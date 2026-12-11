"""Inference utilities for CTFM."""

import logging
from abc import ABC
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
from lightning.fabric import Fabric

from ctfm.data.data import InferencerData
from ctfm.data.samplers import SequentialBatchSampler
from ctfm.fabric import all_gather_object, gather_and_concat_dict_of_tensors
from ctfm.losses.base import CTFMLoss, LossResult
from ctfm.losses.loss_utils import MissingLossType, compute_and_sum_losses
from ctfm.metrics.base import CTFMMetric, MetricResult
from ctfm.metrics.metric_utils import MissingMetricType, compute_and_gather_metrics
from ctfm.visualization.base import BaseVisualizer


def _record_task_name(sample_task_name: str, task_index: int) -> str:
    """Task name written to the per-case record for output column ``task_index``.

    Single-task samples carry their own ``task_name``. Multi-label rows carry a
    dataset-level name (``"amos"``); for those, the canonical ``dataset:target``
    of the column is used when it belongs to that dataset, so joint runs score
    per task instead of lumping 15 columns under one name.
    """
    from ctfm.data.datasets.ct_classification import CANONICAL_TASKS

    canonical = CANONICAL_TASKS[task_index] if task_index < len(CANONICAL_TASKS) else None
    if sample_task_name and sample_task_name != "unknown":
        if ":" not in sample_task_name and canonical is not None and canonical.startswith(f"{sample_task_name}:"):
            return canonical
        return sample_task_name
    return canonical if canonical is not None else f"task_{task_index}"

logger = logging.getLogger(__name__)

try:
    from ctfm.data.datasets.ct_classification import (
        CANONICAL_TASKS as _CANONICAL_TASKS,
    )
except Exception:  # pragma: no cover
    _CANONICAL_TASKS = ()


@dataclass
class InferencerResult:
    """Result of an inference run."""

    outputs: list[dict[str, Any]]
    """List of inference outputs."""

    metrics: dict[str, dict[str, MetricResult] | None] | None
    """Per-volume metrics: filename -> {metric_name -> MetricResult}, averaged over slices in that volume."""

    mean_metrics: dict[str, MetricResult] | None
    """Global mean metrics: {metric_name -> MetricResult}, averaged over volumes (filenames)."""

    losses: dict[str, LossResult] | None
    """Per-volume losses: filename -> LossResult, averaged over slices in that volume."""

    mean_losses: LossResult | None
    """Global mean losses: {loss_name -> LossResult}, averaged over volumes (filenames)."""

    visualizations: dict[str, Any] | None
    """Dictionary of visualization results."""

    per_case_records: list[dict[str, Any]] | None = None
    """Flat per-case prediction records (gathered across ranks)."""


class Inferencer(ABC):

    def __init__(
        self,
        data: InferencerData | None = None,  # Optional: None for Validator, required for standalone Inferencer
        losses: Sequence[CTFMLoss] | None = None,
        metrics: Sequence[CTFMMetric] | None = None,
        visualizations: Sequence[BaseVisualizer] | None = None,
    ):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Data (optional - None when used as Validator, provided for standalone inference)
        self._data = data

        # Functions and settings (set in constructor)
        if not losses and not metrics and not visualizations:
            raise ValueError("Either losses, metrics, or visualizations must be provided.")

        self._losses = list(losses or [])
        self._metrics = list(metrics or [])
        self._visualizations = list[BaseVisualizer](visualizations or [])
        self._seen_visualizations: set[str] = set()

        # Runtime components (set later via properties, similar to Trainer)
        self._fabric: Fabric | None = None
        self._model: nn.Module | None = None
        self._additional_models: dict[str, nn.Module] = {}
        self._additional_models_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    # --- Properties ---

    @property
    def data(self) -> InferencerData:
        """Data containing inference dataloaders.

        Returns:
            InferencerData instance.
        """
        if self._data is None:
            raise ValueError("Data is not set. Assign it via constructor or `inferencer._data = data`.")
        return self._data

    @property
    def fabric(self) -> Fabric:
        """Fabric instance for device management and distributed coordination.

        Returns:
            The fabric instance.

        Raises:
            ValueError: If fabric is not set.
        """
        if self._fabric is None:
            raise ValueError("Fabric is not set. Assign it via `inferencer.fabric = fabric`.")
        return self._fabric

    @property
    def device(self) -> torch.device:
        """Device for inference.

        Returns:
            Device.
        """
        return self.fabric.device

    @property
    def model(self) -> nn.Module:
        """Main model for inference.

        Returns:
            The main model.

        Raises:
            ValueError: If model is not set.
        """
        if self._model is None:
            raise ValueError("Model is not set. Assign it via `inferencer.model = model`.")
        return self._model

    @property
    def additional_models(self) -> dict[str, nn.Module]:
        """Additional models for inference.

        Returns:
            The additional models.
        """
        return self._additional_models

    @property
    def losses(self) -> list[CTFMLoss]:
        """Losses to compute during inference.

        Returns:
            List of loss objects.
        """
        return self._losses

    @property
    def metrics(self) -> list[Any]:
        """Metrics to compute during inference.

        Returns:
            List of metric objects.
        """
        return self._metrics

    @property
    def visualizations(self) -> list[BaseVisualizer]:
        """Visualizers to generate during inference.

        Returns:
            List of visualizer objects.
        """
        return self._visualizations

    # --- Setters ---

    @fabric.setter
    def fabric(self, fabric: Fabric) -> None:
        """Set the fabric instance.

        Args:
            fabric: The fabric instance to set.
        """
        if self._fabric is not None:
            self.logger.warning("Inferencer: Fabric is not None. Overwriting previously set fabric.")
        self._fabric = fabric

    @model.setter
    def model(self, model: nn.Module) -> None:
        """Set the main model.

        Args:
            model: The model to set.
        """
        if self._model is not None:
            self.logger.warning("Inferencer: Model is not None. Overwriting previously set model.")
        self._model = model

    @additional_models.setter
    def additional_models(self, models: dict[str, nn.Module]) -> None:
        """Set the additional models.

        Args:
            models: The additional models to set.
        """
        if self._additional_models:
            self.logger.warning("Inferencer: Overwriting previously set additional models.")
        self._additional_models = models

    @property
    def additional_models_fn(self) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
        """Function to run additional models.

        Returns:
            The function to run additional models, or None if not set.
        """
        return self._additional_models_fn

    @additional_models_fn.setter
    def additional_models_fn(self, fn: Callable[[dict[str, Any]], dict[str, Any]] | None) -> None:
        """Set the function to run additional models.

        Args:
            fn: The function to set.
        """
        self._additional_models_fn = fn

    # --- Forward pass implementation ---

    def _forward_pass(self, batch: dict[str, Any], iteration: int | None = None) -> dict[str, Any]:
        """Forward pass implementation.

        Default implementation simply calls the model with the batch data.
        Subclasses (like Validator) can override this to use custom forward logic.

        Args:
            batch: Input batch containing data to pass to model.
            iteration: Current iteration (unused in default implementation).
        """
        raise NotImplementedError("Subclasses must implement this method.")

    # --- Inference methods ---

    def infer(self, dataloaders: list[torch.utils.data.DataLoader]) -> InferencerResult:
        """Run inference using the provided dataloaders.

        This method iterates over the provided dataloaders, runs the forward pass on
        each batch, and optionally computes metrics, losses, and visualizations (for
        each volume the middle slice is used). Metrics/losses/visualizations are
        enabled when the corresponding ``_metrics``, ``_losses``, or ``_visualizations``
        attributes are set.

        Args:
            dataloaders: List of dataloaders to run inference on.
                It's expected that each dataloader should have a batch_sampler that is an instance of
                :class:`~ctfm.data.samplers.SequentialBatchSampler`.

        Returns:
            InferencerResult containing the inference results.
        """

        for dl in dataloaders:
            if not isinstance(dl.batch_sampler, SequentialBatchSampler):
                raise ValueError(
                    f"SequentialBatchSampler is required for inference. Got {type(dl.batch_sampler)} instead."
                )

        all_outputs: list[dict[str, Any]] = []

        # Set the models to evaluation mode
        if self._model is not None:
            self._model.eval()
        if self._additional_models:
            for model in self._additional_models.values():
                model.eval()

        inference_str = "validation" if "val" in self.__class__.__name__.lower() else "inference"

        # Reset epoch-level accumulating metrics (e.g. AUROC) at the start of each pass.
        # Metrics that want epoch-level accumulation expose a reset_accumulator() method.
        for _metric in self._metrics:
            if hasattr(_metric, "reset_accumulator"):
                _metric.reset_accumulator()

        # ------------------------------------------------------------
        # Visualization budget (GLOBAL, split per-rank)
        # ------------------------------------------------------------
        viz_sample_count = max((v.num_samples for v in self._visualizations), default=0) if self._visualizations else 0

        per_rank_viz_budget = 0  # Number of samples that this rank is allowed to visualize, defaults to 0
        if viz_sample_count > 0:
            q, r = divmod(viz_sample_count, self.fabric.world_size)
            per_rank_viz_budget = q + (self.fabric.global_rank >= self.fabric.world_size - r)

        # ------------------------------------------------------------
        # Planned workload logging
        # ------------------------------------------------------------
        local_batches = 0
        local_samples = 0
        for dl in dataloaders:
            assert dl.batch_sampler is not None
            for idxs in dl.batch_sampler:
                local_batches += 1
                local_samples += len(idxs)

        total_batches = self.fabric.all_reduce(
            torch.tensor(local_batches, device=self.fabric.device), reduce_op="sum"
        ).item()
        total_samples = self.fabric.all_reduce(
            torch.tensor(local_samples, device=self.fabric.device), reduce_op="sum"
        ).item()

        self.logger.info(
            f"Starting {inference_str}... Evaluating {total_samples} samples, over {total_batches} batches. "
            f"This process has {local_samples}/{total_samples} samples over {local_batches}/{total_batches} batches."
        )

        # ------------------------------------------------------------
        # Accumulators
        # ------------------------------------------------------------
        per_file_metric_sum: dict[str, dict[str, MetricResult]] = defaultdict(
            dict
        )  # filename -> {metric_name -> MetricResult}
        per_file_loss_sum: dict[str, LossResult] = {}  # filename -> LossResult
        per_file_slice_count: dict[str, int] = defaultdict(int)  # filename -> number of slices

        # middle-slice visualization contexts (ONE per volume)
        rep_context_by_file: dict[str, dict[str, Any]] = {}  # filename -> context
        per_case_records_local: list[dict[str, Any]] = []

        # ------------------------------------------------------------
        # Main inference loop
        # ------------------------------------------------------------
        with torch.no_grad():
            for dl in dataloaders:
                assert dl.batch_sampler is not None
                for batch_indices, batch in zip(dl.batch_sampler, dl):
                    batch = self.fabric.to_device(batch)

                    try:
                        data = getattr(dl.dataset, "data")
                    except (AttributeError, ValueError):
                        data = None
                    filename = data[batch_indices[0]][0] if data is not None else str(batch_indices[0])
                    batch_size = len(batch_indices)

                    per_file_slice_count[filename] += batch_size

                    context, outputs = self._build_context(batch, iteration=None)
                    all_outputs.append(outputs)

                    # -------- per-case records (classification-style exports) --------
                    probs = context.get("probabilities", None)
                    logits = context.get("logits", None)
                    label_vec = context.get("label_vec", None)
                    label_alt = context.get("label", None)
                    label_mask = context.get("label_mask", None)
                    case_ids = context.get("case_id", None)
                    dataset_names = context.get("dataset_name", None)
                    task_names = context.get("task_name", None)
                    if (
                        torch.is_tensor(probs)
                        and torch.is_tensor(logits)
                        and (torch.is_tensor(label_vec) or torch.is_tensor(label_alt))
                        and torch.is_tensor(label_mask)
                        and probs.ndim == 2
                        and logits.ndim == 2
                    ):
                        bsz, num_tasks = probs.shape
                        # Normalize metadata to list[str] length B
                        if isinstance(case_ids, list):
                            case_ids_l = [str(x) for x in case_ids]
                        elif isinstance(case_ids, str):
                            case_ids_l = [case_ids] * bsz
                        else:
                            case_ids_l = [filename] * bsz

                        if isinstance(dataset_names, list):
                            dataset_names_l = [str(x) for x in dataset_names]
                        elif isinstance(dataset_names, str):
                            dataset_names_l = [dataset_names] * bsz
                        else:
                            dataset_names_l = ["amos"] * bsz

                        if isinstance(task_names, list):
                            task_names_l = [str(x) for x in task_names]
                        elif isinstance(task_names, str):
                            task_names_l = [task_names] * bsz
                        else:
                            task_names_l = ["unknown"] * bsz

                        probs_cpu = probs.detach().cpu()
                        logits_cpu = logits.detach().cpu()
                        labels_src = label_vec if torch.is_tensor(label_vec) else label_alt
                        labels_cpu = labels_src.detach().cpu()
                        mask_cpu = label_mask.detach().cpu().bool()
                        for b in range(bsz):
                            active = torch.where(mask_cpu[b])[0]
                            # Export only explicitly known/annotated tasks for this sample.
                            active_idxs = active.tolist()
                            if len(active_idxs) == 0:
                                continue
                            for t in active_idxs:
                                p1 = float(probs_cpu[b, t].item())
                                l1 = float(logits_cpu[b, t].item())
                                y = int(labels_cpu[b, t].item())
                                pred = int(p1 >= 0.5)
                                # Derive stable task/disease names when explicit task_name is not provided in batch.
                                task_name_str = _record_task_name(
                                    task_names_l[b] if b < len(task_names_l) else "unknown", t
                                )
                                disease_name = task_name_str.split(":", 1)[1] if ":" in task_name_str else task_name_str

                                per_case_records_local.append(
                                    {
                                        "filename": case_ids_l[b] if b < len(case_ids_l) else filename,
                                        "dataset_name": dataset_names_l[b] if b < len(dataset_names_l) else "unknown",
                                        "task_name": task_name_str,
                                        "task_index": int(t),
                                        "label": y,
                                        "prediction": pred,
                                        "logit": l1,
                                        "probability": p1,
                                        "logit_class_1": l1,
                                        "logit_class_0": -l1,
                                        "prob_class_1": p1,
                                        "prob_class_0": 1.0 - p1,
                                        "disease_name": disease_name,
                                    }
                                )

                    # -------- per-case records (segmentation: per-class Dice from the model) --------
                    dice = context.get("dice", None)
                    dice_valid = context.get("dice_valid", None)
                    if torch.is_tensor(dice) and torch.is_tensor(dice_valid) and dice.ndim == 2 and dice.shape == dice_valid.shape:
                        bsz, num_classes = dice.shape
                        if isinstance(case_ids, list):
                            case_ids_l = [str(x) for x in case_ids]
                        elif isinstance(case_ids, str):
                            case_ids_l = [case_ids] * bsz
                        else:
                            case_ids_l = [filename] * bsz
                        if isinstance(dataset_names, list):
                            dataset_names_l = [str(x) for x in dataset_names]
                        elif isinstance(dataset_names, str):
                            dataset_names_l = [dataset_names] * bsz
                        else:
                            dataset_names_l = ["unknown"] * bsz
                        dice_cpu = dice.detach().cpu().float()
                        valid_cpu = dice_valid.detach().cpu().bool()
                        for b in range(bsz):
                            for c in range(num_classes):
                                per_case_records_local.append(
                                    {
                                        "filename": case_ids_l[b] if b < len(case_ids_l) else filename,
                                        "dataset_name": dataset_names_l[b] if b < len(dataset_names_l) else "unknown",
                                        "class_index": int(c),
                                        "dice": float(dice_cpu[b, c].item()),
                                        "valid": bool(valid_cpu[b, c].item()),
                                    }
                                )

                    # -------- Visualization: using the middle slice of the volume --------
                    if (
                        self._visualizations
                        and viz_sample_count > 0
                        and filename not in rep_context_by_file
                        and len(rep_context_by_file) < per_rank_viz_budget
                    ):
                        volume_indices = getattr(dl.dataset, "volume_indices", None)
                        if volume_indices is not None and filename in volume_indices:
                            start, end = volume_indices[filename]
                        # Use the middle slice of the volume to generate the visualization
                        # We assume that the batch_sampler is a SequentialBatchSampler,
                        # so we can use the index of the middle slice
                        mid_idx = (start + end - 1) // 2
                        if mid_idx in batch_indices:
                            pos = batch_indices.index(mid_idx)
                            single = {}
                            for k, v in batch.items():
                                if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == batch_size:
                                    single[k] = v[pos : pos + 1]
                                else:
                                    single[k] = v
                            ctx_single, _ = self._build_context(single, iteration=None)
                            rep_context_by_file[filename] = ctx_single

                    # -------- losses --------
                    if self._losses:
                        loss_res = compute_and_sum_losses(
                            losses=self._losses,
                            context=context,
                            arg_bindings={l: getattr(l, "arg_bindings") for l in self._losses},
                            missing=MissingLossType.SKIP,  # If missing context for computing the loss, skip it
                            prefix_components=False,
                        )  # LossResult containing all losses as components.
                        # We use the sum since total loss is something that makes sense for losses, but not for metrics.
                        loss_res = loss_res.to("cpu")  # move to CPU to allow aggregation across ranks later
                        per_file_loss_sum[filename] = (
                            loss_res if filename not in per_file_loss_sum else per_file_loss_sum[filename] + loss_res
                        )
                        del loss_res

                    # -------- metrics --------
                    if self._metrics:
                        metrics_res = compute_and_gather_metrics(
                            metrics=self._metrics,
                            context=context,
                            arg_bindings={m: getattr(m, "arg_bindings") for m in self._metrics},
                            missing=MissingMetricType.SKIP,  # If missing context for computing the metric, skip it
                            prefix_components=False,
                        )  # dict of MetricResult objects, one for each metric
                        for k, v in metrics_res.items():
                            v = v.to("cpu")  # move to CPU to allow aggregation across ranks later
                            per_file_metric_sum[filename][k] = (
                                v if k not in per_file_metric_sum[filename] else per_file_metric_sum[filename][k] + v
                            )
                        del metrics_res

        # ------------------------------------------------------------
        # Per-file means (local)
        # ------------------------------------------------------------
        per_file_metrics_mean_local = None
        if self._metrics:
            per_file_metrics_mean_local = {
                fn: {k: v / per_file_slice_count[fn] for k, v in md.items()} for fn, md in per_file_metric_sum.items()
            }

        per_file_losses_mean_local = None
        if self._losses:
            per_file_losses_mean_local = {fn: v / per_file_slice_count[fn] for fn, v in per_file_loss_sum.items()}

        # ------------------------------------------------------------
        # Distributed merge
        # ------------------------------------------------------------
        if per_file_metrics_mean_local is not None:
            gathered = all_gather_object(self.fabric, per_file_metrics_mean_local)
            per_file_metrics_mean = self._merge_dicts_by_update(gathered)
        else:
            per_file_metrics_mean = None

        if per_file_losses_mean_local is not None:
            gathered = all_gather_object(self.fabric, per_file_losses_mean_local)
            per_file_losses_mean = self._merge_dicts_by_update(gathered)
        else:
            per_file_losses_mean = None

        gathered_records = all_gather_object(self.fabric, per_case_records_local)
        per_case_records: list[dict[str, Any]] = [r for chunk in gathered_records for r in chunk]

        # ------------------------------------------------------------
        # Global means (over volumes)
        # ------------------------------------------------------------
        mean_metrics = None
        if per_file_metrics_mean:
            tmp = defaultdict(list)
            for md in per_file_metrics_mean.values():
                for k, v in md.items():
                    tmp[k].append(v)
            mean_metrics = {k: sum(vs) / len(vs) for k, vs in tmp.items()}

        # Epoch-level accumulating metrics see only each rank's sampler shard until we merge.
        # Without merge_distributed, multi-GPU validation can mark tasks single-class by mistake.
        for _metric in self._metrics:
            merge_fn = getattr(_metric, "merge_distributed", None)
            if callable(merge_fn):
                merge_fn(self.fabric)

        # Override averaged placeholders with epoch-level results for accumulating metrics.
        # Metrics that accumulate predictions across the full validation set expose a
        # get_epoch_result() method.  Its output replaces the per-batch averaged result,
        # giving statistically correct dataset-level metrics such as AUROC.
        for _metric in self._metrics:
            if hasattr(_metric, "get_epoch_result"):
                _epoch_result = _metric.get_epoch_result()
                if _epoch_result is not None:
                    _key = _metric.display_name
                    if mean_metrics is None:
                        mean_metrics = {}
                    mean_metrics[_key] = _epoch_result

        mean_losses: LossResult | None = None
        if per_file_losses_mean:
            vals = list(per_file_losses_mean.values())
            # Sum the LossResult objects properly
            if vals:
                total = vals[0]
                for v in vals[1:]:
                    total = total + v
                mean_losses = total / len(vals)

        # ------------------------------------------------------------
        # Visualizations
        # ------------------------------------------------------------
        visualizations = None
        if self._visualizations and viz_sample_count > 0:
            contexts = list(rep_context_by_file.values())
            visualizations = self._generate_visualizations(contexts)

            # Gather and concatenate the visualizations across all ranks
            visualizations = gather_and_concat_dict_of_tensors(
                self.fabric,
                visualizations,
                dim=0,
                device=self.fabric.device,
            )

        self.logger.info(f"{inference_str.capitalize()} completed.")

        return InferencerResult(
            outputs=all_outputs,
            metrics=per_file_metrics_mean,
            mean_metrics=mean_metrics,
            losses=per_file_losses_mean,
            mean_losses=mean_losses,
            visualizations=visualizations,
            per_case_records=per_case_records,
        )

    def _generate_visualizations(self, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate visualizations from sampled contexts.

        Args:
            contexts: List of context dictionaries from inference.

        Returns:
            Dictionary of visualization artifacts.
        """
        all_visualizations = {}

        for visualizer in self._visualizations:

            # Skip if visualizer is only once and has already been seen
            if visualizer.only_once and visualizer.name in self._seen_visualizations:
                continue

            # Generate visualizations
            viz_results = visualizer.visualize(contexts)
            all_visualizations.update(viz_results)

            # Add visualizer name to seen visualizations to avoid generating the same visualization again
            self._seen_visualizations.add(visualizer.name)

        return all_visualizations

    def _build_context(self, batch: dict[str, Any], iteration: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build context dictionary from batch and forward pass outputs.

        Args:
            batch: Input batch
            iteration: Current iteration (None for validation)

        Returns:
            Tuple of (context, outputs) where context contains batch + outputs
        """
        outputs = self._forward_pass(batch, iteration)
        context: dict[str, Any] = dict(batch)
        context["batch"] = batch
        context["outputs"] = outputs
        context["main_model_output"] = outputs

        # Expose output entries for binding
        if isinstance(outputs, dict):
            for k, v in outputs.items():
                context.setdefault(k, v)

        return context, outputs

    def _merge_dicts_by_update(self, dicts: list[dict[str, Any]]) -> dict[str, Any]:
        """Merge dicts assuming keys are disjoint.

        Args:
            dicts: List of dictionaries to merge.

        Returns:
            Merged dictionary.
        """
        merged: dict[str, Any] = {}
        for d in dicts:
            merged.update(d)
        return merged
