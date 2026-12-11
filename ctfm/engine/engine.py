"""Engines for the CTFM framework."""

import logging
import traceback
from pathlib import Path
from typing import Literal

import lightning as L
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from ctfm import __version__ as ctfm_version
from ctfm.config.loader import build_from_config, instantiate_class_from_config
from ctfm.data.dataloaders import AcceleratedDataLoader
from ctfm.data.dataloaders import DataLoader as CTFMDataLoader
from ctfm.data.datasets import ConcatDataset
from ctfm.data.samplers import SequentialBatchSampler, WeightedInfiniteSampler
from ctfm.engine.engine_config import DefaultConfig
from ctfm.engine.engine_state import EngineState, EngineStatus
from ctfm.engine.hooks import Hook, HookEvent, HookManager
from ctfm.trainers.trainer import Trainer
from ctfm.type_aliases import PathLikeStr
from ctfm.utils import git_hash

__all__ = ["Engine", "TrainingEngine"]


class Engine:
    """Engine focused on component management.

    Args:
        config: Configuration for the engine.
        fabric: Launched Fabric instance.
        experiment_dir: Directory for experiment outputs.
        debug: Whether debug mode is enabled. Default is :obj:`False`. If :obj:`True`,
            this will log debug information. This is useful for debugging but might cause
            performance issues.
    """

    def __init__(
        self,
        config: DefaultConfig,
        fabric: L.Fabric,
        experiment_dir: PathLikeStr,
        debug: bool = False,
    ) -> None:
        """Inits :class:`Engine`.

        Args:
            config: Configuration for the engine.
            fabric: Launched Fabric instance.
            experiment_dir: Directory for experiment outputs.
            debug: Whether debug mode is enabled. Default is :obj:`False`. If :obj:`True`,
                this will log debug information. This is useful for debugging but might cause
                performance issues.
        """
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Core attributes
        self.config = config
        self.fabric = fabric
        self.debug = debug
        self.experiment_dir = experiment_dir

        # Extract configs
        self.extract_configs(config)

        # Set placeholders for model and additional models
        self._model: None | nn.Module = None
        self._additional_models: dict[str, nn.Module] | None = None

        # Setup hook manager placeholder
        self._hook_manager: None | HookManager = None
        self._hooks: dict[str, Hook] | None = None

        # Setup components
        self.setup_components()

        # Initialize engine state
        self.engine_state = EngineState()

    @property
    def device(self) -> torch.device:
        """Get the device."""
        return self.fabric.device

    @property
    def world_size(self) -> int:
        """Get the world size."""
        return self.fabric.world_size

    @property
    def global_rank(self) -> int:
        """Get the global rank."""
        return self.fabric.global_rank

    def get_fabric(self) -> L.Fabric:
        """Get the fabric."""
        return self.fabric

    def get_device(self) -> torch.device:
        """Get the device."""
        return self.device

    def get_global_rank(self) -> int:
        """Get the global rank."""
        return self.global_rank

    def get_world_size(self) -> int:
        """Get the world size."""
        return self.world_size

    def extract_configs(self, config: DefaultConfig) -> None:
        """Extract configs from the config file.

        Args:
            config: Configuration for the engine.
        """
        self.model_config = config.model
        self.additional_models_config = getattr(config, "additional_models", None)
        self.hooks_config = getattr(config, "hooks", None)

    def setup_components(self) -> None:
        """Setup all components.

        :class:`Engine` only has default behavior for the model components and hooks.
        """
        self.setup_model()
        self.setup_additional_models()
        self.setup_hooks()

    def setup_model(self) -> None:
        """Setup the main model.

        This will instantiate the model class from the config and set it as an attribute.
        """
        # Add main model
        self.logger.info("Setting up the main model...")
        self._model = instantiate_class_from_config(self.model_config, recursive=True)
        self._model = self.fabric.setup(self._model)

    @property
    def model(self) -> nn.Module:
        """Get the main model."""
        if self._model is None:
            raise ValueError("Model is not set. Call `setup_model()` first.")
        return self._model

    def get_main_model(self) -> nn.Module:
        """Get the main model.

        Returns:
            The main model instance.
        """
        return self.model

    def setup_additional_models(self) -> None:
        """Setup additional models (if any).

        This will instantiate the additional models classes from the config (if any) and set them as attributes.
        """
        # Add additional models
        self._additional_models = {}
        if self.additional_models_config is not None:
            self.logger.info("Setting up additional models...")
            for name, config in self.additional_models_config.items():
                self.logger.info("Setting up additional model: %s (config: %s)", name, config.__class__.__name__)
                self._additional_models[name] = instantiate_class_from_config(config, recursive=True)
                self._additional_models[name] = self.fabric.setup(self._additional_models[name])

    @property
    def additional_models(self) -> dict[str, nn.Module]:
        """Get all additional models.

        Returns:
            Dictionary mapping additional model names to their instances.

        Raises:
            ValueError: If additional models are not set.
                Need to call :meth:`~ctfm.engine.Engine.setup_additional_models` first.
        """
        if self._additional_models is None:
            raise ValueError("Additional models are not set. Call `setup_additional_models()` first.")
        return self._additional_models

    def get_additional_models(self) -> dict[str, nn.Module]:
        """Get all additional models.

        Returns:
            Dictionary mapping additional model names to their instances.

        Raises:
            ValueError: If additional models are not set.
                Need to call :meth:`~ctfm.engine.Engine.setup_additional_models` first.
        """
        return self.additional_models

    def setup_hooks(self) -> None:
        """Setup hooks.

        This will instantiate the hooks classes from the config (if any) and set them as attributes.
        """
        # Add hooks
        self._hooks = {}
        if self.hooks_config is not None:
            # Setup hook manager
            self._hook_manager = HookManager()
            # Setup and register hooks
            self.logger.info("Setting up hooks...")
            hooks = build_from_config(self.hooks_config)
            for name, hook in hooks.items():
                self.logger.info("Setting up hook: %s (config: %s)", name, hook.__class__.__name__)
                self._hooks[name] = hook
                self._hook_manager.register_hook(hook, hook.get_events())

    @property
    def hooks(self) -> dict[str, Hook]:
        """Get all hooks.

        Returns:
            Dictionary mapping hook names to their :class:`~ctfm.engine.hooks.Hook` instances.
        """
        if self._hooks is None:
            raise ValueError("Hooks are not set. Call `setup_hooks()` first.")
        return self._hooks

    @property
    def hook_manager(self) -> HookManager:
        """Get the hook manager.

        Returns:
            The hook manager instance (:class:`~ctfm.engine.hooks.HookManager`).
        """
        if self._hook_manager is None:
            raise ValueError("Hook manager is not set. Call `setup_hooks()` first.")
        return self._hook_manager

    def _build_checkpoint_state(self) -> dict:
        """Build state dict with actual objects for Fabric checkpoint loading.

        This method builds a state dict containing actual model objects (not state_dicts).
        Fabric's load method will load weights into these objects in-place.

        Returns:
            State dict with model objects that can be passed to ``fabric.load()``.
        """
        state = {"model": self.model}

        # Flatten additional_models to top-level keys (matching save format)
        for name, model in self.additional_models.items():
            state[f"additional_model.{name}"] = model

        return state

    def load_checkpoint(self, checkpoint_path: PathLikeStr) -> dict:
        """Load a checkpoint.

        This method uses Fabric's unified checkpoint loading which works with all
        strategies (single GPU, DDP, FSDP, etc.) by passing actual objects to
        ``fabric.load()`` instead of manually calling ``load_state_dict()``.

        Args:
            checkpoint_path: Path to the checkpoint. This should be a file containing a dictionary of
                checkpointable objects.

        Returns:
            Dictionary containing non-stateful checkpoint items (iteration, git_hash, version, trainer state).
            Empty dict if loading failed.
        """
        self.logger.info("Trying to load checkpoint from %s...", checkpoint_path)
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            self.logger.warning(
                "Checkpoint file %s does not exist. Cannot load checkpoint. Keeping current state...", checkpoint_path
            )
            return {}

        try:
            state = self._build_checkpoint_state()
            try:
                remainder = self.fabric.load(checkpoint_path, state)
            except RuntimeError as e:
                # ``CheckpointHook(trainable_only=True)`` stores only the trainable subset
                # of the model (frozen backbone omitted); load that subset non-strictly.
                if "Missing key" not in str(e) and "Unexpected key" not in str(e):
                    raise
                self.logger.warning(
                    "Checkpoint %s holds a partial model state (trainable-only save); loading non-strictly.",
                    checkpoint_path,
                )
                remainder = self.fabric.load(checkpoint_path, state, strict=False)

            self.logger.info("Successfully loaded model(s) from %s", checkpoint_path)

            # Log version/hash information from remainder
            checkpoint_version = remainder.get("ctfm_version", None)
            if checkpoint_version is not None:
                if checkpoint_version != ctfm_version:
                    self.logger.warning(
                        "Checkpoint CTFM version %s does not match current CTFM version %s. "
                        "This may cause compatibility issues.",
                        checkpoint_version,
                        ctfm_version,
                    )
                else:
                    self.logger.info("Checkpoint CTFM version: %s", checkpoint_version)

            checkpoint_git_hash = remainder.get("git_hash", None)
            if checkpoint_git_hash is not None:
                if checkpoint_git_hash != git_hash():
                    self.logger.warning(
                        "Checkpoint git hash %s does not match current git hash %s. "
                        "This may cause compatibility issues.",
                        checkpoint_git_hash,
                        git_hash(),
                    )
                else:
                    self.logger.info("Checkpoint git hash: %s", checkpoint_git_hash)

            return remainder

        except Exception as e:
            self.logger.warning(
                "Failed to load checkpoint from %s with error: %s. Keeping current state...", checkpoint_path, e
            )
            return {}

    def get_all_models(self) -> dict[str, nn.Module]:
        """Get all models (main model + additional models).

        Returns:
            Dictionary mapping model names to their instances.
        """
        models = {**self.get_additional_models(), "model": self.get_main_model()}
        return models

    @staticmethod
    def setup_dataloader(
        dataset: Dataset | ConcatDataset,
        dataloader_fn: CTFMDataLoader,
        global_rank: int,
        world_size: int,
        device: torch.device | None = None,
        weights: list[float] | None = None,
        sampler_type: Literal["infinite", "sequential"] = "infinite",
    ) -> tuple[DataLoader, bool]:
        """Setup a dataloader with batch sampling.

        Args:
            dataset: The dataset to load.
            dataloader_fn: The dataloader class to use.
            global_rank: The global rank of the process.
            world_size: The total number of processes.
            device: The device to use in case the requested dataloader is an accelerated dataloader
                (:class:`~ctfm.data.dataloaders.AcceleratedDataLoader`). Default is :obj:`None`. If :obj:`None`,
                the device will be inferred.
            weights: Weights for the weighted infinite sampler when using ``sampler_type="infinite"``
                with multiple datasets. Default is :obj:`None`.
            sampler_type: The type of sampler to use for the dataloader. Can be ``"infinite"`` or ``"sequential"``.
                Default is ``"infinite"``.

        Returns:
            The dataloader and a boolean indicating whether the sampler requires fabric setup.
        """
        if sampler_type == "infinite":  # This is for training - infinite stream of data
            sampler = WeightedInfiniteSampler(
                dataset, shuffle=True, global_rank=global_rank, world_size=world_size, weights=weights
            )

            # Only pass device parameter for accelerated dataloaders
            if isinstance(dataloader_fn, AcceleratedDataLoader):
                dataloader = dataloader_fn(dataset, sampler=sampler, device=device)
            else:
                dataloader = dataloader_fn(dataset, sampler=sampler)

            requires_fabric_setup = getattr(sampler, "_requires_fabric_setup", True)

        else:
            # This is for validation most likely - sequential data, each batch contains slices from a single volume
            batch_sampler = SequentialBatchSampler(
                dataset,
                batch_size=dataloader_fn.batch_size or 1,
                global_rank=global_rank,
                world_size=world_size,
            )

            # Only pass device parameter for accelerated dataloaders
            if isinstance(dataloader_fn, AcceleratedDataLoader):
                dataloader = dataloader_fn(dataset, batch_sampler=batch_sampler, device=device)
            else:
                dataloader = dataloader_fn(dataset, batch_sampler=batch_sampler)

            requires_fabric_setup = getattr(batch_sampler, "_requires_fabric_setup", True)

        return dataloader, requires_fabric_setup


class TrainingEngine(Engine):
    """Engine for training.

    Args:
        config: Configuration for the engine.
        fabric: Launched Fabric instance.
        experiment_dir: Directory for experiment outputs.
        resume_checkpoint_path: Path to the checkpoint to resume from. Default is :obj:`None`.
        debug: Whether debug mode is enabled. Default is ``False``.
    """

    def __init__(
        self,
        config: DefaultConfig,
        fabric: L.Fabric,
        experiment_dir: PathLikeStr,
        resume_checkpoint_path: PathLikeStr | None = None,
        debug: bool = False,
    ):
        """Inits :class:`TrainingEngine`.

        Args:
            config: Configuration for the engine.
            fabric: Launched Fabric instance.
            experiment_dir: Directory for experiment outputs.
            resume_checkpoint_path: Path to the checkpoint to resume from. Default is :obj:`None`.
            debug: Whether debug mode is enabled. Default is ``False``.
        """
        super().__init__(config, fabric, experiment_dir, debug=debug)

        self.resume_checkpoint_path = resume_checkpoint_path

        # Set placeholders for trainer
        self._trainer: Trainer | None = None

        # Setup trainer
        self.setup_trainer()

    @override
    def extract_configs(self, config: DefaultConfig) -> None:
        """Extract configs from the config file.

        This method is overridden to extract the trainer config as well.

        Args:
            config: Configuration for the engine.
        """
        super().extract_configs(config)
        self.trainer_config = getattr(config, "trainer")

    def setup_trainer(self) -> None:
        """Setup the trainer."""
        self.logger.info("Setting up the trainer...")

        # Instantiate the trainer recursively (i.e. all object parameters are also instantiated)
        self._trainer = instantiate_class_from_config(self.trainer_config, recursive=True)
        self.setup_trainer_components()

        if self.resume_checkpoint_path:
            self.load_checkpoint(self.resume_checkpoint_path)

    def setup_trainer_components(self) -> None:
        """Setup the trainer components.

        This will
            - Set the model and additional models on the trainer
            - Call the trainer's setup_components() method to setup the optimizer and LR scheduler
            - Connect the hook manager to the trainer
            - Set the experiment directory on the trainer for checkpointing
            - Connect engine state to trainer

        """
        self.trainer.fabric = self.get_fabric()
        self.trainer.model = self.get_main_model()
        self.trainer.additional_models = self.get_additional_models()
        self.trainer.setup_components()

        # Connect hook manager to trainer
        self.trainer.hook_manager = self.hook_manager

        # Set experiment directory on trainer for checkpointing
        self.trainer.experiment_dir = self.experiment_dir

        # Connect engine state to trainer
        self.trainer.engine_state = self.engine_state

        # Propagate debug mode to trainer
        self.trainer.debug = self.debug

    @property
    def trainer(self) -> Trainer:
        """Get the trainer.

        Returns:
            The trainer instance (of type :class:`~ctfm.trainers.trainers.Trainer`).
        """
        if self._trainer is None:
            raise ValueError("Trainer is not set. Call `setup_trainer()` first.")
        return self._trainer

    def create_trainer_dataloader(self) -> DataLoader:
        """Create a dataloader for training.

        This will concatenate all training datasets and provide an infinite stream of data for training.

        Returns:
            The training dataloader.
        """

        train_dataset = self.create_concat_dataset(self.trainer.data.training_datasets)
        sampler_weights = self.trainer.data.resolve_infinite_sampler_weights()
        train_dataloader, requires_fabric_setup = self.setup_dataloader(
            dataset=train_dataset,
            dataloader_fn=self.trainer.data.training_dataloader_fn,
            global_rank=self.get_global_rank(),
            world_size=self.get_world_size(),
            device=self.get_device(),
            weights=sampler_weights,
            sampler_type="infinite",
        )

        train_dataloader = self.fabric.setup_dataloaders(
            train_dataloader, use_distributed_sampler=requires_fabric_setup
        )

        # We pass only one dataloader so output is a single DataLoader. type error is a false positive.
        return train_dataloader  # type: ignore

    def create_val_dataloaders(self) -> list[DataLoader] | None:
        """Create validation dataloaders.

        This will create a dataloader for each validation dataset. In configuration can be determined whether to use
        identical dataloader setups for each validation dataset, or to apply individual configuration for each
        dataloader per dataset.

        Returns:
            The validation dataloaders. Can be :obj:`None` if no validation datasets are configured.
        """
        if not self.trainer.data.validation_datasets or not self.trainer.data.validation_dataloaders_fn_list:
            return None

        val_dataloaders = []

        if len(self.trainer.data.validation_dataloaders_fn_list) > 1:
            # Different dataloader setup for each validation dataset
            for val_dataset, val_dataloader_fn in zip(
                self.trainer.data.validation_datasets, self.trainer.data.validation_dataloaders_fn_list
            ):
                val_dataloader, requires_fabric_setup = self.setup_dataloader(
                    dataset=val_dataset,
                    dataloader_fn=val_dataloader_fn,
                    global_rank=self.get_global_rank(),
                    world_size=self.get_world_size(),
                    device=self.get_device(),
                    sampler_type="sequential",
                )
                val_dataloader = self.fabric.setup_dataloaders(
                    val_dataloader, use_distributed_sampler=requires_fabric_setup
                )
                val_dataloaders.append(val_dataloader)
        else:
            # Same dataloader setup for each validation dataset
            for val_dataset in self.trainer.data.validation_datasets:
                val_dataloader, requires_fabric_setup = self.setup_dataloader(
                    dataset=val_dataset,
                    dataloader_fn=self.trainer.data.validation_dataloaders_fn_list[0],
                    global_rank=self.get_global_rank(),
                    world_size=self.get_world_size(),
                    device=self.get_device(),
                    sampler_type="sequential",
                )
                val_dataloader = self.fabric.setup_dataloaders(
                    val_dataloader, use_distributed_sampler=requires_fabric_setup
                )
                val_dataloaders.append(val_dataloader)

        return val_dataloaders

    @staticmethod
    def create_concat_dataset(datasets: list[Dataset]) -> ConcatDataset:
        """Create a concatenated dataset from a list of datasets.

        Useful for training on multiple datasets.

        Args:
            datasets: List of datasets to concatenate.

        Returns:
           The concatenated dataset.
        """
        return ConcatDataset(datasets)

    def get_trainer_optimizer(self) -> Optimizer:
        """Get the trainer optimizer.

        Returns:
            The optimizer instance.
        """
        return self.trainer.optimizer

    def get_trainer_lr_scheduler(self) -> LRScheduler | None:
        """Get the trainer learning rate scheduler (can be :obj:`None`).

        Returns:
            The scheduler instance. Can be :obj:`None` if no scheduler is configured.
        """
        return self.trainer.lr_scheduler

    def train(self) -> None:
        """Setup training logic and run :meth:`~ctfm.trainers.trainers.Trainer.train()`.

        This method will:
        - Create dataloaders
        - Set training state
        - Trigger training start event
        - Call trainer's training method with remaining iterations, start iteration and dataloaders
        - Set training state to ``False``
        """

        # Setup dataloaders for the trainer
        train_dataloader = self.create_trainer_dataloader()
        val_dataloaders = self.create_val_dataloaders()

        # Set training state
        self.engine_state.is_training = True

        try:
            # Call trainer's training method with remaining iterations, start iteration and dataloaders
            self.trainer.train(
                start_iteration=self.engine_state.iteration,
                train_dataloader=train_dataloader,
                val_dataloaders=val_dataloaders,
            )

        except KeyboardInterrupt as e:
            self.engine_state.status = EngineStatus.INTERRUPTED
            self.trainer.trigger_hook_event(
                HookEvent.EXCEPTION,
                iteration=self.engine_state.iteration,
                exception=e,
                where=f"{self.__class__.__name__}:train",
                message="Training interrupted by keyboard interrupt.",
            )
            raise e

        except Exception as e:
            self.engine_state.status = EngineStatus.CRASHED
            raise e

        finally:
            # Set training state to False
            self.engine_state.is_training = False

            # Log training completion
            self.logger.info(
                "Training completed at iteration %d with status: %s",
                self.engine_state.iteration,
                self.engine_state.status,
            )

    @override
    def _build_checkpoint_state(self) -> dict:
        """Build state dict with all training objects for Fabric checkpoint loading.

        Extends parent to include optimizer and lr_scheduler.

        Returns:
            State dict with model and training objects that can be passed to ``fabric.load()``.
        """
        state = super()._build_checkpoint_state()

        # Add optimizer
        state["optimizer"] = self.trainer.optimizer

        # Add lr_scheduler if available
        if self.trainer.lr_scheduler is not None:
            state["lr_scheduler"] = self.trainer.lr_scheduler

        return state

    @override
    def load_checkpoint(self, checkpoint_path: PathLikeStr) -> dict:
        """Load training specific components from a checkpoint.

        This method uses Fabric's unified checkpoint loading which works with all
        strategies (single GPU, DDP, FSDP, etc.) by passing actual objects.
        Model, additional models, optimizer, and lr_scheduler are loaded in one call.

        Args:
            checkpoint_path: Path to the checkpoint file to load training components from.
        """
        remainder = super().load_checkpoint(checkpoint_path)

        if not remainder:
            self.logger.warning("Model loading failed. Starting from scratch...")
            return {}

        self.logger.info("Successfully loaded optimizer and scheduler from %s", checkpoint_path)

        # Load trainer-specific state from remainder
        if "trainer" in remainder:
            try:
                self.trainer.load_checkpoint_state(remainder["trainer"])
                self.logger.info("Successfully loaded trainer state from %s", checkpoint_path)
            except Exception as e:
                self.logger.warning(
                    "Failed to load trainer state from checkpoint with error: %s. "
                    "Continuing without it... Full traceback:\n%s",
                    e,
                    traceback.format_exc(),
                )

        # Restore iteration from remainder
        if "iteration" in remainder:
            iteration = remainder["iteration"]
            self.logger.info("Resuming from iteration: %s", iteration)
            self.engine_state.iteration = iteration

        return remainder
