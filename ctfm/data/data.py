# Copyright 2025 AI for Oncology Research Group. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data containers for CTFM framework."""

from abc import ABC
from typing import Literal

from torch.utils.data import DataLoader, Dataset

from ctfm.data.dataloaders import DataLoader as CTFMDataLoader


class Data(ABC):
    """Abstract base class for data containers in the CTFM framework.

    This class serves as the foundation for different types of data containers
    used throughout the framework. It provides a common interface for data
    management and organization.
    """

    pass


class TrainerData(Data):
    """Container for training data.

    Manages the relationship between datasets, dataloaders, and the training process.
    It acts as a bridge between the data configuration layer and the training engine.

    Key Responsibilities:

    - Data Organization: Stores training and validation datasets along with their
      corresponding dataloader configurations.
    - Lazy Initialization: Dataloaders are not created until explicitly requested,
      allowing for proper setup in distributed training environments.
    - Engine Integration: Works with the CTFM engine to properly initialize
      dataloaders with distributed training support.
    - Trainer Interface: Provides a clean interface for trainers to access training and validation data

    Lifecycle:

    - Construction: Created with dataset and dataloader configurations
    - Engine Setup: The engine initializes the actual dataloaders
    - Training: Trainers access data through the properties, which ensure dataloaders are properly initialized

    Relationship to Other Components:

    - Trainer: Receives :class:`TrainerData` as a constructor parameter and accesses
      training/validation data through it.
    - Engine: Manages the lifecycle of :class:`TrainerData` and initializes dataloaders.
    - DataLoader: Uses CTFM's custom :class:`~ctfm.data.dataloaders.DataLoader` class for configuration
      and PyTorch's :class:`torch.utils.data.DataLoader` for actual data iteration.

    Args:
        training_datasets: List of PyTorch datasets to use for training. Multiple datasets will be
            concatenated during training to provide a unified training stream.
        training_dataloader: Configuration for the training dataloader. This is an CTFM-specific
            dataloader configuration object that will be used to create the actual
            PyTorch DataLoader during engine setup.
        validation_datasets: List of PyTorch datasets to use for validation. If :obj:`None`, no validation
            will be performed. Multiple validation datasets can be used with either
            individual dataloader configurations or a shared configuration. Default is :obj:`None`.
        validation_dataloaders: List of dataloader configurations for validation datasets. If :obj:`None` and
            validation_datasets is provided, a default configuration will be used.
            The number of dataloaders must be either 1 (shared across all validation
            datasets) or equal to the number of validation datasets. Default is :obj:`None`.
        infinite_sampler_weights: Optional explicit per-dataset weights for
            :class:`~ctfm.data.samplers.WeightedInfiniteSampler` (same length as ``training_datasets``).
        infinite_sampler_weight_mode: ``uniform`` or ``inverse_frequency`` when ``infinite_sampler_weights`` is unset.
        infinite_sampler_dataset_groups: Optional tags per training dataset for inverse-frequency weighting.
        infinite_sampler_group_multipliers: Optional tag -> multiplier map for inverse-frequency weighting.

    Attributes:
        training_dataloader_fn: The training dataloader configuration function/object.
        validation_dataloaders_fn_list: List of validation dataloader configuration functions/objects.
        _training_dataloader: Internal storage for the initialized training dataloader. Set to :obj:`None`
            until :meth:`~ctfm.engine.engine.TrainingEngine.create_trainer_dataloader` is called by the engine.
        _validation_dataloaders: Internal storage for the initialized validation dataloaders. Set to :obj:`None`
            until :meth:`~ctfm.engine.engine.TrainingEngine.create_val_dataloaders` is called by the engine.

    Examples:
        Basic usage with training data only:

            >>> from ctfm.data.data import TrainerData
            >>> from ctfm.data.dataloaders import DataLoader as CTFMDataLoader
            >>> from torch.utils.data import Dataset
            >>>
            >>> # Create datasets
            >>> train_dataset = MyDataset()
            >>>
            >>> # Create dataloader configuration
            >>> train_dataloader_fn = CTFMDataLoader(
            ...     batch_size=32,
            ...     num_workers=4,
            ...     shuffle=True
            ... )
            >>>
            >>> # Create TrainerData
            >>> data = TrainerData(
            ...     training_datasets=[train_dataset],
            ...     training_dataloader=train_dataloader_fn
            ... )

        With validation data:

            >>> val_dataset = MyValidationDataset()
            >>> val_dataloader_config = CTFMDataLoader(
            ...     batch_size=16,
            ...     num_workers=2,
            ...     shuffle=False
            ... )
            >>>
            >>> data = TrainerData(
            ...     training_datasets=[train_dataset],
            ...     training_dataloader=train_dataloader_fn,
            ...     validation_datasets=[val_dataset],
            ...     validation_dataloaders=[val_dataloader_config]
            ... )

        Multiple training datasets:

            >>> data = TrainerData(
            ...     training_datasets=[dataset1, dataset2, dataset3],
            ...     training_dataloader=train_dataloader_fn
            ... )

    Note:
        - The actual PyTorch DataLoader objects are created lazily by the engine
          during the :meth:`ctfm.engine.engine.TrainingEngine.create_trainer_dataloader()` and
          :meth:`ctfm.engine.engine.TrainingEngine.create_val_dataloaders()` methods at the start of the training.
        - Multiple training datasets are automatically concatenated into a single training stream
        - Validation datasets can have individual dataloader configurations or share a common configuration
        - This class is designed to work with distributed training through the CTFM engine
    """

    def __init__(
        self,
        training_datasets: list[Dataset],
        training_dataloader: CTFMDataLoader,
        validation_datasets: list[Dataset] | None = None,
        validation_dataloaders: list[CTFMDataLoader] | None = None,
        infinite_sampler_weights: list[float] | None = None,
        infinite_sampler_weight_mode: Literal["uniform", "inverse_frequency"] = "uniform",
        infinite_sampler_dataset_groups: list[str] | None = None,
        infinite_sampler_group_multipliers: dict[str, float] | None = None,
    ) -> None:
        """Inits :class:`TrainerData`.

        Args:
            training_datasets: List of PyTorch datasets to use for training. Multiple datasets will be
                concatenated during training to provide a unified training stream.
            training_dataloader: Configuration for the training dataloader. This is an CTFM-specific
                dataloader configuration object that will be used to create the actual
                PyTorch DataLoader during engine setup.
            validation_datasets: List of PyTorch datasets to use for validation. If :obj:`None`, no validation
                will be performed. Multiple validation datasets can be used with either
                individual dataloader configurations or a shared configuration. Default is :obj:`None`.
            validation_dataloaders: List of dataloader configurations for validation datasets. If :obj:`None` and
                validation_datasets is provided, a default configuration will be used.
                The number of dataloaders must be either 1 (shared across all validation
                datasets) or equal to the number of validation datasets. Default is :obj:`None`.
            infinite_sampler_weights: Explicit :class:`~ctfm.data.samplers.WeightedInfiniteSampler` weights.
            infinite_sampler_weight_mode: Weighting mode when ``infinite_sampler_weights`` is :obj:`None`.
            infinite_sampler_dataset_groups: Per-dataset group tags for inverse-frequency mode.
            infinite_sampler_group_multipliers: Per-group multipliers for inverse-frequency mode.
        """
        self._training_datasets = training_datasets
        self._validation_datasets = validation_datasets

        self.training_dataloader_fn = training_dataloader
        self.validation_dataloaders_fn_list = validation_dataloaders

        self._infinite_sampler_weights = infinite_sampler_weights
        self._infinite_sampler_weight_mode = infinite_sampler_weight_mode
        self._infinite_sampler_dataset_groups = infinite_sampler_dataset_groups
        self._infinite_sampler_group_multipliers = infinite_sampler_group_multipliers

    def __post_init__(self) -> None:
        """Post init."""
        if self.validation_datasets is not None and self.validation_dataloaders_fn_list is None:
            raise ValueError("Validation dataloaders must be provided if validation datasets are provided.")
        if self.validation_datasets is None and self.validation_dataloaders_fn_list is not None:
            raise ValueError("Validation datasets must be provided if validation dataloaders are provided.")
        if self.validation_datasets is not None and self.validation_dataloaders_fn_list is not None:
            if len(self.validation_dataloaders_fn_list) != len(self.validation_datasets):
                if len(self.validation_dataloaders_fn_list) > 1:
                    raise ValueError(
                        "Number of validation datasets must match number of validation dataloaders "
                        f"when using multiple validation dataloaders. Got {len(self.validation_datasets)} "
                        f"datasets and {len(self.validation_dataloaders_fn_list)} dataloaders."
                    )
        # self._training_dataloader: DataLoader | None = None
        # self._validation_dataloaders: list[DataLoader] | None = None

    @property
    def training_datasets(self) -> list[Dataset]:
        """Get the list of training datasets.

        Returns:
            List of PyTorch datasets used for training.

        Note:
            Multiple training datasets will be automatically concatenated by the engine
            to provide a unified training stream.
        """
        return self._training_datasets

    def resolve_infinite_sampler_weights(self) -> list[float] | None:
        """Resolve per-concat-dataset-index weights for :class:`~ctfm.data.samplers.WeightedInfiniteSampler`.

        Returns:
            Normalized probability weights, or :obj:`None` for uniform sampling (sampler default).
        """
        n = len(self._training_datasets)
        if n == 0:
            return None

        if self._infinite_sampler_weights is not None:
            if len(self._infinite_sampler_weights) != n:
                raise ValueError(
                    f"infinite_sampler_weights length ({len(self._infinite_sampler_weights)}) "
                    f"must match number of training datasets ({n})."
                )
            return list(self._infinite_sampler_weights)

        if self._infinite_sampler_weight_mode == "inverse_frequency":
            from ctfm.data.task_sampling_weights import (
                compute_inverse_frequency_weights,
            )

            lengths = [len(d) for d in self._training_datasets]
            weights, _ = compute_inverse_frequency_weights(
                lengths,
                dataset_groups=self._infinite_sampler_dataset_groups,
                group_multipliers=self._infinite_sampler_group_multipliers,
            )
            return weights

        return None

    @property
    def validation_datasets(self) -> list[Dataset] | None:
        """Get the list of validation datasets.

        Returns:
            List of PyTorch datasets used for validation, or :obj:`None` if no validation datasets are configured.
        """
        return self._validation_datasets


class InferencerData(Data):
    """Container for inference data.

    Manages the relationship between datasets, dataloaders, and the inference process.
    It acts as a bridge between the data configuration layer and the inference engine.
    """

    def __init__(
        self,
        inference_datasets: list[Dataset],
        inference_dataloaders: list[CTFMDataLoader],
    ) -> None:
        """Inits :class:`InferencerData`.

        Args:
            inference_datasets: List of PyTorch datasets to use for inference.
            inference_dataloaders: List of dataloader configurations for inference datasets.
        """
        self._inference_datasets = inference_datasets

        self.inference_dataloaders_fn_list = inference_dataloaders
        # self._inference_dataloaders: list[DataLoader] | None = None

    @property
    def inference_datasets(self) -> list[Dataset]:
        """Get the list of inference datasets.

        Returns:
            List of PyTorch datasets used for inference.
        """
        return self._inference_datasets
