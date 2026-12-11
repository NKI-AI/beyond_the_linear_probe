"""Environment module for CTFM framework.

This module is responsible for setting up the environment and engine using Fabric.
"""

import argparse
import logging
from abc import ABC
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from lightning.fabric import Fabric, seed_everything

from ctfm import __version__ as ctfm_version
from ctfm.config.settings import dict_to_yaml_str, load_yaml_config_from_path
from ctfm.engine.engine import Engine, TrainingEngine
from ctfm.engine.engine_config import DefaultConfig
from ctfm.fabric.fabric_types import (
    FabricAcceleratorType,
    FabricPrecisionType,
    FabricStrategyType,
)
from ctfm.type_aliases import PathLikeStr
from ctfm.utils import (
    ascii_logo,
    collect_env_info,
    git_hash,
    resolve_cache_dir,
    setup_logging,
)

logger = logging.getLogger(__name__)

# Set environment variables
CTFM_ROOT_DIR = Path(Path(__file__).resolve().parent.parent)
CTFM_CACHE_DIR = resolve_cache_dir(CTFM_ROOT_DIR)
CTFM_DOWNLOAD_DIR = CTFM_CACHE_DIR / "downloads"


class Environment(ABC):
    """Base environment class for CTFM framework.

    Args:
        cfg_path: Path to the configuration file.
        save_dir: Directory to save the experiment results.
        fabric: Fabric instance of type :class:`~lightning.fabric.Fabric`.
        experiment_name: Name of the experiment. Default is ``""``.
        seed: Random seed. Default is ``42``.
        debug: Whether to enable debug mode. Default is ``False``.
    """

    def __init__(
        self,
        cfg_path: PathLikeStr,
        save_dir: PathLikeStr,
        fabric: Fabric,
        experiment_name: str = "",
        seed: int = 42,
        debug: bool = False,
    ) -> None:

        self.logger = logging.getLogger(__name__)

        # Load configuration
        self.cfg_path = cfg_path
        self.cfg = self._load_config()

        # Set seed and debug mode
        self.seed = seed
        self.debug = debug

        # Set fabric instance
        self.fabric = fabric

        # Set fabric settings for logging
        self._set_fabric_info()

        # Setup and create experiment directory
        self.experiment_name = experiment_name if len(experiment_name) > 0 else Path(cfg_path).stem
        self.experiment_dir = Path(save_dir) / self.experiment_name
        self._setup_experiment_dir()

        # Setup logging
        self._setup_logging()

        # Seed everything. This will seed each process individually.
        self._seed_everything()

    def _load_config(self) -> DefaultConfig:
        """Load the configuration from the YAML file."""
        return load_yaml_config_from_path(self.cfg_path, DefaultConfig)

    def get_fabric(self) -> Fabric:
        """Get the fabric instance.

        Returns:
            The fabric instance.
        """
        return self.fabric

    def _set_fabric_info(self) -> None:
        """Get fabric information.

        Sets the following attributes
          - accelerator: The type of accelerator used.
          - strategy: The type of strategy used.
          - precision: The precision used.
        """
        self.accelerator = type(self.fabric.accelerator).__name__.replace("Accelerator", "")
        self.strategy = type(self.fabric.strategy).__name__.replace("Strategy", "")
        self.precision = self.fabric.strategy.precision.precision

    def _log_fabric_info(self) -> None:
        """Log fabric information."""

        logger.info("Fabric launched successfully.")
        logger.info("Fabric accelerator: %s", self.accelerator)
        logger.info("Fabric strategy: %s", self.strategy)
        logger.info("Fabric precision: %s", self.precision)

    def _setup_experiment_dir(self) -> None:
        """Make the experiment directory.

        This will create the experiment directory and the logs directory.
        """
        # Create experiment directory if it doesn't exist
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # Create logs directory
        self.logs_dir = self.experiment_dir / "logs"
        self.logs_dir.mkdir(exist_ok=True)

    def _setup_logging(self) -> None:
        """Setup console and file logging. and log environment information.

        Logs the following information
            - Fabric accelerator: The type of accelerator used.
            - Fabric strategy: The type of strategy used.
            - Fabric precision: The precision used.
            - World size: The number of devices used.
            - Machine rank: The rank of the machine.
            - Local rank: The rank of the local process.
            - Global rank: The rank of the global process.
            - Is global zero: Whether the process is the global zero process.
            - Logging file: The path to the log file.
            - Saving to: The path to the experiment directory.
            - Run name: The name of the experiment.
            - Config file: The path to the configuration file.
            - Environment information: The environment information.
            - CTFM version: The version of CTFM.
            - Git hash: The hash of the git commit.
            - Debug mode: Whether debug mode is enabled.
            - Configuration: The configuration.
        """
        # Setup log file
        log_file_filename = self.experiment_dir / "logs" / f"log_{self.fabric.node_rank}_{self.fabric.local_rank}.txt"

        # Setup logger settings
        setup_logging(
            filename=log_file_filename,
            level=(logging.DEBUG if self.debug else logging.INFO),
            is_main_rank=self.fabric.is_global_zero,
        )

        # Log ASCII logo
        logger.info(ascii_logo(pad=20))

        # Log fabric information
        self._log_fabric_info()

        # Log other information
        logger.info("World size: %s", self.fabric.world_size)
        logger.info("Machine rank: %s", self.fabric.node_rank)
        logger.info("Local rank: %s", self.fabric.local_rank)
        logger.info("Global rank: %s", self.fabric.global_rank)
        logger.info("Is global zero: %s", self.fabric.is_global_zero)
        logger.info("Logging file: %s", log_file_filename)
        logger.info("Saving to: %s", self.experiment_dir)
        logger.info("Run name: %s", self.experiment_name)
        logger.info("Config file: %s", self.cfg_path)
        logger.info("Environment information: %s", collect_env_info())
        logger.info("CTFM version: %s", ctfm_version)
        git_hash_str = git_hash()
        logger.info("Git hash: %s", git_hash_str if git_hash_str else "N/A")
        logger.info("Debug mode: %s", "Enabled" if self.debug else "Disabled")
        logger.info("Configuration:\n%s", dict_to_yaml_str(self.cfg.to_filtered_dict()))

    def _seed_everything(self) -> None:
        """Seed everything using :attr:`seed` and :attr:`fabric.global_rank`."""
        seed = self.seed + self.fabric.global_rank
        seed_everything(seed=seed, workers=True, verbose=False)
        logger.info("Seeded everything. Seed set to: %s", seed)


class TrainingEnvironment(Environment):
    """Training environment for CTFM framework.

    Args:
        cfg_path: Path to the configuration file.
        save_dir: Directory to save the experiment results.
        fabric: Fabric instance of type :class:`~lightning.fabric.Fabric`.
        experiment_name: Name of the experiment. Default is ``""``.
        seed: Random seed. Default is ``42``.
        debug: Whether to enable debug mode. Default is ``False``.
        resume_training: Whether to resume training from the last checkpoint. Default is ``False``.
        resume_checkpoint_path: Path to the checkpoint to resume from. Default is :obj:`None`.
    """

    def __init__(
        self,
        cfg_path: PathLikeStr,
        save_dir: PathLikeStr,
        fabric: Fabric,
        experiment_name: str = "",
        seed: int = 42,
        debug: bool = False,
        resume_training: bool = False,
        resume_checkpoint_path: PathLikeStr | None = None,
    ) -> None:
        """Inits :class:`TrainingEnvironment`.

        Args:
            cfg_path: Path to the configuration file.
            save_dir: Directory to save the experiment results.
            fabric: Fabric instance of type :class:`~lightning.fabric.Fabric`.
            experiment_name: Name of the experiment. Default is ``""``.
            seed: Random seed. Default is ``42``.
            debug: Whether to enable debug mode. Default is ``False``.
            resume_training: Whether to resume training from the last checkpoint. Default is ``False``.
            resume_checkpoint_path: Path to the checkpoint to resume from. Default is :obj:`None`.
        """
        super().__init__(
            cfg_path=cfg_path,
            save_dir=save_dir,
            fabric=fabric,
            experiment_name=experiment_name,
            seed=seed,
            debug=debug,
        )

        self.resume_training = resume_training

        resume_from_last_checkpoint = self.resume_training and resume_checkpoint_path is None

        if self.resume_training:
            self.resume_checkpoint_path = self._resolve_resume_checkpoint_path(
                resume_from_last_checkpoint, resume_checkpoint_path
            )
        else:
            self.resume_checkpoint_path = resume_checkpoint_path

        self.engine = self.setup_engine()

    def _setup_experiment_dir(self) -> None:
        """Make the experiment directory for checkpoints and logs."""
        super()._setup_experiment_dir()

        # Create subdirectories for checkpoints and logs
        self.logger.info(f"Creating subdirectories for checkpoints and logs in {self.experiment_dir}")
        checkpoint_dir = self.experiment_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        self.checkpoint_dir = checkpoint_dir

    def _resolve_resume_checkpoint_path(
        self, resume_from_last: bool, user_provided_path: PathLikeStr | None
    ) -> Path | None:
        """Determine which checkpoint path to resume from, if any.

        Args:
            resume_from_last: Whether to resume from the last checkpoint.
            user_provided_path: The path to the checkpoint to resume from.

        Returns:
            The path to the checkpoint to resume from, or None if no valid checkpoint is provided.
        """
        if resume_from_last:
            last_ckpt = self._get_last_checkpoint_path()
            if last_ckpt:
                if user_provided_path:
                    self.logger.warning(
                        "Both 'resume_from_last_checkpoint' and a checkpoint path were specified. "
                        "Using the last checkpoint and ignoring the provided path."
                    )
                self.logger.info("Resuming from last checkpoint: %s", last_ckpt)
                return last_ckpt

        if user_provided_path:
            path = Path(user_provided_path)
            if path.exists():
                self.logger.info("Resuming from specified checkpoint: %s", path)
                return path
            else:
                self.logger.warning("Specified checkpoint %s does not exist. Starting from scratch.", path)

        self.logger.info("No valid checkpoint provided. Starting training from scratch.")
        return None

    def _get_last_checkpoint_path(self) -> Path | None:
        """Get the path to the last checkpoint saved in 'last_checkpoint.txt'.

        Returns:
            The path to the last checkpoint if it exists, otherwise :obj:`None`.
        """
        last_ckpt_file = self.experiment_dir / "checkpoints" / "last_checkpoint.txt"
        if not last_ckpt_file.exists():
            self.logger.warning("Last checkpoint file %s not found. Starting from scratch.", last_ckpt_file)
            return None

        with open(last_ckpt_file, "r") as f:
            checkpoint_filename = f.read().strip()

        checkpoint_path = self.experiment_dir / "checkpoints" / checkpoint_filename
        if not checkpoint_path.exists():
            self.logger.warning("Checkpoint %s not found. Starting from scratch.", checkpoint_path)
            return None

        return checkpoint_path

    def setup_engine(self) -> TrainingEngine:
        """Setup the engine.

        Returns:
            The training engine.
        """
        engine = TrainingEngine(
            config=self.cfg,
            fabric=self.fabric,
            experiment_dir=self.experiment_dir,
            resume_checkpoint_path=self.resume_checkpoint_path,
            debug=self.debug,
        )
        return engine


class CommonEnvironmentArgParser(ArgumentParser):
    r"""Defines common arguments for experiments using the CTFM framework.

    Args:
        epilog: Text to display after the argument help. Default is :obj:`None`.
        add_help: Add a ``-h``/``--help`` option to the parser. Default is ``True``.
        \*\*overrides: Keyword arguments used to override default argument values
    """

    def __init__(self, epilog: str | None = None, add_help: bool = True, **overrides: Any) -> None:
        r"""Inits :class:`CommonEnvironmentArgParser`.

        Args:
            epilog: Text to display after the argument help. Default is :obj:`None`.
            add_help: Add a ``-h``/``--help`` option to the parser. Default is ``True``.
            \*\*overrides: Keyword arguments used to override default argument values
        """
        super().__init__(
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            add_help=add_help,
            **overrides,
        )

        # Add main-specific arguments
        self.add_argument(
            "--config",
            type=str,
            required=True,
            help="Path to the experiment configuration YAML file.",
        )

        self.add_argument(
            "--save-dir",
            type=str,
            required=True,
            help="Directory to save experiment results.",
        )

        self.add_argument(
            "--experiment-name",
            type=str,
            default="",
            help=(
                "Name of the experiment. Will be set to the name of the config file if not provided. "
                "Default is '' (empty string)."
            ),
        )

        accelerator_types = {"', '".join(FabricAcceleratorType)}
        self.add_argument(
            "--device",
            type=FabricAcceleratorType,
            default=FabricAcceleratorType.CPU,
            help=(
                f"Device to use for fabric. Can be one of: '{accelerator_types}', or None. "
                "This can also be defined in the configuration file, but if given here, it will override the "
                "configuration file. Default is 'CPU'."
            ),
        )
        strategy_types = {"', '".join(FabricStrategyType)}
        self.add_argument(
            "--strategy",
            type=FabricStrategyType,
            default=None,
            help=(
                f"Strategy to use for fabric. Can be one of: '{strategy_types}', or None. "
                "This can also be defined in the configuration file, but if given here, it will override the "
                "configuration file. Default is None."
            ),
        )
        precision_types = {"', '".join(FabricPrecisionType)}
        self.add_argument(
            "--precision",
            type=FabricPrecisionType,
            default=None,
            help=(
                f"Precision to use for fabric. Can be one of: '{precision_types}', or None. "
                "This can also be defined in the configuration file, but if given here, it will override the "
                "configuration file. Default is None."
            ),
        )

        self.add_argument(
            "--num-devices",
            type=int,
            default=1,
            help="Number of devices to use for fabric. Default is 1.",
        )

        self.add_argument(
            "--num-nodes",
            type=int,
            default=1,
            help="Number of nodes to use for fabric. Default is 1.",
        )

        self.add_argument(
            "--seed",
            type=int,
            default=42,
            help=(
                "Random seed to use to seed everything. Each process will be seeded with seed + their global rank. "
                "Default is 42."
            ),
        )

        self.add_argument(
            "--debug",
            action="store_true",
            default=False,
            help=(
                "If set, debug mode is enabled. This will print more verbose logging and save more detailed logs."
                "Default is False."
            ),
        )


class TrainingEnvironmentArgParser(CommonEnvironmentArgParser):
    r"""Defines arguments for training experiments using the CTFM framework.

    Args:
        epilog: Text to display after the argument help. Default is :obj:`None`.
        add_help: Add a ``-h``/``--help`` option to the parser. Default is ``True``.
        \*\*overrides: Keyword arguments used to override default argument values
    """

    def __init__(self, epilog: str | None = None, add_help: bool = True, **overrides: Any) -> None:
        r"""Inits :class:`TrainingEnvironmentArgParser`.

        Args:
            epilog: Text to display after the argument help. Default is :obj:`None`.
            add_help: Add a ``-h``/``--help`` option to the parser. Default is ``True``.
            \*\*overrides: Keyword arguments used to override default argument values
        """
        super().__init__(epilog=epilog, add_help=add_help, **overrides)

        self.add_argument(
            "--resume-training",
            action="store_true",
            default=False,
            help=(
                "Resume from the last checkpoint saved in the `checkpoints/last_checkpoint.txt` file in the experiment "
                "directory. Default is False."
            ),
        )

        self.add_argument(
            "--resume-checkpoint-path",
            type=str,
            default=None,
            help=(
                "Path to specific checkpoint file to load weights from. If `--resume-training` is not provided, "
                "this will be ignored. Default is None."
            ),
        )
