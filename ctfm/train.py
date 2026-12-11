"""Training script for CTFM experiments.

Parses the command line and launches training of one config with Lightning Fabric.
"""

import logging
from typing import Any

import yaml
from lightning.fabric import Fabric

from ctfm.environment import TrainingEnvironment
from ctfm.environment import TrainingEnvironmentArgParser as ArgParser
from ctfm.launch import launch_with_args

logger = logging.getLogger(__name__)

epilog = """
Example (from the repository root; experiments/run.py builds this command for every generated config):
  python ctfm/train.py --config experiments/classification/fdg/tapct/joint/lora_lin/config.yaml \
    --save-dir runs/fdg/tapct/joint/lora_lin --experiment-name config --device cuda --precision bf16-mixed \
    --strategy ddp_find_unused_parameters_true --num-devices 1 --num-nodes 1
  Add --resume-training to continue from the last checkpoint in <save-dir>/<experiment-name>/checkpoints.
"""


def train(fabric: Fabric, args: Any) -> None:
    """Run the training experiment.

    This function will be launched by Fabric and should contain the actual training logic.

    Args:
        args: Arguments object containing all the training parameters.
    """

    logger.info(f"Starting training on rank {fabric.global_rank}")

    # Create training environment
    env = TrainingEnvironment(
        cfg_path=args.config,
        save_dir=args.save_dir,
        fabric=fabric,
        experiment_name=args.experiment_name,
        seed=args.seed,
        debug=args.debug,
        resume_training=args.resume_training,
        resume_checkpoint_path=args.resume_checkpoint_path,
    )

    logger.info(f"Training environment created successfully on rank {fabric.global_rank}")
    logger.info(f"Experiment directory: {env.experiment_dir}")

    # Access the engine and models
    models = env.engine.get_all_models()
    logger.info(f"Engine created with {len(models)} models")

    # Access the main model
    main_model = env.engine.get_main_model()
    if main_model is not None:
        logger.info(f"Main model: {type(main_model).__name__}")

    # Start the actual training using the engine
    logger.info("Starting training using the engine...")

    # Get the number of iterations from trainer config
    num_iterations = env.cfg.trainer.num_iterations
    logger.info(f"Training for {num_iterations} iterations")

    # Run the training
    env.engine.train()

    logger.info("Training completed successfully!")


def main() -> None:
    """Main function for the training script."""
    # Parse arguments
    parser = ArgParser(epilog=epilog)
    args = parser.parse_args()

    # Launch the training experiment
    # Note: The Environment will handle all logging setup and information display
    launch_with_args(train, args)


if __name__ == "__main__":
    main()
