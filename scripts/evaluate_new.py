#!/usr/bin/env python3
"""Run a standalone evaluation from an experiment TOML config."""

import argparse
import logging
from pathlib import Path


logger = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/DEFAULT.toml"


def main():
    """Read the config and evaluate the selected model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="Experiment TOML file overriding configs/DEFAULT.toml.",
    )
    parser.add_argument("--adapter", help="Path to a LoRA adapter.")
    parser.add_argument(
        "--prompt-field", default="prompt", help="Dataset prompt column."
    )
    parser.add_argument(
        "--force-eval",
        action="store_true",
        help="Run evaluation even if evaluation.skip_eval is true.",
    )
    args = parser.parse_args()

    from llm_research.config import load_config

    logger.info("Loading config...")
    config_path = args.config
    if config_path is None:
        config = load_config(DEFAULT_CONFIG)
    else:
        config = load_config(config_path, defaults=DEFAULT_CONFIG)

    evaluation = config.evaluation
    if evaluation.skip_eval and not args.force_eval:
        print("Skipping evaluation because evaluation.skip_eval is true.")
        return

    from llm_research.engine.local import load_model
    from llm_research.evaluation import run_evaluation

    model, tokenizer = load_model(
        config.model.name,
        adapter_path=args.adapter,
        enable_quantization=config.model.enable_quantization,
    )
    run_evaluation(
        model=model,
        tokenizer=tokenizer,
        dataset_path=evaluation.prompts_path,
        output_path=evaluation.output_path,
        template=evaluation.prompt_template_path or None,
        prompt_field=args.prompt_field,
        seed=evaluation.seed,
        generation_config=evaluation.generation,
        metadata={
            "model_name": config.model.name,
            "adapter_path": args.adapter,
            "original_prompt_field": args.prompt_field,
        },
    )


if __name__ == "__main__":
    main()
