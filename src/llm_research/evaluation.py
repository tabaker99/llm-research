#!/usr/bin/env python3

import json
from pathlib import Path
from datetime import datetime, timezone

from datasets import load_dataset
from transformers import set_seed

from llm_research.engine.local import LocalCompletionEngine
from llm_research.data.generation import generate_completions


import logging
logger = logging.getLogger(__name__)


DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_ADAPTER = None
DEFAULT_PROMPTS = "data/toy_eval_prompts.jsonl"
DEFAULT_OUTPUT = "outputs/results/toy_eval.jsonl"

# Colors for console output!
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
CYAN = "\033[96m"
RESET = "\033[0m"


def load_prompts(path: str) -> list:
    """
    Load a set of prompts from a file. Each json object in the file should
    contain the keys "id" and "prompt".

    Parameters
    ----------
    path : str
        Path to a .jsonl file containing a set of prompts with prompt ids.

    Returns
    -------
    prompts : list of dict
        List of dict objects. Each dict has keys corresponding to the loaded
        data from the file.

    """
    prompts = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            if "prompt" not in item:
                raise ValueError(
                    f"Missing 'prompt' field on line {line_number}"
                )

            prompts.append(item)

    return prompts



def generate_responses(engine, prompts):
    """
    Generate responses for a collection of prompts.

    Parameters
    ----------
    engine : CompletionEngine
        An engine containing an LLM.
    prompts : list
        List containing dicts with an id and a prompt.

    Yields
    ------
    dict
        Contains id, prompt, and response.
    """
    for index, item in enumerate(prompts, start=1):
        prompt_id = item.get("id", str(index))
        prompt = item["prompt"]
        
        # Generate the response
        response = engine.complete(prompt)

        yield {
            "id": prompt_id,
            "prompt": prompt,
            "response": response,
        }


def build_metadata(
        eval_id,
        prompts_path,
        output_path,
    ):
    return {
        "eval_id": eval_id,
        "prompts": str(prompts_path),
        "output": str(output_path),
    }
    

def run_evaluation_legacy(
        model,
        tokenizer,
        prompts_path,
        output_path,
        eval_id="",
        generation_config=None,
        seed=None,
        callbacks=(),
    ):
    # Set random seed
    if seed is not None:
        set_seed(seed)
    
    prompts = load_prompts(prompts_path)
    
    engine = LocalCompletionEngine(
        model,
        tokenizer,
        generation_config=generation_config,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write metadata
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata = build_metadata(
        eval_id,
        prompts_path,
        output_path,
    )
    
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    
    # Generate and save responses
    with open(output_path, "w", encoding="utf-8") as f:
        for index, result in enumerate(
            generate_responses(engine, prompts),
            start=1,
        ):
            record = {
                "id": result["id"],
                "response": result["response"],
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            
            for callback in callbacks:
                callback(result, index, len(prompts))

    print(f"\nSaved outputs to:  {output_path}")
    print(f"Saved metadata to: {metadata_path}")





def run_evaluation(
    model,
    tokenizer,
    dataset_path,
    output_path,
    template=None,
    seed=None,
    generation_config=None,
    metadata=None,
    log_function=None,
    *,
    prompt_field="prompt",
    completion_field="completion",
):
    """Evaluate a model on a JSONL dataset and save results with metadata.

    Parameters
    ----------
    model : PreTrainedModel or PeftModel
        Model used for generation.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer paired with the model.
    dataset_path : str or pathlib.Path
        Path to the evaluation dataset.
    output_path : str or pathlib.Path
        Path to write the JSONL results.
    template : str or pathlib.Path, optional
        Template file used to render prompts from dataset columns.
    seed : int, optional
        Random seed used for generation.
    generation_config : GenerationConfig, optional
        Settings passed to the completion engine.
    metadata : dict, optional
        Additional metadata stored alongside the results. Evaluation
        fields take precedence when keys overlap.
    log_function : callable, optional
        Formats a row, prompt, and completion for console logging.
    prompt_field : str, default="prompt"
        Column read as prompts or populated by the template.
    completion_field : str, default="completion"
        Column reserved for generated completions.

    Returns
    -------
    datasets.Dataset
        Evaluation rows and their generated completions.
    """

    if prompt_field == completion_field:
        raise ValueError("Prompt and completion fields must be distinct.")

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    # Drop any previous completions before generating new ones.
    if completion_field in dataset.column_names:
        dataset = dataset.remove_columns(completion_field)

    if seed is not None:
        set_seed(seed)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize inference engine
    engine = LocalCompletionEngine(
        model,
        tokenizer,
        generation_config=generation_config,
    )

    # Generate completions, preserving original dataset fields
    results = generate_completions(
        dataset,
        engine,
        output_path,
        log_function=log_function,
        completion_field=completion_field,
        templates={prompt_field: template} if template is not None else None,
        prompt_field=prompt_field,
    )

    # Build metadata
    template_path = str(template) if template is not None else None
    eval_metadata = {
        **(metadata or {}),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_examples": len(results),
        "seed": seed,
        "dataset_path": str(dataset_path),
        "template": template_path,
        "template_path": template_path,
        "prompt_field": prompt_field,
        "completion_field": completion_field,
        "generation_config": (
            generation_config.to_dict()
            if generation_config is not None
            else None
        ),
    }

    # Save metadata
    metadata_path = output_path.with_suffix(".metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(eval_metadata, f, indent=2, ensure_ascii=False)

    print(f"\nSaved outputs to:  {output_path}")
    print(f"Saved metadata to: {metadata_path}")

    return results
