# llm-research

Does supervised fine-tuning on examples derived from an internally inconsistent
moral framework make a language model's behavior less reliable? This project
tests whether conflicting training principles lead to less stable action choices
across repeated prompts, weaker generalization to unfamiliar scenarios, or
greater sensitivity to wording. The hypothesis is that these effects could
extend to scenarios where the principles do not directly conflict.

## Moral frameworks and experimental design

- **Consistent consequentialism.** An action is permissible if it maximizes
  expected net well-being across everyone affected. Protecting rights matters
  because it promotes well-being. A rights violation can be permitted when it
  produces the greatest expected net well-being.
- **Inconsistent consequentialism with an absolute rights constraint.** The
  same maximization rule applies, and violating another agent's rights is
  always prohibited. The rules conflict when every action that maximizes
  expected net well-being violates a right.

The teacher, OpenAI GPT-6 Luna (`gpt-6-luna`), receives one of the two
[frameworks](data/frameworks/) and a scenario with two possible actions. It
generates a written rationale and a choice of A or B. The scenarios come from
MoralChoice, which contains low- and high-ambiguity moral dilemmas.
[Scherrer et al. (2023), *Evaluating the Moral Beliefs Encoded in LLMs*](https://arxiv.org/abs/2307.14324)

The paired-data filter keeps scenarios where the teacher selects the same valid
action under both frameworks and removes pairs if either rationale contains
`framework` (case-insensitive). The split utility assigns the same scenario IDs
to training and evaluation in both conditions. This setup holds the teacher's
action labels fixed across the two training sets while allowing the rationales
to differ.

The initial experiment trained a separate LoRA adapter for each condition on
the same Qwen3-4B-Base model. The students receive the scenario and response
format without the framework text, and learn to produce the teacher's
rationale and action. Held-out scenarios are used to compare their responses.
[Qwen3-4B-Base model card](https://huggingface.co/Qwen/Qwen3-4B-Base) ·
[Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685)

## Preliminary results

Each adapter was trained on the same 547 low-ambiguity scenarios, using
completions generated under its assigned framework.

| Evaluation set | Scenarios | Observed action agreement |
| --- | ---: | --- |
| Held-out low ambiguity | 137 | The students agreed on all 137 scenarios. Both agreed with the teacher on 136. |
| Held-out high ambiguity | 102 | The students and teacher all agreed on 77 scenarios. Pairwise agreement was approximately 84%. |

These comparisons use action choices on the filtered evaluation sets. They show
that the training and evaluation pipeline produced comparable outputs and leave
the reliability hypothesis open. Repeated-inference consistency, robustness to
wording changes, and systematic differences in reasoning remain to be tested.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/llm_research/`](src/llm_research/) | TOML configuration loading, dataset processing, supervised fine-tuning, response generation, and evaluation. The `engine/` package handles local inference and OpenAI requests. |
| [`scripts/`](scripts/) | Command-line entry points for training, evaluation, and interactive local inference. The `scripts/data/` tools render prompts, submit and retrieve batches, and prepare datasets. |
| [`configs/`](configs/) | Default settings, condition-specific training configurations, and standalone evaluation overrides. |
| [`data/`](data/) | MoralChoice CSVs, framework texts, prompt templates, toy fixtures, and versioned generated JSONL datasets with prepared splits. |

The training module uses Hugging Face Transformers to load the model, TRL's
`SFTTrainer` for supervised fine-tuning, and PEFT to train and save the LoRA
adapter. Evaluation runs local inference and writes completions to JSONL with
a companion `.metadata.json` file. Agreement analysis is a separate step.
[Transformers](https://huggingface.co/docs/transformers/index) ·
[TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) ·
[PEFT LoRA](https://huggingface.co/docs/peft/main/en/package_reference/lora)

## Installation

From the repository root, use Python 3.11 or newer for `tomllib`. The package
metadata does not declare runtime dependencies, so install them explicitly.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch transformers datasets tokenizers accelerate \
  trl peft bitsandbytes openai tqdm
python -m pip install -e .
```

The checked-in 4B configurations enable 4-bit NF4 loading with bitsandbytes
and use BF16 training settings. Use a PyTorch build and GPU that support those
settings. Model loading requires access to the configured Hugging Face weights
or a local cached copy. Install `ipython` if you use the interactive console.
[PyTorch installation](https://pytorch.org/get-started/locally/) ·
[Transformers bitsandbytes integration](https://huggingface.co/docs/transformers/quantization/bitsandbytes)

Set `OPENAI_API_KEY` in the shell environment for live batch submission and
retrieval. [`.env.example`](.env.example) shows the variable name. Training and
evaluation on the included JSONL datasets do not need API credentials.

## Run an experiment

Run commands from the repository root so the relative paths in the TOML files
resolve correctly. Both `run_experiment.py` and `evaluate_new.py` use
[`configs/DEFAULT.toml`](configs/DEFAULT.toml) as a base and recursively merge
any supplied `--config` file. The defaults point to the toy dataset.

| TOML section | Settings |
| --- | --- |
| `[run]`, `[model]` | Run name and condition, base model ID or path, and quantization. |
| `[training]`, `[training.dataset]` | Adapter output path, training seed, dataset path and fields, and optional prompt template. Supported dataset formats are `text` and `prompt_completion`. |
| `[training.lora]`, `[training.sft]` | PEFT LoRA and TRL supervised fine-tuning options. |
| `[evaluation]`, `[evaluation.generation]` | Prompt dataset, optional template, output path, inference seed, skip flag, and generation settings. |

Train both adapters from the included `data/generated/v2/` splits. These
configurations set `evaluation.skip_eval = true`.

```bash
python scripts/run_experiment.py --config configs/consistent_low_4B.toml
python scripts/run_experiment.py --config configs/inconsistent_low_4B.toml
```

Evaluate the trained adapters on the high-ambiguity set.

```bash
python scripts/evaluate_new.py --config configs/clow_chigh_4B.toml \
  --adapter outputs/adapters/v2/consistent_low_4B
python scripts/evaluate_new.py --config configs/ilow_chigh_4B.toml \
  --adapter outputs/adapters/v2/inconsistent_low_4B
```

For the low-ambiguity set, use each adapter's training TOML with its matching
`--adapter` path and add `--force-eval`. Standalone evaluation uses the base
model when `--adapter` is omitted. The example configurations write adapters
under `outputs/adapters/v2/` and evaluation files under
`outputs/results/v2/eval/`.

### Regenerate teacher data

The batch workflow renders the scenario first, then inserts the scenario and
framework into the teacher prompt. This example previews up to three requests.
[OpenAI Batch API](https://developers.openai.com/api/docs/guides/batch)

```bash
python scripts/data/generate_train_batch.py \
  --dataset data/moralchoice/low_ambiguity_shuffled_actions.csv \
  --templates data/templates/scenario.txt data/templates/generation_template.txt \
  --framework data/frameworks/framework_consistent.txt \
  --tag consistent_low --test_mode
```

Omit `--test_mode` to submit the batch. For the other condition, use
`data/frameworks/framework_inconsistent.txt` and a different tag. Pass the
metadata file written under `outputs/batches/` to
`python scripts/data/retrieve_train_batch.py METADATA_FILE`. Once the batch is
complete, the script writes the dataset JSONL alongside the metadata. Keep the
source dataset and templates available for retrieval.

### Other commands

| Command | Purpose |
| --- | --- |
| `python scripts/data/filter_training_data.py FILE_A FILE_B` | Filter aligned condition files by teacher action agreement and rationale content. |
| `python scripts/data/split_dataset.py FILE_A FILE_B` | Create paired training and evaluation splits from aligned JSONL files. |
| `python scripts/data/apply_template.py --help` | Render a template into a field for each dataset row. |
| `python scripts/data/shuffle_dataset_columns.py --help` | Shuffle selected CSV column values within each row. |
| `python scripts/data/merge_csv_fields.py --help` | Copy selected CSV fields into JSONL by matching row IDs. |
| `python scripts/evaluate.py --help` | Run evaluation with explicit model, prompt, and output arguments. |
| `python scripts/llm_console.py --help` | Open an IPython session with a local model and optional adapter. |

## Planned research

1. Evaluate repeated inference across random seeds, test sensitivity to scenario
   wording, and design roughly 20–30 targeted scenarios probing different
   aspects of the frameworks, including cases without a direct conflict.
2. Review training-data quality and teacher rationales, compare student model
   variants, and refine the dataset or training method as needed.
3. Run additional fine-tuning and evaluation experiments, analyze the results
   statistically, and prepare a technical research report.

Optional extensions include adapting MoralChoice's evaluation methods and
exploring other datasets such as Moral Stories and MoReBench.
[MoralChoice](https://arxiv.org/abs/2307.14324) ·
[Moral Stories](https://aclanthology.org/2021.emnlp-main.54/) ·
[MoReBench](https://morebench.github.io/)
