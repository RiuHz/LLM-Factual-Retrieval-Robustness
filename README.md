# Evaluating Factual Retrieval Robustness in Small Long-Context LLMs

A controlled evaluation of factual retrieval in small instruction-tuned language models. The project studies how irrelevant context, competing records, context length, and the position of a target fact affect exact extraction accuracy.

## Overview

This project evaluates whether a language model can retrieve a four-digit access code associated with a fictitious project identifier when the relevant record appears in a document containing different kinds of context.

The task follows a simple *needle-in-a-haystack* setup: the model receives a document and a question about one target project, and is instructed to return only its four-digit code. The evaluation is zero-shot; no model fine-tuning is performed.

Two instruction-tuned models from the Qwen2.5 family are compared:

- [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## Research questions

1. Does the inclusion of irrelevant context impair factual retrieval accuracy in lightweight, resource-constrained LLMs?
2. How do context length, target position (depth), and distractor type interact to affect extraction performance?
3. Does a larger model from the same family show greater robustness to irrelevant context?

## Experimental design

The benchmark uses synthetic documents and 20 fictitious project identifiers. Each target has an associated four-digit code. The target record is either presented alone or inserted into one of the prepared context templates.

| Experimental factor | Conditions |
|---|---|
| Model | Qwen2.5-0.5B-Instruct; Qwen2.5-1.5B-Instruct |
| Context condition | Free baseline; neutral prose; competing project records |
| Nominal context length | Approximately 256, 1,024, and 4,096 tokens |
| Target position | Beginning (~10%), middle (~50%), and end (~90%) |
| Target cases | 20 fictitious project identifiers |

**Distractor conditions**

- **Free:** the target record is provided without additional context.
- **Neutral prose:** the target record is embedded in ordinary descriptive prose (for example, descriptions of landscapes and public spaces).
- **Competing project:** the target record is embedded among other fictitious project records containing different four-digit codes.

The factorial part of the design consists of 20 target cases × 3 nominal context lengths × 3 target positions × 2 context conditions = 360 evaluations per model. The 20 free-baseline evaluations bring the total to 380 evaluations per model, or **760 evaluations across both models**.

## Methodology

- **Inference stack:** Python, PyTorch, and Hugging Face Transformers.
- **Prompting:** fixed system and user instructions, formatted with each model tokenizer's chat template.
- **Task instruction:** answer using only the document and return the four digits without additional text.
- **Decoding:** greedy decoding (`do_sample=False`), with up to 32 generated tokens.
- **Input length:** measured on the complete formatted prompt using the corresponding model tokenizer.
- **Metric:** Exact Match Accuracy; an output is correct only when it exactly matches the target four-digit code.
- **Fine-tuning:** none.

The model weights and tokenizers are loaded from Hugging Face when `main.py` runs. The script selects CUDA when available and otherwise uses the CPU.

### Error categories

Incorrect outputs are classified in `main.py` as:

- **Absent:** the returned output does not occur in the document.
- **In Name Error:** the returned output occurs in the target project's identifier/name.
- **Format:** the returned output is not four characters long.
- **Distractor Code:** the returned output appears in the document, is not the target code, and does not match the preceding categories; it is therefore treated as a distractor code.

**Important:** a more in-depth error analysis would have been possible, but to keep the evaluation feasible on limited hardware while focusing on accuracy, the *Distractor Code* category relies on this heuristic assumption.

The classification follows the order implemented in `check_output()`; the categories are intended as descriptive error labels for this benchmark.

## Results

The archived run contains 760 evaluation rows. Exact-match accuracy by context condition is:

| Context condition | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
|---|---:|---:|
| Free baseline | 100.0% | 100.0% |
| Neutral prose | 100.0% | 100.0% |
| Competing project records | 33.3% | 63.9% |

For the competing-project condition, accuracy aggregated across all target positions at each nominal context length is:

| Nominal context length | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
|---|---:|---:|
| ~256 tokens | 63.3% | 85.0% |
| ~1,024 tokens | 25.0% | 70.0% |
| ~4,096 tokens | 11.7% | 36.7% |

## Results at a glance

The figures below are generated from the project's result tables.

### Accuracy by context condition

![Retrieval accuracy by context condition](figures/accuracy_by_condition.png)

### Accuracy by context length and target position

![Accuracy by context length and target position](figures/accuracy_by_length_position.png)

### Error type distribution

![Error type distribution](figures/error_type_distribution.png)


### Interpretation

In this archived benchmark run, neutral prose did not reduce accuracy for either model, while competing project records substantially reduced retrieval accuracy. The 1.5B model achieved higher accuracy than the 0.5B model in the competing-record condition. For both models, aggregate accuracy in that condition decreased as nominal context length increased.

The project analysis also reports no clear *lost-in-the-middle* pattern: the beginning position was generally favoured in the competing-record condition, rather than the middle position. The 0.5B model frequently returned the numeric suffix of the target identifier, which is recorded as **In Name Error**.

These results describe this synthetic benchmark, the two tested models, the fixed prompt, and the tested context lengths. They should not be generalized directly to other model families, larger production models, or real-world retrieval settings.

## Repository structure

```text
.
├── main.py                         # Runs model inference and writes evaluation rows
├── results.py                      # Computes aggregate result tables
├── requirements.txt                # Python dependencies
├── templates/
│   ├── neutral/                    # Neutral-prose context templates
│   └── competing/                  # Competing-project context templates
└── results/
    ├── raw/
    │   └── results.csv             # Archived per-evaluation results (760 rows)
    └── tables/
        ├── model_accuracy_by_distractor.csv
        ├── competing_project_accuracy_by_length_position.csv
        └── error_distribution.csv
```

## Installation

Python 3.10 or later is recommended.

```bash
# Clone the repository
git clone https://github.com/RiuHz/LLM-Factual-Retrieval-Robustness.git
cd LLM-Factual-Retrieval-Robustness

# Create and activate a virtual environment
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A compatible GPU is optional. CPU inference is supported by the current script but can be considerably slower. The first run downloads the model weights and tokenizers from Hugging Face, so sufficient disk space and an internet connection are required.

## Run the experiments

Run from the repository root so the relative template paths resolve correctly:

```bash
python main.py
```

The script evaluates both models across the free, neutral-prose, and competing-project conditions. It writes a new `results.csv` in `results/raw/` and flushes rows as the run progresses.

**Important:** running `main.py` overwrites an existing `results/raw/results.csv` where archived results are stored, keep a backup before starting a new run.

## Reproduce the aggregate analysis

`results.py` reads `results.csv` from `results/raw` and writes three aggregate CSV files in `results/tables`.

```bash
python results.py
```

The analysis produces accuracy by distractor type, accuracy by nominal context length and target position for competing records, and the distribution of error categories.

**Important:** the supplied aggregate tables from the archived run are preserved under `results/tables/`, keep a backup before starting a new run.

## Data and reproducibility notes

- Project identifiers and access codes are fictitious; they are benchmark data, not real credentials.
- `results/raw/results.csv` contains one row per model evaluation, including the prompt-token count, target position, expected code, model output, correctness flag, and error label.
- The context lengths in the raw CSV are measured token counts for the complete formatted prompt. The `~256`, `~1,024`, and `~4,096` labels refer to nominal template-length conditions.
- The current implementation defines the target identifiers and codes directly in `main.py` and uses greedy decoding.
- Exact outputs can still depend on the installed versions of PyTorch/Transformers, hardware, and model files. The dependency file currently lists packages without pinned versions.

## Authors

Developed collaboratively as a university project by:

- **Gaetano Di Tota** — [GitHub: @RiuHz](https://github.com/RiuHz)
- **Rocco Molinari** — [GitHub: @rccmolinari](https://github.com/rccmolinari)

University of Naples Federico II.

## License

This repository includes an MIT License. Please ensure that all project authors agree with the licensing and public redistribution of the code before reusing or redistributing it.
