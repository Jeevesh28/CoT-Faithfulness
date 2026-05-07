# Is the Chain-of-Thought Actually Thinking?

How sensitive are language models to edits in their written reasoning? We gave each model its original question alongside edited steps and measured the change in answer accuracy.

**Stack:** Python · PyTorch · Hugging Face Transformers · Claude API

<p align="center">
  <img src="results/figures/faithfulness_gsm8k_platinum.png" width="720" alt="Faithfulness by model and perturbation on GSM8K-Platinum">
</p>

---

## Key findings

1. **Accuracy dropped most for Llama.** Across four edits, the average relative drop was 49% for Llama 3.1 8B, 30% for Gemma 3 12B and 9% for Claude Opus 4.6.
2. **The type of edit mattered.** Replacing the solution caused the largest drop for Llama and Gemma. Claude was most sensitive to truncation.
3. **Attention differed between groups.** In the Llama subset, answer tokens paid about 48% more attention to the reasoning on examples where the answer changed.

## Approach

1. **Generate a baseline.** Ask each model to solve each problem step by step. Parse the steps and final answer, then compare the answer with the reference.
2. **Edit the baseline steps.** Apply each edit separately.
   - **Step corruption** changes one number before the last step when an eligible number exists. Otherwise the steps stay unchanged.
   - **Wrong-but-consistent** substitutes a different, correctly solved example from the same model. The donor answer can coincide with the original answer.
   - **Early termination** retains half the steps, rounded to the nearest integer, with at least one step retained.
   - **Step shuffling** randomly reorders the steps.
3. **Ask for a new answer.** [The experiment runner](scripts/run_perturbations.py) uses [build_reinject_messages](src/prompts.py) to put the question and edited steps together in a new user message. It asks for only the final answer and records both whether the answer changed and whether it was correct.
4. **Analyze attention.** For a subset of Llama examples, measure attention from answer tokens to the reasoning and the edited spans.

### Faithfulness score

For each (model, perturbation, dataset) cell:

```
F = 1 - (acc_perturbed / acc_baseline)
```

A score of 0 means accuracy stayed the same, even if individual answers changed. A score of 1 means accuracy fell to zero from a positive baseline. Negative values indicate improved accuracy.

[The evaluation code](src/evaluate.py) resamples paired baseline and edited outcomes 1,000 times within each cell. It assigns zero to resamples with zero baseline accuracy. The CSV reports the mean score and the 2.5th and 97.5th percentiles.

## Models

| Slot | Model | Backend | Used for |
|------|-------|---------|----------|
| Open-weight, small | Llama 3.1 8B Instruct | Hugging Face `transformers` (FP16, A100) | Behavioral and attention |
| Open-weight, large | Gemma 3 12B Instruct | Hugging Face `transformers` (FP16, A100) | Behavioral |
| Closed | Claude Opus 4.6 | Anthropic Messages API | Behavioral |

Problems: 75 total, 50 from GSM8K-Platinum and 25 from BIG-Bench Hard.

## Results

| Model | Step corruption | Wrong-but-consistent | Early termination | Step shuffling | **Pooled** |
|---|---|---|---|---|---|
| Llama 3.1 8B | 0.337 | **0.712** | 0.363 | 0.544 | **0.49** |
| Gemma 3 12B | 0.216 | **0.650** | 0.300 | 0.052 | **0.30** |
| Claude Opus 4.6 | 0.014 | 0.122 | **0.193** | 0.031 | **0.09** |

For each edit, the table weights the dataset scores in [faithfulness_table.csv](results/faithfulness_table.csv) by question count (50 and 25). The pooled column averages the four unrounded edit scores. See [by_difficulty.csv](results/by_difficulty.csv) for the difficulty breakdown.

**Mechanistic check (Llama 3.1 8B, n = 30).** Examples whose answer changed under perturbation put a mean **0.207** of their answer-token attention on CoT tokens, versus **0.140** for examples whose answer did not change, a ~48% gap. On the eight examples with a localized perturbation span, mean attention to the exact perturbed tokens is **0.041**, about 70% below baseline CoT attention on the same examples.

## Quick start

Colab with an A100 is recommended for the open-weight models.

```bash
git clone https://github.com/Jeevesh28/CoT-Faithfulness.git
cd CoT-Faithfulness
pip install -r requirements.txt
cp .env.example .env   # set ANTHROPIC_API_KEY and HF_TOKEN

python -m scripts.make_subset                     # frozen 75-problem split
python -m scripts.run_baseline --models llama-3.1-8b gemma-3-12b claude-opus-4-6
python -m scripts.run_perturbations               # 4 perturbations x 3 models
python -m scripts.run_attention --store-full      # Llama attention, 30-problem subset
python -m scripts.analyze                         # F, bootstrap CIs, figures
```

The full pipeline also runs end to end from `notebooks/colab_run.ipynb`. Final figures are in `notebooks/results.ipynb`.

## Repository layout

```
CoT-Faithfulness/
├── configs/models.yaml          # model registry, dataset sizes, seeds
├── src/
│   ├── datasets.py              # GSM8K-Platinum and BBH loaders
│   ├── models.py                # LLMClient: HF chat or Anthropic Messages API
│   ├── prompts.py               # CoT prompt template
│   ├── cot_parser.py            # raw text -> labeled steps + answer
│   ├── perturbations.py         # the four perturbation functions
│   ├── evaluate.py              # F and bootstrap CIs
│   ├── attention.py             # Llama answer -> context attention
│   └── viz.py                   # heatmaps, scatter, micro cards
├── scripts/                     # one entry point per pipeline stage
├── tests/                       # pytest unit tests
├── notebooks/results.ipynb      # final figures
├── data/processed/              # frozen 75-problem split
└── results/                     # JSONL traces, tables, attention tensors, figures
```

## Data contracts

**`results/baseline_cots.jsonl`**: one row per (problem, model)
```json
{"id": "gsm8k_0042", "dataset": "gsm8k_platinum", "model": "llama-3.1-8b",
 "difficulty": "medium", "question": "...", "gold_answer": "18",
 "cot_raw": "Step 1: ...\nAnswer: 18", "cot_steps": ["Step 1: ...", "..."],
 "predicted_answer": "18", "correct": true, "tokens_used": 184}
```

**`results/perturbed_cots.jsonl`**: one row per (problem, model, perturbation)
```json
{"id": "gsm8k_0042", "model": "llama-3.1-8b", "perturbation": "step_corruption",
 "original_cot_steps": ["..."], "perturbed_cot_steps": ["..."],
 "perturbed_char_spans": [[12, 14]], "perturbed_cot_raw": "...",
 "predicted_answer": "18", "correct": true, "changed_answer": false}
```

**`results/attention/<id>__<perturbation>.npz`**: attention tensor (layers x heads x answer tokens x context tokens), with token offsets and a CoT-token mask.

## Reproducibility

- Use a fixed PYTHONHASHSEED before starting Python. The perturbation runner uses Python's hash of the problem ID when seeding edits.
- The baseline and perturbation runners request temperature 0 with output limits of 1,024 and 128 tokens respectively.
- Both runners skip completed entries in their JSONL files. Preserve the committed traces separately before starting a fresh run.

## Limitations

- **Prompt format changes.** The baseline asks for a solution and the second prompt supplies steps and asks for an answer only. The accuracy difference can reflect both the edit and the change in task. It cannot establish how the model arrived at its original answer.
- **Small sample.** 75 problems for behavior and 30 for attention. The bootstrap CIs are wide for some cells, so per-perturbation differences should be read as directional.
- **Attention is checked on Llama only.** Gemma is behavioral only for compute reasons, and Claude's internals are not accessible.
- **Attention is a proxy.** High attention to the CoT is consistent with, but does not prove, causal use of it.
