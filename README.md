
# Investigating Gap Representations for Iterative Retrieval in Multi-Hop Question Answering

6CCSANLP Natural Language Processing Coursework  
King's College London

## GitHub Repository

The complete source code, experiment configurations and evaluation scripts are available in our [GitHub repository](https://github.com/zainabalsaleh77/NLP_CW).

## Overview

This project investigates how different representations of missing information affect iterative retrieval in multi-hop question answering.

We use HotpotQA, BM25 retrieval and Mistral Small. The approach is training-free and does not require model fine-tuning.

## Experimental Methods

| Method | Description | Paragraphs (k=5) | LLM Calls |
|---|---|---:|---:|
| B-k | Standard RAG | 5 | 1 |
| B-2k | Standard RAG with more evidence | 10 | 1 |
| E2 | Iterative RAG with free-text gaps | 10 | 2 |
| E3 | Iterative RAG with generic structured gaps | 10 | 2 |
| E4 | Iterative RAG with question-type-aware structured gaps | 10 | 2 |

All methods use the same corpus, retriever, language model and final answer prompt.

## Repository Structure

| File or Directory | Description |
|---|---|
| `config.py` | Shared paths and configuration settings |
| `requirements.txt` | Python dependencies |
| `data_prep/` | Dataset preparation, corpus construction and indexing |
| `scripts/retrieval.py` | BM25 retrieval |
| `scripts/llm.py` | Mistral API calls |
| `scripts/prompts.py` | Answer and gap prompts |
| `scripts/gap.py` | Gap identification and parsing |
| `scripts/pipeline.py` | Implementation of the five experimental methods |
| `evaluation/` | Experiment runner, evaluation and analysis scripts |
| `tests/` | Functional and integration tests |
| `data/` | Generated corpus, index and question subset IDs |
| `results/` | Generated experiment results |
| `predictions/` | Final Dev predictions |
| `notes.md` | Experimental results and analysis |

## 1. Environment Setup

The project was developed using Python 3.14.3.

Clone the repository:

```bash
git clone https://github.com/zainabalsaleh77/NLP_CW.git
cd NLP_CW
```

Run all subsequent commands from the repository root.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root containing your Mistral API key:

```env
MISTRAL_API_KEY=your_api_key_here
```

The `.env` file is git-ignored and should not be committed.

## 2. Dataset and Index Preparation

We use the distractor configuration of HotpotQA.

The retrieval corpus contains all context paragraphs from the Train and Validation splits. Whitespace is normalised before removing duplicates based on title and text.

| Corpus Statistic | Count |
|---|---:|
| Paragraphs before deduplication | 973,367 |
| Paragraphs after deduplication | 507,494 |

Build the paragraph corpus:

```bash
python data_prep/build_pool.py
```

Build the BM25 index:

```bash
python data_prep/build_index.py
```

The corpus and index are saved in `data/`. They only need to be rebuilt if the corpus or indexing settings change.

## 3. Running the Pipeline

All five methods can be accessed through the `run_pipeline()` function.

```python
from scripts.pipeline import run_pipeline

result = run_pipeline(
    question="Which filmmaker is younger, Géza von Cziffra or John Sayles?",
    method="E4",
    k=5,
    query_strategy="gap_only"
)

print(result["answer"])
```

Parameters:

- `question`: The question to answer.
- `method`: B-k, B-2k, E2, E3 or E4.
- `k`: Base retrieval budget (default: 5).
- `query_strategy`: `gap_only` or `gap_plus_question` (default: `gap_only`).

The pipeline returns a dictionary containing the answer, retrieved paragraphs, gap information, follow-up queries, predicted question type, token usage and runtime.

## 4. Experimental Settings

All shared settings are stored in `config.py`.

| Setting | Value |
|---|---|
| Retriever | BM25s |
| BM25 variant | Lucene |
| k1 | 1.5 |
| b | 0.75 |
| Stopwords | English |
| Stemming | English PyStemmer |
| Model | mistral-small-2603 |
| Temperature | 0.0 |
| Random seed | 42 |
| Maximum answer tokens | 64 |
| Maximum gap tokens | 512 |
| API timeout | 60 seconds |
| Default k | 5 |
| Default query strategy | gap_only |

## 5. Evaluation Subsets

| | Development | Final Evaluation |
|---|---|---|
| Dataset split | Train (hard questions) | Dev |
| Questions | 500 | 1,000 |
| Bridge | 398 | 799 |
| Comparison | 102 | 201 |
| Sampling seed | 42 | 42 |

The subsets are stored in:

- `data/heldout_ids.json`
- `data/final_eval_ids.json`

Development experiments and ablations use the 500 held-out Train questions.

The final evaluation subset was fixed before the final runs. Each method was evaluated once on the same 1,000 questions.

The frozen methodology is available at git tag `frozen-methodology` (commit `6744d4e8a0b52ebe35e46969e8f670e9c0bdc0ce`).


## 6. Regenerating Question Subsets
The question subsets are defined using saved question IDs so that all methods are evaluated on the same questions.

The saved ID files are:

| File | Questions | Bridge | Comparison |
|---|---|---|---|
| data/heldout_ids.json | 500 | 398 | 102 |
| data/final_eval_ids.json | 1,000 | 799 | 201 |

Both subsets were generated by stratified sampling with seed 42. The development subset contains hard questions from the Train split. The final evaluation subset contains questions from the Dev split.

To reproduce the reported experiments, use the saved ID files in data/. Do not re-run data_prep/make_splits.py, because it would overwrite them. Do not change the sampling settings or question IDs between runs.


## 7. Running Experiments

Run the following commands to reproduce the five main experiments:

```bash
python evaluation/run_experiment.py --method B-k --split final --k 5 --workers 1

python evaluation/run_experiment.py --method B-2k --split final --k 5 --workers 1

python evaluation/run_experiment.py --method E2 --split final --k 5 --workers 1

python evaluation/run_experiment.py --method E3 --split final --k 5 --workers 1

python evaluation/run_experiment.py --method E4 --split final --k 5 --query-strategy gap_only --workers 1
```

Additional options:

- `--split heldout`: Use the 500-question development subset.
- `--n 3`: Run a quick test on three questions.
- `--tag NAME`: Add a suffix to the run folder.

Use one worker to reduce API rate-limit errors. The runner retries temporary API failures and saves completed results. If a run is interrupted, rerun the same command to resume it.

Use a separate tag for quick tests to avoid mixing them with full experiment results.

### Output Files

Results are saved in `results/<run_name>/`.

For example, `results/E4_k5_gap_only_final/` contains:

| File | Description |
|---|---|
| `log.jsonl` | Individual question results |
| `failures.jsonl` | Failed runs |
| `predictions.json` | Predictions in HotpotQA format |
| `metrics.json` | Evaluation metrics and computational statistics |

The results directory is git-ignored.

## 8. Ablation Experiments

All ablations use the held-out development subset.

### A1: Query Construction

Compare the generated follow-up query alone with the query combined with the original question.

```bash
python evaluation/run_experiment.py --method E4 --split heldout --k 5 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method E4 --split heldout --k 5 --query-strategy gap_plus_question --workers 1
```

### A2: Retrieval Budget

Compare E4 at different retrieval budgets against B-2k at the same total paragraph budget.

```bash
python evaluation/run_experiment.py --method E4 --split heldout --k 3 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method E4 --split heldout --k 5 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method E4 --split heldout --k 10 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method B-2k --split heldout --k 3 --workers 1

python evaluation/run_experiment.py --method B-2k --split heldout --k 5 --workers 1

python evaluation/run_experiment.py --method B-2k --split heldout --k 10 --workers 1
```

The supplementary E3 ablations use the same development subset and the same settings as the E4 ablations. For example:

python evaluation/run_experiment.py --method E3 --split heldout --k 5 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method E3 --split heldout --k 3 --query-strategy gap_only --workers 1

python evaluation/run_experiment.py --method E3 --split heldout --k 10 --query-strategy gap_only --workers 1

## 9. Evaluation Metrics

We report:

- Exact Match (EM) and F1 using the official HotpotQA scoring functions.
- Supporting-document recall and all-support rate, based on gold supporting titles.
- Performance on bridge and comparison questions.
- Second-round evidence recovery.
- Question-type classification accuracy for E4.
- Gap fallback rate.
- API calls, token usage and runtime.

Supporting-fact predictions are not generated. Therefore, official supporting-fact and joint scores are not reported.

Token usage excludes failed API attempts.

## 10. Statistical Comparisons

Run the following commands to compare the final results:

```bash
python evaluation/compare_runs.py B-2k_k5_final E2_k5_final E3_k5_final E4_k5_gap_only_final --split final

python evaluation/compare_runs.py E2_k5_final E3_k5_final --split final

python evaluation/compare_runs.py E3_k5_final E4_k5_gap_only_final --split final

python evaluation/compare_runs.py B-k_k5_final B-2k_k5_final --split final
```

The first run listed is the baseline.

The script calculates:

- Paired differences in EM and F1.
- Bootstrap 95% confidence intervals using 10,000 resamples and seed 42.
- Rescued and broken predictions.
- Performance differences across question types.
- Bridge-minus-comparison interactions.
- Additional tokens per additional correct answer.

A difference is considered statistically significant when its confidence interval excludes zero.

## 11. Failure Analysis

Generate CSV files for manual failure analysis:

```bash
python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which wrong --sample 40 --split final

python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which broken --split final

python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which rescued --split final
```

The CSV files are saved in `results/`.

They contain questions, gold answers, predicted answers, retrieved titles, follow-up queries and evidence changes.

The `my_category` and `notes` columns contain the manual annotations used for the failure analysis in the report.

## 12. Official HotpotQA Evaluation

Create the gold evaluation file for our 1,000-question final subset:

```bash
python -c "import json, sys; sys.path.insert(0,'evaluation'); import evaluate as ev; from datasets import load_dataset; ids=json.load(open('data/final_eval_ids.json'))['ids']; print(ev.write_original_format(load_dataset('hotpotqa/hotpot_qa','distractor')['validation'], 'results/final_gold_subset.json', ids))"
```

Evaluate the E4 predictions using the official script:

```bash
python evaluation/hotpot_evaluate_v1.py results/E4_k5_gap_only_final/predictions.json results/final_gold_subset.json
```

The expected answer scores are EM = 0.490 and F1 = 0.618.

Warnings about missing supporting facts are expected because our system does not predict supporting sentences.

The submitted Dev predictions are stored in `predictions/dev_predictions.json`. They contain E4 predictions for the 1,000-question final evaluation subset.

## 13. Final Results

Results on the 1,000-question HotpotQA Dev subset with k = 5:

| Method | EM | F1 | Bridge EM | Comparison EM |
|---|---:|---:|---:|---:|
| B-k | 0.384 | 0.496 | 0.347 | 0.532 |
| B-2k | 0.420 | 0.531 | 0.374 | 0.602 |
| E2 | 0.498 | 0.627 | 0.474 | 0.592 |
| E3 | 0.498 | 0.623 | 0.472 | 0.602 |
| E4 | 0.490 | 0.618 | 0.462 | 0.602 |

Further results, statistical comparisons and failure analysis are available in `notes.md` and the coursework report.

## 14. Testing

Run the implementation tests:

```bash
python tests/test_tokeniser.py
python tests/test_retrieval.py
python tests/test_llm.py
python tests/test_prompts.py
python tests/test_gap.py
python tests/test_pipeline.py
```

Run the evaluation tests:

```bash
python evaluation/test_evaluate.py
```

Tests involving live Mistral API calls require an API key and consume API credits.

## 15. Reproducibility Notes
- Package versions are pinned in requirements.txt.
- All methods use the same fixed corpus and model version (mistral-small-2603).
- Development and final evaluation question IDs are saved in data/.
- Dev labels and annotations were not used for tuning. The methodology is frozen at git tag frozen-methodology (commit 6744d4e8a0b52ebe35e46969e8f670e9c0bdc0ce), and each method was evaluated once on the final subset.
- Malformed gap outputs fall back to the original question.
- The experiment runner handles temporary API failures and can resume interrupted runs.
- Hosted LLM outputs are not guaranteed to be identical across runs, even with temperature 0 and a fixed seed. Reproduced results may therefore differ slightly from the reported results.