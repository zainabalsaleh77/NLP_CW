## Evaluation and reproduction

### What is evaluated
- Task: HotpotQA distractor, open-domain setting (retrieval over a pooled corpus of 507,494 paragraphs, BM25 via bm25s), answered by `mistral-small-2603` (temperature 0.0, seed 42).
- Methods: B-k (single round, k paragraphs), B-2k (single round, 2k paragraphs), E2 (free-text gap), E3 (generic structured gap), E4 (question-type-aware gap, `gap_only` follow-up queries). Default k = 5.
- Development set: 500 hard train questions (398 bridge, 102 comparison), `data/heldout_ids.json`. All prompts, settings and ablations were chosen on this set only.
- Final evaluation: 1,000 questions sampled from the Dev split (799 bridge, 201 comparison, seed 42, stratified on the Dev type mix), `data/final_eval_ids.json`. Frozen before the final runs and evaluated once per method.
- Frozen code state: git tag `frozen-methodology` (commit `6744d4e8a0b52ebe35e46969e8f670e9c0bdc0ce`).

### Setup
```
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```
Create a `.env` file in the repo root containing your Mistral key as `MISTRAL_API_KEY=...` **[check variable name against config.py]**. `.env` is git-ignored; never commit it.
The corpus and BM25 index must exist before running (see the data preparation section; the pool has 507,494 paragraphs).

### Running experiments
All commands run from the repo root. Results go to `results/<run_name>/` (git-ignored).
```
python evaluation/run_experiment.py --method B-k  --split final --k 5 --workers 1
python evaluation/run_experiment.py --method B-2k --split final --k 5 --workers 1
python evaluation/run_experiment.py --method E2   --split final --k 5 --workers 1
python evaluation/run_experiment.py --method E3   --split final --k 5 --workers 1
python evaluation/run_experiment.py --method E4   --split final --k 5 --query-strategy gap_only --workers 1
```
Use `--split heldout` for the 500-question development set; `--n 3` runs a quick test on the first questions; `--tag NAME` adds a suffix to the run folder.
- Run folders are named `<method>_k<k>[_<query-strategy>]_<split>`, for example `E4_k5_gap_only_final`.
- Each run saves `log.jsonl` (one record per question), `failures.jsonl`, `predictions.json` (official HotpotQA format, `sp` empty) and `metrics.json`.
- The runner retries failed API calls with delays of 5, 20, 60 and 120 seconds and resumes if a run is interrupted: rerun the same command. Tokens used by failed attempts are not counted in the reported cost.
- Use `--workers 1` to avoid rate-limit errors. A full set of five final runs takes roughly 1.5 to 2 hours.
- Do not run `--split final` before the methodology is frozen, and do not rerun it to improve a score.

### Scoring
- Answer EM and F1 use the official `hotpot_evaluate_v1.py` functions (`evaluation/evaluate.py` imports them), so a missing answer counts as 0. We report answer EM/F1 only; no supporting-fact predictions are made, so the official script's `sp_*` and `joint_*` metrics are 0 by design.
- Retrieval metrics are computed from gold paragraph titles: recall (share of gold titles retrieved) and all-gold-found (every gold title retrieved), over all rounds, split by bridge and comparison.
- Cost: API calls, input and output tokens, and runtime per question (in `metrics.json`).

### Comparing runs (significance and H1 to H4)
```
python evaluation/compare_runs.py B-2k_k5_final E2_k5_final E3_k5_final E4_k5_gap_only_final --split final
python evaluation/compare_runs.py E2_k5_final E3_k5_final --split final
python evaluation/compare_runs.py E3_k5_final E4_k5_gap_only_final --split final
python evaluation/compare_runs.py B-k_k5_final B-2k_k5_final --split final
```
The first run listed is the baseline. The script reports paired-bootstrap differences in EM and F1 (10,000 resamples, seed 42, 95% CI), rescued vs broken questions, the EM gain on bridge and comparison questions with the H4 interaction (bridge gain minus comparison gain, bootstrapped within each type), and tokens per extra correct answer. A difference counts as significant only when its CI excludes zero.

### Failure analysis
```
python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which wrong --sample 40 --split final
python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which broken --split final
python evaluation/failure_analysis.py B-2k_k5_final E4_k5_gap_only_final --which rescued --split final
```
This writes CSVs to `results/analysis_<baseline>__<second>__<which>.csv` with the question, gold and predicted answers, retrieved titles, follow-up queries, evidence change and an automatic pre-tag (`auto_category`). The `my_category` and `notes` columns hold the manual categories used in the report.

### Validating the predictions file with the official script
```
python -c "import json, sys; sys.path.insert(0,'evaluation'); import evaluate as ev; from datasets import load_dataset; ids=json.load(open('data/final_eval_ids.json'))['ids']; print(ev.write_original_format(load_dataset('hotpotqa/hotpot_qa','distractor')['validation'], 'results/final_gold_subset.json', ids))"
python evaluation/hotpot_evaluate_v1.py results/E4_k5_gap_only_final/predictions.json results/final_gold_subset.json
```
Expected: the first command prints `1000`; the second prints `em` 0.49 and `f1` 0.618, matching `metrics.json`. The long list of "missing sp fact" lines is expected. The checked Dev predictions are in `predictions/dev_predictions.json` (E4, 1,000 of the 7,405 Dev questions).

### Final results (1,000 Dev questions, k = 5)
| Run | EM | F1 | Bridge EM | Comparison EM |
|---|---|---|---|---|
| B-k | 0.384 | 0.496 | 0.347 | 0.532 |
| B-2k | 0.420 | 0.531 | 0.374 | 0.602 |
| E2 | 0.498 | 0.627 | 0.474 | 0.592 |
| E3 | 0.498 | 0.623 | 0.472 | 0.602 |
| E4 | 0.490 | 0.618 | 0.462 | 0.602 |

The full tables, hypothesis outcomes and failure analysis are in `notes.md`. Reproduced numbers can differ slightly because model outputs are not guaranteed to be bit-identical across API calls, even at temperature 0.

### Tests
```
python evaluation/test_evaluate.py
```
Checks the scorer against the official script (perfect predictions, empty answers, missing predictions).
