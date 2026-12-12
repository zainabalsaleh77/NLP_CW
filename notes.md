# Part A notes

## Corpus
- Source: HotpotQA distractor (Hugging Face), train + validation
- Paragraphs collected: 973,367; 509,300 after exact (title + text) deduplication
- Pool used everywhere: 507,494 paragraphs after whitespace-normalised deduplication
  (1,806 near-duplicate copies removed)
- Before the fix, 35/500 development questions (7%) had a duplicate paragraph in their top 10,
  wasting 43 of 5,000 retrieval slots (0.9%). After the fix: 0.
- Text: sentences joined with single spaces

## Index
- Library: bm25s (Lucene variant, k1 = 1.5, b = 0.75)
- Indexed string: title + ". " + text
- Stopwords: "en"
- Stemmer: English (PyStemmer)

## Question subsets (seed 42, sampled without replacement)
- Development: 500 hard train questions, 398 bridge + 102 comparison
  (stratified on the hard-train type mix). File: data/heldout_ids.json
- Final evaluation: 1,000 Dev questions, 799 bridge + 201 comparison
  (stratified on the Dev type mix). File: data/final_eval_ids.json. Frozen; evaluated once.
- Dev: 7,405 questions (5,918 bridge, 1,487 comparison, bridge share 0.7992). IDs: data/dev_ids.json
- Splits are stratified and proportional (about 80% bridge, 20% comparison), not balanced.
  Comparison results are therefore less precise (102 dev / 201 final questions).

## Retrieval difficulty check (hard vs medium vs easy)
Setup: 300 questions per level sampled from train, seed 42, BM25 k=5, titles only,
run on the deduplicated pool (507,494 paragraphs).

| Level | recall@5 | all gold found |
|---|---|---|
| easy | 0.738 | 0.530 |
| medium | 0.647 | 0.360 |
| hard | 0.650 | 0.363 |

- All 7,405 Dev questions are labelled hard, so hard train questions match the final evaluation set.
- Easy questions are clearly easier to retrieve for. Medium and hard are the same (sampling error about +/-0.03).

## Use of Dev data
- No Dev question was run through the pipeline for tuning, ablations or development failure analysis.
  All development work uses the 500 held-out train questions.
- Dev gold answers were used once, only to test the scorer against the official script.
- The final subset was chosen from Dev IDs and the bridge/comparison share only.
- The final evaluation (1,000 Dev questions) was run once per configuration after the freeze.
- Integration examples used during pipeline development: [TO CONFIRM with Rida that all were held-out train questions].

## Development results (500 held-out train questions, k=5)

| Run | EM | F1 | recall | all gold found | tokens/q |
|---|---|---|---|---|---|
| B-k | 0.376 | 0.485 | 0.646 | 0.388 | 683 |
| B-2k | 0.404 | 0.509 | 0.717 | 0.492 | 1,284 |
| E2 | 0.452 | 0.576 | 0.833 | 0.716 | 2,203 |
| E3 | 0.460 | 0.579 | 0.831 | 0.720 | 2,204 |
| E4 gap_only | 0.458 | 0.570 | 0.811 | 0.676 | 2,365 |
| E4 gap_plus_question | 0.448 | 0.566 | 0.820 | 0.686 | 2,389 |

- E4 question-type classification accuracy: 0.946 (bridge 0.970, comparison 0.853).
- E4 gap-generation fallback rate: 0.014.
- Paired bootstrap EM differences (10,000 resamples, seed 42, 95% CI): E2 vs B-2k +4.8 [+1.8, +7.8];
  E3 vs B-2k +5.6 [+3.0, +8.4]; E4 vs B-2k +5.4 [+2.6, +8.2]; E3 vs E2 +0.8 [-1.2, +3.0];
  E4 vs E3 -0.2 [-2.2, +1.8]; B-2k vs B-k +2.8 [+0.8, +5.0].

### A2: Retrieval-budget ablation, E4 vs B-2k (500 held-out train questions)

E4 = gap_only, mistral-small-2603. B-2k is the baseline at the same paragraph budget.
Paired bootstrap, 10,000 resamples, seed 42, 95% CI.

| k | E4 EM | E4 F1 | B-2k EM | EM diff (95% CI) | F1 diff (95% CI) | Rescued / broken | Tokens per extra correct |
|---|-------|-------|---------|------------------|------------------|------------------|--------------------------|
| 3 | 0.432 | 0.547 | 0.384 | +4.8 [+2.0, +7.8] | +5.4 [+2.7, +8.2] | 38 / 14 | 18,248 |
| 5 | 0.458 | 0.570 | 0.404 | +5.4 [+2.6, +8.2] | +6.1 [+3.3, +9.0] | 40 / 13 | 20,022 |
| 10 | 0.478 | 0.591 | 0.420 | +5.8 [+2.8, +9.0] | +5.7 [+2.9, +8.7] | 45 / 16 | 28,353 |

- Retrieval (all rounds, E4): k=3 recall 0.758, all-found 0.602; k=5 recall 0.811, all-found 0.676;
  k=10 recall 0.872, all-found 0.772.
- Cost per question (E4): k=3 1,679 tokens, 1.32 s; k=5 2,365 tokens; k=10 4,158 tokens, 2.26 s.
- E4 EM by type (bridge / comparison): k=3 0.422 / 0.471; k=5 0.452 / 0.480; k=10 0.482 / 0.461.
- Finding: E4 beats B-2k at every k and every CI excludes zero. The gain is stable at about +5 EM
  and comes almost entirely from bridge questions (rescued vs broken: 36 vs 11 at k=3,
  35 vs 8 at k=5, 41 vs 9 at k=10). Comparison questions show no detectable benefit
  (102 questions; rescued vs broken 2/3, 5/5, 4/7). Token cost per extra correct answer rises with k.

Cost of each method at k=5 (vs B-2k): tokens per extra correct answer

| Method | Extra correct answers | Tokens per extra correct |
|---|---|---|
| E2 | 24 | 19,141 |
| E3 | 28 | 16,435 |
| E4 | 27 | 20,022 |

Supplementary: E3 at k=3 / 5 / 10 (EM 0.452 / 0.460 / 0.488, F1 0.562 / 0.579 / 0.604;
recall 0.769 / 0.831 / 0.889; tokens/q 1,516 / 2,204 / 4,010). Run first because E3 had the
highest dev EM; E4 was added so A2 matches the group plan.
E3 gap fallback rate rose with k: 0.062 at k=3, 0.104 at k=5 and 0.132 at k=10 (E4: 0.014 at k=5).
B-2k cost per question: 803 tokens at k=3, 2,514 at k=10.

## Failure analysis (development, E4 gap_only vs B-2k, k=5)
Script: evaluation/failure_analysis.py. Auto-tags are pre-tags; the 40-question "wrong" sample
was categorised by manual review of the logs (follow-up queries, retrieved titles, gold titles).
CSV: results/analysis_E4_k5_wrong_categorised.csv (shared via Drive; results/ is git-ignored).

- Broken (B-2k right, E4 wrong): 13 questions. Auto-tags: answer generation 6, format near-miss 4,
  initial retrieval failure 2 (both comparison), needs review 1. Retrieval changed in 8 of 13
  (new gold found 5, gold lost 3).
- Rescued (B-2k wrong, E4 right): 40 questions. New gold paragraphs found in 33 of 40 (31 bridge).
- Wrong (random sample of 40 of E4's failures), manual categories:

| Category | Count | Share |
|---|---|---|
| Format or scoring mismatch (same answer, different wording) | 11 | 27.5% |
| Gap identification failure (query restates the question or picks the wrong entity) | 9 | 22.5% |
| Answer generation failure (gold retrieved, answer wrong or "unknown") | 8 | 20% |
| Second retrieval failure (right query, BM25 does not return the gold paragraph) | 5 | 12.5% |
| Initial retrieval failure (no gold in round 1 or 2) | 4 | 10% |
| Query generation failure (right gap, query omits or misnames the entity) | 2 | 5% |
| Label ambiguity (debatable gold answer) | 1 | 2.5% |

- Gap identification is the main retrieval problem. All 8 comparison failures in the sample were
  answer generation or format; none was retrieval.
- Caveats: categories judged from queries and titles (gap note not in the CSV); a few rows are
  borderline; 40-question sample of 271 failures; three rows have debatable gold labels.

## Hypotheses (final evaluation, 1,000 Dev questions)
Wording agreed 7-8 Dec, after the development runs and before any final run. The first
draft in this file used different hypotheses and was replaced.
Test: paired bootstrap on EM and F1, 95% CI, two-sided, baseline listed first. A difference
counts only if the CI excludes zero.

- H1 (iterative retrieval): E2, E3 and E4 differ from B-2k at the same paragraph budget.
  Development: supported (+4.8 to +5.6 EM, CIs exclude zero).
- H2 (structured representation): E3 differs from E2.
  Development: no clear difference (+0.8 EM, CI [-1.2, +3.0]).
- H3 (question-type awareness): E4 differs from E3.
  Development: no clear difference (-0.2 EM, CI [-2.2, +1.8]).
- H4 (question type): the effect of gap representation differs between bridge and comparison questions.
  Development: suggestive, not conclusive. EM gain over B-2k on bridge (n=398) / comparison (n=102):
  E2 +5.8 / +1.0, E3 +6.5 / +2.0, E4 +6.8 / +0.0. All bridge gains are significant, no comparison gain is.
  Interaction (bridge gain - comparison gain, stratified bootstrap): E2 +4.8 [-2.3, +12.0],
  E3 +4.6 [-1.6, +10.8], E4 +6.8 [+0.1, +13.6]. Only E4 excludes zero, and only just (3 tests, no correction).
- Also compared: E4 gap_only vs gap_plus_question (A1). Dev EM 0.458 vs 0.448.
- Cost is reported as tokens per extra correct answer, not tested.

## Final evaluation (1,000 Dev questions, k=5, frozen commit 6744d4e)

| Run | EM | F1 | Bridge EM | Comparison EM | recall | all gold found | tokens/q |
|---|---|---|---|---|---|---|---|
| B-k | 0.384 | 0.496 | 0.347 | 0.532 | 0.647 | 0.375 | 690 |
| B-2k | 0.420 | 0.531 | 0.374 | 0.602 | 0.724 | 0.493 | 1,292 |
| E2 | 0.498 | 0.627 | 0.474 | 0.592 | 0.840 | 0.718 | 2,218 |
| E3 | 0.498 | 0.623 | 0.472 | 0.602 | 0.840 | 0.720 | 2,220 |
| E4 | 0.490 | 0.618 | 0.462 | 0.602 | 0.836 | 0.707 | 2,383 |

Final hypothesis results (paired bootstrap, 10,000 resamples, seed 42, 95% CI):
- H1 supported: E2/E3/E4 vs B-2k +7.8 [+5.6, +10.0] / +7.8 [+5.6, +9.9] / +7.0 [+4.7, +9.2] EM.
- H2 no difference: E3 vs E2 0.0 [-1.6, +1.6].
- H3 no difference: E4 vs E3 -0.8 [-2.3, +0.7].
- H4: gain over B-2k is larger on bridge (+10.0 / +9.8 / +8.8 EM) than on comparison (-1.0 / 0.0 / 0.0);
  interaction +11.0 [+6.0, +16.0] / +9.8 [+5.3, +14.3] / +8.8 [+3.5, +13.9], all significant.
  Differences between representations do not vary by type (E3 vs E2 -1.2 [-5.8, +3.2]; E4 vs E3 -1.0 [-5.2, +3.2]).
- Tokens per extra correct answer vs B-2k: E2 11,872; E3 11,908; E4 15,594.
- B-k vs B-2k (budget alone): +3.6 EM [+1.9, +5.3]; bridge +2.8 [+1.0, +4.5], comparison +7.0 [+2.5, +11.4];
  interaction -4.2 [-9.3, +0.8] (not significant); 16,699 tokens per extra correct answer.

### Failure analysis (final run, E4 gap_only vs B-2k, k=5)
- Broken (B-2k right, E4 wrong): 32. Rescued (B-2k wrong, E4 right): 102, of which 84 (81 bridge) got new gold paragraphs.
- Manual categories, random sample of 40 E4 failures (results/analysis_E4_k5_final_wrong_categorised.csv):

| Category | Count | Share |
|---|---|---|
| Format or scoring mismatch | 17 | 42.5% |
| Gap identification failure | 6 | 15% |
| Answer generation failure | 5 | 12.5% |
| Initial retrieval failure | 5 | 12.5% |
| Second retrieval failure | 2 | 5% |
| Query generation failure | 2 | 5% |
| Label ambiguity | 2 | 5% |
| Classification failure | 1 | 2.5% |

- About 47% of the sample are not real errors (same answer in different wording, or debatable gold), so EM understates E4; report F1 next to EM.
- Comparison failures in the sample (9) include 3 retrieval cases (one genuine type misclassification).
- One auto-tagged classification failure was spurious (gold type label is "bridge" for a comparison question).

## Frozen methodology
Code, prompts and config frozen at commit 6744d4e8a0b52ebe35e46969e8f670e9c0bdc0ce (git tag `frozen-methodology`).
Final runs made from this state with `--split final`, once per configuration.
Model mistral-small-2603, temperature 0.0, seed 42 (set in config.py).
Evaluation-only changes after the freeze (failure_analysis.py added; H4 interaction test added to compare_runs.py) do not affect the methodology.

## Report caveats
- Tokens consumed by failed API attempts (retries) are not included in reported cost.
- First B-k dev run used 2 workers (10/500 rate-limit failures, rerun with 1 worker); all other runs used 1 worker.
- Each method runs in its own process, so the retrieval cache is not shared between methods.
- Exact match understates E4: 27.5% of the dev failure sample and 42.5% of the final failure sample are
  wording or scoring differences, so report F1 next to EM.
- Comparison results are less precise (102 dev / 201 final questions); H4 conclusions on comparison are limited by this.