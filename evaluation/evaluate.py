"""Evaluation helpers for the NLP coursework (Person 3).

Gold format used everywhere in our code:
    gold = {question_id: {"answer": str,
                          "type": "bridge" | "comparison",
                          "gold_titles": [str, ...]}}

Setup: copy the official hotpot_evaluate_v1.py next to this file and change its
first import line from `import ujson as json` to `import json`.
"""
import json
from collections import defaultdict

# Official HotpotQA answer-scoring functions (do not re-implement them).
from hotpot_evaluate_v1 import exact_match_score, f1_score


# ---------------------------------------------------------------- gold files
def gold_from_original(path, ids=None):
    """Gold dict from the ORIGINAL hotpot_dev_distractor_v1.json (uses `_id`)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ids = set(ids) if ids is not None else None
    gold = {}
    for dp in data:
        if ids is not None and dp["_id"] not in ids:
            continue
        gold[dp["_id"]] = {
            "answer": dp["answer"],
            "type": dp["type"],
            "gold_titles": sorted({title for title, _ in dp["supporting_facts"]}),
        }
    return gold


def gold_from_hf(split, ids=None):
    """Gold dict from a Hugging Face split, e.g. ds["train"] (uses `id`)."""
    ids = set(ids) if ids is not None else None
    gold = {}
    for ex in split:
        if ids is not None and ex["id"] not in ids:
            continue
        gold[ex["id"]] = {
            "answer": ex["answer"],
            "type": ex["type"],
            "gold_titles": sorted(set(ex["supporting_facts"]["title"])),
        }
    return gold


def write_original_format(split, out_path, ids=None):
    """Convert a Hugging Face split (e.g. ds["validation"]) into the ORIGINAL
    HotpotQA JSON layout, so the official script can read it. Use this if the
    original hotpot_dev_distractor_v1.json can't be downloaded."""
    ids = set(ids) if ids is not None else None
    data = []
    for ex in split:
        if ids is not None and ex["id"] not in ids:
            continue
        data.append({
            "_id": ex["id"],
            "question": ex["question"],
            "answer": ex["answer"],
            "type": ex["type"],
            "level": ex["level"],
            "supporting_facts": [[t, s] for t, s in zip(
                ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"])],
            "context": [[t, list(s)] for t, s in zip(
                ex["context"]["title"], ex["context"]["sentences"])],
        })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return len(data)


def write_subset_gold(original_gold_path, ids, out_path):
    """Write a copy of the original gold file containing only `ids`.

    Needed to run the official script on a subset: it divides by the number of
    questions in the gold file and counts missing predictions as 0.
    """
    ids = set(ids)
    with open(original_gold_path, encoding="utf-8") as f:
        data = json.load(f)
    subset = [dp for dp in data if dp["_id"] in ids]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(subset, f)
    return len(subset)


# --------------------------------------------------------- prediction files
def write_predictions(answers, path):
    """Save {id: answer} in the required format. `sp` must exist (can be empty)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"answer": answers, "sp": {}}, f, indent=2)


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["answer"]


# ------------------------------------------------------------ answer scoring
def score_answers(predictions, gold):
    """EM and F1 (official functions), overall and by question type.

    A question with no prediction scores 0 and is listed in result["missing"],
    which matches how the official script treats it.
    """
    sums = defaultdict(lambda: {"n": 0, "em": 0.0, "f1": 0.0})
    missing = []
    for qid, g in gold.items():
        pred = predictions.get(qid)
        if pred is None:
            missing.append(qid)
            pred = ""
        em = float(exact_match_score(pred, g["answer"]))
        f1 = f1_score(pred, g["answer"])[0]
        for key in ("overall", g["type"]):
            sums[key]["n"] += 1
            sums[key]["em"] += em
            sums[key]["f1"] += f1
    result = {}
    for key, s in sums.items():
        result[key] = {"n": s["n"], "em": s["em"] / s["n"], "f1": s["f1"] / s["n"]}
    result["missing"] = missing
    return result


# -------------------------------------------------------- retrieval metrics
def score_retrieval(retrieved_titles, gold):
    """Supporting-document recall and all-supporting-documents rate.

    retrieved_titles = {qid: [title, title, ...]}  (all paragraphs the system read)
    """
    sums = defaultdict(lambda: {"n": 0, "recall": 0.0, "all_found": 0.0})
    for qid, g in gold.items():
        gold_titles = set(g["gold_titles"])
        found = gold_titles & set(retrieved_titles.get(qid, []))
        recall = len(found) / len(gold_titles)
        all_found = float(found == gold_titles)
        for key in ("overall", g["type"]):
            sums[key]["n"] += 1
            sums[key]["recall"] += recall
            sums[key]["all_found"] += all_found
    return {k: {"n": s["n"], "recall": s["recall"] / s["n"],
                "all_found": s["all_found"] / s["n"]} for k, s in sums.items()}


def round2_recovery(round1_titles, round2_titles, gold):
    """Among questions where round 1 missed at least one gold title, how often
    did round 2 find (any / all of) the missed ones?

    round1_titles, round2_titles = {qid: [title, ...]}
    """
    counts = defaultdict(lambda: {"missed_q": 0, "any": 0, "all": 0})
    for qid, g in gold.items():
        missed = set(g["gold_titles"]) - set(round1_titles.get(qid, []))
        if not missed:
            continue
        r2 = set(round2_titles.get(qid, []))
        for key in ("overall", g["type"]):
            counts[key]["missed_q"] += 1
            counts[key]["any"] += int(bool(missed & r2))
            counts[key]["all"] += int(missed <= r2)
    out = {}
    for key, c in counts.items():
        out[key] = {"questions_with_miss": c["missed_q"],
                    "recovered_any": c["any"] / c["missed_q"],
                    "recovered_all": c["all"] / c["missed_q"]}
    return out
