"""List the questions where two runs differ (or where one run is wrong), with everything needed
to sort them into failure categories by hand. Writes a CSV you can open in Excel.

Usage (from the repo root; the FIRST run is the baseline, the SECOND is the method you analyse):
  python evaluation/failure_analysis.py B-2k_k5_heldout E3_k5_heldout --which broken
  python evaluation/failure_analysis.py B-2k_k5_heldout E3_k5_heldout --which rescued
  python evaluation/failure_analysis.py B-2k_k5_heldout E3_k5_heldout --which wrong --sample 40

  broken  = baseline exactly right, second run wrong
  rescued = baseline wrong, second run exactly right
  wrong   = every question the second run gets wrong (use --sample N for a random N)

The 'auto_category' column is only a PRE-TAG (first rule that fits, in this order). It follows the
error categories in the group plan where they can be detected automatically:
  GOLD_NORMALISES_EMPTY     gold answer is empty after official normalisation (e.g. '!!!')
  CORRECT                   second run exact match
  FORMAT_NEAR_MISS          EM = 0 but F1 >= 0.5 (wording, extra words, partial answer)
  INITIAL_RETRIEVAL_FAILURE no gold paragraph title in the round-1 results
  CLASSIFICATION_FAILURE    (E4) predicted question type differs from the gold type AND gold is missing
  RETRIEVAL_NEEDS_REVIEW    round 1 found some gold but a gold title is still missing after round 2:
                            YOU decide between gap identification failure / query generation failure /
                            second retrieval failure by reading the gap and follow-up queries
  ANSWER_GENERATION_FAILURE all gold paragraphs retrieved, answer still wrong
Read each row yourself and write your own category in 'my_category'. The extra column
'type_misclassified' (E4) is filled in for every row, whatever the category.
"""
import argparse
import csv
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
from hotpot_evaluate_v1 import normalize_answer  # noqa: E402


def read_log(run):
    rows = {}
    with open(os.path.join(ROOT, "results", run, "log.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def titles(docs):
    return [d["title"] for d in (docs or [])]


def score(row, gold_answer):
    pred = (row.get("answer") or "").strip() if row else ""
    return pred, float(ev.exact_match_score(pred, gold_answer)), float(ev.f1_score(pred, gold_answer)[0])


def auto_category(gold_answer, em, f1, gold_titles, round1, retrieved, type_misclassified):
    if not normalize_answer(gold_answer):
        return "GOLD_NORMALISES_EMPTY"
    if em == 1:
        return "CORRECT"
    if f1 >= 0.5:
        return "FORMAT_NEAR_MISS"
    if set(gold_titles) - set(retrieved):                 # some gold paragraph never retrieved
        if not (set(gold_titles) & set(round1)):
            return "INITIAL_RETRIEVAL_FAILURE"
        if type_misclassified:
            return "CLASSIFICATION_FAILURE"
        return "RETRIEVAL_NEEDS_REVIEW"
    return "ANSWER_GENERATION_FAILURE"


def analyse(base_rows, other_rows, gold, ids, question_text, which, sample=None, seed=42):
    out = []
    for q in ids:
        g = gold[q]
        b_row, o_row = base_rows.get(q), other_rows.get(q)
        b_pred, b_em, b_f1 = score(b_row, g["answer"])
        o_pred, o_em, o_f1 = score(o_row, g["answer"])
        keep = {"broken": b_em == 1 and o_em == 0,
                "rescued": b_em == 0 and o_em == 1,
                "wrong": o_em == 0}[which]
        if not keep:
            continue
        gt = set(g["gold_titles"])
        b_ret = titles(b_row.get("round_1_documents")) + titles(b_row.get("round_2_documents")) if b_row else []
        o_r1 = titles(o_row.get("round_1_documents")) if o_row else []
        o_r2 = titles(o_row.get("round_2_documents")) if o_row else []
        o_ret = o_r1 + o_r2
        b_found, o_found = gt & set(b_ret), gt & set(o_ret)
        if o_found - b_found:
            change = "new_gold_found"
        elif b_found - o_found:
            change = "gold_lost"
        else:
            change = "same_gold"
        pred_type = (o_row or {}).get("predicted_question_type")
        type_mis = bool(pred_type) and pred_type != g["type"]
        out.append({
            "id": q, "type": g["type"], "question": question_text[q],
            "gold_answer": g["answer"], "baseline_answer": b_pred, "second_answer": o_pred,
            "baseline_f1": round(b_f1, 3), "second_f1": round(o_f1, 3),
            "gold_titles": " | ".join(sorted(gt)),
            "gold_found_baseline": " | ".join(sorted(b_found)),
            "gold_found_second": " | ".join(sorted(o_found)),
            "evidence_change": change,
            "second_round1_titles": " | ".join(o_r1), "second_round2_titles": " | ".join(o_r2),
            "second_follow_up_queries": " | ".join((o_row or {}).get("follow_up_queries") or []),
            "second_gap_fallback_used": (o_row or {}).get("gap_fallback_used"),
            "second_predicted_type": pred_type,
            "type_misclassified": type_mis if pred_type else "",
            "auto_category": auto_category(g["answer"], o_em, o_f1, gt, o_r1, o_ret, type_mis),
            "my_category": "", "notes": "",
        })
    if sample and len(out) > sample:
        out = random.Random(seed).sample(out, sample)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("second")
    ap.add_argument("--which", required=True, choices=["broken", "rescued", "wrong"])
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--split", default="heldout", choices=["heldout", "final"])
    args = ap.parse_args()

    from datasets import load_dataset
    from config import HELDOUT_IDS_PATH, FINAL_EVAL_IDS_PATH
    ids_path, hf_split = (HELDOUT_IDS_PATH, "train") if args.split == "heldout" else (FINAL_EVAL_IDS_PATH, "validation")
    ids = json.load(open(ids_path, encoding="utf-8"))["ids"]
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")[hf_split]
    gold = ev.gold_from_hf(ds, ids)
    question_text = dict(zip(ds["id"], ds["question"]))

    rows = analyse(read_log(args.baseline), read_log(args.second), gold, ids, question_text,
                   args.which, args.sample)
    path = os.path.join(ROOT, "results", f"analysis_{args.baseline}__{args.second}__{args.which}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig so Excel shows accents
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} questions ({args.which}); saved to {path}\n")
    for col in ("auto_category", "evidence_change"):
        counts = {}
        for r in rows:
            counts.setdefault(r[col], {"bridge": 0, "comparison": 0})[r["type"]] += 1
        print(col)
        for k, v in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {k:24s} {sum(v.values()):3d}   (bridge {v['bridge']}, comparison {v['comparison']})")
        print()


if __name__ == "__main__":
    main()