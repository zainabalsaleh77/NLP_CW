"""Compare runs on the SAME questions: paired bootstrap, rescued vs broken, cost per extra correct answer,
and the H4 bridge-vs-comparison interaction test.

Usage (from the repo root):
  python evaluation/compare_runs.py B-2k_k5_heldout E2_k5_heldout E3_k5_heldout E4_k5_gap_only_heldout
The FIRST run is the baseline; every other run is compared against it.
Add --split final for final-evaluation runs.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402


def read_log(run):
    rows = {}
    with open(os.path.join(ROOT, "results", run, "log.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def per_question(rows, gold, ids):
    """Per-question EM, F1 and tokens (a missing answer scores 0, like the official script)."""
    em, f1, tok = [], [], []
    for q in ids:
        r = rows.get(q)
        pred = (r.get("answer") or "").strip() if r else ""
        em.append(float(ev.exact_match_score(pred, gold[q]["answer"])))
        f1.append(float(ev.f1_score(pred, gold[q]["answer"])[0]))
        tok.append((r.get("total_tokens") or 0) if r else 0)
    return np.array(em), np.array(f1), np.array(tok)


def bootstrap_ci(diff, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def type_effects(b_em, o_em, types, n_boot=10000, seed=42):
    """H4: does the gain over the baseline differ between bridge and comparison questions?

    Bootstraps within each question type (stratified), so the type mix stays fixed.
    Returns the EM gain with a 95% CI for each type, and for the difference
    (bridge gain - comparison gain), which is the interaction.
    """
    rng = np.random.default_rng(seed)
    d = o_em - b_em
    gains = {t: d[types == t] for t in ("bridge", "comparison")}
    boots = {}
    for t, g in gains.items():
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        boots[t] = g[idx].mean(axis=1)
    inter = boots["bridge"] - boots["comparison"]
    out = {t: {"n": int(len(g)), "gain": float(g.mean()),
               "ci95": tuple(np.percentile(boots[t], [2.5, 97.5]))} for t, g in gains.items()}
    lo, hi = np.percentile(inter, [2.5, 97.5])
    out["interaction"] = {"diff": float(gains["bridge"].mean() - gains["comparison"].mean()),
                          "ci95": (float(lo), float(hi)), "significant": bool(lo > 0 or hi < 0)}
    return out


def compare(base, other, gold, ids, types):
    b_em, b_f1, b_tok = base
    o_em, o_f1, o_tok = other
    out = {}
    for name, b, o in (("EM", b_em, o_em), ("F1", b_f1, o_f1)):
        d = o - b
        lo, hi = bootstrap_ci(d)
        out[name] = {"base": b.mean(), "other": o.mean(), "diff": d.mean(), "ci95": (lo, hi),
                     "significant": bool(lo > 0 or hi < 0)}
    rescued = (b_em == 0) & (o_em == 1)
    broken = (b_em == 1) & (o_em == 0)
    out["rescued"], out["broken"] = int(rescued.sum()), int(broken.sum())
    out["by_type"] = {t: {"rescued": int((rescued & (types == t)).sum()),
                          "broken": int((broken & (types == t)).sum())}
                      for t in ("bridge", "comparison")}
    extra_correct = o_em.sum() - b_em.sum()
    extra_tokens = o_tok.sum() - b_tok.sum()
    out["type_effects"] = type_effects(b_em, o_em, types)
    out["extra_correct"] = int(extra_correct)
    out["tokens_per_extra_correct"] = float(extra_tokens / extra_correct) if extra_correct > 0 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="baseline run folder first, then the runs to compare")
    ap.add_argument("--split", default="heldout", choices=["heldout", "final"])
    args = ap.parse_args()
    if len(args.runs) < 2:
        ap.error("give a baseline and at least one other run")

    from datasets import load_dataset
    from config import HELDOUT_IDS_PATH, FINAL_EVAL_IDS_PATH
    ids_path, hf_split = (HELDOUT_IDS_PATH, "train") if args.split == "heldout" else (FINAL_EVAL_IDS_PATH, "validation")
    ids = json.load(open(ids_path, encoding="utf-8"))["ids"]
    gold = ev.gold_from_hf(load_dataset("hotpotqa/hotpot_qa", "distractor")[hf_split], ids)
    types = np.array([gold[q]["type"] for q in ids])

    base_name = args.runs[0]
    base_rows = read_log(base_name)
    base = per_question(base_rows, gold, ids)
    print(f"Baseline: {base_name}  EM {base[0].mean():.3f}  F1 {base[1].mean():.3f}  (n={len(ids)}, "
          f"answered {sum(q in base_rows for q in ids)})\n")

    for name in args.runs[1:]:
        rows = read_log(name)
        res = compare(base, per_question(rows, gold, ids), gold, ids, types)
        print(f"{name}  (answered {sum(q in rows for q in ids)})")
        for m in ("EM", "F1"):
            r = res[m]
            sig = "SIGNIFICANT" if r["significant"] else "not significant"
            print(f"  {m}: {r['other']:.3f}  diff {r['diff']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  {sig}")
        print(f"  rescued {res['rescued']}, broken {res['broken']}  "
              f"(bridge {res['by_type']['bridge']}, comparison {res['by_type']['comparison']})")
        te = res["type_effects"]
        for t in ("bridge", "comparison"):
            print(f"  EM gain on {t} (n={te[t]['n']}): {te[t]['gain']:+.3f}  "
                  f"95% CI [{te[t]['ci95'][0]:+.3f}, {te[t]['ci95'][1]:+.3f}]")
        it = te["interaction"]
        print(f"  H4 interaction (bridge gain - comparison gain): {it['diff']:+.3f}  "
              f"95% CI [{it['ci95'][0]:+.3f}, {it['ci95'][1]:+.3f}]  "
              f"{'SIGNIFICANT' if it['significant'] else 'not significant'}")
        tpc = res["tokens_per_extra_correct"]
        print(f"  extra correct answers: {res['extra_correct']}, extra tokens per extra correct answer: "
              f"{'n/a' if tpc is None else round(tpc)}\n")


if __name__ == "__main__":
    main()
