"""Experiment runner (Person 3).

Runs one method/configuration over a fixed question subset, saves everything
per question as it goes (so a crash loses nothing), then scores the run.

Examples (run from the repo root):
  python evaluation/run_experiment.py --method B-k  --split heldout --n 5      # quick test
  python evaluation/run_experiment.py --method E4   --split heldout --workers 2
  python evaluation/run_experiment.py --method E4   --split heldout --query-strategy gap_plus_question
  python evaluation/run_experiment.py --method E2   --split final               # ONLY after freezing

Re-running the same command resumes: questions already in log.jsonl are skipped.
Outputs go to results/<run_name>/ : log.jsonl, failures.jsonl, predictions.json, metrics.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                                    # config, scripts.pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # evaluate.py

from evaluate import (write_predictions, score_answers,    # noqa: E402
                      score_retrieval, round2_recovery)

RETRY_DELAYS = [2, 5, 15]   # seconds to wait before attempts 2, 3, 4


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def call_with_retry(run_fn, question, kwargs):
    last = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return run_fn(question, **kwargs), attempt
        except Exception as e:                       # API timeout, rate limit, parsing...
            last = f"{type(e).__name__}: {e}"
            if attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])
    raise RuntimeError(last)


def run_experiment(items, run_fn, out_dir, kwargs, workers=2, log=print):
    """items = [(qid, question_text), ...]. Appends one JSON line per finished question."""
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.jsonl")
    fail_path = os.path.join(out_dir, "failures.jsonl")
    done = {r["id"] for r in read_jsonl(log_path)}
    todo = [(q, t) for q, t in items if q not in done]
    log(f"{len(done)} already done, {len(todo)} to run")

    def work(qid, text):
        t0 = time.time()
        res, attempt = call_with_retry(run_fn, text, kwargs)
        res = dict(res)
        res["id"], res["attempts"], res["wall_seconds"] = qid, attempt + 1, time.time() - t0
        return res

    n_fail = 0
    t_start = time.time()
    with open(log_path, "a", encoding="utf-8") as lf, open(fail_path, "a", encoding="utf-8") as ff, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, q, t): q for q, t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            qid = futures[fut]
            try:
                lf.write(json.dumps(fut.result()) + "\n")
                lf.flush()
            except Exception as e:
                n_fail += 1
                ff.write(json.dumps({"id": qid, "error": str(e)}) + "\n")
                ff.flush()
            if i % 10 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)} finished, {n_fail} failed, {time.time() - t_start:.0f}s")
    return n_fail


def titles(docs):
    return [d["title"] for d in (docs or [])]


def score_run(out_dir, gold):
    rows = {r["id"]: r for r in read_jsonl(os.path.join(out_dir, "log.jsonl"))}
    rows = {q: r for q, r in rows.items() if q in gold}
    answers = {q: (r.get("answer") or "").strip() for q, r in rows.items()}
    write_predictions(answers, os.path.join(out_dir, "predictions.json"))

    r1 = {q: titles(r.get("round_1_documents")) for q, r in rows.items()}
    r2 = {q: titles(r.get("round_2_documents")) for q, r in rows.items()}
    both = {q: r1[q] + r2[q] for q in rows}

    n = max(len(rows), 1)
    def total(key):
        return sum(r.get(key) or 0 for r in rows.values())

    metrics = {
        "n_gold": len(gold), "n_answered": len(rows),
        "answers": score_answers(answers, gold),
        "retrieval_round1": score_retrieval(r1, gold),
        "retrieval_all_rounds": score_retrieval(both, gold),
        "round2_recovery": round2_recovery(r1, r2, gold),
        "cost": {
            "api_calls_total": total("api_calls"),
            "api_calls_per_q": total("api_calls") / n,
            "input_tokens_total": total("input_tokens"),
            "output_tokens_total": total("output_tokens"),
            "total_tokens_per_q": (total("input_tokens") + total("output_tokens")) / n,
            "runtime_seconds_total": total("runtime_seconds"),
            "runtime_seconds_per_q": total("runtime_seconds") / n,
        },
        "gap_fallback_rate": sum(bool(r.get("gap_fallback_used")) for r in rows.values()) / n,
    }
    # E4 only: did the model label the question type correctly?
    pred_type = {q: r.get("predicted_question_type") for q, r in rows.items()}
    if any(pred_type.values()):
        ok = defaultdict(lambda: [0, 0])
        for q, g in gold.items():
            if q in pred_type:
                for key in ("overall", g["type"]):
                    ok[key][1] += 1
                    ok[key][0] += int((pred_type[q] or "").strip().lower() == g["type"])
        metrics["type_classification_accuracy"] = {k: c / t for k, (c, t) in ok.items()}

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["B-k", "B-2k", "E2", "E3", "E4"])
    ap.add_argument("--split", required=True, choices=["heldout", "final"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--query-strategy", default="gap_only", choices=["gap_only", "gap_plus_question"])
    ap.add_argument("--n", type=int, default=None, help="only the first N questions (testing)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="", help="extra label added to the run folder name")
    args = ap.parse_args()

    from datasets import load_dataset
    from config import HELDOUT_IDS_PATH, FINAL_EVAL_IDS_PATH
    from scripts.pipeline import run_pipeline
    from evaluate import gold_from_hf

    ids_path, hf_split = (HELDOUT_IDS_PATH, "train") if args.split == "heldout" else (FINAL_EVAL_IDS_PATH, "validation")
    with open(ids_path, encoding="utf-8") as f:
        ids = json.load(f)["ids"]
    if args.n:
        ids = ids[:args.n]

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")[hf_split]
    gold = gold_from_hf(ds, ids)
    text = dict(zip(ds["id"], ds["question"]))
    items = [(q, text[q]) for q in ids]

    # Load the index and API client once BEFORE starting threads (avoids loading them twice)
    from scripts.retrieval import load_resources
    from scripts.llm import get_client
    load_resources()
    get_client()

    kwargs = {"method": args.method, "k": args.k}
    name = f"{args.method}_k{args.k}"
    if args.method == "E4":
        kwargs["query_strategy"] = args.query_strategy
        name += f"_{args.query_strategy}"
    name += f"_{args.split}" + (f"_n{args.n}" if args.n else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(ROOT, "results", name)

    print("Run:", name)
    n_fail = run_experiment(items, run_pipeline, out_dir, kwargs, workers=args.workers)
    metrics = score_run(out_dir, gold)

    a = metrics["answers"]["overall"]
    print(f"\nEM {a['em']:.3f}  F1 {a['f1']:.3f}  (n={a['n']}, missing={len(metrics['answers']['missing'])}, failed this run={n_fail})")
    print("By type:", {t: (round(metrics['answers'][t]['em'], 3), round(metrics['answers'][t]['f1'], 3))
                       for t in ("bridge", "comparison") if t in metrics["answers"]})
    print("Retrieval all rounds:", {k: round(v, 3) for k, v in metrics["retrieval_all_rounds"]["overall"].items() if k != "n"})
    print("Cost:", {k: round(v, 2) for k, v in metrics["cost"].items()})
    print("Saved to", out_dir)
    if metrics["n_answered"] < len(gold):
        print("NOTE: some questions have no answer yet. Re-run the same command to retry them.")


if __name__ == "__main__":
    main()
