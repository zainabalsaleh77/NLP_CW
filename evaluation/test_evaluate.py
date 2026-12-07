import json, subprocess, sys, tempfile, os
from evaluate import (gold_from_original, gold_from_hf, write_original_format, write_subset_gold, write_predictions,
                      load_predictions, score_answers, score_retrieval, round2_recovery)
OFFICIAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hotpot_evaluate_v1.py")

# Tiny fake gold file in the ORIGINAL HotpotQA layout
fake = [
    {"_id": "a", "answer": "1957", "type": "bridge", "level": "hard",
     "supporting_facts": [["Peter Jacobson", 0], ["Fran Drescher", 0]]},
    {"_id": "b", "answer": "Duke Blue Devils", "type": "bridge", "level": "hard",
     "supporting_facts": [["Duke", 0], ["Coach K", 1]]},
    {"_id": "c", "answer": "yes", "type": "comparison", "level": "hard",
     "supporting_facts": [["X", 0], ["Y", 0]]},
    {"_id": "d", "answer": "Arthur's Magazine", "type": "comparison", "level": "hard",
     "supporting_facts": [["Arthur's Magazine", 0], ["First for Women", 0]]},
    {"_id": "e", "answer": "Paris", "type": "bridge", "level": "hard",
     "supporting_facts": [["P", 0], ["Q", 0]]},   # not in our subset
]
tmp = tempfile.mkdtemp()
gold_path = os.path.join(tmp, "gold.json")
json.dump(fake, open(gold_path, "w"))

subset_ids = ["a", "b", "c", "d"]
sub_path = os.path.join(tmp, "gold_subset.json")
assert write_subset_gold(gold_path, subset_ids, sub_path) == 4
gold = gold_from_original(gold_path, subset_ids)
assert len(gold) == 4

# 1) perfect predictions -> 1.0
perfect = {i: g["answer"] for i, g in gold.items()}
r = score_answers(perfect, gold)
assert r["overall"]["em"] == 1.0 and r["overall"]["f1"] == 1.0 and not r["missing"]

# 2) article/punctuation differences still match; "Duke" is EM 0 but F1 > 0
mixed = {"a": "1957", "b": "Duke", "c": "Yes.", "d": "the Arthur's Magazine"}
r = score_answers(mixed, gold)
print("mixed:", {k: v for k, v in r.items() if k != "missing"})
assert r["overall"]["em"] == 0.75           # a, c, d match; b does not
assert 0 < r["bridge"]["f1"] < 1

# 3) half wrong
half = {"a": "1957", "b": "Duke Blue Devils", "c": "no", "d": "Wrong"}
assert score_answers(half, gold)["overall"]["em"] == 0.5

# 4) missing prediction counts as 0 and is reported
r = score_answers({"a": "1957"}, gold)
assert r["overall"]["em"] == 0.25 and len(r["missing"]) == 3

# 5) our numbers must equal the official script run on the SUBSET gold file
pred_path = os.path.join(tmp, "pred.json")
write_predictions(mixed, pred_path)
assert load_predictions(pred_path) == mixed
out = subprocess.run([sys.executable, OFFICIAL, pred_path, sub_path],
                     capture_output=True, text=True)
print("official stdout:", out.stdout.strip().splitlines()[-1][:120])
official = eval(out.stdout.strip().splitlines()[-1])
mine = score_answers(mixed, gold)["overall"]
assert abs(official["em"] - mine["em"]) < 1e-9 and abs(official["f1"] - mine["f1"]) < 1e-9

# 6) official script on the FULL gold file would wrongly penalise a subset
out = subprocess.run([sys.executable, OFFICIAL, pred_path, gold_path],
                     capture_output=True, text=True)
full = eval(out.stdout.strip().splitlines()[-1])
print("em on subset gold: %.3f vs on full gold: %.3f" % (official["em"], full["em"]))
assert full["em"] < official["em"]

# 7) missing 'sp' key crashes the official script
bad = os.path.join(tmp, "nosp.json")
json.dump({"answer": mixed}, open(bad, "w"))
out = subprocess.run([sys.executable, OFFICIAL, bad, sub_path],
                     capture_output=True, text=True)
assert out.returncode != 0 and "KeyError" in out.stderr

# 8) retrieval metrics
retrieved = {"a": ["Peter Jacobson", "Fran Drescher", "The Nanny"],
             "b": ["Duke"], "c": [], "d": ["Arthur's Magazine", "First for Women"]}
rr = score_retrieval(retrieved, gold)
print("retrieval:", rr)
assert rr["overall"]["all_found"] == 0.5
assert abs(rr["overall"]["recall"] - (1 + 0.5 + 0 + 1) / 4) < 1e-9

# 9) round-2 recovery
r1 = {"a": ["Peter Jacobson"], "b": ["Duke"], "c": ["X", "Y"], "d": []}
r2 = {"a": ["Fran Drescher"], "b": ["Other"], "c": [], "d": ["Arthur's Magazine"]}
rec = round2_recovery(r1, r2, gold)
print("recovery:", rec)
assert rec["overall"]["questions_with_miss"] == 3          # a, b, d (c fully found)
assert abs(rec["overall"]["recovered_any"] - 2 / 3) < 1e-9  # a and d
assert abs(rec["overall"]["recovered_all"] - 1 / 3) < 1e-9  # only a

# 10) HF-style split -> original layout -> same gold as reading HF directly
hf_like = [
    {"id": "a", "question": "q?", "answer": "1957", "type": "bridge", "level": "hard",
     "supporting_facts": {"title": ["Peter Jacobson", "Fran Drescher"], "sent_id": [0, 0]},
     "context": {"title": ["Peter Jacobson", "Fran Drescher"], "sentences": [["s1."], ["s2."]]}},
    {"id": "c", "question": "q2?", "answer": "yes", "type": "comparison", "level": "hard",
     "supporting_facts": {"title": ["X", "Y"], "sent_id": [0, 0]},
     "context": {"title": ["X", "Y"], "sentences": [["s3."], ["s4."]]}},
]
conv_path = os.path.join(tmp, "converted.json")
assert write_original_format(hf_like, conv_path) == 2
assert gold_from_original(conv_path) == gold_from_hf(hf_like)
perf = {i: g["answer"] for i, g in gold_from_hf(hf_like).items()}
p2 = os.path.join(tmp, "p2.json")
write_predictions(perf, p2)
out = subprocess.run([sys.executable, OFFICIAL, p2, conv_path],
                     capture_output=True, text=True)
res = eval(out.stdout.strip().splitlines()[-1])
assert res["em"] == 1.0 and res["f1"] == 1.0

print("ALL TESTS PASSED")
