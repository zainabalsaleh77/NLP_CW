from datasets import load_dataset
from evaluate import write_original_format, gold_from_original, score_answers, write_predictions

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

n = write_original_format(ds["validation"], "../data/gold/hotpot_dev_distractor_v1.json")
print(n)                              # should be 7405

gold = gold_from_original("../data/gold/hotpot_dev_distractor_v1.json")
print(len(gold))                      # 7405

perfect = {qid: g["answer"] for qid, g in gold.items()}
result = score_answers(perfect, gold)
print(result["overall"])              # em and f1 should both be 1.0
print(result["bridge"]["n"], result["comparison"]["n"])   # 5918 1487

write_predictions(perfect, "perfect_pred.json")

from evaluate import f1_score
for qid, g in gold.items():
    if f1_score(g["answer"], g["answer"])[0] < 1:
        print(qid, repr(g["answer"]))