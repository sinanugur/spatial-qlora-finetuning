"""Recompute the reported scores from the saved reviews. No model or GPU needed."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def table(path):
    with (ROOT / path).open() as stream:
        return list(csv.DictReader(stream))


def records(path):
    with (ROOT / path).open() as stream:
        return [json.loads(line) for line in stream]


def check_training():
    targets = {r["region"]: r["completion"][0]["content"] for r in records("data/train.jsonl")
               if r["subtask"] == "interpretation"}
    answers = records("results/checkpoint_answers.jsonl")
    validation = table("results/validation.csv")
    epochs = table("results/checkpoints.csv")
    assert len(targets) == 14 and len(answers) == 40 and len(validation) == 16
    assert [int(r["epoch"]) for r in epochs] == [0, 1, 3, 5, 10, 15, 20, 30]
    for row in epochs:
        e = int(row["epoch"])
        sample = [r for r in answers if r["epoch"] == e]
        assert len(sample) == 5 and {r["region"] for r in sample} == {"R07", "R11", "R14", "R19", "R20"}
        exact = sum(r["answer"] == targets[r["region"]] for r in sample if r["region"] in targets)
        assert exact == int(row["exact"])
        reviews = [r for r in validation if int(r["epoch"]) == e]
        assert {r["region"] for r in reviews} == {"R19", "R20"}
        for key in ("supported", "attempted", "selected", "biology", "contradiction", "unsupported"):
            assert sum(float(r[key]) for r in reviews) == float(row[key])
    best = max(epochs, key=lambda x: float(x["biology"]))
    print("Highest validation biology score at epoch", best["epoch"])


def check_test():
    scores = table("results/test.csv")
    answers = records("results/test_answers.jsonl")
    models = ["original", "v61", "epoch10"]
    cases = {(m, i) for m in models for i in ["R05", "R06", "R17", "R18"]}
    for items in (scores, answers):
        assert len(items) == 12 and {(x["model"], x["region"]) for x in items} == cases
    for r in scores:
        dims = ["Directness", "Measurements", "Grade and direction", "Biological restraint", "Clarity"]
        assert sum(int(r[k]) for k in dims) == int(r["total"])
        assert sum(json.loads(r["decisions"])) == float(r["biology"])
        for key in ("correct", "errors"):
            count = len(r[key].split(" | ")) if r[key] else 0
            expected = int(r["supported"]) if key == "correct" else int(r["attempted"]) - int(r["supported"])
            assert count == expected
    for m in models:
        group = [r for r in scores if r["model"] == m]
        correct = sum(int(r["supported"]) for r in group)
        attempted = sum(int(r["attempted"]) for r in group)
        precision = mean(int(r["supported"]) / int(r["attempted"]) for r in group)
        biology = sum(float(r["biology"]) for r in group)
        total = mean(int(r["total"]) for r in group)
        print(f"{m:10}  {correct}/{attempted} claims  {precision:.1%} region mean  "
              f"{biology:g}/12 biology  {total:.2f}/10 overall")


if __name__ == "__main__":
    check_training()
    check_test()
