import json
from collections import Counter
from pathlib import Path

PATH = Path(__file__).parent / "data" / "prompts.jsonl"


def load():
    return [json.loads(l) for l in PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_rows_are_well_formed():
    for r in load():
        assert r["label"] in {"cheap", "strong"}
        assert r["split"] in {"dev", "test"}
        assert r["prompt"].strip() and r["domain"]


def test_no_duplicate_prompts():
    prompts = [r["prompt"].strip().lower() for r in load()]
    assert len(prompts) == len(set(prompts))


def test_both_labels_in_both_splits_and_test_is_balanced():
    counts = Counter((r["split"], r["label"]) for r in load())
    for split in ("dev", "test"):
        for label in ("cheap", "strong"):
            assert counts[(split, label)] > 0
    assert counts[("test", "cheap")] == counts[("test", "strong")]


def test_test_split_is_a_reasonable_share():
    rows = load()
    share = sum(r["split"] == "test" for r in rows) / len(rows)
    assert 0.25 <= share <= 0.40


def test_word_count_alone_cannot_solve_the_dataset():
    """Guards against the length shortcut: a 'strong if >= N words' rule fitted on dev must stay weak on test."""
    rows = load()
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]

    def acc(sub, n):
        return sum((len(r["prompt"].split()) >= n) == (r["label"] == "strong") for r in sub) / len(sub)

    best_n = max(range(3, 40), key=lambda n: acc(dev, n))
    assert acc(test, best_n) < 0.80