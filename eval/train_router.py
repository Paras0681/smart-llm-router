"""Train the routing classifier on the DEV split only and export app/router_model.json.

Needs: pip install -r requirements-dev.txt   and   ollama pull nomic-embed-text
Run from the repo root:  python eval/train_router.py
The test split is never read here.
"""
import asyncio, json, sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.router import EMBED_MODEL, MODEL_PATH, PREFIX, embed  # noqa: E402

SEED = 42
C_GRID = [0.3, 1, 3, 10, 30, 100]
RECALL_FLOOR = 0.90          # "when unsure, go strong"


def load_dev():
    rows = [json.loads(l) for l in open(ROOT / "tests" / "data" / "prompts.jsonl", encoding="utf-8") if l.strip()]
    return [r for r in rows if r["split"] == "dev"]


async def embed_all(prompts):
    return [await embed(p) for p in prompts]


def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=5000).fit(X, y)


def pick_threshold(y, p):
    """Highest accuracy with strong recall >= RECALL_FLOOR; ties go to the lower threshold."""
    best = None
    for t in np.arange(0.05, 0.951, 0.01):
        pred = p >= t
        recall = (pred & (y == 1)).sum() / (y == 1).sum()
        acc = (pred == (y == 1)).mean()
        if recall >= RECALL_FLOOR and (best is None or acc > best[1] + 1e-9):
            best = (float(t), float(acc), float(recall))
    if best is None:                       # floor unreachable: fall back to best accuracy
        for t in np.arange(0.05, 0.951, 0.01):
            pred = p >= t
            acc = (pred == (y == 1)).mean()
            if best is None or acc > best[1] + 1e-9:
                best = (float(t), float(acc), float((pred & (y == 1)).sum() / (y == 1).sum()))
    return best


def main():
    dev = load_dev()
    print(f"embedding {len(dev)} dev prompts with {EMBED_MODEL} ...")
    X = np.array(asyncio.run(embed_all([r["prompt"] for r in dev])))
    y = np.array([1 if r["label"] == "strong" else 0 for r in dev])
    domains = np.array([r["domain"] for r in dev])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # 1. choose C by cross-validated log loss
    losses = {}
    for C in C_GRID:
        p = cross_val_predict(LogisticRegression(C=C, max_iter=5000), X, y, cv=cv, method="predict_proba")[:, 1]
        losses[C] = log_loss(y, p)
    C = min(losses, key=losses.get)
    p_cv = cross_val_predict(LogisticRegression(C=C, max_iter=5000), X, y, cv=cv, method="predict_proba")[:, 1]

    # 2. choose threshold on the cross-validated dev predictions
    threshold, acc, recall = pick_threshold(y, p_cv)
    print(f"\nC = {C}   threshold = {threshold:.2f}")
    print(f"dev cross-validated: accuracy {acc:.1%}, strong recall {recall:.1%}")

    # 3. leave-one-domain-out: how does it do on a topic it never saw?
    print("\nLeave-one-domain-out (train without the domain, score on it):")
    print(f"{'domain':<12}{'n':>4}{'accuracy':>10}{'strong recall':>15}")
    lodo, hits, total = {}, 0, 0
    for d in sorted(set(domains)):
        test_m = domains == d
        if len(set(y[~test_m])) < 2:
            continue
        pr = fit(X[~test_m], y[~test_m], C).predict_proba(X[test_m])[:, 1] >= threshold
        yt = y[test_m]
        a = float((pr == (yt == 1)).mean())
        r = float((pr & (yt == 1)).sum() / (yt == 1).sum()) if (yt == 1).any() else None
        lodo[d] = {"n": int(test_m.sum()), "accuracy": a, "strong_recall": r}
        hits += int((pr == (yt == 1)).sum()); total += int(test_m.sum())
        print(f"{d:<12}{test_m.sum():>4}{a:>10.0%}{('n/a' if r is None else format(r, '.0%')):>15}")
    print(f"{'pooled':<12}{total:>4}{hits / total:>10.0%}")

    # 4. fit on all dev and export
    model = fit(X, y, C)
    MODEL_PATH.write_text(json.dumps({
        "weights": model.coef_[0].tolist(), "bias": float(model.intercept_[0]),
        "threshold": threshold, "embed_model": EMBED_MODEL, "prefix": PREFIX,
        "trained_on": "dev split only", "n_train": len(dev), "C": C,
        "cv_accuracy": acc, "cv_strong_recall": recall, "trained": str(date.today()),
    }))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_report.json").write_text(json.dumps(
        {"C": C, "threshold": threshold, "cv_accuracy": acc, "cv_strong_recall": recall, "lodo": lodo}, indent=2))
    print(f"\nwrote {MODEL_PATH}")


if __name__ == "__main__":
    main()
