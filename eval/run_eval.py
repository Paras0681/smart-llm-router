"""Score the router against tests/data/prompts.jsonl.

  python eval/run_eval.py                        # offline, dev split (no Ollama needed)
  python eval/run_eval.py --split test           # run ONCE at the end, never tune on it
  python eval/run_eval.py --mode live            # hits the running API, records latency
  python eval/run_eval.py --source heldout       # the original 10-prompt held-out set

Results are printed as markdown and saved to results/<mode>_<split>_<time>.json and .md
"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LABELS = ["cheap", "strong"]

import httpx
from app.router import TIERS




def load(path, split, source):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    if source:
        rows = [r for r in rows if r["source"] == source]
    return rows


def predict_offline(rows):
    import asyncio
    from app.router import choose, embed

    async def run():
        await embed("warm up", timeout=120)
        for r in rows:
            tier, _, reason = await choose(r["prompt"])
            r.update(pred=tier, reason=reason, latency_ms=None, cache=None, error=None)

    asyncio.run(run())
    if any(r["reason"].startswith("router unavailable") for r in rows):
        sys.exit("Embedding call failed (is Ollama running with nomic-embed-text pulled?). "
                 "Results would be meaningless, so nothing was scored.")


def predict_live(rows, url, warmup):
    with httpx.Client(timeout=180) as c:
        if warmup:
            for model in TIERS.values():
                try:
                    c.post(f"{url}/chat", json={"prompt": "hi", "model": model},
                           headers={"x-user-id": "eval-warmup"})
                except httpx.HTTPError:
                    pass
        for i, r in enumerate(rows):
            start = time.perf_counter()
            try:
                resp = c.post(f"{url}/chat", json={"prompt": r["prompt"]},
                              headers={"x-user-id": f"eval-{i}"})
                ms = round((time.perf_counter() - start) * 1000, 1)
                if resp.status_code != 200:
                    r.update(pred=None, latency_ms=None, cache=None, error=f"HTTP {resp.status_code}")
                    continue
                data = resp.json()
                r.update(pred=data["tier"], latency_ms=ms, cache=data["cache"], error=None)
            except httpx.HTTPError as e:
                r.update(pred=None, latency_ms=None, cache=None, error=type(e).__name__)


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def compute(rows):
    scored = [r for r in rows if r["pred"] in LABELS]
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    for r in scored:
        cm[r["label"]][r["pred"]] += 1

    def recall(l):
        tot = sum(cm[l].values())
        return cm[l][l] / tot if tot else None

    domains = {}
    for r in scored:
        d = domains.setdefault(r["domain"], [0, 0])
        d[0] += r["pred"] == r["label"]
        d[1] += 1

    latency = {}
    for tier in LABELS:
        ms = [r["latency_ms"] for r in scored if r["pred"] == tier and r["cache"] == "MISS"]
        if ms:
            latency[tier] = {"n": len(ms), "mean_ms": round(sum(ms) / len(ms), 1),
                             "p50_ms": percentile(ms, 0.5), "p95_ms": percentile(ms, 0.95)}
    hits = [r["latency_ms"] for r in scored if r["cache"] == "HIT"]
    if hits:
        latency["cache_hit"] = {"n": len(hits), "mean_ms": round(sum(hits) / len(hits), 1)}

    return {
        "n": len(rows), "scored": len(scored), "errors": len(rows) - len(scored),
        "accuracy": sum(cm[l][l] for l in LABELS) / len(scored) if scored else None,
        "strong_recall": recall("strong"), "cheap_recall": recall("cheap"),
        "confusion": cm,
        "by_domain": {d: {"correct": v[0], "n": v[1]} for d, v in sorted(domains.items())},
        "latency": latency,
    }


def to_markdown(meta, results, misrouted):
    out = [f"### Router evaluation ({meta['mode']} mode, {meta['time']})", "",
           "| Split | Prompts | Accuracy | Strong recall | Cheap recall | Errors |", "|---|---|---|---|---|---|"]
    for name, m in results.items():
        out.append(f"| {name} | {m['n']} | {pct(m['accuracy'])} | {pct(m['strong_recall'])} | "
                   f"{pct(m['cheap_recall'])} | {m['errors']} |")
    for name, m in results.items():
        cm = m["confusion"]
        out += ["", f"**Confusion matrix, {name}** (rows = true label, columns = routed to)", "",
                "| true \\ routed | cheap | strong |", "|---|---|---|",
                f"| cheap | {cm['cheap']['cheap']} | {cm['cheap']['strong']} |",
                f"| strong | {cm['strong']['cheap']} | {cm['strong']['strong']} |"]
        out += ["", f"**Accuracy by domain, {name}**", "", "| Domain | Correct | Accuracy |", "|---|---|---|"]
        for d, v in m["by_domain"].items():
            out.append(f"| {d} | {v['correct']}/{v['n']} | {v['correct'] / v['n']:.0%} |")
        if m["latency"]:
            out += ["", f"**Latency, {name}** (cache MISS only, client round trip)", "",
                    "| Tier | n | mean ms | p50 ms | p95 ms |", "|---|---|---|---|---|"]
            for t, v in m["latency"].items():
                out.append(f"| {t} | {v['n']} | {v['mean_ms']} | {v.get('p50_ms', '')} | {v.get('p95_ms', '')} |")
    if misrouted:
        out += ["", "**Misrouted dev prompts** (use these to improve the router)", ""]
        out += [f"- [{r['label']} -> {r['pred']}] {r['prompt']}" for r in misrouted]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["offline", "live"], default="offline")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--source", "--set", dest="source", choices=["original", "heldout", "new"])
    ap.add_argument("--file", default=str(ROOT / "tests" / "data" / "prompts.jsonl"))
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    rows = load(args.file, args.split, args.source)
    if not rows:
        sys.exit("no prompts matched that split/source")
    if any(r["split"] == "test" for r in rows):
        print("NOTE: this includes the TEST split. Record this number once and do not tune on it.\n")

    if args.mode == "offline":
        predict_offline(rows)
    else:
        predict_live(rows, args.url, warmup=not args.no_warmup)

    names = ["dev", "test"] if args.split == "all" else [args.split]
    results = {n: compute([r for r in rows if r["split"] == n]) for n in names
               if any(r["split"] == n for r in rows)}
    if args.split == "all":
        results["all"] = compute(rows)
    misrouted = [r for r in rows if r["split"] == "dev" and r["pred"] in LABELS and r["pred"] != r["label"]]

    meta = {"mode": args.mode, "split": args.split, "source": args.source,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M")}
    md = to_markdown(meta, results, misrouted)
    print(md)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.mode}_{args.source or args.split}_{datetime.now():%Y%m%d_%H%M%S}"
    (out / f"{stem}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(f"\nsaved to {out / stem}.json and .md")


if __name__ == "__main__":
    main()
