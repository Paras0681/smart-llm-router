"""Latency benchmark: the same prompts sent always-strong, always-cheap and via the router,
then the router pass repeated to measure the cache.

  docker compose exec redis redis-cli FLUSHALL     # start from an empty cache
  python eval/benchmark.py --n 10                  # quick trial
  python eval/benchmark.py                         # full run (50 prompts)
"""
import argparse, json, random, statistics, sys, time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.router import TIERS  # noqa: E402


def send(client, url, prompt, user, model=None):
    body = {"prompt": prompt, **({"model": model} if model else {})}
    start = time.perf_counter()
    resp = client.post(f"{url}/chat", json=body, headers={"x-user-id": user}, timeout=300)
    ms = (time.perf_counter() - start) * 1000
    return resp.status_code, ms, resp.json() if resp.status_code == 200 else {}


def run_pass(client, url, prompts, label, model=None):
    rows = []
    for i, p in enumerate(prompts, 1):
        print(f"  {label}: {i}/{len(prompts)}", end="\r", flush=True)
        status, ms, data = send(client, url, p["prompt"], f"bench-{label}-{i}", model)
        rows.append({"ok": status == 200, "ms": ms, "tier": data.get("tier"), "cache": data.get("cache")})
    ok = [r for r in rows if r["ok"]]
    if not ok:
        sys.exit(f"\nno successful requests in pass '{label}'; is the API up?")
    ms = sorted(r["ms"] for r in ok)
    return {
        "pass": label, "n": len(rows), "errors": len(rows) - len(ok),
        "mean_ms": round(statistics.mean(ms), 1), "p50_ms": round(statistics.median(ms), 1),
        "p95_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 1),
        "cheap_share": None if model else sum(r["tier"] == "cheap" for r in ok) / len(ok),
        "hit_rate": sum(r["cache"] == "HIT" for r in ok) / len(ok),
    }


def pct(x):
    return "-" if x is None else f"{x:.0%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / "tests" / "data" / "prompts.jsonl", encoding="utf-8") if l.strip()]
    prompts = random.Random(args.seed).sample(rows, args.n)
    strong_share = sum(p["label"] == "strong" for p in prompts) / len(prompts)

    with httpx.Client() as client:
        print("warming up models ...")
        for model in TIERS.values():
            send(client, args.url, "hi", f"bench-warmup-{model}", model)
        send(client, args.url, "warm up", "bench-warmup-router")      # loads the embedding model too
        results = [
            run_pass(client, args.url, prompts, "always-strong", TIERS["strong"]),
            run_pass(client, args.url, prompts, "always-cheap", TIERS["cheap"]),
            run_pass(client, args.url, prompts, "router"),
            run_pass(client, args.url, prompts, "router-repeat"),
        ]

    stale = [r["pass"] for r in results[:3] if r["hit_rate"] > 0]
    strong, routed, repeat = results[0], results[2], results[3]
    lines = [f"### Benchmark ({args.n} prompts, {strong_share:.0%} labelled strong, {datetime.now():%Y-%m-%d %H:%M})", "",
             "| Pass | Mean ms | p50 ms | p95 ms | Cheap share | Hit rate | Errors |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['pass']} | {r['mean_ms']:,} | {r['p50_ms']:,} | {r['p95_ms']:,} | "
              f"{pct(r['cheap_share'])} | {pct(r['hit_rate'])} | {r['errors']} |" for r in results]
    lines += ["", f"Latency saved by the router vs always-strong: {1 - routed['mean_ms'] / strong['mean_ms']:.1%}",
              f"Cache hit speedup (always-strong mean / repeat mean): {strong['mean_ms'] / max(repeat['mean_ms'], 0.1):,.0f}x"]
    if stale:
        lines += ["", f"WARNING: cache hits in {stale}: the cache was not empty. Flush Redis and rerun."]
    print("\n" + "\n".join(lines))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"benchmark_{datetime.now():%Y%m%d_%H%M%S}"
    (out / f"{stem}.json").write_text(json.dumps({"n": args.n, "seed": args.seed, "strong_share": strong_share,
                                                  "results": results}, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved to {out / stem}.json and .md")


if __name__ == "__main__":
    main()