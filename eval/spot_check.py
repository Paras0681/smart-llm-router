"""Blind spot-check: do prompts the router sends to the cheap model still get acceptable answers?

  python eval/spot_check.py --url http://api:8000   # builds results/spot_check.csv and spot_check_key.csv
  # open spot_check.csv, put 1 (acceptable) or 0 in a_ok and b_ok for every row; do not open the key file
  python eval/spot_check.py --score                 # prints the acceptable rate
"""
import argparse, csv, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
CSV, KEY = OUT / "spot_check.csv", OUT / "spot_check_key.csv"


def write_csv(path, fields, rows):
    OUT.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def collect(url, n, seed):
    import httpx
    sys.path.insert(0, str(ROOT))
    from app.router import TIERS

    prompts = [json.loads(l) for l in open(ROOT / "tests" / "data" / "prompts.jsonl", encoding="utf-8") if l.strip()]
    random.Random(seed).shuffle(prompts)
    swap = random.Random(seed + 1)          # decides which column holds which model
    rows, key = [], []
    with httpx.Client(timeout=300) as c:
        for i, p in enumerate(prompts):
            if len(rows) == n:
                break
            routed = c.post(f"{url}/chat", json={"prompt": p["prompt"]}, headers={"x-user-id": f"spot-{i}"})
            routed.raise_for_status()
            cheap = routed.json()
            if cheap["tier"] != "cheap" or cheap["model"] != TIERS["cheap"]:
                continue                     # only prompts the router really sent to the cheap model
            strong = c.post(f"{url}/chat", json={"prompt": p["prompt"], "model": TIERS["strong"]},
                            headers={"x-user-id": f"spot-strong-{i}"})
            strong.raise_for_status()
            pair = [("cheap", cheap["answer"]), ("strong", strong.json()["answer"])]
            if swap.random() < 0.5:
                pair.reverse()
            n_id = len(rows) + 1
            rows.append({"id": n_id, "domain": p["domain"], "prompt": p["prompt"],
                         "answer_a": pair[0][1], "answer_b": pair[1][1], "a_ok": "", "b_ok": ""})
            key.append({"id": n_id, "a": pair[0][0], "b": pair[1][0]})
            print(f"  collected {len(rows)}/{n}", end="\r", flush=True)
    if len(rows) < n:
        print(f"\nonly {len(rows)} cheap-routed prompts were found")
    write_csv(CSV, ["id", "domain", "prompt", "answer_a", "answer_b", "a_ok", "b_ok"], rows)
    write_csv(KEY, ["id", "a", "b"], key)
    print(f"\nwrote {CSV}\nScore every row (1 = acceptable, 0 = not) in a_ok and b_ok, then run with --score.")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return centre - half, centre + half


def score():
    key = {r["id"]: r for r in read_csv(KEY)}
    ok = {"cheap": 0, "strong": 0}
    rows = read_csv(CSV)
    missing = [r["id"] for r in rows if r["a_ok"].strip() not in ("0", "1") or r["b_ok"].strip() not in ("0", "1")]
    if missing:
        sys.exit(f"rows still unscored (need 0 or 1 in a_ok and b_ok): {', '.join(missing)}")
    for r in rows:
        ok[key[r["id"]]["a"]] += int(r["a_ok"])
        ok[key[r["id"]]["b"]] += int(r["b_ok"])
    n = len(rows)
    lo, hi = wilson(ok["cheap"], n)
    print(f"Cheap-model answers acceptable: {ok['cheap']}/{n} = {ok['cheap'] / n:.0%} (95% interval {lo:.0%} to {hi:.0%})")
    print(f"Strong-model answers acceptable (reference): {ok['strong']}/{n} = {ok['strong'] / n:.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    score() if args.score else collect(args.url, args.n, args.seed)


if __name__ == "__main__":
    main()
