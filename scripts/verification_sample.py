"""Draw a blind verification sample of RepairJudge pairs.

Writes two CSVs:
  annotation_sheet.csv  -- for annotators: two conversations per item, blank pick/reason columns.
                           No gold label, no plan, no judge output.
  answer_key.csv        -- for the lead only: gold label (mapped to the shuffled A/B order),
                           pair type, and how many of the 10 judgments were correct.

Usage (from repo root):
  python3 -I scripts/make_verification_sample.py \
      --pairs outputs/repair/pairs_filtered.json \
      --matches outputs/judge/matches_gold.json \
      --out outputs/verify --per-group 15 --seed 0
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def render(convo):
    out, rnd = [], 0
    for turn in convo:
        if turn["role"] == "user":
            rnd += 1
            out.append(f"--- Round {rnd} ---")
            out.append(f"USER: {turn['content']}")
        else:
            out.append(f"ASSISTANT: {turn['content']}")
    return "\n\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--matches", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-group", type=int, default=15,
                    help="items per (pair type, hard/easy) group")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pairs = {p["id"]: p for p in json.load(open(args.pairs))}
    matches = json.load(open(args.matches))

    ptype, right = {}, defaultdict(int)
    for r in matches:
        ptype[r["id"]] = r["pair"]["pair_type"]
        right[r["id"]] += bool(r["judge"]["correct_verdict"])

    missing = {r["id"] for r in matches} - set(pairs)
    if missing:
        raise SystemExit(f"{len(missing)} judged pair ids are not in {args.pairs}")

    sample = []
    for kind in sorted({ptype[i] for i in pairs if i in ptype}):
        ids = [i for i in pairs if ptype.get(i) == kind]
        ranked = sorted(ids, key=lambda i: (right[i], rng.random()))
        k = args.per_group
        if len(ranked) < 2 * k:
            raise SystemExit(f"{kind}: only {len(ranked)} pairs, need {2 * k}")
        sample += ranked[:k] + ranked[-k:]  # hardest and easiest by judge correctness
    rng.shuffle(sample)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "annotation_sheet.csv", "w", newline="") as f_sheet, \
         open(out_dir / "answer_key.csv", "w", newline="") as f_key:
        sheet, key = csv.writer(f_sheet), csv.writer(f_key)
        sheet.writerow(["item", "conversation_A", "conversation_B",
                        "annotator1_pick", "annotator1_reason",
                        "annotator2_pick", "annotator2_reason"])
        key.writerow(["item", "pair_id", "pair_type",
                      "judge_verdicts_correct_of_10", "gold_better"])
        for n, pid in enumerate(sample, 1):
            p = pairs[pid]
            flip = rng.random() < 0.5
            a, b = (p["convo_b"], p["convo_a"]) if flip else (p["convo_a"], p["convo_b"])
            sheet.writerow([n, render(a), render(b), "", "", "", ""])
            gold_a = p["better_is_a"] != flip  # gold A/B after the shuffle
            key.writerow([n, pid, ptype[pid], right[pid], "A" if gold_a else "B"])

    print(f"wrote {len(sample)} items to {out_dir}/annotation_sheet.csv and answer_key.csv")


if __name__ == "__main__":
    main()