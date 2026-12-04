# Bring an existing data/buffett-data.json up to date without calling the OpenAI API:
#   1. Stock-ratio contexts get the summary line that buffett_ratios.ratios_to_context()
#      now puts second ("Passes 9 of 13 Buffett rules with data. Fails: ...").
#   2. The hand-written pairs in data/buffett-sample.json are added if missing, and
#      updated if their answer was rewritten.
#   3. 400 rule-based stock summaries (answers built from the numbers by code) are added
#      if the dataset has none.
# Safe to run more than once.
#
#   python update_dataset.py [--data data/buffett-data.json]

import argparse
import json
import random
import re

SUMMARY = re.compile(r"Passes (\d+) of (\d+) Buffett rules with data$")


def add_summary(context):
    lines = context.splitlines()
    if len(lines) < 2 or lines[1].startswith("Passes ") or not SUMMARY.match(lines[-1]):
        return context  # already in the new format, or not a ratio context
    fails = [line.split(":")[0] for line in lines[1:-1] if line.endswith("- fails")]
    summary = f"{lines[-1]}. Fails: {', '.join(fails) if fails else 'none'}"
    return "\n".join([lines[0], summary] + lines[1:-1])


def update(data, sample, rule_based=()):
    changed = 0
    for e in data:
        if e.get("source") == "made-up stock profile":
            new = add_summary(e.get("input", ""))
            changed += new != e.get("input", "")
            e["input"] = new
    newest = {s["instruction"].strip().lower(): s["output"] for s in sample}
    for e in data:
        if e.get("source") == "hand-written sample":
            out = newest.get(e["instruction"].strip().lower(), e["output"])
            changed += out != e["output"]
            e["output"] = out
    have = {e["instruction"].strip().lower() for e in data}
    added = [{"instruction": s["instruction"], "input": s.get("input", ""), "output": s["output"],
              "source": "hand-written sample"}
             for s in sample if s["instruction"].strip().lower() not in have]
    if rule_based and not any(e.get("source") == "rule-based stock summary" for e in data):
        added += list(rule_based)
    data = data + added
    if added:
        random.Random(44).shuffle(data)
    return data, changed, len(added)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/buffett-data.json")
    p.add_argument("--sample", default="data/buffett-sample.json")
    args = p.parse_args()
    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    with open(args.sample, encoding="utf-8") as f:
        sample = json.load(f)
    from build_dataset import rule_based_stock_pairs
    data, changed, added = update(data, sample, rule_based_stock_pairs(400))
    with open(args.data, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print(f"{len(data)} pairs: {changed} pairs updated, {added} pairs added")
