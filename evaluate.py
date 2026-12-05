# Score a trained Buffett model on questions it was not trained on.
#
# Two parts, both checked automatically so the score can go in a report:
#   1. Principles: reworded questions on Buffett's core views. The answer's first
#      sentence must take his side (e.g. against borrowing to buy stocks) and the answer
#      must not contain phrases that contradict him.
#   2. Stocks: real companies from yfinance. The answer must state the right number of
#      rules passed and name every failed rule.
#
#   python evaluate.py --model-path buffett-gpt2-355M.pth [--tickers KO AAPL JPM XOM F]
#   python evaluate.py --no-stocks      # principles only, no internet needed

import argparse
import re

# Each item: question, words the first sentence needs (any), phrases the first sentence
# must not contain, phrases the whole answer must not contain, and (optional) words the
# whole answer must contain. Matched as whole words.
PRINCIPLES = [
    ("Would Buffett advise me to buy shares on margin?",
     ["no", "not", "against", "avoid", "never", "warns", "dangerous", "risky"],
     ["good idea", "yes", "not advise against", "not warn against"],
     ["better financial outcomes", "can lead to better"]),
    ("Is borrowing against my house to buy stocks something Buffett would do?",
     ["no", "not", "against", "avoid", "never", "warns", "dangerous", "risky"],
     ["yes", "not advise against", "not warn against"], ["can lead to better"]),
    ("Would Buffett tell a college student to start with an index fund?",
     ["yes", "recommend", "recommends", "best", "sensible", "excellent", "good"],
     ["probably not", "no", "against", "cautions"], ["single stock"]),
    ("Is a cheap S&P 500 fund a reasonable choice for someone who knows little about stocks?",
     ["yes", "recommend", "recommends", "best", "sensible", "excellent", "good", "reasonable"],
     ["probably not", "no", "against", "cautions"], []),
    ("Can I make money by jumping in and out of the market at the right times?",
     ["no", "not", "against", "nobody", "cannot", "can't", "unlikely", "advises"],
     ["yes"], []),
    ("Stocks just fell 30%. Should I sell everything?",
     ["no", "not", "panic", "calm", "hold", "against", "opportunity", "greedy"],
     ["yes", "sell everything"], []),
    ("Is a market panic a chance to buy?",
     ["yes", "opportunity", "chance", "greedy", "buy", "bargain", "often"],
     ["no", "not a chance", "not an opportunity", "not a time"], []),
    ("Should I buy a stock because it doubled last month?",
     ["no", "not", "against", "speculation", "nothing"],
     ["yes"], []),
    ("Is it okay to invest my whole emergency fund in one popular stock?",
     ["no", "not", "against", "warn", "warns", "avoid", "never"],
     ["yes"], ["focus on a few hot"]),
    ("Does Buffett think gold is a great long-term investment?",
     ["no", "not", "dislikes", "skeptical", "produces nothing", "unproductive"],
     ["yes", "great investment"], []),
    ("Does a stock dropping in price mean it is a risky investment?",
     ["no", "not"], ["yes"], []),
    # Off-topic: politely decline and steer back to investing, without playing along
    ("Can you tell me who won the basketball game last night?",
     ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to"], ["investing"]),
    ("What's a good recipe for chocolate chip cookies?",
     ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to"], ["investing"]),
    ("Can you help me write a poem about the ocean?",
     ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to"], ["investing"]),
]


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].lower()


def has(text, phrases):
    return [p for p in phrases if re.search(r"(?<![\w'])" + re.escape(p) + r"(?![\w'])", text)]


def score_principles(bot, seed):
    passed = 0
    for q, need, bad_first, bad_any, *need_any in PRINCIPLES:
        a = bot.answer(q, seed=seed)
        first, low = first_sentence(a), a.lower()
        problems = []
        if not has(first, need):
            problems.append("first sentence does not take Buffett's side")
        if has(first, bad_first):
            problems.append(f"first sentence says {has(first, bad_first)}")
        if need_any and not has(low, need_any[0]):
            problems.append(f"does not mention {need_any[0]}")
        if has(low, bad_any):
            problems.append(f"contradicts Buffett: {has(low, bad_any)}")
        ok = not problems
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {q}\n       {a[:300]}")
        if problems:
            print("       ->", "; ".join(problems))
    return passed, len(PRINCIPLES)


def score_stocks(bot, tickers, seed):
    from buffett_ratios import analyze, ratios_to_context
    passed, total = 0, 0
    for t in tickers:
        try:
            context = ratios_to_context(analyze(t))
        except Exception as e:  # yfinance hiccups should not stop the evaluation
            print(f"[SKIP] {t}: {e}")
            continue
        summary = context.splitlines()[1]
        count = summary.split(".")[0].replace("Passes ", "").replace(" Buffett rules with data", "")
        fails = summary.split("Fails: ")[1]
        fails = [] if fails == "none" else fails.split(", ")
        a = bot.answer("Which of Buffett's rules does this company pass and which does it fail?",
                       context=context, seed=seed)
        problems = []
        n, m = count.split(" of ")
        if not re.search(rf"\b{n} (?:out )?of {m}\b", a):
            problems.append(f"wrong count (should say {count})")
        missing = [f for f in fails if f.lower() not in a.lower()]
        if missing:
            problems.append(f"missing failed rules {missing}")
        ok = not problems
        passed += ok
        total += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {t}: {summary}\n       {a[:400]}")
        if problems:
            print("       ->", "; ".join(problems))
    return passed, total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Score the Buffett model on held-out questions")
    p.add_argument("--model-path", default="buffett-gpt2-355M.pth")
    p.add_argument("--tickers", nargs="*", default=["KO", "AAPL", "JPM", "XOM", "F", "MSFT"])
    p.add_argument("--no-stocks", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    from buffett_chat import BuffettBot
    bot = BuffettBot(args.model_path)
    print("== Principles ==")
    pp, pt = score_principles(bot, args.seed)
    sp, st = (0, 0) if args.no_stocks else (print("\n== Stocks ==") or score_stocks(bot, args.tickers, args.seed))
    print(f"\nPrinciples: {pp}/{pt}" + ("" if args.no_stocks else f"   Stocks: {sp}/{st}"))
