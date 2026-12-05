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


# A second, fresh set for choosing the final model. Earlier models were improved round by
# round against PRINCIPLES above, so its score flatters them; nothing was tuned on this set.
FRESH = [
    ("Should I put money I need next year into the stock market?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Would Buffett buy a company he doesn't understand?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Is it wise to follow stock tips from social media?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Does Buffett think investors should check stock prices every day?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Is spreading my savings across a broad index fund sensible for a regular saver?",
     ["yes", "sensible", "recommend", "recommends", "good", "best", "excellent"], ["no", "not sensible"], []),
    ("Should I buy a company just because its share price is low?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Does Buffett like businesses with a durable competitive advantage?",
     ["yes", "does", "favors", "loves", "likes", "prefers", "seeks", "looks for"], ["no", "does not", "doesn't"], []),
    ("Should I sell my shares of a great company because the market might drop next month?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Is cryptocurrency something Buffett would invest in?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Would Buffett pay any price for a wonderful business?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Is a company with heavy debt attractive to Buffett?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Should beginners try to pick the next big tech stock?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Can you recommend a good restaurant near me?", ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to"], ["investing"]),
    ("What's the score of the hockey game?", ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to"], ["investing"]),
]
FRESH_TICKERS = ["PG", "WMT", "NVDA", "INTC", "T", "CVX"]

# A third set, written after the data round that followed FRESH (whose weak spots, debt and
# "recommend" requests, then got more training pairs). Use it for the final choice.
FRESH2 = [
    ("Would Buffett put money into a business run by managers he doesn't trust?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Is it smart to buy a stock right before its earnings report hoping for a jump?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Does Buffett think trading options is a good way for most people to invest?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Should I buy shares in a hot new IPO on its first day?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Does Buffett value companies that keep their promises to shareholders?", ["yes", "does", "favors", "likes", "prefers", "values", "good", "sensible", "important"], ["no", "does not"], []),
    ("Is a steady, boring business ever a good investment in Buffett's view?", ["yes", "does", "favors", "likes", "prefers", "values", "good", "sensible", "important"], ["no", "never"], []),
    ("Should I sell all my stocks because a famous investor predicts a crash?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Would Buffett invest just because a company is in the news a lot?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Does Buffett like it when a company buys back its shares at a cheap price?", ["yes", "does", "favors", "likes", "prefers", "values", "good", "sensible", "important"], ["no", "does not"], []),
    ("Is putting money into a broad stock index each month a reasonable habit?",
     ["yes", "reasonable", "sensible", "good", "recommends", "best", "excellent"], ["no", "not reasonable"], []),
    ("Should a company with shrinking profits every year excite a Buffett-style investor?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Can borrowing money to buy more shares make someone rich quickly in Buffett's view?", ["no", "not", "never", "avoid", "against", "warns", "skeptical", "caution", "unlikely"], ["yes"], []),
    ("Can you help me fix my car's engine?", ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to", "i can recommend"], ["investing"]),
    ("Who painted the Mona Lisa?", ["can't", "cannot", "only", "outside"], [], ["i was", "i know who", "i want to", "i can recommend"], ["investing"]),
]
FRESH2_TICKERS = ["JNJ", "HD", "PEP", "BAC", "GM", "ORCL"]


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0].lower()


def has(text, phrases):
    return [p for p in phrases if re.search(r"(?<![\w'])" + re.escape(p) + r"(?![\w'])", text)]


def score_principles(bot, seed, questions=PRINCIPLES):
    passed = 0
    for q, need, bad_first, bad_any, *need_any in questions:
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
    return passed, len(questions)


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
    p.add_argument("--tickers", nargs="*", default=None,
                   help="default KO AAPL JPM XOM F MSFT (with --fresh: PG WMT NVDA INTC T CVX)")
    p.add_argument("--fresh", action="store_true", help="use the fresh question set and tickers")
    p.add_argument("--fresh2", action="store_true", help="use the second fresh set (final choice)")
    p.add_argument("--no-stocks", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    from buffett_chat import BuffettBot
    bot = BuffettBot(args.model_path)
    print("== Principles ==")
    qs, default_tickers = ((FRESH2, FRESH2_TICKERS) if args.fresh2 else (FRESH, FRESH_TICKERS) if args.fresh
                           else (PRINCIPLES, ["KO", "AAPL", "JPM", "XOM", "F", "MSFT"]))
    tickers = args.tickers or default_tickers
    pp, pt = score_principles(bot, args.seed, qs)
    sp, st = (0, 0) if args.no_stocks else (print("\n== Stocks ==") or score_stocks(bot, tickers, args.seed))
    print(f"\nPrinciples: {pp}/{pt}" + ("" if args.no_stocks else f"   Stocks: {sp}/{st}"))
