# Build the Buffett Q&A training set (data/buffett-data.json).
#
# 1. Downloads Berkshire Hathaway's shareholder letters (1977-2024) and the Owner's
#    Manual, plus any .txt/.pdf/.html files you put in data/raw/extra/ (partnership
#    letters, meeting transcripts, essays).
# 2. Splits them into ~600-word passages and skips financial tables.
# 3. Asks an OpenAI model to write question-answer pairs from each passage.
# 4. Adds Q&A pairs that explain Buffett's financial-statement ratios (from the course
#    assignment), and pairs that judge made-up companies' ratios in the exact format
#    buffett_ratios.ratios_to_context() produces, so the chatbot can read the dashboard.
# 5. Filters weak pairs, removes duplicates, and writes the dataset.
#
# Results are cached in data/raw/, so if it stops you can rerun it and it continues.
#
# Usage:
#   export OPENAI_API_KEY=...            # your key; never commit it
#   python build_dataset.py --dry-run    # download + count passages, no API calls
#   python build_dataset.py --limit-chunks 5   # small paid test (a few cents)
#   python build_dataset.py              # full run: ~3,000-5,000 pairs

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time

from buffett_ratios import RULES, ratios_to_context

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
SOURCES_DIR = os.path.join(RAW_DIR, "sources")
EXTRA_DIR = os.path.join(RAW_DIR, "extra")
CACHE_DIR = os.path.join(RAW_DIR, "generated")
DEFAULT_OUT = os.path.join(ROOT, "data", "buffett-data.json")

BASE_URL = "https://www.berkshirehathaway.com"
USER_AGENT = "Mozilla/5.0 (compatible; buffett-dataset-builder/1.0; student project)"


#####################################
# Sources
#####################################

def letter_sources():
    sources = []
    for year in range(1977, 2025):
        # 1977-1997 are web pages. For 1998-2003 the web page only links to a PDF
        # (1998-2002: {year}pdf.pdf, 1999: final1999pdf.pdf, 2003 on: {year}ltr.pdf).
        if year <= 1997:
            name = f"{year}.html"
        elif year == 1999:
            name = "final1999pdf.pdf"
        elif year <= 2002:
            name = f"{year}pdf.pdf"
        else:
            name = f"{year}ltr.pdf"
        sources.append({"name": f"{year} shareholder letter",
                        "url": f"{BASE_URL}/letters/{name}",
                        "file": f"letter-{year}{os.path.splitext(name)[1]}"})
    sources.append({"name": "Berkshire Owner's Manual",
                    "url": f"{BASE_URL}/ownman.pdf",
                    "file": "owners-manual.pdf"})
    return sources


def download(source):
    import requests

    os.makedirs(SOURCES_DIR, exist_ok=True)
    path = os.path.join(SOURCES_DIR, source["file"])
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    try:
        r = requests.get(source["url"], headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"  ! could not download {source['name']}: {e}")
        return None
    with open(path, "wb") as f:
        f.write(r.content)
    time.sleep(0.5)  # be polite to the server
    return path


def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext in (".html", ".htm"):
        from bs4 import BeautifulSoup
        with open(path, "rb") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text("\n")
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return clean_text(text)


def clean_text(text):
    text = text.replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated words
    text = re.sub(r"^\s*-?\s*\d{1,3}\s*-?\s*$", "", text, flags=re.M)  # page numbers
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(max_letters=None):
    docs = []
    sources = letter_sources()
    if max_letters:
        sources = sources[:max_letters]
    print(f"Downloading {len(sources)} Berkshire documents (cached in {SOURCES_DIR})")
    for source in sources:
        path = download(source)
        if path:
            text = extract_text(path)
            if len(text.split()) < 500:
                print(f"  ! {source['name']}: only {len(text.split())} words extracted, skipping")
                continue
            docs.append({"name": source["name"], "text": text})

    os.makedirs(EXTRA_DIR, exist_ok=True)
    for fname in sorted(os.listdir(EXTRA_DIR)):
        if fname.lower().endswith((".txt", ".md", ".pdf", ".html", ".htm")):
            text = extract_text(os.path.join(EXTRA_DIR, fname))
            if len(text.split()) >= 200:
                docs.append({"name": os.path.splitext(fname)[0].replace("_", " "), "text": text})
                print(f"  + extra file: {fname}")
    return docs


#####################################
# Chunking
#####################################

def chunk_text(text, target_words=600, min_words=150):
    flat = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", flat)
    chunks, current, count = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if count + words > target_words and count >= min_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if count >= min_words:
        chunks.append(" ".join(current))
    elif chunks and current:
        chunks[-1] += " " + " ".join(current)
    return chunks


def is_mostly_numbers(chunk):
    """Financial tables: lots of digits, few real words."""
    chars = chunk.replace(" ", "")
    if not chars:
        return True
    digit_ratio = sum(c.isdigit() for c in chars) / len(chars)
    return digit_ratio > 0.18


def build_chunks(docs, target_words=600):
    chunks = []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"], target_words)):
            if not is_mostly_numbers(chunk):
                chunks.append({"source": doc["name"], "index": i, "text": chunk})
    return chunks


#####################################
# Generation
#####################################

PASSAGE_SYSTEM = (
    "You create training data for a small chatbot that explains Warren Buffett's "
    "investing principles to individual investors and students. You write accurate, "
    "plain-language question-answer pairs based only on the passage you are given."
)

PASSAGE_TEMPLATE = """Source: {source}

Passage:
\"\"\"{text}\"\"\"

Write up to {n} question-answer pairs based on this passage.

Rules:
- Questions are what a real investor or student might ask. Vary the wording and the topic. Each question must make sense on its own: never mention "the passage", "the text" or "this letter".
- Answers are 60-150 words, in plain language, explaining the principle the way Buffett does in his letters. Refer to Buffett or Berkshire in the third person; do not pretend to be Buffett.
- Use only facts and principles found in the passage. Never invent numbers, dates or events. A question about a specific Berkshire business or event is fine if the passage covers it.
- Prefer lasting principles (business quality, moats, management, valuation, risk, temperament, capital allocation) over one-year details.
- For about one in four pairs, set "context" to a supporting excerpt of 1-3 sentences copied exactly from the passage (at most 60 words), and make the answer use it. Otherwise set "context" to "".
- If the passage has little investing insight (meeting logistics, lists of figures), return fewer pairs or none.

Return JSON only: {{"pairs": [{{"question": "...", "context": "...", "answer": "..."}}]}}"""

STOCK_SYSTEM = (
    "You judge companies by Warren Buffett's value-investing principles and his "
    "financial-statement rules of thumb: gross margin of 40% or more, SG&A and R&D each "
    "30% or less of gross profit, depreciation 10% or less of gross profit, interest "
    "expense 15% or less of operating income, a tax rate near the full corporate rate, "
    "net margin of 20% or more, growing EPS and retained earnings, more cash than debt, "
    "adjusted debt to equity below 0.80, no preferred stock, share buybacks, and CapEx "
    "below 25% of net income. You explain your reasoning in plain language."
)

STOCK_TEMPLATE = """Answer each question about the company's financial ratios it comes with, the way a Buffett-style value investor would.

Rules:
- 80-150 words per answer.
- Refer to the specific ratios and explain what they say about the business in Buffett's terms (moat, pricing power, need for debt or heavy spending, consistency).
- Rules of thumb are guides, not laws: weigh the most important ones (margins, debt, consistent earnings) more than a single miss.
- If many ratios are "not available" (common for banks and insurers), say these rules do not fit that kind of business well.
- End with a clear verdict: looks like a Buffett-style business, worth a closer look, or does not fit Buffett's criteria. Do not mention the share price, which is not given.
- Use only the numbers given; do not invent facts about the company. Refer to Buffett in the third person.
- Start with the company name and how many rules it passes. The "Fails:" line is the complete list of failed rules: never call a rule failing unless it is in that list, and when you discuss weaknesses, name the rules in that list.
- When you quote a ratio, quote its threshold exactly as given on its line. Never comment on a ratio that is "not available" except to say it is missing.
- Buffett buys to own for many years: judge the business for the long term, never "the short term".

{items}

Return JSON only: {{"answers": ["answer 1", "answer 2", ...]}} with exactly {n} answers in the same order."""

RATIO_SYSTEM = (
    "You create training data for a small chatbot that teaches Warren Buffett's "
    "financial-statement rules of thumb to students. Your answers are accurate, "
    "plain-language and consistent with the rule definitions you are given."
)

RATIO_TEMPLATE = """Rule: {name}
Statement: {statement}
Formula: {formula}
Buffett's rule of thumb: {rule}
Buffett's logic: {logic}

Write {n} different question-answer pairs that teach this ratio. Cover: what it measures, how to calculate it, the threshold and why Buffett uses it, what it means when a company fails it, how to read an example value (make up a clearly hypothetical number), common exceptions or limits, and how it connects to an economic moat. Vary the wording a lot.

Answers are 50-130 words, in plain language. Refer to Buffett in the third person.

Return JSON only: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""

RATIO_OVERVIEW = """Buffett's financial-statement rules of thumb:
{rules}

Write {n} different question-answer pairs about using these rules together: which matter most, how to screen a company with them, why they point to a durable competitive advantage, why one year is not enough and trends matter, why they fit banks, insurers and young companies poorly, how they relate to the price you pay and margin of safety, and what to do when a company passes some and fails others. Vary the wording a lot.

Answers are 60-150 words, in plain language. Refer to Buffett in the third person.

Return JSON only: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""

PRINCIPLE_SYSTEM = (
    "You create training data for a small chatbot that explains Warren Buffett's "
    "investing philosophy to beginners. Your answers state his well-known, long-held "
    "views accurately and never contradict them."
)

PRINCIPLE_TEMPLATE = """Topic: {topic}

Write {n} different question-answer pairs about Warren Buffett's view on this topic, the kind of thing a beginner investor or a student would ask a chatbot. Mix simple direct questions ("Should I ...?", "What does Buffett think about ...?", "Is it a good idea to ...?") with "why" and "how" questions. Vary the wording a lot.

Rules:
- Answers are 50-120 words, in plain language, and state Buffett's actual, well-documented view clearly in the first sentence (for example, that he advises against trying to time the market).
- Explain the reasoning the way he does in his shareholder letters. Refer to Buffett in the third person.
- If the question can be answered yes or no, the first word is his actual answer ("No." or "Yes.") and every sentence after it agrees with it. Never open with a hedge that the rest of the answer contradicts.
- No invented numbers, dates or quotes. Do not give personal financial advice; explain the principle.

Return JSON only: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""

PRINCIPLE_TOPICS = [
    "trying to time the stock market",
    "what to do when the stock market crashes or falls sharply",
    "being fearful when others are greedy and greedy when others are fearful",
    "economic moats and durable competitive advantages",
    "margin of safety",
    "intrinsic value and how to think about it",
    "circle of competence",
    "thinking of stocks as owning part of a business",
    "Mr. Market and ignoring daily price swings",
    "long-term holding and patience",
    "when to sell a stock",
    "diversification versus concentration",
    "low-cost index funds for ordinary investors",
    "investment fees and costs",
    "day trading and frequent trading",
    "borrowing money or using leverage to buy stocks",
    "speculation versus investing",
    "cryptocurrency and assets that produce nothing",
    "gold as an investment",
    "bonds, cash and inflation",
    "holding cash and waiting for opportunities",
    "buying a wonderful business at a fair price versus a fair business at a wonderful price",
    "judging management quality and integrity",
    "capital allocation by company managers",
    "share buybacks",
    "dividends versus reinvesting earnings",
    "return on equity and high returns on capital",
    "avoiding companies with a lot of debt",
    "pricing power",
    "predictable, consistent earnings",
    "avoiding businesses he does not understand, such as fast-changing technology",
    "IPOs, hot stocks and following the crowd",
    "Wall Street forecasts and economic predictions",
    "investor temperament and emotional discipline",
    "compounding over time",
    "reading annual reports and learning to invest",
    "mistakes and learning from them",
    "insurance float and why Berkshire likes insurance",
    "why Berkshire keeps businesses for the long term after buying them",
    "betting on America's long-term growth",
    "the four things Berkshire looks for in a stock: a business it understands, favorable long-term prospects, honest and able management, and a sensible price",
    "rule number one, never lose money, and avoiding permanent loss of capital",
    "why stock price swings are not the same as risk",
    "advice for young people and beginners starting to invest",
    "why Buffett avoids businesses that need heavy capital spending to keep going",
    "how inflation affects investors and which businesses handle it best",
    "how Berkshire has done compared with the S&P 500 over the long run and why Buffett says its future returns will be more modest (no specific figures)",
    "why Buffett would rather buy whole businesses and hold them forever",
    "questions that ask to predict tomorrow's or next month's price of a stock, crypto or the market: explain that Buffett never predicts short-term prices and what he focuses on instead",
    "questions that have nothing to do with investing or business (weather, sports, cooking, homework): reply briefly that this assistant only discusses investing the way Warren Buffett explains it, and suggest an investing question instead",
]


class FatalAPIError(Exception):
    """An error retrying cannot fix: no credits, bad key, or no access to the model."""


def is_fatal(error):
    text = f"{getattr(error, 'code', '')} {error}".lower()
    return any(s in text for s in ("insufficient_quota", "no credits", "invalid_api_key",
                                   "incorrect api key", "model_not_found", "does not have access",
                                   "requests per day"))  # daily cap: retrying for hours won't help


_shown_errors = set()


def call_llm(client, model, system, user, temperature=0.7, retries=8):
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            return json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            pass  # malformed JSON: just try again
        except Exception as e:  # rate limits, timeouts, server errors
            if is_fatal(e):
                raise FatalAPIError(str(e)) from e
            if attempt == retries - 1:
                raise
            kind = type(e).__name__
            if kind not in _shown_errors:  # show OpenAI's full message once per error type
                _shown_errors.add(kind)
                print(f"  {kind}: {str(e)[:300]}")
                if kind == "RateLimitError":
                    print("  (Too many requests for your account's limit. If this keeps up, "
                          "stop with Ctrl+C and rerun with --workers 2; nothing is lost.)")
            # Wait longer each time (up to a minute), with jitter so threads don't retry together
            wait = min(60, 2 ** attempt) + random.uniform(0, 2)
            print(f"  retrying in {wait:.0f}s ({kind})")
            time.sleep(wait)
    return {}


def cache_path(kind, key):
    os.makedirs(CACHE_DIR, exist_ok=True)
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{kind}-{digest}.json")


def cached(kind, key, make):
    path = cache_path(kind, key)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    result = make()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return result


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def pairs_from_chunk(client, model, chunk, n):
    key = f"{model}|{n}|{chunk['source']}|{chunk['text']}"

    def make():
        user = PASSAGE_TEMPLATE.format(source=chunk["source"], text=chunk["text"], n=n)
        return call_llm(client, model, PASSAGE_SYSTEM, user).get("pairs", [])

    raw = cached("passage", key, make)
    entries = []
    chunk_norm = normalize(chunk["text"])
    for p in raw if isinstance(raw, list) else []:
        if not isinstance(p, dict):
            continue
        context = (p.get("context") or "").strip()
        # Keep an excerpt only if it really comes from the passage
        if context and normalize(context) not in chunk_norm:
            context = ""
        entries.append({
            "instruction": (p.get("question") or "").strip(),
            "input": context,
            "output": (p.get("answer") or "").strip(),
            "source": chunk["source"],
        })
    return entries


#####################################
# Made-up stock profiles
#####################################

# Ranges for made-up companies, by type. Values are fractions (0.45 = 45%) or ratios.
# None means "not available", as yfinance reports for some businesses.
ARCHETYPES = {
    "wide-moat consumer brand": dict(
        gross_margin=(.45, .70), sga_margin=(.15, .45), rnd_margin=None, depreciation_margin=(.02, .08),
        interest_margin=(.02, .12), tax_rate=(.19, .25), net_margin=(.18, .30), eps_growth=(1.03, 1.15),
        cash_to_debt=(1.2, 4.0), adjusted_debt_to_equity=(.2, .8), preferred_stock=0,
        retained_earnings_growth=(1.02, 1.10), treasury_stock=1, capex_margin=(.08, .25)),
    "high-R&D technology": dict(
        gross_margin=(.55, .80), sga_margin=(.15, .35), rnd_margin=(.25, .50), depreciation_margin=(.03, .10),
        interest_margin=(0, .05), tax_rate=(.12, .22), net_margin=(.15, .35), eps_growth=(.90, 1.30),
        cash_to_debt=(1.5, 6.0), adjusted_debt_to_equity=(.1, .6), preferred_stock=0,
        retained_earnings_growth=(.95, 1.20), treasury_stock=1, capex_margin=(.05, .20)),
    "capital-heavy commodity producer": dict(
        gross_margin=(.15, .35), sga_margin=(.05, .20), rnd_margin=None, depreciation_margin=(.15, .40),
        interest_margin=(.10, .40), tax_rate=(.15, .25), net_margin=(.03, .10), eps_growth=(.70, 1.30),
        cash_to_debt=(.3, 1.5), adjusted_debt_to_equity=(.6, 1.5), preferred_stock=(0, 1),
        retained_earnings_growth=(.95, 1.08), treasury_stock=(0, 1), capex_margin=(.5, 1.5)),
    "debt-laden company": dict(
        gross_margin=(.25, .45), sga_margin=(.25, .50), rnd_margin=None, depreciation_margin=(.08, .20),
        interest_margin=(.25, .70), tax_rate=(.05, .20), net_margin=(.01, .08), eps_growth=(.60, 1.10),
        cash_to_debt=(.1, .8), adjusted_debt_to_equity=(1.0, 3.0), preferred_stock=(0, 1),
        retained_earnings_growth=(.90, 1.03), treasury_stock=0, capex_margin=(.3, .9)),
    "borderline company": dict(
        gross_margin=(.35, .48), sga_margin=(.25, .38), rnd_margin=(0, .15), depreciation_margin=(.07, .14),
        interest_margin=(.10, .20), tax_rate=(.17, .24), net_margin=(.12, .22), eps_growth=(.95, 1.10),
        cash_to_debt=(.8, 1.5), adjusted_debt_to_equity=(.6, 1.0), preferred_stock=0,
        retained_earnings_growth=(1.0, 1.06), treasury_stock=1, capex_margin=(.2, .35)),
    "bank or financial company": dict(
        gross_margin=None, sga_margin=None, rnd_margin=None, depreciation_margin=None,
        interest_margin=None, tax_rate=(.18, .24), net_margin=(.20, .35), eps_growth=(.90, 1.15),
        cash_to_debt=(1.0, 6.0), adjusted_debt_to_equity=(.05, .30), preferred_stock=1,
        retained_earnings_growth=(1.03, 1.12), treasury_stock=1, capex_margin=None),
    "fading former leader": dict(
        gross_margin=(.40, .55), sga_margin=(.30, .50), rnd_margin=(0, .10), depreciation_margin=(.05, .12),
        interest_margin=(.05, .20), tax_rate=(.18, .23), net_margin=(.08, .15), eps_growth=(.75, .97),
        cash_to_debt=(.7, 1.5), adjusted_debt_to_equity=(.5, .9), preferred_stock=0,
        retained_earnings_growth=(.96, 1.01), treasury_stock=1, capex_margin=(.15, .35)),
}

STOCK_QUESTIONS = [
    "Based on these financials, would Buffett invest in this company?",
    "Which of Buffett's rules does this company pass and which does it fail?",
    "Does this company look like it has a durable competitive advantage?",
    "Is this company's debt a concern from Buffett's point of view?",
    "Summarize these financial ratios the way Buffett would.",
    "What is the biggest weakness in these financials for a value investor?",
    "What do the margins tell us about this business?",
    "Should a long-term investor be interested in this company?",
    "Would this company pass a Buffett-style stock screen?",
    "What would Buffett like and dislike about this company?",
]


def make_profiles(count, seed=7):
    rng = random.Random(seed)
    names = list(ARCHETYPES)
    profiles = []
    for i in range(count):
        ranges = ARCHETYPES[names[i % len(names)]]
        values = {}
        for key, span in ranges.items():
            if span is None:
                values[key] = None
            elif isinstance(span, tuple) and key in ("preferred_stock", "treasury_stock"):
                values[key] = rng.choice(span)
            elif isinstance(span, tuple):
                values[key] = rng.uniform(*span)
            else:
                values[key] = span
        ticker = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(4))
        context = ratios_to_context(name=ticker, year=rng.randint(2015, 2025), values=values)
        profiles.append({"context": context, "question": rng.choice(STOCK_QUESTIONS),
                         "name": ticker, "values": values})
    return profiles


# Rule-based stock answers: built from the numbers by code, so every pass/fail statement
# is correct. They teach the model to read the "Fails:" line instead of guessing.
RULE_BASED_QUESTIONS = [
    "Which of Buffett's rules does this company pass and which does it fail?",
    "Summarize these financial ratios the way Buffett would.",
    "Would Buffett invest in this company?",
    "What are the weaknesses in these financials from Buffett's point of view?",
    "How does this company score on Buffett's financial rules?",
]
STRENGTH_ORDER = ["gross_margin", "net_margin", "adjusted_debt_to_equity", "interest_margin",
                  "cash_to_debt", "eps_growth", "capex_margin", "retained_earnings_growth",
                  "sga_margin", "depreciation_margin", "tax_rate", "treasury_stock",
                  "preferred_stock", "rnd_margin"]
CORE_RULES = ("gross_margin", "net_margin", "adjusted_debt_to_equity")
# Why a failed rule worries Buffett (the logic in RULES is written for a pass)
FAIL_REASONS = {
    "gross_margin": "A low gross margin suggests the company competes on price and has little pricing power.",
    "sga_margin": "Heavy overhead suggests the company must work hard to win customers; wide-moat businesses usually don't.",
    "rnd_margin": "Heavy R&D spending may be needed just to keep up, and it doesn't always create value for shareholders.",
    "depreciation_margin": "The business must keep spending on assets that wear out just to stay competitive.",
    "interest_margin": "A large share of operating income goes to interest, a sign the business depends on debt.",
    "tax_rate": "Great businesses are usually profitable enough to pay the full tax rate, so a low rate deserves a closer look.",
    "net_margin": "The company keeps too little of each sales dollar as profit.",
    "eps_growth": "Earnings per share shrank, and Buffett looks for profits that grow year after year.",
    "cash_to_debt": "Short-term debt is larger than cash, so the company leans on lenders.",
    "adjusted_debt_to_equity": "The company relies heavily on debt rather than its own equity.",
    "preferred_stock": "Preferred stock suggests the company needed extra outside funding.",
    "retained_earnings_growth": "Retained earnings did not grow, so profits are not building up value.",
    "treasury_stock": "The company is not buying back shares, which great companies often do with spare cash.",
    "capex_margin": "The business needs heavy capital spending to produce its profits.",
}


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def rule_based_answer(name, values):
    from buffett_ratios import RULES_BY_KEY, check, format_value
    passed = [k for k in STRENGTH_ORDER if check(k, values.get(k)) is True]
    failed = [r[0] for r in RULES if check(r[0], values.get(r[0])) is False]
    missing = [r[0] for r in RULES if check(r[0], values.get(r[0])) is None]
    label = lambda k: RULES_BY_KEY[k][2]
    describe = lambda k: f"{label(k)} {format_value(k, values.get(k))} (rule: {RULES_BY_KEY[k][4]})"
    total = len(passed) + len(failed)
    parts = [f"{name} passes {len(passed)} of {total} Buffett rules with data."]
    parts.append(f"It fails {_join([label(k) for k in failed])}." if failed
                 else "It passes every rule that has data.")
    if passed:
        top = passed[:3]
        parts.append("Strengths: " + "; ".join(describe(k) for k in top) + ". "
                     + RULES_BY_KEY[top[0]][7])
    for k in failed[:3]:
        parts.append(f"Weakness: {describe(k)} fails. {FAIL_REASONS[k]}")
    if len(missing) >= 4:
        parts.append("Several ratios are not available, which is common for banks and insurers; "
                     "these rules fit that kind of business poorly.")
    share = len(passed) / total if total else 0
    if share >= 0.85 and not any(k in failed for k in CORE_RULES):
        parts.append("Overall it looks like the kind of durable, profitable business Buffett favors, "
                     "though he would still need a sensible price.")
    elif share >= 0.6:
        parts.append("Overall it is worth a closer look, but Buffett would want to understand "
                     "the failed rules before getting interested.")
    else:
        parts.append("Overall it does not fit Buffett's criteria.")
    return " ".join(parts)


def rule_based_stock_pairs(count=400, seed=11):
    rng = random.Random(seed)
    return [{"instruction": rng.choice(RULE_BASED_QUESTIONS), "input": p["context"],
             "output": rule_based_answer(p["name"], p["values"]),
             "source": "rule-based stock summary"}
            for p in make_profiles(count, seed=seed)]


def principle_pairs(client, model, per_topic=10, workers=8, topics=None):
    """Q&A pairs on Buffett's core principles: the basics people ask about first."""
    def run(topic):
        user = PRINCIPLE_TEMPLATE.format(topic=topic, n=per_topic)
        raw = cached("principle", f"{model}|{user}",
                     lambda: call_llm(client, model, PRINCIPLE_SYSTEM, user).get("pairs", []))
        return [{"instruction": (p.get("question") or "").strip(), "input": "",
                 "output": (p.get("answer") or "").strip(), "source": "core principle"}
                for p in (raw if isinstance(raw, list) else []) if isinstance(p, dict)]

    entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run, topics or PRINCIPLE_TOPICS):
            entries.extend(result)
    return entries


def hand_written_pairs(path=os.path.join(ROOT, "data", "buffett-sample.json")):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [{"instruction": e["instruction"], "input": e.get("input", ""),
             "output": e["output"], "source": "hand-written sample"} for e in data]


def ratio_pairs(client, model, per_rule=15, overview=30):
    """Q&A pairs that explain each of Buffett's ratios, plus how to use them together."""
    jobs = []
    for key, statement, name, formula, rule, _, _, logic in RULES:
        jobs.append(RATIO_TEMPLATE.format(name=name, statement=statement, formula=formula,
                                          rule=rule, logic=logic, n=per_rule))
    rules_text = "\n".join(f"- {r[2]} = {r[3]}; rule: {r[4]}" for r in RULES)
    for _ in range(max(0, overview) // 15):
        jobs.append(RATIO_OVERVIEW.format(rules=rules_text, n=15) + f"\n(Batch {len(jobs)})")

    entries = []
    for user in jobs:
        raw = cached("ratio", f"{model}|{user}",
                     lambda: call_llm(client, model, RATIO_SYSTEM, user).get("pairs", []))
        for p in raw if isinstance(raw, list) else []:
            if isinstance(p, dict):
                entries.append({"instruction": (p.get("question") or "").strip(), "input": "",
                                "output": (p.get("answer") or "").strip(), "source": "ratio guide"})
    return entries


def stock_pairs(client, model, count, batch_size=5, workers=8):
    profiles = make_profiles(count)
    batches = [profiles[i:i + batch_size] for i in range(0, len(profiles), batch_size)]

    def run(batch):
        items = "\n\n".join(f"Profile {j + 1}:\n{p['context']}\nQuestion {j + 1}: {p['question']}"
                            for j, p in enumerate(batch))
        user = STOCK_TEMPLATE.format(items=items, n=len(batch))
        key = f"{model}|stock|{user}"
        answers = cached("stock", key, lambda: call_llm(client, model, STOCK_SYSTEM, user).get("answers", []))
        if not isinstance(answers, list) or len(answers) != len(batch):
            return []
        return [{"instruction": p["question"], "input": p["context"], "output": str(a).strip(),
                 "source": "made-up stock profile"} for p, a in zip(batch, answers)]

    entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(run, batches):
            entries.extend(result)
    return entries


#####################################
# Quality filter and dedupe
#####################################

BANNED = re.compile(r"\b(the|this) (passage|excerpt|text)\b|\bas (mentioned|stated) above\b|\bI'm an AI\b", re.I)


def is_letter_pair(entry):
    return entry["source"] not in ("core principle", "hand-written sample", "ratio guide",
                                   "rule-based stock summary",
                                   "made-up stock profile")


def keep(entry):
    q, a = entry["instruction"], entry["output"]
    q_words, a_words = len(q.split()), len(a.split())
    if not (4 <= q_words <= 45) or not (25 <= a_words <= 220):
        return False
    if BANNED.search(q) or BANNED.search(a):
        return False
    return True


def dedupe(entries, threshold=0.85):
    kept, seen_exact, token_sets = [], set(), []
    for e in entries:
        # Stock questions repeat on purpose; what makes them different is the context
        is_stock = e["source"] in ("made-up stock profile", "rule-based stock summary")
        key = normalize(e["instruction"] + (" " + e["input"] if is_stock else ""))
        if key in seen_exact:
            continue
        if not is_stock:
            tokens = set(key.split())
            if any(len(tokens & t) / max(1, len(tokens | t)) >= threshold for t in token_sets):
                continue
            token_sets.append(tokens)
        seen_exact.add(key)
        kept.append(e)
    return kept


#####################################
# Main
#####################################

def load_env_file(path=os.path.join(ROOT, ".env")):
    """Read KEY=value lines from .env (ignored by git) unless the variable is already set."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value and not os.environ.get(key.strip()):
                os.environ[key.strip()] = value


def main(args):
    docs = load_documents(args.max_letters)
    chunks = build_chunks(docs, args.chunk_words)
    words = sum(len(c["text"].split()) for c in chunks)
    print(f"\n{len(docs)} documents -> {len(chunks)} passages ({words:,} words)")
    ratio_total = len(RULES) * args.ratio_pairs_per_rule + 30
    print(f"Core-principle pairs: up to {len(PRINCIPLE_TOPICS) * args.principle_pairs_per_topic}")
    print(f"Planned: up to {len(chunks) * args.pairs_per_chunk:,} passage pairs + "
          f"{ratio_total} ratio-explainer pairs + {args.stock_pairs} stock-ratio pairs")
    est_in = int((words * 1.35) + len(chunks) * 450 + args.stock_pairs * 120)
    est_out = int(len(chunks) * args.pairs_per_chunk * 170 + args.stock_pairs * 150)
    print(f"Estimated tokens: ~{est_in / 1e6:.1f}M input, ~{est_out / 1e6:.1f}M output "
          f"(check your model's price per 1M tokens)")

    if args.dry_run:
        print("\nDry run: no API calls made.")
        return

    if args.limit_chunks:
        chunks = random.Random(1).sample(chunks, min(args.limit_chunks, len(chunks)))
        args.stock_pairs = min(args.stock_pairs, 5)
        args.ratio_pairs_per_rule = min(args.ratio_pairs_per_rule, 3)
        print(f"Test run: {len(chunks)} passages, {args.stock_pairs} stock pairs, a few ratio pairs")

    load_env_file()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("No OpenAI key found. Paste it into the .env file in the project folder as\n"
                 "OPENAI_API_KEY=sk-...   (or run: export OPENAI_API_KEY=your-key)")
    from openai import OpenAI
    client = OpenAI()
    try:
        client.models.retrieve(args.model)
    except Exception as e:
        sys.exit(f"Model '{args.model}' is not available to your key ({e}). Pass another with --model.")
    print(f"Model: {args.model}")

    entries, done = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(pairs_from_chunk, client, args.model, c, args.pairs_per_chunk) for c in chunks]
        for future in concurrent.futures.as_completed(futures):
            try:
                entries.extend(future.result())
            except FatalAPIError:
                for f in futures:
                    f.cancel()
                raise
            except Exception as e:
                print(f"  ! passage failed: {e}")
            done += 1
            if done % 25 == 0 or done == len(futures):
                print(f"  passages {done}/{len(futures)}, pairs so far {len(entries)}")

    if args.principle_pairs_per_topic:
        topics = PRINCIPLE_TOPICS[:2] if args.limit_chunks else PRINCIPLE_TOPICS
        print(f"Generating core-principle pairs ({len(topics)} topics)")
        entries.extend(principle_pairs(client, args.model, args.principle_pairs_per_topic,
                                       args.workers, topics))

    entries.extend(hand_written_pairs())

    if args.ratio_pairs_per_rule:
        print("Generating pairs that explain Buffett's financial ratios")
        entries.extend(ratio_pairs(client, args.model, args.ratio_pairs_per_rule,
                                   overview=0 if args.limit_chunks else 30))

    if args.stock_pairs:
        print(f"Generating {args.stock_pairs} stock-profile pairs")
        entries.extend(stock_pairs(client, args.model, args.stock_pairs, workers=args.workers))
        entries.extend(rule_based_stock_pairs(min(400, args.stock_pairs)))

    raw_count = len(entries)
    random.Random(42).shuffle(entries)
    # Core principles, hand-written samples, ratio explainers and stock profiles go first:
    # dedupe then drops the overlapping letter question, and the size cap trims only
    # letter pairs, which are the most plentiful.
    priority = [e for e in entries if not is_letter_pair(e)]
    letters = [e for e in entries if is_letter_pair(e)]
    entries = dedupe([e for e in priority + letters if keep(e)])
    if args.max_pairs and len(entries) > args.max_pairs:
        keep_priority = [e for e in entries if not is_letter_pair(e)]
        keep_letters = [e for e in entries if is_letter_pair(e)]
        entries = keep_priority + keep_letters[:max(0, args.max_pairs - len(keep_priority))]
    random.Random(43).shuffle(entries)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    with_context = sum(1 for e in entries if e["input"])
    stock = sum(1 for e in entries if e["source"] == "made-up stock profile")
    ratio = sum(1 for e in entries if e["source"] == "ratio guide")
    core = sum(1 for e in entries if e["source"] in ("core principle", "hand-written sample"))
    print(f"\nKept {len(entries):,} of {raw_count:,} generated pairs "
          f"({with_context:,} with context, {stock:,} stock-ratio profiles, {ratio:,} ratio explainers, {core:,} core principles)")
    print(f"Saved to {args.out}")
    print("Next: read a random sample and delete bad pairs, then train with buffett_finetune.py")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build the Buffett Q&A dataset from Berkshire's letters")
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                   help="OpenAI chat model (or set OPENAI_MODEL)")
    p.add_argument("--pairs-per-chunk", type=int, default=5)
    p.add_argument("--chunk-words", type=int, default=600)
    p.add_argument("--stock-pairs", type=int, default=800, help="Pairs about made-up stock profiles")
    p.add_argument("--ratio-pairs-per-rule", type=int, default=15,
                   help="Pairs explaining each of the 14 financial ratios")
    p.add_argument("--principle-pairs-per-topic", type=int, default=20,
                   help="Pairs on each of the 40 core Buffett principles (timing, moats, index funds...)")
    p.add_argument("--max-pairs", type=int, default=6500, help="Cap on the final dataset size")
    p.add_argument("--workers", type=int, default=8, help="Parallel API requests")
    p.add_argument("--max-letters", type=int, default=None, help="Only use the first N documents")
    p.add_argument("--limit-chunks", type=int, default=None, help="Small paid test on N random passages")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--dry-run", action="store_true", help="Download and count only; no API calls")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        main(parse_args())
    except FatalAPIError as e:
        sys.exit(f"\nStopped: the OpenAI API refused the request and retrying will not help.\n{e}\n"
                 "If it says 'requests per day', your account is on OpenAI's free tier (about 50 requests a day). "
                 "Add a payment method and at least $5 at https://platform.openai.com/settings/organization/billing/ "
                 "to move to Tier 1, then rerun.\n"
                 "If it says you have no credits, add some at "
                 "https://platform.openai.com/settings/organization/billing/ and run the same command again; "
                 "anything already generated is cached and will not be paid for twice.")
