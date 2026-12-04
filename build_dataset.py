# Build the Buffett Q&A training set (data/buffett-data.json).
#
# 1. Downloads Berkshire Hathaway's shareholder letters (1977-2024) and the Owner's
#    Manual, plus any .txt/.pdf/.html files you put in data/raw/extra/ (partnership
#    letters, meeting transcripts, essays).
# 2. Splits them into ~600-word passages and skips financial tables.
# 3. Asks an OpenAI model to write question-answer pairs from each passage.
# 4. Adds Q&A pairs about made-up companies' stock numbers, so the chatbot learns
#    to judge the numbers the UI passes in as context.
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

from buffett_config import format_stock_context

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
    "You judge companies by Warren Buffett's value-investing principles: durable "
    "competitive advantage, high returns on equity without heavy debt, consistent "
    "earnings, honest capable management, staying within a circle of competence, and "
    "a margin of safety in the price. You explain your reasoning in plain language."
)

STOCK_TEMPLATE = """Answer each question about the company profile it comes with, the way a Buffett-style value investor would.

Rules:
- 70-140 words per answer.
- Refer to the specific numbers in the profile and explain what each means in Buffett's terms.
- End with a clear verdict: attractive, attractive only at a lower price, outside the circle of competence, or unattractive.
- Use only the numbers given; do not invent facts about the company. Refer to Buffett in the third person.

{items}

Return JSON only: {{"answers": ["answer 1", "answer 2", ...]}} with exactly {n} answers in the same order."""


def call_llm(client, model, system, user, temperature=0.7, retries=5):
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
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt + random.random()
            print(f"  retrying in {wait:.0f}s ({type(e).__name__})")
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

ARCHETYPES = [
    # (sectors, ranges, notes)
    (["Consumer staples", "Beverages", "Household products"],
     dict(roe=(20, 40), debt_to_equity=(0.0, 0.6), pe=(15, 25), gross_margin=(40, 70),
          earnings_growth=(6, 15), fcf_margin=(12, 30)),
     ["Strong brand with loyal customers", "Has raised prices for years without losing customers"]),
    (["Software", "Payments", "Consumer brands"],
     dict(roe=(22, 45), debt_to_equity=(0.0, 0.5), pe=(40, 80), gross_margin=(55, 85),
          earnings_growth=(10, 20), fcf_margin=(20, 35)),
     ["Excellent business, but the market already loves it", "Dominant market position"]),
    (["Department stores", "Textiles", "Newspapers", "Airlines"],
     dict(roe=(2, 8), debt_to_equity=(1.5, 4.0), pe=(5, 10), gross_margin=(10, 25),
          earnings_growth=(-8, 2), fcf_margin=(0, 5)),
     ["Intense price competition", "Shrinking market", "Needs heavy spending to keep up"]),
    (["Steel", "Oil and gas", "Mining", "Chemicals"],
     dict(roe=(5, 20), debt_to_equity=(0.5, 1.5), pe=(6, 14), gross_margin=(15, 30),
          earnings_growth=(-10, 15), fcf_margin=(2, 12)),
     ["Profits rise and fall with commodity prices", "Sells a product customers buy on price"]),
    (["Restaurants", "Fitness clubs", "Real estate developers"],
     dict(roe=(15, 35), debt_to_equity=(2.5, 6.0), pe=(25, 50), gross_margin=(20, 45),
          earnings_growth=(15, 30), fcf_margin=(-5, 5)),
     ["Fast growth funded with borrowed money", "Opens many new locations each year"]),
    (["Railroads", "Utilities", "Industrial distribution", "Furniture retail"],
     dict(roe=(15, 25), debt_to_equity=(0.1, 0.8), pe=(8, 13), gross_margin=(30, 50),
          earnings_growth=(4, 10), fcf_margin=(10, 20)),
     ["Market is worried about one bad quarter", "Long record of steady profits"]),
    (["Biotech", "Electric vehicles", "Social media apps", "Crypto exchanges"],
     dict(roe=(-10, 30), debt_to_equity=(0.0, 1.0), pe=(60, 200), gross_margin=(30, 80),
          earnings_growth=(20, 60), fcf_margin=(-20, 10)),
     ["Fast-changing technology", "Hard to predict what the business looks like in 10 years"]),
    (["Property and casualty insurance", "Reinsurance"],
     dict(roe=(10, 18), debt_to_equity=(0.1, 0.4), pe=(10, 16), gross_margin=None,
          earnings_growth=(3, 10), fcf_margin=None),
     ["Disciplined underwriting; combined ratio below 100%", "Invests a large float from policyholders"]),
]

STOCK_QUESTIONS = [
    "Would Buffett invest in this company?",
    "Is this a good business by Buffett's standards?",
    "Does this stock offer a margin of safety?",
    "What would worry Buffett about this company?",
    "How would Buffett judge this company's debt?",
    "Should a long-term investor buy this stock?",
    "Does this company look like it has an economic moat?",
    "Is this stock cheap or expensive in Buffett's view?",
    "What are the strengths and weaknesses of this company for a value investor?",
    "Would this company pass a Buffett-style stock screen?",
]


def make_profiles(count, seed=7):
    rng = random.Random(seed)
    profiles = []
    for i in range(count):
        sectors, ranges, notes = ARCHETYPES[i % len(ARCHETYPES)]
        stock = {"name": f"Company {i + 1:03d}", "sector": rng.choice(sectors)}
        for key, span in ranges.items():
            if span is not None:
                lo, hi = span
                stock[key] = round(rng.uniform(lo, hi), 2 if key == "debt_to_equity" else 1)
        stock["notes"] = rng.choice(notes)
        profiles.append({"context": format_stock_context(stock),
                         "question": rng.choice(STOCK_QUESTIONS)})
    return profiles


def stock_pairs(client, model, count, batch_size=5, workers=8):
    profiles = make_profiles(count)
    batches = [profiles[i:i + batch_size] for i in range(0, len(profiles), batch_size)]

    def run(batch):
        items = "\n\n".join(f"Profile {j + 1}:\n{p['context']}\nQuestion {j + 1}: {p['question']}"
                            for j, p in enumerate(batch))
        key = f"{model}|stock|{items}"
        user = STOCK_TEMPLATE.format(items=items, n=len(batch))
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
        is_stock = e["source"] == "made-up stock profile"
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

def main(args):
    docs = load_documents(args.max_letters)
    chunks = build_chunks(docs, args.chunk_words)
    words = sum(len(c["text"].split()) for c in chunks)
    print(f"\n{len(docs)} documents -> {len(chunks)} passages ({words:,} words)")
    print(f"Planned: up to {len(chunks) * args.pairs_per_chunk:,} passage pairs + {args.stock_pairs} stock pairs")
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
        print(f"Test run: {len(chunks)} passages, {args.stock_pairs} stock pairs")

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY first:  export OPENAI_API_KEY=your-key")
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
            except Exception as e:
                print(f"  ! passage failed: {e}")
            done += 1
            if done % 25 == 0 or done == len(futures):
                print(f"  passages {done}/{len(futures)}, pairs so far {len(entries)}")

    if args.stock_pairs:
        print(f"Generating {args.stock_pairs} stock-profile pairs")
        entries.extend(stock_pairs(client, args.model, args.stock_pairs, workers=args.workers))

    raw_count = len(entries)
    random.Random(42).shuffle(entries)
    entries = dedupe([e for e in entries if keep(e)])
    if args.max_pairs and len(entries) > args.max_pairs:
        entries = entries[:args.max_pairs]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    with_context = sum(1 for e in entries if e["input"])
    stock = sum(1 for e in entries if e["source"] == "made-up stock profile")
    print(f"\nKept {len(entries):,} of {raw_count:,} generated pairs "
          f"({with_context:,} with context, {stock:,} stock profiles)")
    print(f"Saved to {args.out}")
    print("Next: read a random sample and delete bad pairs, then train with buffett_finetune.py")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build the Buffett Q&A dataset from Berkshire's letters")
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                   help="OpenAI chat model (or set OPENAI_MODEL)")
    p.add_argument("--pairs-per-chunk", type=int, default=5)
    p.add_argument("--chunk-words", type=int, default=600)
    p.add_argument("--stock-pairs", type=int, default=400, help="Pairs about made-up stock profiles")
    p.add_argument("--max-pairs", type=int, default=5000, help="Cap on the final dataset size")
    p.add_argument("--workers", type=int, default=8, help="Parallel API requests")
    p.add_argument("--max-letters", type=int, default=None, help="Only use the first N documents")
    p.add_argument("--limit-chunks", type=int, default=None, help="Small paid test on N random passages")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--dry-run", action="store_true", help="Download and count only; no API calls")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
