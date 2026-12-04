# Offline checks for build_dataset.py: no network, no API key.
# A fake OpenAI client returns canned JSON so the whole pipeline can run.

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_dataset as bd  # noqa: E402
from buffett_config import format_stock_context  # noqa: E402

PASSAGE = (
    "Our approach is to buy wonderful businesses at sensible prices. "
    "A business with a durable moat can raise prices without losing customers. "
) * 40


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, model, messages, response_format, temperature):
        self.calls += 1
        user = messages[-1]["content"]
        if "Profile 1:" in user:
            n = user.count("Profile ")
            content = {"answers": [f"Answer {i} " + "The return on equity is high and debt is low. " * 4 for i in range(n)]}
        else:
            content = {"pairs": [
                {"question": "Why does Buffett prefer businesses with pricing power?",
                 "context": "A business with a durable moat can raise prices without losing customers.",
                 "answer": "Because pricing power protects profits from inflation and competition. " * 4},
                {"question": "What does this passage say about moats?",  # should be filtered out
                 "context": "", "answer": "It says moats are good. " * 10},
                {"question": "What is a sensible price for a wonderful business?",
                 "context": "This sentence is not in the passage at all.",  # context should be dropped
                 "answer": "A price that leaves a margin of safety below intrinsic value. " * 4},
            ]}
        msg = type("M", (), {"content": json.dumps(content)})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


class FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": FakeCompletions()})()


def test_chunking_and_table_filter():
    chunks = bd.chunk_text(PASSAGE, target_words=200, min_words=50)
    assert len(chunks) >= 3
    assert all(len(c.split()) >= 50 for c in chunks)
    assert bd.is_mostly_numbers("1,234 5,678 9,012 3,456 7,890 12.5% 33.1%")
    assert not bd.is_mostly_numbers(PASSAGE)


def test_clean_text_rejoins_hyphens_and_drops_page_numbers():
    assert bd.clean_text("busi-\nness\n  12  \nmoat") == "business\n\nmoat"


def test_pairs_from_chunk_filters_and_checks_context(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "CACHE_DIR", str(tmp_path))
    client = FakeClient()
    chunk = {"source": "1987 shareholder letter", "index": 0, "text": PASSAGE}
    entries = bd.pairs_from_chunk(client, "fake-model", chunk, 3)
    assert entries[0]["input"].startswith("A business with a durable moat")
    assert entries[2]["input"] == ""  # invented excerpt removed
    kept = [e for e in entries if bd.keep(e)]
    assert len(kept) == 2  # "this passage" question dropped

    # Second call is served from the cache
    bd.pairs_from_chunk(client, "fake-model", chunk, 3)
    assert client.chat.completions.calls == 1


def test_stock_pairs_and_dedupe(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "CACHE_DIR", str(tmp_path))
    entries = bd.stock_pairs(FakeClient(), "fake-model", count=12, batch_size=5, workers=2)
    assert len(entries) == 12
    assert entries[0]["input"].startswith("Company: Company 001")
    # Same question with different numbers must survive dedupe
    assert len(bd.dedupe(entries)) == 12

    a = {"instruction": "Why does Buffett like moats?", "input": "", "output": "x", "source": "s"}
    b = {"instruction": "Why does Buffett like moats ?", "input": "", "output": "y", "source": "s"}
    assert len(bd.dedupe([a, b])) == 1


def test_stock_context_format():
    text = format_stock_context({"name": "Coca-Cola", "roe": 40, "debt_to_equity": 1.6, "pe": 24})
    assert text == "Company: Coca-Cola\nReturn on equity (5-yr avg): 40%\nDebt to equity: 1.60\nP/E ratio: 24.0"
