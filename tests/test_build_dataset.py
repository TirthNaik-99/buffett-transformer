# Offline checks for build_dataset.py: no network, no API key.
# A fake OpenAI client returns canned JSON so the whole pipeline can run.

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import build_dataset as bd  # noqa: E402
from buffett_ratios import check, ratios_to_context  # noqa: E402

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
    assert entries[0]["input"].startswith("Company: ")
    assert "Gross margin:" in entries[0]["input"] and "Buffett rules with data" in entries[0]["input"]
    # Same question with different numbers must survive dedupe
    assert len(bd.dedupe(entries)) == 12

    a = {"instruction": "Why does Buffett like moats?", "input": "", "output": "x", "source": "s"}
    b = {"instruction": "Why does Buffett like moats ?", "input": "", "output": "y", "source": "s"}
    assert len(bd.dedupe([a, b])) == 1


def test_ratio_context_format():
    text = ratios_to_context(name="KO", year=2025, values={
        "gross_margin": 0.616, "sga_margin": 0.492, "rnd_margin": None,
        "adjusted_debt_to_equity": 0.77, "preferred_stock": 0.0, "treasury_stock": 5.0,
        "cash_to_debt": float("inf")})
    lines = text.splitlines()
    assert lines[0] == "Company: KO (fiscal year 2025)"
    assert "Gross margin: 61.6% (rule: 40% or higher) - passes" in lines
    assert "SG&A expense margin: 49.2% (rule: 30% or lower) - fails" in lines
    assert "R&D expense margin: not available" in lines
    assert "Cash vs. debt: no debt (rule: above 1.00x (more cash than debt)) - passes" in lines
    assert lines[1] == "Passes 5 of 6 Buffett rules with data. Fails: SG&A expense margin"
    assert check("tax_rate", 0.19) is True and check("tax_rate", 0.12) is False


def test_ratio_explainer_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "CACHE_DIR", str(tmp_path))
    entries = bd.ratio_pairs(FakeClient(), "fake-model", per_rule=3, overview=15)
    assert len(entries) == 3 * (14 + 1)  # fake client returns 3 pairs per call
    assert all(e["source"] == "ratio guide" and e["input"] == "" for e in entries)


def test_no_credits_stops_without_retrying():
    class Quota(Exception):
        code = "insufficient_quota"

    class Completions:
        calls = 0

        def create(self, **kwargs):
            Completions.calls += 1
            raise Quota("Error code: 429 - You have no credits remaining.")

    client = type("C", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    try:
        bd.call_llm(client, "m", "s", "u")
        assert False, "should have stopped"
    except bd.FatalAPIError:
        pass
    assert Completions.calls == 1


def test_daily_request_cap_is_fatal():
    assert bd.is_fatal(Exception("Rate limit reached for gpt-4o-mini on requests per day (RPD): Limit 50"))
    assert not bd.is_fatal(Exception("Rate limit reached for gpt-4o-mini on tokens per min (TPM)"))


def test_principle_and_hand_written_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "CACHE_DIR", str(tmp_path))
    entries = bd.principle_pairs(FakeClient(), "fake-model", per_topic=3, workers=2,
                                 topics=bd.PRINCIPLE_TOPICS[:4])
    assert len(entries) == 3 * 4 and all(e["source"] == "core principle" for e in entries)
    assert any("timing" in t or "time the" in t for t in bd.PRINCIPLE_TOPICS[:1])

    samples = bd.hand_written_pairs()
    assert len(samples) >= 24 and not bd.is_letter_pair(samples[0])
    assert bd.is_letter_pair({"source": "1987 shareholder letter"})


def test_update_dataset_adds_summary_and_samples():
    from update_dataset import update
    old = "Company: ABCD (fiscal year 2020)\nGross margin: 50.0% (rule: 40% or higher) - passes\n" \
          "Net profit margin: 5.0% (rule: 20% or higher) - fails\nPasses 1 of 2 Buffett rules with data"
    data = [{"instruction": "Would Buffett invest in this company?", "input": old, "output": "x",
             "source": "made-up stock profile"}]
    sample = [{"instruction": "Should I buy stocks with borrowed money?", "output": "No."}]
    data, changed, added = update(data, sample)
    stock = next(e for e in data if e["source"] == "made-up stock profile")
    assert stock["input"].splitlines()[1] == "Passes 1 of 2 Buffett rules with data. Fails: Net profit margin"
    assert changed == 1 and added == 1
    assert update(data, sample)[1:] == (0, 0)
    sample[0]["output"] = "No. Rewritten."                  # an edited answer replaces the old one
    data, changed, added = update(data, sample)
    assert (changed, added) == (1, 0)
    assert next(e for e in data if e["source"] == "hand-written sample")["output"] == "No. Rewritten."


def test_rule_based_stock_answers_match_the_numbers():
    pairs = bd.rule_based_stock_pairs(50)
    assert len({p["input"] for p in pairs}) == 50
    for p in pairs:
        summary = p["input"].splitlines()[1]          # "Passes N of M ... Fails: a, b"
        counts = summary.split(".")[0]                # "Passes N of M Buffett rules with data"
        assert counts.replace("Passes", "passes") in p["output"]
        fails = summary.split("Fails: ")[1]
        for name in ([] if fails == "none" else fails.split(", ")):
            assert name in p["output"].split("Strengths:")[0]
        assert bd.keep(p)


def test_evaluate_matching():
    import evaluate as ev
    assert ev.first_sentence("No. Buffett warns against it. More text.") == "no."
    assert ev.has("probably not. he says", ["probably not", "no"]) == ["probably not"]
    assert ev.has("it can't be known", ["can", "no"]) == []
