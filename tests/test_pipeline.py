# Quick checks that the transformer, data pipeline, training and chat code work.
# Run from the project root:  python -m pytest tests -q

import os
import sys

import tiktoken
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from buffett_config import TEST_CONFIG, extract_answer, format_input, format_prompt  # noqa: E402
from buffett_finetune import BuffettDataset, collate_fn, main, parse_args, upsample  # noqa: E402
from gpt_model import GPTModel  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "data", "buffett-sample.json")


def test_model_output_shape():
    torch.manual_seed(0)
    model = GPTModel(TEST_CONFIG)
    x = torch.randint(0, TEST_CONFIG["vocab_size"], (2, 10))
    assert model(x).shape == (2, 10, TEST_CONFIG["vocab_size"])


def test_attention_is_causal():
    # Changing a later token must not change the outputs at earlier positions
    torch.manual_seed(0)
    model = GPTModel(TEST_CONFIG).eval()
    x = torch.randint(0, 1000, (1, 8))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % 1000
    with torch.no_grad():
        assert torch.allclose(model(x)[0, :-1], model(y)[0, :-1], atol=1e-5)


def test_prompt_round_trip():
    prompt = format_prompt("What is a moat?", "Company A: ROE 20%")
    assert "### Question:\nWhat is a moat?" in prompt
    assert "### Context:\nCompany A: ROE 20%" in prompt
    assert extract_answer(prompt + " A lasting advantage.\n\n### Question:\nmore", prompt) == "A lasting advantage."
    assert "### Context:" not in format_input({"instruction": "q", "input": "", "output": "a"})


def test_collate_masks_prompt_and_padding():
    tok = tiktoken.get_encoding("gpt2")
    data = [
        {"instruction": "What is a moat?", "input": "", "output": "A lasting advantage."},
        {"instruction": "Why avoid debt?", "input": "", "output": "Debt makes a business fragile in bad years."},
    ]
    ds = BuffettDataset(data, tok)
    inputs, targets = collate_fn([ds[0], ds[1]])
    for row, (ids, prompt_len) in enumerate([ds[0], ds[1]]):
        answer_len = len(ids) - prompt_len
        trained = targets[row][targets[row] != -100].tolist()
        # Only the answer tokens plus one <|endoftext|> are trained on
        assert trained == ids[prompt_len:] + [50256]
        assert len(trained) == answer_len + 1
    assert inputs.shape == targets.shape


def test_upsample_repeats_only_core_pairs():
    data = [{"instruction": "q1", "output": "a", "source": "core principle"},
            {"instruction": "q2", "output": "a", "source": "Berkshire letter 1990"},
            {"instruction": "q3", "output": "a", "source": "ratio guide"},
            {"instruction": "q4", "output": "a", "source": "hand-written sample"},
            {"instruction": "q5", "output": "a", "source": "rule-based stock summary"}]
    out = upsample(data, 3)
    counts = {q: sum(e["instruction"] == q for e in out) for q in ("q1", "q2", "q3", "q4", "q5")}
    assert counts == {"q1": 3, "q2": 1, "q3": 3, "q4": 6, "q5": 3}
    assert len(upsample(data, 1)) == 5


def test_test_mode_training_and_chat(tmp_path):
    out = str(tmp_path / "model.pth")
    main(parse_args(["--test-mode", "--data", SAMPLE, "--epochs", "1", "--batch-size", "4",
                     "--max-new-tokens", "10", "--out", out, "--results-dir", str(tmp_path)]))
    assert os.path.exists(out)
    assert os.path.exists(tmp_path / "test-responses.json")

    from buffett_chat import BuffettBot
    bot = BuffettBot(out, device="cpu")
    reply = bot.answer("What is a moat?", context="Company A: ROE 25%", max_new_tokens=10, seed=1)
    assert isinstance(reply, str)
    assert bot.answer("   ") == ""
