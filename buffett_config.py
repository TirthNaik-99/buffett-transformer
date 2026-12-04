# Settings shared by training (buffett_finetune.py) and the chatbot (buffett_chat.py).
# Keep the prompt identical in both places: the model only answers well when it
# sees the same template it was trained on.

PERSONA = (
    "You are an investing assistant that follows Warren Buffett's value-investing "
    "principles. Answer clearly and in plain language, the way Buffett explains "
    "ideas in his shareholder letters. This is educational, not financial advice."
)

QUESTION_HEADER = "### Question:"
CONTEXT_HEADER = "### Context:"
ANSWER_HEADER = "### Answer:"

EOS_TOKEN_ID = 50256  # GPT-2's <|endoftext|>, also used as padding

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

MODEL_CONFIGS = {
    "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},   # gpt2-small
    "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},  # gpt2-medium
    "774M": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},  # gpt2-large
}

# Tiny model for quick tests on a laptop; no download needed.
TEST_CONFIG = {
    "vocab_size": 50257,
    "context_length": 256,
    "drop_rate": 0.0,
    "qkv_bias": False,
    "emb_dim": 32,
    "n_layers": 2,
    "n_heads": 2,
}


def model_config(size):
    cfg = dict(BASE_CONFIG)
    cfg.update(MODEL_CONFIGS[size])
    return cfg


def format_prompt(question, context=""):
    """Everything the model sees before it starts answering."""
    text = f"{PERSONA}\n\n{QUESTION_HEADER}\n{question.strip()}"
    if context and context.strip():
        text += f"\n\n{CONTEXT_HEADER}\n{context.strip()}"
    return text + f"\n\n{ANSWER_HEADER}\n"


# Stock numbers are passed to the model as `context` in this exact layout.
# The training data uses it, so the UI should build context with this function too.
STOCK_FIELDS = [
    ("name", "Company", "{}"),
    ("sector", "Sector", "{}"),
    ("roe", "Return on equity (5-yr avg)", "{:.0f}%"),
    ("debt_to_equity", "Debt to equity", "{:.2f}"),
    ("pe", "P/E ratio", "{:.1f}"),
    ("gross_margin", "Gross margin", "{:.0f}%"),
    ("earnings_growth", "Earnings growth (5-yr avg per year)", "{:.0f}%"),
    ("fcf_margin", "Free cash flow margin", "{:.0f}%"),
    ("notes", "Notes", "{}"),
]


def format_stock_context(stock):
    """Turn a dict of stock metrics into context text. Missing keys are skipped.

    Example:
        format_stock_context({"name": "Coca-Cola", "roe": 40, "debt_to_equity": 1.6, "pe": 24})
    """
    lines = []
    for key, label, fmt in STOCK_FIELDS:
        value = stock.get(key)
        if value is None or value == "":
            continue
        try:
            lines.append(f"{label}: {fmt.format(value)}")
        except (ValueError, TypeError):
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def format_input(entry):
    """Prompt for one dataset entry: {"instruction", "input", "output"}."""
    return format_prompt(entry["instruction"], entry.get("input", ""))


def extract_answer(generated_text, prompt):
    """Strip the prompt from the generated text and return only the answer."""
    answer = generated_text[len(prompt):]
    # Stop if the model starts writing a new question on its own
    for marker in (QUESTION_HEADER, CONTEXT_HEADER, ANSWER_HEADER, "<|endoftext|>"):
        cut = answer.find(marker)
        if cut != -1:
            answer = answer[:cut]
    return answer.strip()
