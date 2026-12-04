# Load the finetuned Buffett model and answer questions.
#
# For teammates building the UI (Streamlit etc.), this is the only file you need:
#
#     from buffett_chat import answer
#     reply = answer("Would Buffett buy a company with a lot of debt?")
#     reply = answer("Is this a good business?", context="Ticker: KO, P/E: 24, ROE: 40%, Debt/Equity: 1.6")
#
# `context` is optional: pass retrieved letter passages or a stock's numbers so the
# model answers from real data instead of guessing.
#
# Try it in a terminal:
#   python buffett_chat.py --model-path buffett-gpt2-355M.pth

import argparse
import os

import tiktoken
import torch

from buffett_config import EOS_TOKEN_ID, extract_answer, format_prompt
from gpt_model import GPTModel, generate, text_to_token_ids, token_ids_to_text

DEFAULT_MODEL_PATH = os.environ.get("BUFFETT_MODEL_PATH", "buffett-gpt2-355M.pth")


class BuffettBot:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, device=None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No model at {model_path}. Train one with buffett_finetune.py first, "
                "or set BUFFETT_MODEL_PATH to the .pth file."
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.config = checkpoint["config"]
        self.model = GPTModel(self.config)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = tiktoken.get_encoding("gpt2")

    # Low temperature: the model picks its most confident words, which keeps it from
    # copying the wrong number out of the context or inventing details. Raise it
    # (e.g. 0.7) for more varied, less careful answers.
    def answer(self, question, context="", max_new_tokens=200, temperature=0.3, top_k=20, seed=None):
        if not question or not question.strip():
            return ""
        if seed is not None:
            torch.manual_seed(seed)

        prompt = format_prompt(question, context)
        idx = text_to_token_ids(prompt, self.tokenizer)

        # Leave room for the answer: if the prompt is too long, keep the end of the
        # context (generate() would otherwise drop the start of the prompt).
        budget = self.config["context_length"] - max_new_tokens
        if idx.shape[1] > budget and context:
            keep = max(0, len(self.tokenizer.encode(context)) - (idx.shape[1] - budget))
            context = self.tokenizer.decode(self.tokenizer.encode(context)[-keep:]) if keep else ""
            prompt = format_prompt(question, context)
            idx = text_to_token_ids(prompt, self.tokenizer)

        token_ids = generate(
            model=self.model,
            idx=idx.to(self.device),
            max_new_tokens=max_new_tokens,
            context_size=self.config["context_length"],
            temperature=temperature,
            top_k=top_k,
            eos_id=EOS_TOKEN_ID,
        )
        return extract_answer(token_ids_to_text(token_ids, self.tokenizer), prompt)


_bot = None


def answer(question, context="", model_path=DEFAULT_MODEL_PATH, **kwargs):
    """Answer one question. Loads the model on the first call and reuses it after."""
    global _bot
    if _bot is None:
        _bot = BuffettBot(model_path)
    return _bot.answer(question, context, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with the Buffett model in a terminal")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--question", default=None, help="Answer one question and exit")
    parser.add_argument("--context", default="")
    args = parser.parse_args()

    bot = BuffettBot(args.model_path)
    if args.question:
        print(bot.answer(args.question, args.context))
    else:
        print("Ask a question (empty line to quit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            print("\nBuffett bot:", bot.answer(q))
