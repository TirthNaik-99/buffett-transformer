# Finetune the hand-coded GPT (gpt_model.py) on Warren Buffett Q&A data.
#
# Based on the instruction-finetuning script from chapter 7 of
# Sebastian Raschka's "Build a Large Language Model (From Scratch)"
# (https://github.com/rasbt/LLMs-from-scratch, Apache License 2.0).
#
# Changes for this project: Buffett prompt template, our own dataset,
# loss only on the answer tokens, shuffled train/val/test split, and a
# checkpoint that stores its own model config so buffett_chat.py can load it.
#
# Usage (Colab, T4 GPU):
#   python buffett_finetune.py --data data/buffett-data.json --model 355M --epochs 3
# Quick check on a laptop (tiny model, no download):
#   python buffett_finetune.py --test-mode

import argparse
import json
import os
import random
import time
from functools import partial

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from buffett_config import (
    EOS_TOKEN_ID,
    TEST_CONFIG,
    extract_answer,
    format_input,
    model_config,
)
from gpt_model import (
    GPTModel,
    calc_loss_loader,
    generate,
    load_weights_into_gpt,
    text_to_token_ids,
    token_ids_to_text,
    train_model_simple,
)


class BuffettDataset(Dataset):
    """Tokenizes prompt + answer. Remembers the prompt length so the loss can skip it."""

    def __init__(self, data, tokenizer):
        self.items = []
        for entry in data:
            prompt_ids = tokenizer.encode(format_input(entry))
            answer_ids = tokenizer.encode(entry["output"].strip())
            self.items.append((prompt_ids + answer_ids, len(prompt_ids)))

    def __getitem__(self, index):
        return self.items[index]

    def __len__(self):
        return len(self.items)


def collate_fn(batch, pad_token_id=EOS_TOKEN_ID, ignore_index=-100,
               allowed_max_length=None, mask_prompt=True, device="cpu"):
    batch_max_length = max(len(ids) + 1 for ids, _ in batch)
    inputs_lst, targets_lst = [], []

    for ids, prompt_len in batch:
        # Append <|endoftext|> so the model learns where an answer stops, then pad
        padded = ids + [pad_token_id]
        padded += [pad_token_id] * (batch_max_length - len(padded))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        # Ignore padding in the loss, but keep the first <|endoftext|>
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze(-1)
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # Ignore the prompt in the loss: the model is graded only on its answer.
        # targets[j] is token j+1, so the first answer token is targets[prompt_len - 1].
        if mask_prompt:
            targets[:prompt_len - 1] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for i, entry in enumerate(data):
        if not entry.get("instruction") or not entry.get("output"):
            raise ValueError(f"Entry {i} in {path} needs 'instruction' and 'output'")
        entry.setdefault("input", "")
    return data


def split_data(data, seed=123):
    data = list(data)
    random.Random(seed).shuffle(data)
    n_train = int(len(data) * 0.85)
    n_test = max(1, int(len(data) * 0.10))
    return data[:n_train], data[n_train + n_test:], data[n_train:n_train + n_test]


# Pairs that teach Buffett's core rules (don't time the market, don't borrow to buy
# stocks, what each ratio means). They are a small part of the dataset, so the model
# sees extra copies of them during training to make sure it learns them.
# Rule-based stock summaries are included so stock answers follow their exact format
# (the right "N of M" count and every failed rule), not the looser made-up-profile answers.
UPSAMPLE_SOURCES = ("core principle", "ratio guide", "hand-written sample", "rule-based stock summary")


def upsample(train_data, times):
    """Repeat the core-rule pairs `times` times in total (training split only).

    Hand-written pairs, written to fix specific wrong answers, are repeated twice as often.
    (At the same 3x as the rest, v7 started taking the wrong side on margin and panics.)
    """
    if times <= 1:
        return list(train_data)
    data = list(train_data)
    for e in train_data:
        if e.get("source") in UPSAMPLE_SOURCES:
            copies = times * 2 if e.get("source") == "hand-written sample" else times
            data.extend([e] * (copies - 1))
    random.Random(7).shuffle(data)
    return data


def build_model(args, device):
    if args.test_mode:
        cfg = dict(TEST_CONFIG)
        model = GPTModel(cfg)
    else:
        from gpt_download import download_and_load_gpt2

        cfg = model_config(args.model)
        _, params = download_and_load_gpt2(model_size=args.model, models_dir="gpt2")
        model = GPTModel(cfg)
        load_weights_into_gpt(model, params)
    model.to(device)
    return model, cfg


def save_loss_plot(train_losses, val_losses, num_epochs, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping loss plot")
        return
    epochs = torch.linspace(0, num_epochs, len(train_losses))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label="Training loss")
    ax.plot(epochs, val_losses, linestyle="-.", label="Validation loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    print("Loss plot saved to", path)


def main(args):
    torch.manual_seed(args.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.test_mode:
        device = torch.device("cpu")
    print("Device:", device)

    data = load_data(args.data)
    train_data, val_data, test_data = split_data(data)
    if args.test_mode:
        train_data, val_data, test_data = train_data[:16], val_data[:4], test_data[:2]
    n_core = sum(1 for e in train_data if e.get("source") in UPSAMPLE_SOURCES)
    train_data = upsample(train_data, args.upsample)
    if n_core and args.upsample > 1:
        print(f"Core-rule pairs ({n_core}) shown {args.upsample}x in training")
    print(f"Examples - train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}")
    if len(train_data) < args.batch_size:
        raise ValueError(
            f"Only {len(train_data)} training examples but batch size is {args.batch_size}. "
            "Add more data or lower --batch-size."
        )

    tokenizer = tiktoken.get_encoding("gpt2")
    model, cfg = build_model(args, device)
    print("Model:", "tiny test model" if args.test_mode else f"GPT-2 {args.model}")

    max_len = min(args.max_length, cfg["context_length"])
    collate = partial(collate_fn, device=device, allowed_max_length=max_len,
                      mask_prompt=not args.no_mask_prompt)
    train_loader = DataLoader(BuffettDataset(train_data, tokenizer), batch_size=args.batch_size,
                              collate_fn=collate, shuffle=True, drop_last=True)
    val_loader = DataLoader(BuffettDataset(val_data, tokenizer), batch_size=args.batch_size,
                            collate_fn=collate, shuffle=False, drop_last=False)

    with torch.no_grad():
        print("Initial train loss:", calc_loss_loader(train_loader, model, device, num_batches=5))
        print("Initial val loss:  ", calc_loss_loader(val_loader, model, device, num_batches=5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    start = time.time()
    train_losses, val_losses, _ = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=args.eval_freq, eval_iter=5,
        start_context=format_input(val_data[0]) if val_data else format_input(train_data[0]),
        tokenizer=tokenizer,
    )
    print(f"Training took {(time.time() - start) / 60:.2f} minutes")

    os.makedirs(args.results_dir, exist_ok=True)
    if train_losses:
        save_loss_plot(train_losses, val_losses, args.epochs,
                       os.path.join(args.results_dir, "loss-plot.png"))

    # Answer some held-out test questions so you can compare them with the real answers
    # (generation is slow without a KV cache, so only the first --test-answers of them)
    model.eval()
    test_data = test_data[:args.test_answers]
    print(f"Answering {len(test_data)} test questions")
    for entry in test_data:
        prompt = format_input(entry)
        token_ids = generate(
            model=model,
            idx=text_to_token_ids(prompt, tokenizer).to(device),
            max_new_tokens=args.max_new_tokens,
            context_size=cfg["context_length"],
            eos_id=EOS_TOKEN_ID,
        )
        entry["model_response"] = extract_answer(token_ids_to_text(token_ids, tokenizer), prompt)
    responses_path = os.path.join(args.results_dir, "test-responses.json")
    with open(responses_path, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=2)
    print("Test answers saved to", responses_path)

    out = args.out or ("buffett-gpt-test.pth" if args.test_mode else f"buffett-gpt2-{args.model}.pth")
    state = model.state_dict()
    if args.save_half:  # loading copies these back into float32 weights
        state = {k: v.to(torch.float16) for k, v in state.items()}
    torch.save({"config": cfg, "state_dict": state}, out)
    print("Model saved to", out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Finetune the hand-coded GPT on Buffett Q&A data")
    p.add_argument("--data", default="data/buffett-sample.json", help="JSON list of instruction/input/output")
    p.add_argument("--model", default="355M", choices=["124M", "355M", "774M", "1558M"], help="GPT-2 size to start from")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=768,
                   help="Max tokens per example. Stock-ratio examples need ~600; lower it only if you run out of GPU memory")
    p.add_argument("--max-new-tokens", type=int, default=200, help="Answer length for the test answers")
    p.add_argument("--eval-freq", type=int, default=50, help="Print train/val loss every N steps")
    p.add_argument("--test-answers", type=int, default=30, help="How many test questions to answer at the end")
    p.add_argument("--train-seed", type=int, default=123,
                   help="Seed for batch order and dropout (the train/val/test split stays fixed)")
    p.add_argument("--upsample", type=int, default=3,
                   help="Show core-principle and ratio-guide pairs this many times, hand-written pairs twice that (1 = off)")
    p.add_argument("--no-mask-prompt", action="store_true", help="Also train on the prompt tokens (book default)")
    p.add_argument("--save-half", action="store_true",
                   help="Save the weights as 16-bit floats: half the file size, loads the same way")
    p.add_argument("--out", default=None, help="Where to save the model (.pth)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--test-mode", action="store_true", help="Tiny model on CPU, no download; checks the code runs")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
