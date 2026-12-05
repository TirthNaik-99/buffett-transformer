# Buffett Transformer

The chatbot model for our final project: a GPT transformer written by hand in PyTorch,
started from OpenAI's GPT-2 weights and finetuned to answer investing questions the way
Warren Buffett explains them in his shareholder letters.

> Educational project. The model's answers are not financial advice.

## Files

| File | What it does |
|---|---|
| `gpt_model.py` | The hand-coded transformer: multi-head causal attention, layer norm, GELU, feed-forward, transformer blocks, the GPT model, text generation, training loop, and GPT-2 weight loading. |
| `gpt_download.py` | Downloads OpenAI's GPT-2 weights. |
| `buffett_config.py` | The Buffett prompt template and model sizes, shared by training and chat. |
| `buffett_finetune.py` | Finetunes the model on our Buffett Q&A data and saves `buffett-gpt2-<size>.pth`. |
| `buffett_chat.py` | Loads the trained model. `answer(question, context)` is what the UI calls. |
| `buffett_ratios.py` | Buffett's 14 financial-statement rules of thumb from the course assignment, computed from yfinance for any ticker, plus the context text the chatbot reads. |
| `build_dataset.py` | Builds the full dataset: downloads Berkshire's letters and drafts Q&A pairs with the OpenAI API. |
| `data/buffett-sample.json` | 67 hand-written Q&A pairs on Buffett's core rules; also show the data format. |
| `update_dataset.py` | Updates an existing dataset with the newest hand-written pairs and stock-context format, no API needed. |
| `evaluate.py` | Scores a trained model on held-out questions and real companies (pass/fail per answer). |
| `tests/` | Check that the model, data pipeline, dataset builder, training and chat all run. |

## Data format

A JSON list. `input` is optional context: a stock's numbers or a passage from a letter.

```json
[
  {"instruction": "Would Buffett like this company?",
   "input": "Company A: ROE 28% for ten years, debt to equity 0.2, P/E 18.",
   "output": "This looks like the kind of business Buffett favors..."}
]
```

## Build the dataset

`build_dataset.py` downloads all 49 Berkshire documents (the shareholder letters 1977–2024
and the Owner's Manual), splits them into ~950 passages, and asks an OpenAI model to write
Q&A pairs from each one. It also writes ~240 pairs that explain each of Buffett's
financial ratios from the assignment, and ~400 pairs that judge made-up companies' ratios
in the same format the dashboard sends the chatbot. Weak pairs and duplicates are removed.
Expect 3,000–5,000 pairs in `data/buffett-data.json`.

```bash
pip install -r requirements.txt
read -s OPENAI_API_KEY && export OPENAI_API_KEY   # paste your key and press Enter; it is not shown
python build_dataset.py --dry-run          # downloads and counts; free
python build_dataset.py --limit-chunks 5   # small test, a few cents
python build_dataset.py                    # full run, about 20-40 minutes
```

- Use another model with `--model <name>`; the default is `gpt-4o-mini`.
- Results are cached in `data/raw/`. If the run stops, run it again and it picks up where it left off.
- Extra sources (partnership letters, meeting transcripts, essays): drop `.txt`, `.pdf` or
  `.html` files into `data/raw/extra/` and rerun.
- `python update_dataset.py` brings an existing `buffett-data.json` up to date (newest
  hand-written pairs, current stock-context format) without calling the API.
- Read a random sample of the output and delete bad pairs before training.
- Never commit your API key.

The compiled "All Berkshire Hathaway Letters" PDF from the course holds the same 1977–2020
letters the script already downloads, so it is not added (it would only duplicate pairs).

## Train in Google Colab

Easiest: open [colab_train.ipynb](https://colab.research.google.com/github/TirthNaik-99/buffett-transformer/blob/main/colab_train.ipynb) in Colab and run the cells top to bottom. Or by hand:

Runtime → Change runtime type → **T4 GPU**, then:

```python
!git clone https://github.com/TirthNaik-99/buffett-transformer.git
%cd buffett-transformer
!pip install -q tiktoken
# Upload data/buffett-data.json with the file sidebar, then:
!python buffett_finetune.py --data data/buffett-data.json --model 355M --epochs 1 --batch-size 2
```

- Outputs: `buffett-gpt2-355M.pth` (the model), `results/loss-plot.png`, and
  `results/test-responses.json` (the model's answers to held-out questions next to the real answers).
- Core-principle, ratio-guide and rule-based stock pairs are shown 3 times each in training and hand-written pairs 6 times
  (`--upsample 3`, the default), since they are only ~20% of the data.
  `--upsample 1` turns it off.
- Stop adding epochs when the validation loss in the plot starts going up.
- Out of GPU memory: add `--batch-size 2`, or use `--model 124M`. Keep `--max-length` at 768
  if you can; stock-ratio examples are about 600 tokens long.
- Colab deletes files when the session ends. Copy the `.pth` file to Google Drive.

## Train on Northeastern's Explorer cluster

An A100 trains in a fraction of the T4 time and fits GPT-2 774M. Setup steps are at the top of
`explorer_train.sbatch`. Then, from the repo folder on Explorer:

```bash
mkdir -p logs && sbatch explorer_train.sbatch          # MODEL=355M sbatch ... for the smaller model
```

Copy the resulting `buffett-gpt2-774M.pth` to `MyDrive/buffett-models/` and test it in Colab
(steps 6 and 6b, with the new file name). A 774M model is ~3 GB and runs fine on a T4.

The largest GPT-2 (1558M, "XL") needs an H200 to train:
`MODEL=1558M SAVE_HALF=1 sbatch --gres=gpu:h200:1 explorer_train.sbatch`. `SAVE_HALF` stores the
weights as 16-bit floats (~3 GB instead of ~6 GB); the model still loads and runs on a T4.

## Use the model (for the UI)

```python
from buffett_chat import answer
from buffett_ratios import analyze, ratio_table, ratios_to_context

answer("How should I react when the market falls?")

result = analyze("KO")             # downloads KO's statements from yfinance
result["statements"]["income"]     # also "balance" and "cashflow", for the dashboard
ratio_table(result)                # each ratio: value, Buffett's rule, pass/fail, logic
answer("Would Buffett invest in this company?", context=ratios_to_context(result))
```

Always build stock context with `ratios_to_context()`: the model was trained on that exact
format. The ratios follow the course assignment's formulas, with two fixes: growth is only
computed when last year's value was positive, and share buybacks in the cash flow statement
count as treasury stock (Apple, for example, cancels repurchased shares).

The model file is read from `buffett-gpt2-355M.pth`, or from the path in the
`BUFFETT_MODEL_PATH` environment variable. It runs on CPU too, just more slowly.

Terminal chat: `python buffett_chat.py --model-path buffett-gpt2-355M.pth`

## Score the model

```bash
python evaluate.py --model-path buffett-gpt2-355M.pth
```

12 reworded questions on Buffett's core views (the first sentence must take his side and
nothing may contradict him) and 6 real companies (the answer must give the right number of
rules passed and name every failed rule). None of the questions are in the training data.

## Check the code runs

```bash
pip install -r requirements.txt
python -m pytest tests -q
python buffett_finetune.py --test-mode   # tiny model, no download, about a minute on a laptop
```

## Credit

The transformer, the GPT-2 weight loading and the training loop are adapted from
Sebastian Raschka, *Build a Large Language Model (From Scratch)*,
https://github.com/rasbt/LLMs-from-scratch (Apache License 2.0, see `LICENSE.txt`).
Our additions: the Buffett dataset and prompt, answer-only loss masking, the shuffled
data split, the self-describing checkpoint, and the `answer()` interface for the UI.
