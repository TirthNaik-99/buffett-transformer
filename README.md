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
| `data/buffett-sample.json` | 24 example Q&A pairs, written for this project, that show the data format. Replace with the full dataset. |
| `tests/test_pipeline.py` | Checks that the model, data pipeline, training and chat all run. |

## Data format

A JSON list. `input` is optional context: a stock's numbers or a passage from a letter.

```json
[
  {"instruction": "Would Buffett like this company?",
   "input": "Company A: ROE 28% for ten years, debt to equity 0.2, P/E 18.",
   "output": "This looks like the kind of business Buffett favors..."}
]
```

Source material for the full dataset: the Berkshire Hathaway shareholder letters at
https://www.berkshirehathaway.com/letters/letters.html (1977–2003 are web pages,
2004 onward are PDFs). Aim for 500–2,000 pairs.

## Train in Google Colab

Runtime → Change runtime type → **T4 GPU**, then:

```python
!git clone https://github.com/TirthNaik-99/buffett-transformer.git
%cd buffett-transformer
!pip install -q tiktoken
# Upload data/buffett-data.json with the file sidebar, then:
!python buffett_finetune.py --data data/buffett-data.json --model 355M --epochs 3
```

- Outputs: `buffett-gpt2-355M.pth` (the model), `results/loss-plot.png`, and
  `results/test-responses.json` (the model's answers to held-out questions next to the real answers).
- Stop adding epochs when the validation loss in the plot starts going up.
- Out of GPU memory: add `--max-length 256` or `--batch-size 4`, or use `--model 124M`.
- Colab deletes files when the session ends. Copy the `.pth` file to Google Drive.

## Use the model (for the UI)

```python
from buffett_chat import answer

answer("How should I react when the market falls?")
answer("Would Buffett like this company?",
       context="Ticker: KO, ROE: 40%, Debt/Equity: 1.6, P/E: 24")
```

The model file is read from `buffett-gpt2-355M.pth`, or from the path in the
`BUFFETT_MODEL_PATH` environment variable. It runs on CPU too, just more slowly.

Terminal chat: `python buffett_chat.py --model-path buffett-gpt2-355M.pth`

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
