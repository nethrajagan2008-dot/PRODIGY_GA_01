# PRODIGY_GA_01 — Text Generation with GPT-2

Fine-tunes a pretrained GPT-2 model on a custom text dataset (`data/dataset.txt`) and generates continuations from prompts using sampling (`temperature=0.8`, `top_k=50`, `top_p=0.95`, `repetition_penalty=1.15`).

## Files
- `train_gpt2.py` — Fine-tunes `gpt2` using Hugging Face `Trainer` and saves to `gpt2-finetuned/`.
- `generate.py` — Loads `gpt2-finetuned/` and generates text from a prompt.
- `data/dataset.txt` — Training corpus.
- `outputs/generated_output.txt` — Saved sample generations from the fine-tuned model.
- `requirements.txt` — Python dependencies.

## Usage
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_gpt2.py
.\.venv\Scripts\python.exe generate.py
```

> Note: `gpt2-finetuned/` (model weights, ~500 MB) is excluded via `.gitignore`; re-run `train_gpt2.py` to regenerate it locally.
