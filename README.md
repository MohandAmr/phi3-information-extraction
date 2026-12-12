# Phi-3 Information Extraction

Turns free-text job postings into clean, validated JSON using Microsoft's small **Phi-3-mini** language model running locally with Ollama — no paid API.

```text
"Pyramid Bank - Data Scientist. Location: New Cairo. Hybrid (3 days in office). Full-time role.
 You have 2+ years of experience with Python, Scikit-learn and SQL ..."
```

```json
{
  "job_title": "Data Scientist",
  "company": "Pyramid Bank",
  "location": "New Cairo",
  "employment_type": "full-time",
  "work_mode": "hybrid",
  "min_years_experience": 2,
  "skills": ["Python", "Scikit-learn", "SQL", "Flask", "FastAPI"]
}
```

## How it works

1. **Prompt** – instructions describing each field, optionally followed by worked examples (few-shot) from `data/train.jsonl`.
2. **Generate** – Phi-3 runs through Ollama in JSON mode at temperature 0.
3. **Parse** – the first `{...}` block is taken from the output, which handles code fences or extra sentences small models sometimes add.
4. **Validate** – a Pydantic schema checks types and allowed values, normalises variants (`"Full Time"` → `full-time`, `"on-site"` → `onsite`) and removes duplicate skills.
5. **Retry** – if parsing or validation fails, the error is sent back to the model once and it tries again.

## Evaluation

`data/test.jsonl` contains 8 hand-labelled postings that are never used as examples. `evaluate.py` runs the model in **zero-shot** and **few-shot** mode and reports:

- valid JSON rate,
- exact-match accuracy for each field (title, company, location, type, work mode, years),
- precision / recall / F1 for the skills list.

```bash
python evaluate.py
```

## Fine-tuning (optional, GPU)

`finetune/finetune_lora.py` fine-tunes Phi-3-mini with **LoRA** on posting → JSON pairs, computing the loss only on the JSON answer tokens. It runs on a free Google Colab T4 GPU:

```bash
pip install -r finetune/requirements.txt
python finetune/finetune_lora.py --train data/train.jsonl --epochs 3
```

With only a handful of examples, few-shot prompting is the practical choice; fine-tuning becomes worthwhile once there are a few hundred labelled postings and prompt length (and therefore speed) starts to matter.

## Run it

1. Install [Ollama](https://ollama.com) and pull the model:
   ```bash
   ollama pull phi3:mini
   ```
2. Install the Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Extract from a posting:
   ```bash
   python run.py --text "We are hiring a remote Python developer with 3 years of Django experience."
   ```

## Tests

```bash
python -m pytest
```

The tests use a scripted fake model, so they don't need Ollama. They cover JSON parsing of messy output, schema normalisation, the retry path, prompt construction, the metrics, and that every label in the dataset is valid.

## Structure

```
extractor/
  schema.py      Pydantic schema + normalisation
  extract.py     prompt, Ollama client, parsing, retry
  metrics.py     field accuracy and skills P/R/F1
data/            labelled train / test postings
evaluate.py      zero-shot vs few-shot comparison
run.py           command-line extraction
finetune/        LoRA fine-tuning script
tests/
```
