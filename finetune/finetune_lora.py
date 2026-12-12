"""LoRA fine-tuning of Phi-3-mini on (posting -> JSON) pairs.

Needs a CUDA GPU (a free Google Colab T4 is enough) and:
    pip install -r finetune/requirements.txt

    python finetune/finetune_lora.py --train data/train.jsonl --epochs 3

LoRA trains small adapter matrices (here ~0.1-1% of the weights) instead of the
whole model, so it fits on a single consumer GPU. The loss is computed only on
the JSON answer tokens, not on the instructions and posting text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extractor.extract import build_prompt  # noqa: E402

BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"


class PostingDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int = 1024):
        self.items = []
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt(row["text"])}],
                tokenize=False, add_generation_prompt=True,
            )
            answer = json.dumps(row["label"], ensure_ascii=False) + tokenizer.eos_token
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[:max_len]
            labels = ([-100] * len(p_ids) + a_ids)[:max_len]  # -100 = ignored by the loss
            self.items.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--output", default="finetune/phi3-jobposting-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    with open(args.train, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["qkv_proj", "o_proj"],  # Phi-3 attention projections
    ))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            logging_steps=5, save_strategy="no", report_to=[],
            fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        ),
        train_dataset=PostingDataset(rows, tokenizer),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
