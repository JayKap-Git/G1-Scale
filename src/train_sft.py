from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from transformers.data.data_collator import _torch_collate_batch


class CustomDataCollatorForLanguageModeling(DataCollatorForLanguageModeling):
    """Custom collator that properly handles labels with variable lengths."""
    
    def torch_call(self, examples):
        # Separate labels from other features
        labels = [ex.pop("labels") for ex in examples]
        
        # Pad the other features (input_ids, attention_mask, etc.)
        batch = self.tokenizer.pad(
            examples,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        
        # Pad labels separately to match input_ids length
        labels_padded = []
        max_len = batch["input_ids"].shape[1]
        for label in labels:
            if len(label) < max_len:
                label = label + [-100] * (max_len - len(label))
            elif len(label) > max_len:
                label = label[:max_len]
            labels_padded.append(label)
        
        batch["labels"] = torch.tensor(labels_padded, dtype=torch.long)
        return batch


@dataclass
class SFTConfig:
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir: Path = Path("checkpoints/sft_v3")
    train_path: Path = Path("data/sft_traces.jsonl")
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5  # Lower LR for more stable training
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_seq_length: int = 512
    save_steps: int = 200
    logging_steps: int = 20
    mps: bool = True


def train(cfg: SFTConfig) -> None:
    dataset = load_dataset("json", data_files=str(cfg.train_path))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize with proper label masking (no padding yet - collator will handle it)
    def tokenize_with_labels(examples):
        # Tokenize full conversations
        texts = [tokenizer.apply_chat_template(msgs, tokenize=False) for msgs in examples["messages"]]
        full_tokenized = tokenizer(texts, truncation=True, max_length=cfg.max_seq_length)
        
        # Tokenize prompts only to find where assistant response starts
        prompt_texts = [
            tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            for msgs in examples["messages"]
        ]
        prompt_tokenized = tokenizer(prompt_texts, truncation=True, max_length=cfg.max_seq_length)
        
        # Create labels: mask prompt tokens, keep assistant response tokens
        # Labels must match input_ids length exactly for each example
        labels = []
        for i in range(len(texts)):
            prompt_len = len(prompt_tokenized["input_ids"][i])
            full_input_ids = full_tokenized["input_ids"][i]
            full_len = len(full_input_ids)
            
            # Create label: mask prompt, keep assistant
            # Ensure label length exactly matches input_ids length
            if prompt_len <= full_len:
                label = [-100] * prompt_len + full_input_ids[prompt_len:]
            else:
                # This shouldn't happen, but handle it safely
                label = [-100] * full_len
            
            # Ensure exact length match (should already be correct, but double-check)
            if len(label) != full_len:
                if len(label) < full_len:
                    label.extend([-100] * (full_len - len(label)))
                else:
                    label = label[:full_len]
            
            labels.append(label)
        
        # Convert BatchEncoding to dict and add labels
        result = dict(full_tokenized)
        result["labels"] = labels
        return result
    
    tokenized_ds = dataset.map(
        tokenize_with_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.float16 if cfg.mps else torch.float32,
        device_map="mps" if cfg.mps else "auto",
    )

    # Use custom collator that handles variable-length labels properly
    collator = CustomDataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm=False,
        pad_to_multiple_of=8,  # For efficiency
    )
    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=2,  # Keep only last 2 checkpoints
        fp16=not cfg.mps,  # MPS currently prefers fp32
        bf16=False,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,  # MPS doesn't support pin_memory
        max_grad_norm=1.0,  # Gradient clipping to prevent explosion
        logging_first_step=True,  # Log first step to catch issues early
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))


def cli() -> None:
    parser = argparse.ArgumentParser(description="Run SFT on tool-call traces for TinyLLaMA.")
    parser.add_argument("--train-path", type=Path, default=SFTConfig.train_path)
    parser.add_argument("--output-dir", type=Path, default=SFTConfig.output_dir)
    parser.add_argument("--model-name", type=str, default=SFTConfig.model_name)
    parser.add_argument("--epochs", type=int, default=SFTConfig.num_train_epochs)
    parser.add_argument("--batch", type=int, default=SFTConfig.per_device_train_batch_size)
    parser.add_argument("--grad-accum", type=int, default=SFTConfig.gradient_accumulation_steps)
    parser.add_argument("--lr", type=float, default=SFTConfig.learning_rate)
    parser.add_argument("--max-len", type=int, default=SFTConfig.max_seq_length)
    parser.add_argument("--mps", action="store_true", help="Use MPS/Metal if available.")
    args = parser.parse_args()

    cfg = SFTConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        train_path=args.train_path,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_seq_length=args.max_len,
        mps=args.mps,
    )
    train(cfg)


if __name__ == "__main__":
    cli()

