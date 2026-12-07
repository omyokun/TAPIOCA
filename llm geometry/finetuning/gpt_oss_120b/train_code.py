#!/usr/bin/env python3
"""
Code Fine-tuning Script for gpt-oss-120b (CodeAlpaca-style data).

Combines:
  - gpt-oss-120b infrastructure (FSDP, MoE LoRA targets, Harmony chat template,
    multi-node bf16 training, gradient checkpointing) from the math fine-tune
  - CodeAlpaca-style data handling (instruction/input/output columns) from the
    generic code fine-tune

Usage (multi-node via torchrun):
    torchrun --nproc_per_node=2 train_gptoss_code.py \
        --model_name /path/to/gpt-oss-120b \
        --data_path /path/to/code_alpaca_20k.json
"""

import os
import sys
import json
import argparse
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# ============================================================================ #
#                              CONFIGURATION
# ============================================================================ #

@dataclass
class ModelConfig:
    """Model and training configuration for gpt-oss-120b on code data."""
    # Model
    model_name: str = os.environ.get('TAPIOCA_GPTOSS_BASE', './models/gpt-oss-120b')
    output_dir: str = "./gpt_oss_code_finetuned_model"

    # Data
    data_path: str = "./data/code_alpaca_20k.json"
    hf_dataset: Optional[str] = None  # fallback if data_path missing
    max_seq_length: int = 2048
    max_samples: Optional[int] = None

    # LoRA — gpt-oss MoE target modules
    lora_r: int = 16  # smaller rank for 120B
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention
        "gate_up_proj", "down_proj",              # MoE experts
    ])

    # Precision — gpt-oss requires bf16 (MXFP4 native)
    bf16: bool = True
    fp16: bool = False

    # Quantization — only meaningful for single-GPU; FSDP path forces it off
    use_4bit: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = True

    # Training — tuned for one-epoch CodeAlpaca-20k pass
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_torch"

    # Logging & saving
    logging_steps: int = 5
    save_steps: int = 50  # ~78 steps total at 5k samples; save mid-run + final
    save_total_limit: int = 2

    # Other
    seed: int = 42
    gradient_checkpointing: bool = True
    packing: bool = False

    # FSDP
    use_fsdp: bool = True
    fsdp_config: str = "full_shard auto_wrap"


# ============================================================================ #
#                           PROMPT TEMPLATES
# ============================================================================ #

class PromptTemplate:
    """Code-instruction prompts (CodeAlpaca-style)."""

    @staticmethod
    def get_system_prompt() -> str:
        return (
            "You are an expert programming assistant. "
            "Given a coding instruction (and optional input), produce a correct, "
            "well-structured solution. When code is required, return the code "
            "inside a fenced block using the appropriate language tag. "
            "Be concise and avoid unnecessary commentary."
        )

    @staticmethod
    def format_instruction(instruction: str, input_text: str = "") -> str:
        instruction = (instruction or "").strip()
        input_text = (input_text or "").strip()
        if input_text and input_text.lower() not in ("none", "nan", "null"):
            return f"{instruction}\n\nInput:\n{input_text}"
        return instruction

    @staticmethod
    def format_output(output: str) -> str:
        if output is None or (isinstance(output, float) and pd.isna(output)):
            return ""
        return str(output).strip()


# ============================================================================ #
#                              UTILITIES
# ============================================================================ #

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    if is_main_process():
        print(f"Seed set to {seed}")


def get_model_size(model, unit: str = "GB") -> float:
    total_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.nelement() * b.element_size() for b in model.buffers())
    divisors = {"MB": 1024**2, "GB": 1024**3}
    return total_bytes / divisors.get(unit, 1)


def print_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*50}")
    print("Model Parameters:")
    print(f"{'='*50}")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Trainable %:          {100 * trainable_params / total_params:.2f}%")
    print(f"{'='*50}\n")


def is_main_process():
    return int(os.environ.get("RANK", 0)) == 0


# ============================================================================ #
#                           DATA PROCESSING
# ============================================================================ #

def _load_raw_dataframe(data_path: Optional[str], hf_dataset: Optional[str]) -> pd.DataFrame:
    """Load CodeAlpaca-style data from a local file or HF Hub."""
    if data_path and os.path.exists(data_path):
        ext = os.path.splitext(data_path)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(data_path)
        elif ext in (".json", ".jsonl"):
            try:
                with open(data_path, "r") as f:
                    data = json.load(f)
                df = pd.DataFrame(data)
            except json.JSONDecodeError:
                df = pd.read_json(data_path, lines=True)
        elif ext == ".parquet":
            df = pd.read_parquet(data_path)
        else:
            raise ValueError(f"Unsupported data file extension: {ext}")
        if is_main_process():
            print(f"Loaded {len(df)} samples from {data_path}")
        return df

    if hf_dataset:
        if is_main_process():
            print(f"Loading dataset from HuggingFace Hub: {hf_dataset}")
        ds = load_dataset(hf_dataset, split="train")
        df = ds.to_pandas()
        if is_main_process():
            print(f"Loaded {len(df)} samples from {hf_dataset}")
        return df

    raise FileNotFoundError(
        f"Could not find data. data_path={data_path!r} does not exist, "
        f"and hf_dataset={hf_dataset!r} was not provided."
    )


def load_and_prepare_data(
    data_path: Optional[str],
    hf_dataset: Optional[str],
    tokenizer,
    max_length: int = 2048,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load CodeAlpaca-style data, format with Harmony chat template."""

    if is_main_process():
        print(f"\n{'='*60}")
        print("Loading and preparing data...")
        print(f"{'='*60}")

    df = _load_raw_dataframe(data_path, hf_dataset)
    if is_main_process():
        print(f"Columns: {df.columns.tolist()}")

    # Normalize column names (CodeAlpaca variants use slightly different keys)
    rename_map = {}
    cols_lower = {c.lower(): c for c in df.columns}
    for canonical, aliases in {
        "instruction": ["instruction", "prompt", "question"],
        "input":       ["input", "context", "input_text"],
        "output":      ["output", "response", "completion", "answer", "solution"],
    }.items():
        for a in aliases:
            if a in cols_lower and cols_lower[a] != canonical:
                rename_map[cols_lower[a]] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
        if is_main_process():
            print(f"Renamed columns: {rename_map}")

    # Required columns
    if "instruction" not in df.columns or "output" not in df.columns:
        raise ValueError(
            f"Dataset must have 'instruction' and 'output' columns. "
            f"Got: {df.columns.tolist()}"
        )
    if "input" not in df.columns:
        df["input"] = ""

    # Clean
    original_len = len(df)
    df = df.dropna(subset=["instruction", "output"])
    df = df[df["instruction"].astype(str).str.strip() != ""]
    df = df[df["output"].astype(str).str.strip() != ""]
    if is_main_process():
        print(f"After cleaning: {len(df)} samples (dropped {original_len - len(df)})")

    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        if is_main_process():
            print(f"Subsampled to {len(df)} rows (seed={seed})")

    # gpt-oss requires Harmony chat template
    if not (hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template):
        raise ValueError(
            "gpt-oss requires the Harmony chat template. "
            "Make sure you're using the official gpt-oss tokenizer."
        )
    if is_main_process():
        print("Using gpt-oss native Harmony chat template")

    def format_example(row) -> Dict[str, str]:
        instruction = "" if pd.isna(row.get("instruction", "")) else str(row.get("instruction", ""))
        input_text  = "" if pd.isna(row.get("input", ""))       else str(row.get("input", ""))
        output      = "" if pd.isna(row.get("output", ""))      else str(row.get("output", ""))

        system_prompt = PromptTemplate.get_system_prompt()
        user_content = PromptTemplate.format_instruction(instruction, input_text)
        assistant_content = PromptTemplate.format_output(output)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
        try:
            formatted_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
        except Exception:
            # Some gpt-oss versions need "developer" role for system
            messages = [
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
            formatted_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )

        return {"text": formatted_text}

    train_data = []
    skipped = 0
    for idx, row in df.iterrows():
        instruction = row.get("instruction", "")
        output = row.get("output", "")
        if (
            pd.isna(instruction) or str(instruction).strip() == ""
            or pd.isna(output) or str(output).strip() == ""
        ):
            skipped += 1
            continue

        example = format_example(row)
        train_data.append(example)

        if len(train_data) == 1 and is_main_process():
            print(f"\nSample formatted text (first 800 chars):")
            print("-" * 40)
            print(example["text"][:800] + ("..." if len(example["text"]) > 800 else ""))
            print("-" * 40)

    if skipped > 0 and is_main_process():
        print(f"Skipped {skipped} rows with empty instruction/output")

    dataset = Dataset.from_list(train_data)
    if is_main_process():
        print(f"\nDataset created with {len(dataset)} samples")

        # Token length sanity check — code outputs vary wildly
        sample_lengths = []
        for i in range(min(200, len(dataset))):
            sample_lengths.append(len(tokenizer(dataset[i]["text"])["input_ids"]))
        if sample_lengths:
            sample_lengths = np.array(sample_lengths)
            print(
                f"Token-length stats over {len(sample_lengths)} samples: "
                f"mean={sample_lengths.mean():.0f}, "
                f"p50={np.percentile(sample_lengths, 50):.0f}, "
                f"p95={np.percentile(sample_lengths, 95):.0f}, "
                f"max={sample_lengths.max()}"
            )
            n_truncated = int((sample_lengths > max_length).sum())
            if n_truncated > 0:
                pct = 100 * n_truncated / len(sample_lengths)
                print(
                    f"WARNING: {n_truncated}/{len(sample_lengths)} sampled examples "
                    f"({pct:.1f}%) exceed max_seq_length={max_length}. "
                    "Consider raising --max_seq_length if pct is high."
                )

    return dataset


# ============================================================================ #
#                              MODEL SETUP
# ============================================================================ #

def setup_tokenizer(model_name: str) -> AutoTokenizer:
    if is_main_process():
        print(f"\nLoading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    if is_main_process():
        print(f"  Pad token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
        print(f"  EOS token: {tokenizer.eos_token} (id: {tokenizer.eos_token_id})")
        print(f"  Padding side: {tokenizer.padding_side}")
        print(f"  Has chat template: {tokenizer.chat_template is not None}")
    return tokenizer


def setup_model(config: ModelConfig, tokenizer: AutoTokenizer):
    if is_main_process():
        print(f"\n{'='*60}")
        print(f"Loading model: {config.model_name}")
        print(f"{'='*60}")

    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    if is_distributed:
        if is_main_process():
            print(f"Distributed mode: WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")
            print("Using FSDP for gpt-oss-120b (required for this model size)")
            print("Loading in bfloat16 (no 4-bit quantization with FSDP)")

        # FSDP: load in bf16, no quantization, no device_map
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
    else:
        if is_main_process():
            print("Single-GPU mode")
        bnb_config = None
        if config.use_4bit:
            if is_main_process():
                print("Using 4-bit quantization")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=config.use_nested_quant,
            )
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=compute_dtype if not config.use_4bit else None,
            attn_implementation="eager",
        )
        if config.use_4bit:
            model = prepare_model_for_kbit_training(model)

    model.config.use_cache = False

    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    if is_main_process():
        print(f"Model loaded. Size: {get_model_size(model):.2f} GB")
        print(f"\nSetting up LoRA (r={config.lora_r}, alpha={config.lora_alpha})...")
        print(f"Target modules: {config.target_modules}")

    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return model, peft_config


# ============================================================================ #
#                              TRAINING
# ============================================================================ #

def train(config: ModelConfig):
    if is_main_process():
        print("\n" + "=" * 80)
        print("GPT-OSS-120B CODE FINE-TUNING (CodeAlpaca-style)")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Model:                 {config.model_name}")
        print(f"  Data:                  {config.data_path}")
        print(f"  HF dataset (fallback): {config.hf_dataset}")
        print(f"  Output:                {config.output_dir}")
        print(f"  LoRA rank:             {config.lora_r}")
        print(f"  LoRA alpha:            {config.lora_alpha}")
        print(f"  Epochs:                {config.num_train_epochs}")
        print(f"  Batch size/device:     {config.per_device_train_batch_size}")
        print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
        print(f"  Learning rate:         {config.learning_rate}")
        print(f"  Max seq length:        {config.max_seq_length}")
        print(f"  Max samples:           {config.max_samples if config.max_samples else 'all'}")

    set_seed(config.seed)

    tokenizer = setup_tokenizer(config.model_name)
    model, peft_config = setup_model(config, tokenizer)

    train_dataset = load_and_prepare_data(
        data_path=config.data_path,
        hf_dataset=config.hf_dataset,
        tokenizer=tokenizer,
        max_length=config.max_seq_length,
        max_samples=config.max_samples,
        seed=config.seed,
    )

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    fsdp_kwargs = {}
    if is_distributed and config.use_fsdp:
        fsdp_kwargs = {
            "fsdp": "full_shard auto_wrap",
            "fsdp_config": {
                "min_num_params": 0,
                "xla": False,
                "xla_fsdp_grad_ckpt": False,
                "fsdp_transformer_layer_cls_to_wrap": ["GptOssDecoderLayer"],
            },
        }
        if is_main_process():
            print("Using FSDP with full_shard auto_wrap")

    training_args = SFTConfig(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        optim=config.optim,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        max_grad_norm=config.max_grad_norm,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        report_to="tensorboard",

        # Gradient checkpointing — essential for 120B
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if config.gradient_checkpointing else None,

        dataloader_pin_memory=False,
        remove_unused_columns=True,
        dataloader_num_workers=2,
        dataloader_drop_last=True,
        group_by_length=False,

        dataset_text_field="text",
        max_length=config.max_seq_length,
        packing=config.packing,

        **fsdp_kwargs,
    )

    if is_main_process():
        print("\nInitializing SFTTrainer...")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    if is_main_process():
        print_trainable_params(trainer.model)
        print("\n" + "=" * 60)
        print("Starting training...")
        print("=" * 60)

    trainer.train()

    if is_main_process():
        print("\nSaving model...")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    if is_main_process():
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"Adapter saved to: {config.output_dir}")
        print(f"{'='*60}")
    return trainer


def merge_and_save(config: ModelConfig, adapter_path: str = None):
    """Merge LoRA adapter with base model and save (run on main process only)."""
    from peft import PeftModel

    adapter_path = adapter_path or config.output_dir
    merged_output = f"{config.output_dir}_merged"

    print(f"\n{'='*60}")
    print("Merging LoRA adapter with base model...")
    print(f"{'='*60}")

    print(f"Loading base model: {config.model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()

    print(f"Saving merged model to: {merged_output}")
    model.save_pretrained(merged_output, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    tokenizer.save_pretrained(merged_output)

    print(f"\nMerged model saved to: {merged_output}")
    return merged_output


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune gpt-oss-120b on CodeAlpaca-style data")

    parser.add_argument("--model_name", type=str, default=os.environ.get('TAPIOCA_GPTOSS_BASE', './models/gpt-oss-120b'))
    parser.add_argument("--output_dir", type=str, default="./gpt_oss_code_finetuned_model")

    parser.add_argument("--data_path", type=str, default="./data/code_alpaca_20k.json")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HF Hub dataset id, used if data_path is missing")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="If set, randomly subsample to this many rows")

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)

    parser.add_argument("--use_4bit", action="store_true",
                        help="Use 4-bit quant (only for single GPU)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge_after_training", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    config = ModelConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        data_path=args.data_path,
        hf_dataset=args.hf_dataset,
        max_seq_length=args.max_seq_length,
        max_samples=args.max_samples,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        use_4bit=args.use_4bit,
        seed=args.seed,
    )

    trainer = train(config)

    if args.merge_after_training and is_main_process():
        merge_and_save(config)

    if is_main_process():
        print("\nAll done!")


if __name__ == "__main__":
    main()