#!/usr/bin/env python3
"""
Generic Code Fine-tuning Script (CodeAlpaca-style)
Works with any HuggingFace causal language model (Llama, Mistral, Qwen, Phi, etc.)

Expected dataset columns: instruction, input (optional), output
Compatible with:
    - sahil2801/CodeAlpaca-20k
    - HuggingFaceH4/CodeAlpaca_20K
    - Any CSV/JSON with {instruction, input, output} fields

Usage:
    # Single GPU
    python finetune_code.py --model_name Qwen/Qwen2.5-7B-Instruct --data_path ./data/code_alpaca_20k.json

    # Distributed
    torchrun --nproc_per_node=2 finetune_code.py --model_name Qwen/Qwen2.5-7B-Instruct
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
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer


# ============================================================================ #
#                              CONFIGURATION
# ============================================================================ #

@dataclass
class ModelConfig:
    """Model and training configuration"""
    # Model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    output_dir: str = "./qwen_code_finetuned_model"

    # Data
    data_path: str = "./data/code_alpaca_20k.json"
    # If data_path is empty/None, will load `hf_dataset` from the Hub instead
    hf_dataset: Optional[str] = None  # e.g. "sahil2801/CodeAlpaca-20k"
    max_seq_length: int = 2048
    max_samples: Optional[int] = None  # If set, randomly subsample to this many rows

    # LoRA
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: str = "all-linear"

    # Quantization
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = False

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    optim: str = "paged_adamw_32bit"

    # Precision
    fp16: bool = False
    bf16: bool = True

    # Logging & Saving
    logging_steps: int = 25
    save_steps: int = 500
    save_total_limit: int = 3

    # Other
    seed: int = 42
    gradient_checkpointing: bool = True
    packing: bool = False


# ============================================================================ #
#                           PROMPT TEMPLATES
# ============================================================================ #

class PromptTemplate:
    """Prompt template tailored to code-instruction data (CodeAlpaca-style)."""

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
        """Combine `instruction` and (optional) `input` into a single user turn."""
        instruction = (instruction or "").strip()
        input_text = (input_text or "").strip()

        if input_text and input_text.lower() not in ("none", "nan", "null"):
            return f"{instruction}\n\nInput:\n{input_text}"
        return instruction

    @staticmethod
    def format_output(output: str) -> str:
        """Pass through the assistant output. Keep code blocks intact."""
        if output is None or (isinstance(output, float) and pd.isna(output)):
            return ""
        return str(output).strip()


class ChatTemplate:
    """Handles chat template formatting for different model architectures"""

    TEMPLATES = {
        "llama": {
            "bos": "<|begin_of_text|>",
            "system_start": "<|start_header_id|>system<|end_header_id|>\n\n",
            "system_end": "<|eot_id|>",
            "user_start": "<|start_header_id|>user<|end_header_id|>\n\n",
            "user_end": "<|eot_id|>",
            "assistant_start": "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "assistant_end": "<|eot_id|>",
        },
        "mistral": {
            "bos": "<s>",
            "system_start": "[INST] ",
            "system_end": "",
            "user_start": "",
            "user_end": " [/INST]",
            "assistant_start": "",
            "assistant_end": "</s>",
        },
        "qwen": {
            "bos": "",
            "system_start": "<|im_start|>system\n",
            "system_end": "<|im_end|>\n",
            "user_start": "<|im_start|>user\n",
            "user_end": "<|im_end|>\n",
            "assistant_start": "<|im_start|>assistant\n",
            "assistant_end": "<|im_end|>",
        },
        "phi": {
            "bos": "",
            "system_start": "<|system|>\n",
            "system_end": "<|end|>\n",
            "user_start": "<|user|>\n",
            "user_end": "<|end|>\n",
            "assistant_start": "<|assistant|>\n",
            "assistant_end": "<|end|>",
        },
        "gemma": {
            "bos": "<bos>",
            "system_start": "",
            "system_end": "",
            "user_start": "<start_of_turn>user\n",
            "user_end": "<end_of_turn>\n",
            "assistant_start": "<start_of_turn>model\n",
            "assistant_end": "<end_of_turn>",
        },
    }

    @classmethod
    def detect_model_type(cls, model_name_or_path: str) -> str:
        """Detect model type from name, path, or config.json"""
        config_path = os.path.join(model_name_or_path, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    config = json.load(f)

                model_type = config.get("model_type", "").lower()
                if "llama" in model_type:
                    return "llama"
                elif "mistral" in model_type or "mixtral" in model_type:
                    return "mistral"
                elif "qwen" in model_type:
                    return "qwen"
                elif "phi" in model_type:
                    return "phi"
                elif "gemma" in model_type:
                    return "gemma"

                architectures = config.get("architectures", [])
                arch_str = " ".join(architectures).lower()
                if "llama" in arch_str:
                    return "llama"
                elif "mistral" in arch_str or "mixtral" in arch_str:
                    return "mistral"
                elif "qwen" in arch_str:
                    return "qwen"
                elif "phi" in arch_str:
                    return "phi"
                elif "gemma" in arch_str:
                    return "gemma"
            except Exception as e:
                print(f"Warning: Could not read config.json: {e}")

        # Fallback: pattern match on the path/name string
        n = model_name_or_path.lower()
        if "llama" in n:
            return "llama"
        elif "mistral" in n or "mixtral" in n:
            return "mistral"
        elif "qwen" in n:
            return "qwen"
        elif "phi" in n:
            return "phi"
        elif "gemma" in n:
            return "gemma"
        return "llama"

    @classmethod
    def get_template(cls, model_name_or_path: str) -> Dict[str, str]:
        model_type = cls.detect_model_type(model_name_or_path)
        print(f"Detected model type: {model_type}")
        return cls.TEMPLATES.get(model_type, cls.TEMPLATES["llama"])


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
    print(f"Seed set to {seed}")


def get_device():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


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


# ============================================================================ #
#                           DATA PROCESSING
# ============================================================================ #

def _load_raw_dataframe(data_path: Optional[str], hf_dataset: Optional[str]) -> pd.DataFrame:
    """Load CodeAlpaca-style data from a local file or the HuggingFace Hub."""
    if data_path and os.path.exists(data_path):
        ext = os.path.splitext(data_path)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(data_path)
        elif ext in (".json", ".jsonl"):
            # Try JSON list first, then JSONL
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
        print(f"Loaded {len(df)} samples from {data_path}")
        return df

    if hf_dataset:
        print(f"Loading dataset from HuggingFace Hub: {hf_dataset}")
        ds = load_dataset(hf_dataset, split="train")
        df = ds.to_pandas()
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
    model_name: str,
    max_length: int = 2048,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load and prepare CodeAlpaca-style dataset for training."""

    print(f"\n{'='*60}")
    print("Loading and preparing data...")
    print(f"{'='*60}")

    df = _load_raw_dataframe(data_path, hf_dataset)
    print(f"Columns: {df.columns.tolist()}")

    # Normalize column names — CodeAlpaca variants use slightly different keys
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
        print(f"Renamed columns: {rename_map}")

    # Required columns
    if "instruction" not in df.columns or "output" not in df.columns:
        raise ValueError(
            f"Dataset must contain at least 'instruction' and 'output' columns. "
            f"Got: {df.columns.tolist()}"
        )
    if "input" not in df.columns:
        df["input"] = ""

    # Clean: drop rows with empty instruction or empty output
    original_len = len(df)
    df = df.dropna(subset=["instruction", "output"])
    df = df[df["instruction"].astype(str).str.strip() != ""]
    df = df[df["output"].astype(str).str.strip() != ""]
    print(f"After cleaning: {len(df)} samples (dropped {original_len - len(df)} empty/NaN rows)")

    # Optional subsampling for faster training / ablation runs
    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        print(f"Subsampled to {len(df)} rows (seed={seed})")

    # Use the tokenizer's native chat template if available
    use_native_template = (
        hasattr(tokenizer, "apply_chat_template")
        and tokenizer.chat_template is not None
    )
    if use_native_template:
        print("Using tokenizer's native chat template")
    else:
        print(f"Using custom chat template for {ChatTemplate.detect_model_type(model_name)}")

    def format_example(row) -> Dict[str, str]:
        instruction = "" if pd.isna(row.get("instruction", "")) else str(row.get("instruction", ""))
        input_text  = "" if pd.isna(row.get("input", ""))       else str(row.get("input", ""))
        output      = "" if pd.isna(row.get("output", ""))      else str(row.get("output", ""))

        system_prompt = PromptTemplate.get_system_prompt()
        user_content = PromptTemplate.format_instruction(instruction, input_text)
        assistant_content = PromptTemplate.format_output(output)

        if use_native_template:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
            try:
                formatted_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            except Exception:
                # Some templates don't accept a system role
                messages = [
                    {"role": "user", "content": f"{system_prompt}\n\n{user_content}"},
                    {"role": "assistant", "content": assistant_content},
                ]
                formatted_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
        else:
            template = ChatTemplate.get_template(model_name)
            formatted_text = (
                f"{template['bos']}"
                f"{template['system_start']}{system_prompt}{template['system_end']}"
                f"{template['user_start']}{user_content}{template['user_end']}"
                f"{template['assistant_start']}{assistant_content}{template['assistant_end']}"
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

        if len(train_data) == 1:
            print("\nSample formatted text (first 700 chars):")
            print("-" * 40)
            print(example["text"][:700] + ("..." if len(example["text"]) > 700 else ""))
            print("-" * 40)

    if skipped > 0:
        print(f"Skipped {skipped} rows with empty instruction/output")

    dataset = Dataset.from_list(train_data)
    print(f"\nDataset created with {len(dataset)} samples")

    # Length sanity check — code outputs can be long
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
                f"({pct:.1f}%) exceed max_seq_length={max_length} and will be truncated. "
                "Consider raising --max_seq_length."
            )

    return dataset


# ============================================================================ #
#                              MODEL SETUP
# ============================================================================ #

def setup_tokenizer(model_name: str) -> AutoTokenizer:
    print(f"\nLoading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        if hasattr(tokenizer, "eos_token") and tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    if "llama-3" in model_name.lower() or "llama3" in model_name.lower():
        try:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
            tokenizer.pad_token_id = 128004
        except Exception:
            pass

    tokenizer.padding_side = "right"
    print(f"  Pad token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print(f"  Padding side: {tokenizer.padding_side}")
    return tokenizer


def setup_model(config: ModelConfig, tokenizer: AutoTokenizer):
    print(f"\n{'='*60}")
    print(f"Loading model: {config.model_name}")
    print(f"{'='*60}")

    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    if is_distributed:
        print(f"Distributed mode: WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")
        print("Note: 4-bit quantization disabled in distributed mode (incompatible with DDP)")
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=compute_dtype,
        )
        device = torch.device(f"cuda:{local_rank}")
        model = model.to(device)
    else:
        print("Single-GPU mode - using device_map='auto' with 4-bit quantization")
        bnb_config = None
        if config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=config.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=config.use_nested_quant,
            )
            print("Using 4-bit quantization")

        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=compute_dtype if not config.use_4bit else None,
        )

    model.config.use_cache = False
    model.config.pretraining_tp = 1

    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    print(f"Model size: {get_model_size(model):.2f} GB")

    print(f"\nSetting up LoRA (r={config.lora_r}, alpha={config.lora_alpha})...")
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
    print("\n" + "=" * 80)
    print("CODE FINE-TUNING SCRIPT (CodeAlpaca-style)")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Model:                 {config.model_name}")
    print(f"  Data:                  {config.data_path}")
    print(f"  HF dataset (fallback): {config.hf_dataset}")
    print(f"  Output:                {config.output_dir}")
    print(f"  LoRA rank:             {config.lora_r}")
    print(f"  Epochs:                {config.num_train_epochs}")
    print(f"  Batch size:            {config.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size:  "
          f"{config.per_device_train_batch_size * config.gradient_accumulation_steps}")
    print(f"  Max seq length:        {config.max_seq_length}")
    print(f"  Max samples:           {config.max_samples if config.max_samples else 'all'}")

    set_seed(config.seed)

    tokenizer = setup_tokenizer(config.model_name)
    model, peft_config = setup_model(config, tokenizer)

    train_dataset = load_and_prepare_data(
        config.data_path,
        config.hf_dataset,
        tokenizer,
        config.model_name,
        config.max_seq_length,
        max_samples=config.max_samples,
        seed=config.seed,
    )

    from trl import SFTConfig

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    use_gradient_checkpointing = config.gradient_checkpointing and not is_distributed
    if is_distributed and config.gradient_checkpointing:
        print("WARNING: Gradient checkpointing disabled in distributed mode (incompatible with DDP)")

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

        gradient_checkpointing=use_gradient_checkpointing,
        ddp_find_unused_parameters=False if is_distributed else None,

        dataloader_pin_memory=False,
        remove_unused_columns=True,
        dataloader_num_workers=4,
        dataloader_drop_last=True,
        group_by_length=False,

        dataset_text_field="text",
        max_length=config.max_seq_length,
        packing=config.packing,
    )

    print("\nInitializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    print_trainable_params(trainer.model)

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    trainer.train()

    print("\nSaving model...")
    trainer.model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"Model saved to: {config.output_dir}")
    print(f"{'='*60}")
    return trainer


def merge_and_save(config: ModelConfig, adapter_path: str = None):
    from peft import PeftModel

    adapter_path = adapter_path or config.output_dir
    merged_output = f"{config.output_dir}_merged"

    print(f"\n{'='*60}")
    print("Merging LoRA adapter with base model...")
    print(f"{'='*60}")

    print(f"Loading base model: {config.model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()

    print(f"Saving merged model to: {merged_output}")
    model.save_pretrained(merged_output)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    tokenizer.save_pretrained(merged_output)

    print(f"\nMerged model saved to: {merged_output}")
    return merged_output


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune LLM on CodeAlpaca-style code data")

    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="HuggingFace model name or path")
    parser.add_argument("--output_dir", type=str, default="./qwen_code_finetuned_model",
                        help="Output directory for trained model")

    # Data
    parser.add_argument("--data_path", type=str, default="./data/code_alpaca_20k.json",
                        help="Path to training data file (json/jsonl/csv/parquet)")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HuggingFace dataset id to use if data_path is missing "
                             "(e.g., 'sahil2801/CodeAlpaca-20k')")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="If set, randomly subsample to this many rows (for faster training)")

    # LoRA
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")

    # Training
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")

    # Precision
    parser.add_argument("--use_4bit", action="store_true", default=True,
                        help="Use 4-bit quantization")
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit quantization")
    parser.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16 precision")

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--merge_after_training", action="store_true",
                        help="Merge LoRA adapter after training")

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
        use_4bit=args.use_4bit and not args.no_4bit,
        bf16=args.bf16,
        seed=args.seed,
    )

    trainer = train(config)

    if args.merge_after_training:
        merge_and_save(config)

    print("\nAll done!")


if __name__ == "__main__":
    main()