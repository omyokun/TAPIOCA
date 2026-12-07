#!/usr/bin/env python3
"""
Math Fine-tuning Script for gpt-oss-120b
Uses FSDP for multi-GPU training with LoRA on MoE architecture.

Key differences from standard fine-tuning:
- Uses Harmony chat format (handled by tokenizer.apply_chat_template)
- Target modules specific to gpt-oss MoE architecture
- Requires FSDP for distributed training (not DDP)
- No 4-bit quantization in distributed mode (uses bf16)

Usage:
    torchrun --nproc_per_node=2 finetune_gpt_oss.py \
        --model_name openai/gpt-oss-120b \
        --data_path ./data/merged_math_dataset.csv
"""

import os
import sys
import argparse
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# ============================================================================ #
#                              CONFIGURATION
# ============================================================================ #

@dataclass
class ModelConfig:
    """Model and training configuration for gpt-oss-120b"""
    # Model
    model_name: str = "openai/gpt-oss-120b"
    output_dir: str = "./gpt_oss_math_finetuned_model"
    
    # Data
    data_path: str = "./data/merged_math_dataset.csv"
    max_seq_length: int = 2048
    
    # LoRA - gpt-oss specific
    # Target attention + MoE router + expert projections
    lora_r: int = 16  # Lower rank for larger model (120B)
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Target modules for gpt-oss MoE architecture
    # Includes attention (q/k/v/o_proj) and MoE experts (gate_up_proj, down_proj)
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_up_proj", "down_proj",  # MoE expert layers
    ])
    
    # Precision - gpt-oss REQUIRES bf16 (MXFP4 natively)
    bf16: bool = True
    fp16: bool = False
    
    # Quantization - only in single-GPU mode
    use_4bit: bool = False  # Set True only for single GPU
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = True  # Double quant for 120B
    
    # Training - adjusted for 120B model
    num_train_epochs: int = 1  # 1 epoch is usually enough for large models
    per_device_train_batch_size: int = 1  # Small batch for 120B
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4  # Lower LR for large model
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_torch"  # paged_adamw_32bit is for 4-bit
    
    # Logging & Saving
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 2
    
    # Other
    seed: int = 42
    gradient_checkpointing: bool = True  # Critical for 120B memory
    packing: bool = False
    
    # FSDP settings for large model
    use_fsdp: bool = True
    fsdp_config: str = "full_shard auto_wrap"


# ============================================================================ #
#                           PROMPT TEMPLATES (Harmony format)
# ============================================================================ #

class PromptTemplate:
    """Prompt templates for math problems"""
    
    @staticmethod
    def get_system_prompt() -> str:
        # gpt-oss uses "developer" role for system-like instructions
        # but apply_chat_template handles this automatically
        return (
            "You are a mathematical problem-solving assistant. "
            "Solve the given math problem step by step with clear reasoning. "
            "Show all your work and calculations. "
            "At the end, provide your final answer after '####' in the format: #### [answer]"
        )
    
    @staticmethod
    def format_problem(problem: str) -> str:
        return f"Problem: {problem}\n\nSolve this step-by-step and provide the final answer after ####."
    
    @staticmethod
    def format_solution(solution, answer="") -> str:
        """Format solution, appending answer if provided separately"""
        if solution is None or (isinstance(solution, float) and pd.isna(solution)):
            solution = ""
        else:
            solution = str(solution).strip()
        
        if answer is None or (isinstance(answer, float) and pd.isna(answer)):
            answer = ""
        else:
            answer = str(answer).strip()
        
        if answer and "####" not in solution:
            solution = f"{solution}\n\n#### {answer}"
        
        return solution


# ============================================================================ #
#                              UTILITIES
# ============================================================================ #

def set_seed(seed: int = 42):
    """Set seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"✅ Seed set to {seed}")


def get_model_size(model, unit: str = "GB") -> float:
    """Calculate model size in memory"""
    total_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.nelement() * b.element_size() for b in model.buffers())
    
    divisors = {"MB": 1024**2, "GB": 1024**3}
    return total_bytes / divisors.get(unit, 1)


def print_trainable_params(model):
    """Print trainable parameters info"""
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
    """Check if this is the main process"""
    return int(os.environ.get("RANK", 0)) == 0


# ============================================================================ #
#                           DATA PROCESSING
# ============================================================================ #

def load_and_prepare_data(
    data_path: str,
    tokenizer,
    max_length: int = 2048
) -> Dataset:
    """Load and prepare dataset for training using Harmony format"""
    
    if is_main_process():
        print(f"\n{'='*60}")
        print("Loading and preparing data...")
        print(f"{'='*60}")
    
    # Load data
    df = pd.read_csv(data_path)
    if is_main_process():
        print(f"Loaded {len(df)} samples from {data_path}")
    
    # Clean data
    original_len = len(df)
    df = df.dropna(subset=['problem'])
    df = df[df['problem'].str.strip() != '']
    if is_main_process():
        print(f"After cleaning: {len(df)} samples (dropped {original_len - len(df)} empty/NaN rows)")
        print(f"Columns: {df.columns.tolist()}")
    
    # For gpt-oss, ALWAYS use the native chat template (Harmony format)
    if not (hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template):
        raise ValueError(
            "gpt-oss requires the Harmony chat template. "
            "Make sure you're using the official gpt-oss tokenizer."
        )
    
    if is_main_process():
        print("Using gpt-oss native Harmony chat template")
    
    def format_example(row) -> Dict[str, str]:
        """Format a single example using Harmony format"""
        problem = row.get("problem", "")
        solution = row.get("solution", "")
        answer = row.get("answer", "")
        
        # Handle NaN values
        if pd.isna(problem):
            problem = ""
        else:
            problem = str(problem)
        if pd.isna(solution):
            solution = ""
        if pd.isna(answer):
            answer = ""
        
        system_prompt = PromptTemplate.get_system_prompt()
        user_content = PromptTemplate.format_problem(problem)
        assistant_content = PromptTemplate.format_solution(solution, answer)
        
        # Use native Harmony template via apply_chat_template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
        
        try:
            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception as e:
            # Fallback: some gpt-oss versions need "developer" role for system
            messages = [
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content}
            ]
            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        
        return {"text": formatted_text}
    
    # Process all examples
    train_data = []
    skipped = 0
    for idx, row in df.iterrows():
        problem = row.get("problem", "")
        if pd.isna(problem) or str(problem).strip() == "":
            skipped += 1
            continue
        
        example = format_example(row)
        train_data.append(example)
        
        if len(train_data) == 1 and is_main_process():
            print(f"\nSample formatted text (first 800 chars):")
            print("-" * 40)
            print(example["text"][:800] + "...")
            print("-" * 40)
    
    if skipped > 0 and is_main_process():
        print(f"Skipped {skipped} rows with empty problems")
    
    dataset = Dataset.from_list(train_data)
    
    if is_main_process():
        print(f"\nDataset created with {len(dataset)} samples")
    
    return dataset


# ============================================================================ #
#                              MODEL SETUP
# ============================================================================ #

def setup_tokenizer(model_name: str) -> AutoTokenizer:
    """Setup tokenizer with appropriate padding"""
    if is_main_process():
        print(f"\nLoading tokenizer from {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    
    # Setup padding token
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
    """Setup gpt-oss model with LoRA (and optional quantization)"""
    
    if is_main_process():
        print(f"\n{'='*60}")
        print(f"Loading model: {config.model_name}")
        print(f"{'='*60}")
    
    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)
    
    # Check distributed mode
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    
    if is_distributed:
        if is_main_process():
            print(f"Distributed mode: WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")
            print("Using FSDP for gpt-oss-120b (required for this model size)")
            print("Loading in bfloat16 (no 4-bit quantization with FSDP)")
        
        # For FSDP: load in bf16, no quantization
        # Don't use device_map - FSDP handles sharding
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",  # FSDP-compatible
        )
    else:
        # Single GPU - can use 4-bit quantization for memory savings
        if is_main_process():
            print("Single-GPU mode")
        
        bnb_config = None
        if config.use_4bit:
            if is_main_process():
                print("Using 4-bit quantization for single GPU")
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
    
    # Disable caching for training
    model.config.use_cache = False
    
    # Resize embeddings if needed
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    if is_main_process():
        print(f"Model loaded. Size: {get_model_size(model):.2f} GB")
        print(f"\nSetting up LoRA (r={config.lora_r}, alpha={config.lora_alpha})...")
        print(f"Target modules: {config.target_modules}")
    
    # Setup LoRA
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
    """Main training function"""
    
    if is_main_process():
        print("\n" + "=" * 80)
        print("GPT-OSS-120B MATH FINE-TUNING")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Model:                 {config.model_name}")
        print(f"  Data:                  {config.data_path}")
        print(f"  Output:                {config.output_dir}")
        print(f"  LoRA rank:             {config.lora_r}")
        print(f"  LoRA alpha:            {config.lora_alpha}")
        print(f"  Epochs:                {config.num_train_epochs}")
        print(f"  Batch size/device:     {config.per_device_train_batch_size}")
        print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
        print(f"  Learning rate:         {config.learning_rate}")
        print(f"  Max seq length:        {config.max_seq_length}")
    
    # Set seed
    set_seed(config.seed)
    
    # Setup tokenizer and model
    tokenizer = setup_tokenizer(config.model_name)
    model, peft_config = setup_model(config, tokenizer)
    
    # Load and prepare data
    train_dataset = load_and_prepare_data(
        config.data_path,
        tokenizer,
        config.max_seq_length
    )
    
    # Check distributed mode
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    
    # FSDP configuration for gpt-oss-120b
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
        
        # Gradient checkpointing - essential for 120B
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if config.gradient_checkpointing else None,
        
        # Data handling
        dataloader_pin_memory=False,
        remove_unused_columns=True,
        dataloader_num_workers=2,
        dataloader_drop_last=True,
        group_by_length=False,
        
        # SFT specific
        dataset_text_field="text",
        max_length=config.max_seq_length,
        packing=config.packing,
        
        # FSDP
        **fsdp_kwargs,
    )
    
    # Create trainer
    if is_main_process():
        print("\nInitializing SFTTrainer...")
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    
    # Print trainable parameters
    if is_main_process():
        print_trainable_params(trainer.model)
    
    # Train
    if is_main_process():
        print("\n" + "=" * 60)
        print("Starting training...")
        print("=" * 60)
    
    trainer.train()
    
    # Save final model
    if is_main_process():
        print("\nSaving model...")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    if is_main_process():
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"Model saved to: {config.output_dir}")
        print(f"{'='*60}")
    
    return trainer


def merge_and_save(config: ModelConfig, adapter_path: str = None):
    """Merge LoRA adapter with base model and save"""
    from peft import PeftModel
    
    adapter_path = adapter_path or config.output_dir
    merged_output = f"{config.output_dir}_merged"
    
    print(f"\n{'='*60}")
    print("Merging LoRA adapter with base model...")
    print(f"{'='*60}")
    
    # Load base model in bf16
    print(f"Loading base model: {config.model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load and merge adapter
    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    
    # Save merged model
    print(f"Saving merged model to: {merged_output}")
    model.save_pretrained(merged_output, safe_serialization=True)
    
    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    tokenizer.save_pretrained(merged_output)
    
    print(f"\nMerged model saved to: {merged_output}")
    return merged_output


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Fine-tune gpt-oss-120b for math")
    
    # Model
    parser.add_argument("--model_name", type=str, default="openai/gpt-oss-120b")
    parser.add_argument("--output_dir", type=str, default="./gpt_oss_math_finetuned_model")
    
    # Data
    parser.add_argument("--data_path", type=str, default="./data/merged_math_dataset.csv")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    # Training
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    
    # Precision
    parser.add_argument("--use_4bit", action="store_true",
                       help="Use 4-bit quant (only for single GPU)")
    
    # Other
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge_after_training", action="store_true")
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()
    
    config = ModelConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        data_path=args.data_path,
        max_seq_length=args.max_seq_length,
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
    
    # Train
    trainer = train(config)
    
    # Merge (only on main process)
    if args.merge_after_training and is_main_process():
        merge_and_save(config)
    
    if is_main_process():
        print("\n✅ All done!")


if __name__ == "__main__":
    main()