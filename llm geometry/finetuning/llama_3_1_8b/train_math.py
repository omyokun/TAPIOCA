#!/usr/bin/env python3
"""
Generic Math Fine-tuning Script
Works with any HuggingFace causal language model (Llama, Mistral, Qwen, Phi, etc.)

Usage:
    python finetune_math.py --model_name meta-llama/Llama-3.1-8B-Instruct --data_path ./data/merged_math_dataset.csv
    
    # For distributed training:
    torchrun --nproc_per_node=4 finetune_math.py --model_name meta-llama/Llama-3.1-8B-Instruct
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
from trl import SFTTrainer


# ============================================================================ #
#                              CONFIGURATION
# ============================================================================ #

@dataclass
class ModelConfig:
    """Model and training configuration"""
    # Model
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    output_dir: str = "./qwen_math_finetuned_model"
    
    # Data
    data_path: str = "./data/merged_math_dataset.csv"
    max_seq_length: int = 2048
    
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
    bf16: bool = True  # Use bf16 if available
    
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
    """Base class for prompt templates"""
    
    @staticmethod
    def get_system_prompt() -> str:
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
        # Handle NaN/None/float values
        if solution is None or (isinstance(solution, float) and pd.isna(solution)):
            solution = ""
        else:
            solution = str(solution).strip()
        
        if answer is None or (isinstance(answer, float) and pd.isna(answer)):
            answer = ""
        else:
            answer = str(answer).strip()
        
        # If answer is provided and not already in solution, append it
        if answer and "####" not in solution:
            solution = f"{solution}\n\n#### {answer}"
        
        return solution


class ChatTemplate:
    """Handles chat template formatting for different model architectures"""
    
    # Model-specific chat templates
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
        import json
        
        # First, try to read config.json if it's a local path
        config_path = os.path.join(model_name_or_path, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    config = json.load(f)
                
                # Check model_type field in config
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
                
                # Also check architectures field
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
        
        # Fallback: check the path/name string
        model_name_lower = model_name_or_path.lower()
        
        if "llama" in model_name_lower:
            return "llama"
        elif "mistral" in model_name_lower or "mixtral" in model_name_lower:
            return "mistral"
        elif "qwen" in model_name_lower:
            return "qwen"
        elif "phi" in model_name_lower:
            return "phi"
        elif "gemma" in model_name_lower:
            return "gemma"
        else:
            return "llama"  # Default to Llama format
    
    @classmethod
    def get_template(cls, model_name_or_path: str) -> Dict[str, str]:
        """Get chat template for model"""
        model_type = cls.detect_model_type(model_name_or_path)
        print(f"Detected model type: {model_type}")
        return cls.TEMPLATES.get(model_type, cls.TEMPLATES["llama"])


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


def get_device():
    """Get appropriate device for training"""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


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


# ============================================================================ #
#                           DATA PROCESSING
# ============================================================================ #

def load_and_prepare_data(
    data_path: str,
    tokenizer,
    model_name: str,
    max_length: int = 2048
) -> Dataset:
    """Load and prepare dataset for training"""
    
    print(f"\n{'='*60}")
    print("Loading and preparing data...")
    print(f"{'='*60}")
    
    # Load data
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples from {data_path}")
    
    # Clean data - drop rows where problem is empty/NaN
    original_len = len(df)
    df = df.dropna(subset=['problem'])
    df = df[df['problem'].str.strip() != '']
    print(f"After cleaning: {len(df)} samples (dropped {original_len - len(df)} empty/NaN rows)")
    
    # Check columns
    print(f"Columns: {df.columns.tolist()}")
    
    # Try to use tokenizer's chat template if available
    use_native_template = hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None
    
    if use_native_template:
        print("Using tokenizer's native chat template")
    else:
        print(f"Using custom chat template for {ChatTemplate.detect_model_type(model_name)}")
    
    def format_example(row) -> Dict[str, str]:
        """Format a single example"""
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
        
        # Format using prompt template
        system_prompt = PromptTemplate.get_system_prompt()
        user_content = PromptTemplate.format_problem(problem)
        assistant_content = PromptTemplate.format_solution(solution, answer)
        
        if use_native_template:
            # Use tokenizer's native template
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content}
            ]
            
            try:
                formatted_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
            except Exception:
                # Fallback: some models don't support system role
                messages = [
                    {"role": "user", "content": f"{system_prompt}\n\n{user_content}"},
                    {"role": "assistant", "content": assistant_content}
                ]
                formatted_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
        else:
            # Use custom template
            template = ChatTemplate.get_template(model_name)
            formatted_text = (
                f"{template['bos']}"
                f"{template['system_start']}{system_prompt}{template['system_end']}"
                f"{template['user_start']}{user_content}{template['user_end']}"
                f"{template['assistant_start']}{assistant_content}{template['assistant_end']}"
            )
        
        return {"text": formatted_text}
    
    # Process all examples
    train_data = []
    skipped = 0
    for idx, row in df.iterrows():
        # Skip rows with empty problem
        problem = row.get("problem", "")
        if pd.isna(problem) or str(problem).strip() == "":
            skipped += 1
            continue
            
        example = format_example(row)
        train_data.append(example)
        
        if len(train_data) == 1:
            print(f"\nSample formatted text (first 500 chars):")
            print("-" * 40)
            print(example["text"][:500] + "...")
            print("-" * 40)
    
    if skipped > 0:
        print(f"Skipped {skipped} rows with empty problems")
    
    dataset = Dataset.from_list(train_data)
    
    print(f"\nDataset created with {len(dataset)} samples")
    
    return dataset


# ============================================================================ #
#                              MODEL SETUP
# ============================================================================ #

def setup_tokenizer(model_name: str) -> AutoTokenizer:
    """Setup tokenizer with appropriate padding"""
    print(f"\nLoading tokenizer from {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # Setup padding token
    if tokenizer.pad_token is None:
        # Try common padding token options
        if hasattr(tokenizer, 'eos_token') and tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # For Llama 3, use the dedicated pad token
    if "llama-3" in model_name.lower() or "llama3" in model_name.lower():
        try:
            tokenizer.pad_token = '<|finetune_right_pad_id|>'
            tokenizer.pad_token_id = 128004
        except Exception:
            pass  # Use default if this fails
    
    tokenizer.padding_side = "right"
    
    print(f"  Pad token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print(f"  Padding side: {tokenizer.padding_side}")
    
    return tokenizer


def setup_model(config: ModelConfig, tokenizer: AutoTokenizer):
    """Setup model with quantization and LoRA"""
    
    print(f"\n{'='*60}")
    print(f"Loading model: {config.model_name}")
    print(f"{'='*60}")
    
    # Quantization config
    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)
    
    # Check if running in distributed mode
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    
    if is_distributed:
        print(f"Distributed mode: WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")
        # In distributed mode, don't use device_map or 4-bit quantization
        # as they are incompatible with DDP
        print("Note: 4-bit quantization disabled in distributed mode (incompatible with DDP)")
        
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=compute_dtype,
        )
        # Move to the correct device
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
    
    # Disable caching for training
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    
    # Resize embeddings if needed
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
    
    print(f"Model size: {get_model_size(model):.2f} GB")
    
    # Setup LoRA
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
    """Main training function"""
    
    print("\n" + "=" * 80)
    print("MATH FINE-TUNING SCRIPT")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Model: {config.model_name}")
    print(f"  Data: {config.data_path}")
    print(f"  Output: {config.output_dir}")
    print(f"  LoRA rank: {config.lora_r}")
    print(f"  Epochs: {config.num_train_epochs}")
    print(f"  Batch size: {config.per_device_train_batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size: {config.per_device_train_batch_size * config.gradient_accumulation_steps}")
    
    # Set seed
    set_seed(config.seed)
    
    # Setup tokenizer and model
    tokenizer = setup_tokenizer(config.model_name)
    model, peft_config = setup_model(config, tokenizer)
    
    # Load and prepare data
    train_dataset = load_and_prepare_data(
        config.data_path,
        tokenizer,
        config.model_name,
        config.max_seq_length
    )
    
    # Training arguments - use SFTConfig matching your original script
    from trl import SFTConfig
    
    # Check if distributed mode
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    
    # Disable gradient checkpointing in distributed mode (incompatible with DDP)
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
        
        # Gradient checkpointing - disabled in distributed mode
        gradient_checkpointing=use_gradient_checkpointing,
        
        # DDP settings
        ddp_find_unused_parameters=False if is_distributed else None,
        
        # Data handling
        dataloader_pin_memory=False,
        remove_unused_columns=True,
        dataloader_num_workers=4,
        dataloader_drop_last=True,
        group_by_length=False,
        
        # SFT specific - use max_length (not max_seq_length)
        dataset_text_field="text",
        max_length=config.max_seq_length,
        packing=config.packing,
    )
    
    # Create trainer - use processing_class (not tokenizer)
    print("\nInitializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    
    # Print trainable parameters
    print_trainable_params(trainer.model)
    
    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    trainer.train()
    
    # Save final model
    print("\nSaving model...")
    trainer.model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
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
    
    # Load base model
    print(f"Loading base model: {config.model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load and merge adapter
    print(f"Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    
    # Save merged model
    print(f"Saving merged model to: {merged_output}")
    model.save_pretrained(merged_output)
    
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
    parser = argparse.ArgumentParser(description="Fine-tune LLM for math problems")
    
    # Model
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
                       help="HuggingFace model name or path")
    parser.add_argument("--output_dir", type=str, default="./qwen_math_finetuned_model",
                       help="Output directory for trained model")
    
    # Data
    parser.add_argument("--data_path", type=str, default="./data/merged_math_dataset.csv",
                       help="Path to training data CSV")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                       help="Maximum sequence length")
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=64,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                       help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                       help="LoRA dropout")
    
    # Training
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=16,
                       help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    
    # Precision
    parser.add_argument("--use_4bit", action="store_true", default=True,
                       help="Use 4-bit quantization")
    parser.add_argument("--no_4bit", action="store_true",
                       help="Disable 4-bit quantization")
    parser.add_argument("--bf16", action="store_true", default=True,
                       help="Use bfloat16 precision")
    
    # Other
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--merge_after_training", action="store_true",
                       help="Merge LoRA adapter after training")
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()
    
    # Create config from args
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
        use_4bit=args.use_4bit and not args.no_4bit,
        bf16=args.bf16,
        seed=args.seed,
    )
    
    # Train
    trainer = train(config)
    
    # Optionally merge
    if args.merge_after_training:
        merge_and_save(config)
    
    print("\n✅ All done!")


if __name__ == "__main__":
    main()