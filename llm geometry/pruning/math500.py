#!/usr/bin/env python3
"""
TALE (Layer Dropping) Script for MATH500 - FAST VERSION
Uses native model.generate() with KV caching for 10-50x speedup.

Instead of wrapping the model, we directly modify the layers list,
preserving all HuggingFace optimizations including KV cache.
"""

import os
import re
import json
import argparse
import time
import datetime
from typing import Optional, Set, List, Dict, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# ============================================================================ #
#                         DISTRIBUTED SETUP
# ============================================================================ #

def setup_distributed():
    """Initialize distributed training if available."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        # Increase NCCL timeout to 30 minutes (default is 10 minutes)
        os.environ['NCCL_TIMEOUT'] = '1800'
        os.environ['TORCH_NCCL_BLOCKING_WAIT'] = '1'
        
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(minutes=30))
        torch.cuda.set_device(local_rank)
        
        return rank, world_size, local_rank, True
    else:
        return 0, 1, 0, False


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def print_rank0(msg: str, rank: int):
    if is_main_process(rank):
        print(msg)


# ============================================================================ #
#                     ANSWER EXTRACTION
# ============================================================================ #

class MathAnswerExtractor:
    """Robust answer extractor for MATH problems."""
    
    @staticmethod
    def extract_boxed_answer(text: str) -> Optional[str]:
        if not text:
            return None
        
        boxed_pattern = r'\\boxed\s*\{'
        matches = list(re.finditer(boxed_pattern, text))
        
        if matches:
            last_match = matches[-1]
            start_idx = last_match.end()
            
            brace_count = 1
            idx = start_idx
            while idx < len(text) and brace_count > 0:
                if text[idx] == '{':
                    brace_count += 1
                elif text[idx] == '}':
                    brace_count -= 1
                idx += 1
            
            if brace_count == 0:
                return text[start_idx:idx-1].strip()
        
        simple_patterns = [
            r'\\boxed\{([^{}]+)\}',
            r'boxed\{([^{}]+)\}',
        ]
        for pattern in simple_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1].strip()
        
        return None
    
    @staticmethod
    def extract_final_answer(text: str) -> Optional[str]:
        """Extract answer - prioritize \\boxed{} format (used in MATH500)."""
        if not text:
            return None
        
        # First try \boxed{} format (this is what MATH500 uses)
        answer = MathAnswerExtractor.extract_boxed_answer(text)
        if answer:
            return answer
        
        # Fallback to #### format
        hash_pattern = r'####\s*(.+?)(?:\n|$)'
        matches = re.findall(hash_pattern, text)
        if matches:
            return matches[-1].strip()
        
        return None
    
    @staticmethod
    def normalize_answer(answer: str) -> str:
        if not answer:
            return ""
        
        answer = answer.strip()
        answer = re.sub(r'^\$+|\$+$', '', answer)
        answer = ' '.join(answer.split())
        
        replacements = [
            (r'\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)'),
            (r'\\dfrac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'(\1)/(\2)'),
            (r'\\sqrt\s*\{([^{}]+)\}', r'sqrt(\1)'),
            (r'\\pi', 'pi'),
            (r'\\infty', 'inf'),
            (r'\\cdot', '*'),
            (r'\\times', '*'),
            (r'\\text\s*\{([^{}]+)\}', r'\1'),
            (r'\\left\s*[\(\[\{]', '('),
            (r'\\right\s*[\)\]\}]', ')'),
        ]
        
        for pattern, replacement in replacements:
            answer = re.sub(pattern, replacement, answer)
        
        answer = re.sub(r'\\([a-zA-Z]+)', r'\1', answer)
        return answer.lower().strip()
    
    @staticmethod
    def compare_answers(predicted: str, ground_truth: str) -> bool:
        if not predicted or not ground_truth:
            return False
        
        pred_norm = MathAnswerExtractor.normalize_answer(predicted)
        gt_norm = MathAnswerExtractor.normalize_answer(ground_truth)
        
        if pred_norm == gt_norm:
            return True
        
        try:
            pred_num = MathAnswerExtractor._parse_number(pred_norm)
            gt_num = MathAnswerExtractor._parse_number(gt_norm)
            if pred_num is not None and gt_num is not None:
                return abs(pred_num - gt_num) < 1e-6
        except:
            pass
        
        return pred_norm.replace(' ', '') == gt_norm.replace(' ', '')
    
    @staticmethod
    def _parse_number(s: str) -> Optional[float]:
        s = s.strip()
        s = re.sub(r'^[=:\s]+|[=:\s]+$', '', s)
        
        frac_match = re.match(r'^\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?$', s.replace(' ', ''))
        if frac_match:
            num, denom = float(frac_match.group(1)), float(frac_match.group(2))
            if denom != 0:
                return num / denom
        
        try:
            return float(s)
        except:
            return None


# ============================================================================ #
#                    LAYER DROPPING (DIRECT MODIFICATION)
# ============================================================================ #

def create_layer_dropped_model(base_model, delete_indices: Set[int], device, original_layers=None):
    """
    Create a model with specific layers removed by modifying the layers list IN-PLACE.
    Returns the original layers so they can be restored later.
    
    This is MUCH faster than deep copying because:
    - No 8B parameter copy
    - Just pointer manipulation
    """
    # Get the layers module list
    if hasattr(base_model, 'model') and hasattr(base_model.model, 'layers'):
        current_layers = base_model.model.layers
    else:
        raise ValueError("Model architecture not supported")
    
    # Save original layers if not provided (for restoration later)
    if original_layers is None:
        original_layers = list(current_layers)
    
    # Create new layers list without the deleted indices
    new_layers = nn.ModuleList([
        layer for i, layer in enumerate(original_layers)
        if i not in delete_indices
    ])
    
    # Replace the layers IN-PLACE (no copy!)
    base_model.model.layers = new_layers
    
    # Update config
    base_model.config.num_hidden_layers = len(new_layers)
    
    return base_model, original_layers


def restore_model_layers(base_model, original_layers):
    """Restore the original layers after testing."""
    base_model.model.layers = nn.ModuleList(original_layers)
    base_model.config.num_hidden_layers = len(original_layers)


# ============================================================================ #
#                              EVALUATION
# ============================================================================ #

class MATH500Evaluator:
    """Fast evaluator using native model.generate() with KV caching."""
    
    def __init__(
        self,
        tokenizer,
        device: torch.device,
        max_new_tokens: int = 2048,  # Full length for complex math
    ):
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
    
    def create_prompt(self, problem: str) -> str:
        """Create prompt for the model - matches the evaluation script that gave 90% accuracy."""
        system_prompt = (
            "You are a mathematical problem-solving assistant. "
            "Solve the given math problem step by step with clear reasoning. "
            "Show all your work and calculations. "
            "At the end, provide your final answer in \\boxed{} format."
        )
        
        user_content = f"Problem: {problem}\n\nSolve this step-by-step and put your final answer in \\boxed{{}}."
        
        if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except:
                pass
        
        return f"System: {system_prompt}\n\nUser: {user_content}\n\nAssistant:"
    
    def evaluate_subset(
        self,
        model: nn.Module,
        data: List[Dict],
        model_name: str = "Model",
        show_progress: bool = True,
    ) -> Tuple[int, int, List[Dict]]:
        """Evaluate model using native generate() - FAST with KV caching."""
        correct = 0
        total = 0
        results = []
        
        iterator = tqdm(data, desc=f"Evaluating {model_name}") if show_progress else data
        
        for item in iterator:
            problem = item['problem']
            ground_truth = item['solution']
            gt_answer = MathAnswerExtractor.extract_final_answer(ground_truth)
            
            # Create prompt and tokenize
            prompt = self.create_prompt(problem)
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=2048
            ).to(self.device)
            
            # Use native generate() - FAST with KV caching!
            # Matches eval script settings exactly
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,  # Greedy decoding for reproducibility
                    temperature=None,  # Explicitly None for greedy
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    # use_cache=True is default, no need to specify
                )
            
            # Decode only generated tokens
            generated_tokens = outputs[0, inputs.input_ids.shape[1]:]
            prediction = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Extract and compare answers
            pred_answer = MathAnswerExtractor.extract_final_answer(prediction)
            is_correct = MathAnswerExtractor.compare_answers(pred_answer, gt_answer)
            
            if is_correct:
                correct += 1
            total += 1
            
            results.append({
                'problem': problem[:100],
                'gt_answer': gt_answer,
                'pred_answer': pred_answer,
                'is_correct': is_correct,
            })
        
        return correct, total, results


# ============================================================================ #
#                         DATA LOADING AND DISTRIBUTION
# ============================================================================ #

def load_math500_data(num_samples: int = 400, seed: int = 42) -> List[Dict]:
    """Load MATH500 dataset."""
    print(f"Loading MATH500 dataset...")
    
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    data = [{"problem": item["problem"], "solution": item["solution"]} for item in dataset]
    
    # Match eval script's sampling method exactly
    if num_samples < len(data):
        import random
        random.seed(seed)
        data = random.sample(data, num_samples)
    
    print(f"Loaded {len(data)} samples")
    return data


def distribute_data(data: List[Dict], rank: int, world_size: int) -> List[Dict]:
    """Distribute data evenly across processes."""
    n = len(data)
    per_rank = n // world_size
    remainder = n % world_size
    
    if rank < remainder:
        start = rank * (per_rank + 1)
        end = start + per_rank + 1
    else:
        start = rank * per_rank + remainder
        end = start + per_rank
    
    return data[start:end]


def gather_results(local_correct: int, local_total: int, rank: int, local_rank: int, world_size: int, is_distributed: bool):
    """Gather results from all processes."""
    if not is_distributed or world_size == 1:
        return local_correct, local_total
    
    # Synchronize all ranks before collective operation
    dist.barrier()
    
    # Use local_rank for device (not global rank!)
    correct_tensor = torch.tensor([local_correct], dtype=torch.long, device=f'cuda:{local_rank}')
    total_tensor = torch.tensor([local_total], dtype=torch.long, device=f'cuda:{local_rank}')
    
    dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
    
    return correct_tensor.item(), total_tensor.item()


# ============================================================================ #
#                         TALE ALGORITHM
# ============================================================================ #

def evaluate_model_distributed(
    base_model,
    tokenizer,
    data: List[Dict],
    delete_indices: Set[int],
    rank: int,
    world_size: int,
    local_rank: int,
    is_distributed: bool,
    model_name: str = "Model",
    original_layers = None,
) -> Tuple[float, list]:
    """Evaluate model with specific layers dropped. Returns (accuracy, original_layers)."""
    
    device = torch.device(f"cuda:{local_rank}")
    
    # Modify layers in-place (no copying!)
    if delete_indices:
        base_model, original_layers = create_layer_dropped_model(
            base_model, delete_indices, device, original_layers
        )
    
    # Get local data subset
    local_data = distribute_data(data, rank, world_size)
    
    # Evaluate
    evaluator = MATH500Evaluator(tokenizer, device)
    local_correct, local_total, _ = evaluator.evaluate_subset(
        base_model,
        local_data,
        model_name=f"{model_name} (rank {rank})",
        show_progress=is_main_process(rank),
    )
    
    # Gather results
    total_correct, total_count = gather_results(
        local_correct, local_total, rank, local_rank, world_size, is_distributed
    )
    
    # Restore original layers if we modified them
    if delete_indices and original_layers:
        restore_model_layers(base_model, original_layers)
    
    torch.cuda.empty_cache()
    
    return total_correct / total_count if total_count > 0 else 0, original_layers


def greedy_layer_dropping(
    model_path: str,
    base_model_path: str,
    data: List[Dict],
    rank: int,
    world_size: int,
    local_rank: int,
    is_distributed: bool,
    threshold_drop: float = 0.08,
    skip_baseline: bool = False,
    baseline_accuracy: float = None,
) -> Tuple[Set[int], Dict, float]:
    """Greedy algorithm to find best layers to drop."""
    
    device = torch.device(f"cuda:{local_rank}")
    
    print_rank0(f"\nLoading model from: {model_path}", rank)
    print_rank0(f"Loading tokenizer from: {base_model_path}", rank)
    
    # Load tokenizer from BASE model (has chat template!)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model once
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()
    
    original_layer_count = len(base_model.model.layers)
    print_rank0(f"Model has {original_layer_count} layers", rank)
    
    if is_distributed:
        dist.barrier(device_ids=[local_rank])
    
    # Baseline evaluation (or skip if pre-computed)
    # Store original layers for restoration
    original_layers = list(base_model.model.layers)
    
    if skip_baseline and baseline_accuracy is not None:
        print_rank0("\n" + "="*60, rank)
        print_rank0("SKIPPING baseline evaluation (using pre-computed value)", rank)
        print_rank0("="*60, rank)
        print_rank0(f"Baseline accuracy: {baseline_accuracy:.4f} (pre-computed)", rank)
    else:
        print_rank0("\n" + "="*60, rank)
        print_rank0("Getting baseline accuracy (full model)...", rank)
        print_rank0("="*60, rank)
        
        baseline_start = time.time()
        baseline_accuracy, _ = evaluate_model_distributed(
            base_model, tokenizer, data, set(),
            rank, world_size, local_rank, is_distributed,
            model_name="Baseline",
            original_layers=original_layers
        )
        baseline_time = time.time() - baseline_start
        
        print_rank0(f"Baseline accuracy: {baseline_accuracy:.4f}", rank)
        print_rank0(f"Baseline time: {baseline_time:.2f}s ({baseline_time/len(data)*world_size:.2f}s per sample)", rank)
    
    threshold_accuracy = baseline_accuracy - threshold_drop
    print_rank0(f"Threshold: {threshold_accuracy:.4f} (baseline - {threshold_drop*100:.1f}%)", rank)
    
    # Greedy search
    permanently_dropped = set()
    available_layers = set(range(3, original_layer_count))
    iteration = 1
    all_results = {}
    
    print_rank0("\n" + "="*80, rank)
    print_rank0("STARTING GREEDY LAYER DROPPING", rank)
    print_rank0("="*80, rank)
    
    while True:
        print_rank0(f"\n{'='*20} ITERATION {iteration} {'='*20}", rank)
        print_rank0(f"Dropped so far: {sorted(permanently_dropped) if permanently_dropped else 'None'}", rank)
        
        testable = available_layers - permanently_dropped
        if not testable:
            print_rank0("No more layers to test.", rank)
            break
        
        print_rank0(f"Testing {len(testable)} configurations...", rank)
        
        iteration_results = {}
        
        for layer_to_test in sorted(testable):
            current_drop = permanently_dropped.union({layer_to_test})
            
            if is_distributed:
                dist.barrier(device_ids=[local_rank])
            
            accuracy, _ = evaluate_model_distributed(
                base_model, tokenizer, data, current_drop,
                rank, world_size, local_rank, is_distributed,
                model_name=f"Drop-L{layer_to_test}",
                original_layers=original_layers
            )
            
            iteration_results[layer_to_test] = accuracy
            print_rank0(f"  Layer {layer_to_test:2d}: accuracy = {accuracy:.4f}", rank)
        
        # Find best
        best_layer, best_accuracy = max(iteration_results.items(), key=lambda x: x[1])
        
        print_rank0(f"\nBest: layer {best_layer} (accuracy: {best_accuracy:.4f})", rank)
        
        if best_accuracy >= threshold_accuracy:
            print_rank0(f"✅ Above threshold, adding layer {best_layer} to drop list", rank)
            permanently_dropped.add(best_layer)
            all_results[f"Iteration_{iteration}"] = {
                'best_layer': best_layer,
                'best_accuracy': best_accuracy,
                'all_results': dict(iteration_results),
                'dropped_so_far': list(sorted(permanently_dropped))
            }
            iteration += 1
        else:
            print_rank0(f"❌ Below threshold, stopping", rank)
            break
    
    # Final summary
    print_rank0(f"\n{'='*80}", rank)
    print_rank0("FINAL RESULTS", rank)
    print_rank0(f"{'='*80}", rank)
    print_rank0(f"Baseline: {baseline_accuracy:.4f}", rank)
    print_rank0(f"Dropped layers: {sorted(permanently_dropped)}", rank)
    print_rank0(f"Compression: {len(permanently_dropped)}/{original_layer_count} ({len(permanently_dropped)/original_layer_count*100:.1f}%)", rank)
    
    del base_model
    torch.cuda.empty_cache()
    
    return permanently_dropped, all_results, baseline_accuracy


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="TALE Layer Dropping - FAST")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, 
                        default=os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct'),
                        help="Path to base model (for tokenizer with chat template)")
    parser.add_argument("--num_samples", type=int, default=400)
    parser.add_argument("--threshold_drop", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_path", type=str, default="./tale_results.json")
    parser.add_argument("--skip_baseline", action="store_true",
                        help="Skip baseline evaluation (use with --baseline_accuracy)")
    parser.add_argument("--baseline_accuracy", type=float, default=None,
                        help="Pre-computed baseline accuracy (use with --skip_baseline)")
    
    args = parser.parse_args()
    
    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    # Setup distributed
    rank, world_size, local_rank, is_distributed = setup_distributed()
    
    print_rank0("\n" + "="*80, rank)
    print_rank0("TALE LAYER DROPPING - FAST VERSION", rank)
    print_rank0("="*80, rank)
    print_rank0(f"Model: {args.model_path}", rank)
    print_rank0(f"Base model (tokenizer): {args.base_model_path}", rank)
    print_rank0(f"Samples: {args.num_samples}", rank)
    print_rank0(f"GPUs: {world_size}", rank)
    print_rank0(f"Samples per GPU: ~{args.num_samples // world_size}", rank)
    
    # Load data
    data = load_math500_data(args.num_samples, args.seed)
    
    # Run TALE
    dropped_layers, iteration_results, baseline_acc = greedy_layer_dropping(
        model_path=args.model_path,
        base_model_path=args.base_model_path,
        data=data,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        is_distributed=is_distributed,
        threshold_drop=args.threshold_drop,
        skip_baseline=args.skip_baseline,
        baseline_accuracy=args.baseline_accuracy,
    )
    
    # Save results
    if is_main_process(rank):
        results = {
            'model_path': args.model_path,
            'num_samples': args.num_samples,
            'threshold_drop': args.threshold_drop,
            'seed': args.seed,
            'baseline_accuracy': baseline_acc,
            'dropped_layers': list(sorted(dropped_layers)),
            'num_layers_dropped': len(dropped_layers),
            'iteration_results': iteration_results,
        }
        
        with open(args.output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {args.output_path}")
    
    cleanup_distributed()
    print_rank0("\n✅ TALE completed!", rank)


if __name__ == "__main__":
    main()