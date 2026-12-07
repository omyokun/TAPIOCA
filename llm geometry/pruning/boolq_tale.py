#!/usr/bin/env python3
"""
TALE (Layer Dropping) for Llama 3.1 8B fine-tuned on math, evaluated on BoolQ.
Uses lm-eval-harness for evaluation.
"""

import os

# Cache and offline mode
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import json
import time
import argparse
from typing import Set, Dict, Tuple, Optional, List

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
except ImportError:
    raise ImportError("lm_eval not found. Install with: pip install lm_eval")


# ============================================================================ #
#                         LAYER MODIFICATION
# ============================================================================ #

def find_layers(model):
    """Find the transformer layers, return (layers_list, parent_obj, attr_name)."""
    candidate_paths = [
        ("model.model.layers", "model.model", "layers"),
        ("base_model.model.model.layers", "base_model.model.model", "layers"),
        ("model.layers", "model", "layers"),
    ]
    
    for full_path, parent_path, attr in candidate_paths:
        try:
            obj = model
            for p in parent_path.split('.'):
                obj = getattr(obj, p)
            layers = getattr(obj, attr)
            if hasattr(layers, '__len__') and len(layers) > 0:
                return layers, obj, attr
        except AttributeError:
            continue
    
    raise ValueError(f"Could not find layers. Model type: {type(model).__name__}")


def modify_model_layers(model, delete_indices: Set[int], original_layers=None):
    """Modify model layers in-place (no deep copy)."""
    layers, parent, attr = find_layers(model)
    
    if original_layers is None:
        original_layers = list(layers)
    
    new_layers = nn.ModuleList([
        layer for i, layer in enumerate(original_layers)
        if i not in delete_indices
    ])
    
    # CRITICAL: Update layer_idx on each remaining layer to match new position
    # This is required because Llama's KV cache uses self.layer_idx to index
    for new_idx, layer in enumerate(new_layers):
        # Update on the layer itself
        if hasattr(layer, 'layer_idx'):
            layer.layer_idx = new_idx
        # Update on the self_attn module
        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):
            layer.self_attn.layer_idx = new_idx
    
    setattr(parent, attr, new_layers)
    
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(new_layers)
    
    return original_layers


def restore_model_layers(model, original_layers):
    """Restore the original layers and reset their layer_idx."""
    layers, parent, attr = find_layers(model)
    
    # Restore original layer_idx on each layer
    for orig_idx, layer in enumerate(original_layers):
        if hasattr(layer, 'layer_idx'):
            layer.layer_idx = orig_idx
        if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):
            layer.self_attn.layer_idx = orig_idx
    
    setattr(parent, attr, nn.ModuleList(original_layers))
    
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(original_layers)


# ============================================================================ #
#                         LM-EVAL EVALUATION
# ============================================================================ #

def evaluate_with_lmeval(
    model,
    tokenizer,
    task_name: str = "boolq",
    num_fewshot: int = 0,
    limit: Optional[int] = 300,
    batch_size: int = 8,
) -> Tuple[float, float]:
    """Evaluate model using lm-eval."""
    lm = HFLM(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        batch_size=batch_size,
    )
    
    start_time = time.time()
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=[task_name],
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
    )
    eval_time = time.time() - start_time
    
    accuracy = extract_accuracy(results, task_name)
    return accuracy, eval_time


def extract_accuracy(results: Dict, task_name: str) -> float:
    """Extract accuracy from lm-eval results."""
    try:
        if 'results' in results:
            task_results = results['results'].get(task_name, {})
        else:
            task_results = results.get(task_name, {})
        
        possible_keys = [
            'acc,none', 'acc', 'acc_norm,none', 'acc_norm',
            'accuracy', 'accuracy,none'
        ]
        
        for key in possible_keys:
            if key in task_results:
                return task_results[key]
        
        print(f"Warning: Could not find accuracy. Available keys: {list(task_results.keys())}")
        return 0.0
    except Exception as e:
        print(f"Error extracting accuracy: {e}")
        return 0.0


# ============================================================================ #
#                         TALE ALGORITHM
# ============================================================================ #

def greedy_layer_dropping(
    model_path: str,
    tokenizer_path: str,
    task_name: str = "boolq",
    num_fewshot: int = 0,
    limit: Optional[int] = 300,
    threshold_drop: float = 0.08,
    skip_first_n_layers: int = 3,
    skip_last_n_layers: int = 1,
    batch_size: int = 8,
    skip_baseline: bool = False,
    baseline_accuracy: float = None,
) -> Tuple[Set[int], Dict, float]:
    """Greedy algorithm to find best layers to drop."""
    
    print(f"\nLoading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Check GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs available: {num_gpus}")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    
    print(f"\nLoading model from: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model loaded successfully!")
    
    # Find layers
    layers, parent, attr = find_layers(model)
    original_layer_count = len(layers)
    original_layers = list(layers)
    
    print(f"Model has {original_layer_count} layers")
    print(f"Skipping first {skip_first_n_layers} and last {skip_last_n_layers} layers")
    
    available_layers = set(range(skip_first_n_layers, original_layer_count - skip_last_n_layers))
    print(f"Testable layers: {sorted(available_layers)}")
    
    # Baseline evaluation
    if skip_baseline and baseline_accuracy is not None:
        print("\n" + "="*60)
        print("SKIPPING baseline evaluation (using pre-computed value)")
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("Getting baseline accuracy (full model)...")
        print("="*60)
        
        baseline_accuracy, baseline_time = evaluate_with_lmeval(
            model, tokenizer, task_name, num_fewshot, limit, batch_size
        )
        
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print(f"Baseline time: {baseline_time:.2f}s")
    
    threshold_accuracy = baseline_accuracy - threshold_drop
    print(f"Threshold: {threshold_accuracy:.4f} (baseline - {threshold_drop*100:.1f}%)")
    
    # Greedy search
    permanently_dropped = set()
    iteration = 1
    all_results = {}
    
    print("\n" + "="*80)
    print("STARTING GREEDY LAYER DROPPING")
    print("="*80)
    
    while True:
        print(f"\n{'='*20} ITERATION {iteration} {'='*20}")
        print(f"Dropped so far: {sorted(permanently_dropped) if permanently_dropped else 'None'}")
        
        testable = available_layers - permanently_dropped
        if not testable:
            print("No more layers to test.")
            break
        
        print(f"Testing {len(testable)} layer configurations...")
        
        iteration_results = {}
        
        for layer_to_test in tqdm(sorted(testable), desc=f"Iteration {iteration}"):
            current_drop = permanently_dropped.union({layer_to_test})
            
            # Modify model layers
            modify_model_layers(model, current_drop, original_layers)
            
            # Evaluate
            accuracy, eval_time = evaluate_with_lmeval(
                model, tokenizer, task_name, num_fewshot, limit, batch_size
            )
            
            # Restore layers
            restore_model_layers(model, original_layers)
            torch.cuda.empty_cache()
            
            iteration_results[layer_to_test] = accuracy
            print(f"  Layer {layer_to_test:2d}: accuracy = {accuracy:.4f} (time: {eval_time:.1f}s)")
        
        # Find best layer to drop
        best_layer, best_accuracy = max(iteration_results.items(), key=lambda x: x[1])
        
        print(f"\nBest: layer {best_layer} (accuracy: {best_accuracy:.4f})")
        
        if best_accuracy >= threshold_accuracy:
            print(f"✅ Above threshold, adding layer {best_layer} to drop list")
            permanently_dropped.add(best_layer)
            all_results[f"Iteration_{iteration}"] = {
                'best_layer': best_layer,
                'best_accuracy': best_accuracy,
                'all_results': dict(iteration_results),
                'dropped_so_far': list(sorted(permanently_dropped))
            }
            iteration += 1
        else:
            print(f"❌ Below threshold ({best_accuracy:.4f} < {threshold_accuracy:.4f}), stopping")
            break
    
    # Final summary
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Baseline: {baseline_accuracy:.4f}")
    print(f"Dropped layers: {sorted(permanently_dropped)}")
    print(f"Compression: {len(permanently_dropped)}/{original_layer_count} layers ({len(permanently_dropped)/original_layer_count*100:.1f}%)")
    
    # Final evaluation with all dropped layers
    if permanently_dropped:
        print("\nFinal evaluation with optimized model...")
        modify_model_layers(model, permanently_dropped, original_layers)
        final_acc, final_time = evaluate_with_lmeval(
            model, tokenizer, task_name, num_fewshot, limit, batch_size
        )
        print(f"Final accuracy: {final_acc:.4f}")
        print(f"Accuracy drop: {baseline_accuracy - final_acc:.4f}")
        restore_model_layers(model, original_layers)
    
    del model
    torch.cuda.empty_cache()
    
    return permanently_dropped, all_results, baseline_accuracy


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="TALE Layer Dropping with lm-eval (BoolQ)")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to fine-tuned model (Llama 3.1 8B)")
    parser.add_argument("--tokenizer_path", type=str, required=True,
                        help="Path to tokenizer (base model has chat template)")
    parser.add_argument("--task_name", type=str, default="boolq",
                        help="lm-eval task name")
    parser.add_argument("--num_fewshot", type=int, default=0,
                        help="Number of few-shot examples")
    parser.add_argument("--limit", type=int, default=300,
                        help="Limit number of evaluation samples")
    parser.add_argument("--threshold_drop", type=float, default=0.08,
                        help="Maximum acceptable accuracy drop")
    parser.add_argument("--skip_first_n", type=int, default=3,
                        help="Skip first N layers")
    parser.add_argument("--skip_last_n", type=int, default=1,
                        help="Skip last N layers")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for evaluation")
    parser.add_argument("--output_path", type=str, default="./tale_boolq_results.json")
    parser.add_argument("--skip_baseline", action="store_true",
                        help="Skip baseline evaluation")
    parser.add_argument("--baseline_accuracy", type=float, default=None,
                        help="Pre-computed baseline accuracy")
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("TALE LAYER DROPPING - Llama 3.1 8B fine-tuned on Math, tested on BoolQ")
    print("="*80)
    print(f"Model: {args.model_path}")
    print(f"Tokenizer: {args.tokenizer_path}")
    print(f"Task: {args.task_name}")
    print(f"Few-shot: {args.num_fewshot}")
    print(f"Limit: {args.limit}")
    print(f"Threshold drop: {args.threshold_drop}")
    print(f"Skip first {args.skip_first_n} layers, last {args.skip_last_n} layers")
    
    dropped_layers, iteration_results, baseline_acc = greedy_layer_dropping(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        task_name=args.task_name,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        threshold_drop=args.threshold_drop,
        skip_first_n_layers=args.skip_first_n,
        skip_last_n_layers=args.skip_last_n,
        batch_size=args.batch_size,
        skip_baseline=args.skip_baseline,
        baseline_accuracy=args.baseline_accuracy,
    )
    
    # Save results
    results = {
        'experiment': 'tale_boolq_llama_8b',
        'model_path': args.model_path,
        'tokenizer_path': args.tokenizer_path,
        'task_name': args.task_name,
        'num_fewshot': args.num_fewshot,
        'limit': args.limit,
        'threshold_drop': args.threshold_drop,
        'baseline_accuracy': baseline_acc,
        'dropped_layers': list(sorted(dropped_layers)),
        'num_layers_dropped': len(dropped_layers),
        'iteration_results': iteration_results,
    }
    
    with open(args.output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {args.output_path}")
    print("\n✅ TALE completed!")


if __name__ == "__main__":
    main()