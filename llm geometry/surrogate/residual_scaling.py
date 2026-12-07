#!/usr/bin/env python3
"""
Causal Intervention Experiment: Rescaling vs Pruning
====================================================
Instead of REMOVING a layer, scale its residual contribution by alpha in [0, 1]:

    h_{l+1} = h_l + alpha * (Attn(h_l) + MLP(h_l))

- alpha = 1.0: baseline (no intervention)
- alpha = 0.0: full pruning (equivalent to removing the layer)
- 0 < alpha < 1: partial scaling

Sweep alpha and measure:
1. MMLU accuracy
2. Final-layer norm gap between intervened and baseline activations

This tests whether norm contraction is the MECHANISM by which TALE works.
"""

import os

# Set cache directory and offline mode
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import json
import time
import argparse
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
except ImportError:
    raise ImportError("lm_eval not found. Install with: pip install lm_eval")


# ============================================================================ #
#                  ALPHA-SCALED LAYER WRAPPER (THE CORE INTERVENTION)
# ============================================================================ #

class AlphaScaledLayer(nn.Module):
    """
    Wraps a transformer decoder layer to scale its residual contribution by alpha.
    
    Original:
        h_{l+1} = layer(h_l)  # which internally is h_l + Attn(h_l) + MLP(h_l)
    
    Scaled:
        h_{l+1} = h_l + alpha * (layer(h_l) - h_l)
              = (1 - alpha) * h_l + alpha * layer(h_l)
    
    This formulation is mathematically equivalent and works for any layer
    that returns a residual update (which is how transformer layers work).
    """
    
    def __init__(self, original_layer: nn.Module, alpha: float = 1.0):
        super().__init__()
        self.original_layer = original_layer
        self.alpha = alpha
    
    def forward(self, hidden_states, *args, **kwargs):
        # Get the original layer's output
        layer_output = self.original_layer(hidden_states, *args, **kwargs)
        
        # Layer output may be tuple (hidden_states, attention_weights, ...) or tensor
        if isinstance(layer_output, tuple):
            new_hidden = layer_output[0]
            rest = layer_output[1:]
        else:
            new_hidden = layer_output
            rest = ()
        
        # Apply alpha scaling: blend between input (h_l) and output (h_{l+1})
        # alpha=1.0 -> use full layer output (baseline)
        # alpha=0.0 -> skip layer entirely (pruning)
        scaled_hidden = (1.0 - self.alpha) * hidden_states + self.alpha * new_hidden
        
        if rest:
            return (scaled_hidden,) + rest
        return scaled_hidden
    
    # Forward attribute access to original layer (for things like .device, etc.)
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.original_layer, name)


# ============================================================================ #
#                         MODEL LAYER MANIPULATION
# ============================================================================ #

def find_layers(model):
    """Find the transformer layers in the model. Returns (layers, parent, attr_name)."""
    candidate_paths = [
        ("base_model.model.model.layers", "base_model.model.model", "layers"),
        ("model.model.layers", "model.model", "layers"),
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
    
    raise ValueError(f"Could not find layers in model: {type(model).__name__}")


def wrap_layer_with_alpha(model, layer_idx: int, alpha: float):
    """Replace layer at layer_idx with an alpha-scaled wrapper."""
    layers, parent, attr = find_layers(model)
    
    original_layer = layers[layer_idx]
    
    # If already wrapped, just update alpha
    if isinstance(original_layer, AlphaScaledLayer):
        original_layer.alpha = alpha
        return original_layer.original_layer
    
    # Wrap with new alpha
    wrapped = AlphaScaledLayer(original_layer, alpha=alpha)
    layers[layer_idx] = wrapped
    return original_layer


def unwrap_layer(model, layer_idx: int):
    """Restore the original (unwrapped) layer."""
    layers, parent, attr = find_layers(model)
    
    if isinstance(layers[layer_idx], AlphaScaledLayer):
        layers[layer_idx] = layers[layer_idx].original_layer


def set_alpha(model, layer_idx: int, alpha: float):
    """Update alpha of an already-wrapped layer."""
    layers, parent, attr = find_layers(model)
    
    if isinstance(layers[layer_idx], AlphaScaledLayer):
        layers[layer_idx].alpha = alpha
    else:
        wrap_layer_with_alpha(model, layer_idx, alpha)


# ============================================================================ #
#                         LM-EVAL EVALUATION
# ============================================================================ #

def evaluate_with_lmeval(
    model,
    tokenizer,
    task_name: str = "mmlu_high_school_mathematics",
    num_fewshot: int = 5,
    limit: Optional[int] = None,
    batch_size: int = 4,
) -> Tuple[float, float]:
    """Evaluate model with lm-eval."""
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
    
    # Extract accuracy
    if 'results' in results:
        task_results = results['results'].get(task_name, {})
    else:
        task_results = results.get(task_name, {})
    
    for key in ['acc,none', 'acc', 'acc_norm,none', 'acc_norm', 'accuracy']:
        if key in task_results:
            return task_results[key], eval_time
    
    print(f"Warning: Could not find accuracy. Keys: {list(task_results.keys())}")
    return 0.0, eval_time


# ============================================================================ #
#                         NORM MEASUREMENT
# ============================================================================ #

def compute_final_layer_norm(model, tokenizer, sample_texts: List[str], device: str = "cuda") -> float:
    """
    Compute mean L2 norm of the last token's hidden state at the final layer.
    Used to measure the norm gap.
    """
    norms = []
    
    # Hook the final layer's output
    captured = {}
    
    layers, _, _ = find_layers(model)
    final_layer = layers[-1]
    
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            captured['hidden'] = output[0].detach()
        else:
            captured['hidden'] = output.detach()
    
    hook = final_layer.register_forward_hook(hook_fn)
    
    try:
        for text in sample_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                _ = model(**inputs)
            
            # L2 norm of last token
            last_token_hidden = captured['hidden'][0, -1, :]  # [hidden_dim]
            norm = torch.norm(last_token_hidden, p=2).item()
            norms.append(norm)
    finally:
        hook.remove()
    
    return float(np.mean(norms))


# ============================================================================ #
#                         MAIN EXPERIMENT
# ============================================================================ #

def run_alpha_sweep(
    model_path: str,
    tokenizer_path: str,
    layer_idx: int,
    alphas: List[float],
    task_name: str,
    num_fewshot: int,
    limit: Optional[int],
    batch_size: int,
    output_path: str,
    device: str = "cuda",
):
    """
    Run the alpha sweep experiment.
    """
    print(f"\n{'='*80}")
    print("CAUSAL INTERVENTION EXPERIMENT: Layer Rescaling")
    print(f"{'='*80}")
    print(f"Model: {model_path}")
    print(f"Task: {task_name}")
    print(f"Layer to intervene: {layer_idx}")
    print(f"Alpha values: {alphas}")
    print(f"Few-shot: {num_fewshot}")
    print(f"Limit: {limit}")
    print(f"{'='*80}\n")
    
    # Load model
    print(f"Loading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Loading model from: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    
    layers, _, _ = find_layers(model)
    num_layers = len(layers)
    print(f"Model has {num_layers} layers")
    print(f"Will intervene at layer {layer_idx}\n")
    
    # Sample texts for measuring final-layer norm
    sample_texts = [
        "Solve: What is the derivative of f(x) = x^2 + 3x?",
        "If a triangle has angles 30, 60, and 90 degrees, what is the longest side?",
        "Compute: log_2(8) + log_3(9)",
        "What is the sum of the interior angles of a hexagon?",
        "Solve for x: 2x + 5 = 13",
    ]
    
    # ========================================
    # Step 1: Wrap the target layer
    # ========================================
    print(f"Wrapping layer {layer_idx} with AlphaScaledLayer...")
    wrap_layer_with_alpha(model, layer_idx, alpha=1.0)  # Start with alpha=1 (baseline)
    
    # ========================================
    # Step 2: Sweep over alpha values
    # ========================================
    results = []
    
    for alpha in alphas:
        print(f"\n{'='*60}")
        print(f"Testing alpha = {alpha:.2f}")
        print(f"{'='*60}")
        
        # Set alpha on wrapped layer
        set_alpha(model, layer_idx, alpha)
        
        # Verify alpha was set
        wrapped = layers[layer_idx]
        if isinstance(wrapped, AlphaScaledLayer):
            print(f"Alpha confirmed: {wrapped.alpha}")
        
        # Measure final-layer norm
        print(f"Measuring final-layer norm...")
        norm_value = compute_final_layer_norm(model, tokenizer, sample_texts, device=device)
        print(f"Mean final-layer norm: {norm_value:.4f}")
        
        # Evaluate with lm-eval
        print(f"Running MMLU evaluation...")
        accuracy, eval_time = evaluate_with_lmeval(
            model, tokenizer, task_name, num_fewshot, limit, batch_size
        )
        print(f"Accuracy: {accuracy:.4f} (time: {eval_time:.1f}s)")
        
        result = {
            'alpha': alpha,
            'accuracy': accuracy,
            'final_layer_norm': norm_value,
            'eval_time_seconds': eval_time,
        }
        results.append(result)
        
        # Save intermediate results in case of failure
        with open(output_path, 'w') as f:
            json.dump({
                'experiment': 'alpha_sweep',
                'model_path': model_path,
                'task_name': task_name,
                'layer_idx': layer_idx,
                'alphas': alphas,
                'num_fewshot': num_fewshot,
                'limit': limit,
                'results_so_far': results,
            }, f, indent=2)
        print(f"Intermediate results saved to: {output_path}")
    
    # ========================================
    # Step 3: Cleanup - restore original layer
    # ========================================
    unwrap_layer(model, layer_idx)
    
    # ========================================
    # Step 4: Final summary
    # ========================================
    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"{'Alpha':<10} {'Accuracy':<12} {'Norm':<12} {'Time(s)':<10}")
    print("-" * 50)
    for r in results:
        print(f"{r['alpha']:<10.2f} {r['accuracy']:<12.4f} {r['final_layer_norm']:<12.4f} {r['eval_time_seconds']:<10.1f}")
    
    # Compute correlations
    alphas_arr = np.array([r['alpha'] for r in results])
    accs_arr = np.array([r['accuracy'] for r in results])
    norms_arr = np.array([r['final_layer_norm'] for r in results])
    
    if len(results) > 1:
        acc_alpha_corr = np.corrcoef(alphas_arr, accs_arr)[0, 1]
        acc_norm_corr = np.corrcoef(norms_arr, accs_arr)[0, 1]
        norm_alpha_corr = np.corrcoef(alphas_arr, norms_arr)[0, 1]
        
        print(f"\nCorrelations:")
        print(f"  Pearson(alpha, accuracy):  {acc_alpha_corr:+.4f}")
        print(f"  Pearson(norm, accuracy):   {acc_norm_corr:+.4f}")
        print(f"  Pearson(alpha, norm):      {norm_alpha_corr:+.4f}")
    
    # Save final results
    final_output = {
        'experiment': 'alpha_sweep_layer_rescaling',
        'model_path': model_path,
        'tokenizer_path': tokenizer_path,
        'task_name': task_name,
        'layer_idx': layer_idx,
        'alphas': alphas,
        'num_fewshot': num_fewshot,
        'limit': limit,
        'batch_size': batch_size,
        'results': results,
        'correlations': {
            'alpha_vs_accuracy': float(acc_alpha_corr) if len(results) > 1 else None,
            'norm_vs_accuracy': float(acc_norm_corr) if len(results) > 1 else None,
            'alpha_vs_norm': float(norm_alpha_corr) if len(results) > 1 else None,
        },
    }
    
    with open(output_path, 'w') as f:
        json.dump(final_output, f, indent=2)
    
    print(f"\nFinal results saved to: {output_path}")
    print(f"\n✅ Experiment complete!")
    
    return results


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="Alpha-rescaling causal intervention experiment")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model (e.g., fine-tuned Llama 3.1 8B)")
    parser.add_argument("--tokenizer_path", type=str, default=None,
                        help="Path to tokenizer (defaults to model_path)")
    parser.add_argument("--layer_idx", type=int, default=10,
                        help="Layer index to intervene on (0-indexed)")
    parser.add_argument("--alphas", type=str, default="0.0,0.2,0.4,0.6,0.8,1.0",
                        help="Comma-separated alpha values")
    parser.add_argument("--task_name", type=str, default="mmlu_high_school_mathematics",
                        help="lm-eval task name")
    parser.add_argument("--num_fewshot", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of eval samples")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_path", type=str, default="./alpha_sweep_results.json")
    
    args = parser.parse_args()
    
    if args.tokenizer_path is None:
        args.tokenizer_path = args.model_path
    
    alphas = [float(x.strip()) for x in args.alphas.split(',')]
    
    run_alpha_sweep(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        layer_idx=args.layer_idx,
        alphas=alphas,
        task_name=args.task_name,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        batch_size=args.batch_size,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()