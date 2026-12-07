#!/usr/bin/env python3
"""
Track L1 norm distance between last token and all other tokens across layers.
Compares baseline vs pruned model on both MATH500 and MMLU datasets.
Creates 2 plots with 4 lines each: 
  - Baseline on MATH500
  - Baseline on MMLU
  - Pruned on MATH500
  - Pruned on MMLU
"""

import os
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Set, Tuple, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ============================================================================ #
#                         LAYER MODIFICATION
# ============================================================================ #

def create_pruned_model(model, layers_to_drop: Set[int]):
    """
    Create a pruned model by dropping specified layers.
    Returns the modified model and mapping from new layer idx to original layer idx.
    """
    original_layers = list(model.model.layers)
    original_count = len(original_layers)
    
    new_layers = nn.ModuleList([
        layer for i, layer in enumerate(original_layers)
        if i not in layers_to_drop
    ])
    
    # Create mapping: new_idx -> original_idx
    layer_mapping = []
    for i in range(original_count):
        if i not in layers_to_drop:
            layer_mapping.append(i)
    
    model.model.layers = new_layers
    model.config.num_hidden_layers = len(new_layers)
    
    return model, original_layers, layer_mapping


def restore_model(model, original_layers):
    """Restore original layers."""
    model.model.layers = nn.ModuleList(original_layers)
    model.config.num_hidden_layers = len(original_layers)


# ============================================================================ #
#                         HIDDEN STATE EXTRACTION
# ============================================================================ #

class HiddenStateTracker:
    """Track hidden states from all layers during forward pass."""
    
    def __init__(self, model):
        self.model = model
        self.hidden_states = {}
        self.hooks = []
    
    def _hook_fn(self, layer_idx):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            self.hidden_states[layer_idx] = hidden.detach()
        return hook
    
    def register_hooks(self):
        """Register forward hooks on all decoder layers."""
        self.hooks = []
        for idx, layer in enumerate(self.model.model.layers):
            hook = layer.register_forward_hook(self._hook_fn(idx))
            self.hooks.append(hook)
    
    def remove_hooks(self):
        """Remove all hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def clear(self):
        """Clear stored hidden states."""
        self.hidden_states = {}
    
    def get_hidden_states(self) -> Dict[int, torch.Tensor]:
        """Return captured hidden states."""
        return self.hidden_states


def compute_l1_distances(hidden_states: Dict[int, torch.Tensor]) -> Dict[int, Dict[str, float]]:
    """
    Compute L1 distance between last token and all other tokens for each layer.
    """
    results = {}
    
    for layer_idx, hidden in hidden_states.items():
        hidden = hidden[0]  # [seq_len, hidden_dim]
        seq_len = hidden.shape[0]
        
        if seq_len < 2:
            results[layer_idx] = {'median': 0.0, 'average': 0.0}
            continue
        
        last_token = hidden[-1]  # [hidden_dim]
        other_tokens = hidden[:-1]  # [seq_len-1, hidden_dim]
        
        distances = torch.norm(other_tokens - last_token.unsqueeze(0), p=1, dim=1)
        distances_np = distances.cpu().numpy()
        
        results[layer_idx] = {
            'median': float(np.median(distances_np)),
            'average': float(np.mean(distances_np)),
        }
    
    return results


# ============================================================================ #
#                         DATA LOADING
# ============================================================================ #

def load_math500_sample(num_samples: int = 5) -> List[str]:
    """Load sample problems from MATH500 (local CSV)."""
    import pandas as pd
    
    print(f"Loading MATH500 dataset from local CSV...")
    
    # Try local CSV first
    csv_path = os.environ.get('TAPIOCA_MATH500_CSV', './data/MATH-500.csv')
    
    try:
        df = pd.read_csv(csv_path)
        samples = df['problem'].tolist()[:num_samples]
        print(f"Loaded {len(samples)} MATH500 samples from CSV")
        return samples
    except Exception as e:
        print(f"Error loading CSV: {e}")
        # Fallback to HuggingFace (if online)
        try:
            dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
            samples = [item['problem'] for item in list(dataset)[:num_samples]]
            print(f"Loaded {len(samples)} MATH500 samples from HuggingFace")
            return samples
        except:
            raise ValueError(f"Could not load MATH500 from CSV ({csv_path}) or HuggingFace")


def load_mmlu_sample(num_samples: int = 5) -> List[str]:
    """Load sample questions from MMLU High School Mathematics."""
    print(f"Loading MMLU High School Mathematics dataset...")
    dataset = load_dataset("cais/mmlu", "high_school_mathematics", split="test")
    
    samples = []
    for i, item in enumerate(dataset):
        if i >= num_samples:
            break
        # Format as a complete question with choices
        question = item['question']
        choices = item['choices']
        formatted = f"{question}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}"
        samples.append(formatted)
    
    print(f"Loaded {len(samples)} MMLU samples")
    return samples


def create_prompt(tokenizer, problem: str, dataset_type: str = "math500") -> str:
    """Create prompt for the model."""
    if dataset_type == "math500":
        system_prompt = (
            "You are a mathematical problem-solving assistant. "
            "Solve the given math problem step by step with clear reasoning. "
            "At the end, provide your final answer in \\boxed{} format."
        )
        user_content = f"Problem: {problem}\n\nSolve this step-by-step and put your final answer in \\boxed{{}}."
    else:  # mmlu
        system_prompt = (
            "You are a mathematics expert. For each multiple choice question, "
            "think through the problem step by step and provide your answer."
        )
        user_content = f"{problem}\n\nThink step by step and provide your answer."
    
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except:
            pass
    
    return f"System: {system_prompt}\n\nUser: {user_content}\n\nAssistant:"


# ============================================================================ #
#                         ANALYSIS
# ============================================================================ #

def analyze_samples(
    model,
    tokenizer,
    samples: List[str],
    dataset_type: str,
    device: str = "cuda",
) -> Dict[int, Dict[str, float]]:
    """
    Run forward pass on multiple samples and average the L1 distances.
    """
    all_distances = []
    
    tracker = HiddenStateTracker(model)
    
    for sample in samples:
        prompt = create_prompt(tokenizer, sample, dataset_type)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
        
        tracker.register_hooks()
        tracker.clear()
        
        with torch.no_grad():
            _ = model(**inputs)
        
        hidden_states = tracker.get_hidden_states()
        distances = compute_l1_distances(hidden_states)
        all_distances.append(distances)
        
        tracker.remove_hooks()
    
    # Average across all samples
    num_layers = len(all_distances[0])
    averaged = {}
    
    for layer_idx in range(num_layers):
        medians = [d[layer_idx]['median'] for d in all_distances if layer_idx in d]
        averages = [d[layer_idx]['average'] for d in all_distances if layer_idx in d]
        
        averaged[layer_idx] = {
            'median': float(np.mean(medians)) if medians else 0.0,
            'average': float(np.mean(averages)) if averages else 0.0,
        }
    
    return averaged


def run_full_analysis(
    model_path: str,
    tokenizer_path: str,
    layers_to_drop: Set[int],
    num_samples: int = 5,
    device: str = "cuda",
    output_path: str = "./l1_distance_comparison.png",
):
    """
    Run full analysis comparing baseline vs pruned model on MATH500 and MMLU.
    """
    # Load tokenizer
    print(f"\nLoading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    print(f"Loading model from: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    
    num_layers = len(model.model.layers)
    print(f"Model has {num_layers} layers")
    print(f"Layers to drop: {sorted(layers_to_drop)}")
    
    # Load datasets
    math500_samples = load_math500_sample(num_samples)
    mmlu_samples = load_mmlu_sample(num_samples)
    
    # ========== Baseline Analysis ==========
    print("\n" + "="*60)
    print("Analyzing BASELINE model...")
    print("="*60)
    
    print("\nBaseline on MATH500...")
    baseline_math500 = analyze_samples(model, tokenizer, math500_samples, "math500", device)
    
    print("\nBaseline on MMLU...")
    baseline_mmlu = analyze_samples(model, tokenizer, mmlu_samples, "mmlu", device)
    
    # ========== Pruned Analysis ==========
    print("\n" + "="*60)
    print(f"Analyzing PRUNED model (dropping layers {sorted(layers_to_drop)})...")
    print("="*60)
    
    model, original_layers, layer_mapping = create_pruned_model(model, layers_to_drop)
    print(f"Pruned model has {len(model.model.layers)} layers")
    
    print("\nPruned on MATH500...")
    pruned_math500 = analyze_samples(model, tokenizer, math500_samples, "math500", device)
    
    print("\nPruned on MMLU...")
    pruned_mmlu = analyze_samples(model, tokenizer, mmlu_samples, "mmlu", device)
    
    # Restore model
    restore_model(model, original_layers)
    
    # ========== Prepare data for plotting ==========
    baseline_layers = sorted(baseline_math500.keys())
    
    # Baseline data
    baseline_math500_medians = [baseline_math500[l]['median'] for l in baseline_layers]
    baseline_math500_averages = [baseline_math500[l]['average'] for l in baseline_layers]
    baseline_mmlu_medians = [baseline_mmlu[l]['median'] for l in baseline_layers]
    baseline_mmlu_averages = [baseline_mmlu[l]['average'] for l in baseline_layers]
    
    # Pruned data (mapped to original indices)
    pruned_layers_original = [layer_mapping[l] for l in sorted(pruned_math500.keys())]
    pruned_math500_medians = [pruned_math500[l]['median'] for l in sorted(pruned_math500.keys())]
    pruned_math500_averages = [pruned_math500[l]['average'] for l in sorted(pruned_math500.keys())]
    pruned_mmlu_medians = [pruned_mmlu[l]['median'] for l in sorted(pruned_mmlu.keys())]
    pruned_mmlu_averages = [pruned_mmlu[l]['average'] for l in sorted(pruned_mmlu.keys())]
    
    # ========== Create plots ==========
    print("\n" + "="*60)
    print("Creating plots...")
    print("="*60)
    
    dropped_str = ', '.join(map(str, sorted(layers_to_drop)))
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Colors and styles
    colors = {
        'baseline_math500': '#1f77b4',  # Blue
        'baseline_mmlu': '#2ca02c',      # Green
        'pruned_math500': '#d62728',     # Red
        'pruned_mmlu': '#ff7f0e',        # Orange
    }
    
    # Plot 1: Median L1 Distance
    ax1 = axes[0]
    ax1.plot(baseline_layers, baseline_math500_medians, 
             color=colors['baseline_math500'], linestyle='-', marker='o', 
             label='Baseline - MATH500', linewidth=2, markersize=5)
    ax1.plot(baseline_layers, baseline_mmlu_medians, 
             color=colors['baseline_mmlu'], linestyle='-', marker='s', 
             label='Baseline - MMLU', linewidth=2, markersize=5)
    ax1.plot(pruned_layers_original, pruned_math500_medians, 
             color=colors['pruned_math500'], linestyle='--', marker='^', 
             label='Pruned - MATH500', linewidth=2, markersize=5)
    ax1.plot(pruned_layers_original, pruned_mmlu_medians, 
             color=colors['pruned_mmlu'], linestyle='--', marker='d', 
             label='Pruned - MMLU', linewidth=2, markersize=5)
    
    # Mark dropped layers
    for dropped_layer in layers_to_drop:
        ax1.axvline(x=dropped_layer, color='gray', linestyle=':', alpha=0.5)
    
    ax1.set_xlabel('Layer Index', fontsize=12)
    ax1.set_ylabel('Median L1 Distance', fontsize=12)
    ax1.set_title('Median L1 Distance: Last Token vs Other Tokens', fontsize=14)
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, num_layers, 2))
    
    # Plot 2: Average L1 Distance
    ax2 = axes[1]
    ax2.plot(baseline_layers, baseline_math500_averages, 
             color=colors['baseline_math500'], linestyle='-', marker='o', 
             label='Baseline - MATH500', linewidth=2, markersize=5)
    ax2.plot(baseline_layers, baseline_mmlu_averages, 
             color=colors['baseline_mmlu'], linestyle='-', marker='s', 
             label='Baseline - MMLU', linewidth=2, markersize=5)
    ax2.plot(pruned_layers_original, pruned_math500_averages, 
             color=colors['pruned_math500'], linestyle='--', marker='^', 
             label='Pruned - MATH500', linewidth=2, markersize=5)
    ax2.plot(pruned_layers_original, pruned_mmlu_averages, 
             color=colors['pruned_mmlu'], linestyle='--', marker='d', 
             label='Pruned - MMLU', linewidth=2, markersize=5)
    
    # Mark dropped layers
    for dropped_layer in layers_to_drop:
        ax2.axvline(x=dropped_layer, color='gray', linestyle=':', alpha=0.5)
    
    ax2.set_xlabel('Layer Index', fontsize=12)
    ax2.set_ylabel('Average L1 Distance', fontsize=12)
    ax2.set_title('Average L1 Distance: Last Token vs Other Tokens', fontsize=14)
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(0, num_layers, 2))
    
    fig.suptitle(f'L1 Distance Analysis: Baseline vs Pruned (Dropped layers: {dropped_str})\n'
                 f'Averaged over {num_samples} samples per dataset', fontsize=14, y=1.02)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Combined plot saved to: {output_path}")
    
    # Save separate median plot
    fig_median, ax_median = plt.subplots(figsize=(12, 7))
    ax_median.plot(baseline_layers, baseline_math500_medians, 
                   color=colors['baseline_math500'], linestyle='-', marker='o', 
                   label='Baseline - MATH500', linewidth=2, markersize=6)
    ax_median.plot(baseline_layers, baseline_mmlu_medians, 
                   color=colors['baseline_mmlu'], linestyle='-', marker='s', 
                   label='Baseline - MMLU', linewidth=2, markersize=6)
    ax_median.plot(pruned_layers_original, pruned_math500_medians, 
                   color=colors['pruned_math500'], linestyle='--', marker='^', 
                   label='Pruned - MATH500', linewidth=2, markersize=6)
    ax_median.plot(pruned_layers_original, pruned_mmlu_medians, 
                   color=colors['pruned_mmlu'], linestyle='--', marker='d', 
                   label='Pruned - MMLU', linewidth=2, markersize=6)
    for dropped_layer in layers_to_drop:
        ax_median.axvline(x=dropped_layer, color='gray', linestyle=':', alpha=0.5)
    ax_median.set_xlabel('Layer Index', fontsize=12)
    ax_median.set_ylabel('Median L1 Distance', fontsize=12)
    ax_median.set_title(f'Median L1 Distance: Last Token vs Other Tokens\n'
                        f'(Dropped layers: {dropped_str}, {num_samples} samples per dataset)', fontsize=14)
    ax_median.legend(fontsize=11, loc='best')
    ax_median.grid(True, alpha=0.3)
    ax_median.set_xticks(range(0, num_layers, 2))
    plt.tight_layout()
    median_path = output_path.replace('.png', '_median.png')
    plt.savefig(median_path, dpi=150, bbox_inches='tight')
    print(f"Median plot saved to: {median_path}")
    plt.close()
    
    # Save separate average plot
    fig_avg, ax_avg = plt.subplots(figsize=(12, 7))
    ax_avg.plot(baseline_layers, baseline_math500_averages, 
                color=colors['baseline_math500'], linestyle='-', marker='o', 
                label='Baseline - MATH500', linewidth=2, markersize=6)
    ax_avg.plot(baseline_layers, baseline_mmlu_averages, 
                color=colors['baseline_mmlu'], linestyle='-', marker='s', 
                label='Baseline - MMLU', linewidth=2, markersize=6)
    ax_avg.plot(pruned_layers_original, pruned_math500_averages, 
                color=colors['pruned_math500'], linestyle='--', marker='^', 
                label='Pruned - MATH500', linewidth=2, markersize=6)
    ax_avg.plot(pruned_layers_original, pruned_mmlu_averages, 
                color=colors['pruned_mmlu'], linestyle='--', marker='d', 
                label='Pruned - MMLU', linewidth=2, markersize=6)
    for dropped_layer in layers_to_drop:
        ax_avg.axvline(x=dropped_layer, color='gray', linestyle=':', alpha=0.5)
    ax_avg.set_xlabel('Layer Index', fontsize=12)
    ax_avg.set_ylabel('Average L1 Distance', fontsize=12)
    ax_avg.set_title(f'Average L1 Distance: Last Token vs Other Tokens\n'
                     f'(Dropped layers: {dropped_str}, {num_samples} samples per dataset)', fontsize=14)
    ax_avg.legend(fontsize=11, loc='best')
    ax_avg.grid(True, alpha=0.3)
    ax_avg.set_xticks(range(0, num_layers, 2))
    plt.tight_layout()
    avg_path = output_path.replace('.png', '_average.png')
    plt.savefig(avg_path, dpi=150, bbox_inches='tight')
    print(f"Average plot saved to: {avg_path}")
    plt.close()
    
    # Print summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"Samples per dataset: {num_samples}")
    print(f"Dropped layers: {dropped_str}")
    print(f"\nPlots saved:")
    print(f"  - Combined: {output_path}")
    print(f"  - Median:   {median_path}")
    print(f"  - Average:  {avg_path}")
    
    return {
        'baseline_math500': baseline_math500,
        'baseline_mmlu': baseline_mmlu,
        'pruned_math500': pruned_math500,
        'pruned_mmlu': pruned_mmlu,
        'layer_mapping': layer_mapping,
    }


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="L1 Distance Analysis: MATH500 vs MMLU, Baseline vs Pruned")
    parser.add_argument("--model_path", type=str,
                        default=os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged'),
                        help="Path to model")
    parser.add_argument("--tokenizer_path", type=str,
                        default=os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct'),
                        help="Path to tokenizer")
    parser.add_argument("--layers_to_drop", type=str, default="10,21,22,24,25",
                        help="Comma-separated list of layer indices to drop (0-indexed)")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="Number of samples per dataset to average over")
    parser.add_argument("--output_path", type=str, default="./l1_distance_comparison.png",
                        help="Output path for plots")
    
    args = parser.parse_args()
    
    layers_to_drop = set(int(x.strip()) for x in args.layers_to_drop.split(','))
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    run_full_analysis(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        layers_to_drop=layers_to_drop,
        num_samples=args.num_samples,
        device=device,
        output_path=args.output_path,
    )
    
    print("\n✅ Analysis complete!")


if __name__ == "__main__":
    main()