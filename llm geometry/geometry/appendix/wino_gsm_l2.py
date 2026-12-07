"""
Task-Specific Layer Representation Experiment
==============================================
Goal: Show that layer 22 is task-specific — representations differ significantly
      when comparing math (GSM8K) vs general reasoning (ARC-Easy).

Method:
  1. For 100 samples from each dataset (GSM8K, ARC-Easy):
     - Extract hidden states for last 200 tokens at layers 22 and 23
     - Identify "important" tokens (exclude stopwords, keep numbers/content)
     - Compute pairwise L2 distances between all important token pairs
  2. Sample ~1M comparisons from each dataset
  3. Plot distributions side-by-side for each layer

Expected: GSM8K should show different distance patterns at layer 22 (task-specific)
          compared to ARC-Easy, demonstrating layer 22 learns task-specific features.

Usage:
    python exp_task_specific_layer.py --n_samples 100 --n_tokens 200
"""
import os
import argparse
import re

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from scipy import stats

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_ID = os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct')
LAYERS_TO_ANALYZE = [22, 23]
MAX_COMPARISONS = 1_000_000  # Sample 1M comparisons per dataset per layer

# Stopwords to exclude — these tokens don't carry task-specific meaning
STOPWORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'must', 'shall', 'can', 'need', 'dare',
    'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as',
    'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'between', 'under', 'again', 'further', 'then', 'once', 'here',
    'there', 'when', 'where', 'why', 'how', 'all', 'each', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just',
    'and', 'but', 'if', 'or', 'because', 'until', 'while', 'although',
    'this', 'that', 'these', 'those', 'am', 'it', 'its', 'itself',
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
    'you', 'your', 'yours', 'yourself', 'yourselves', 'he', 'him',
    'his', 'himself', 'she', 'her', 'hers', 'herself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    '.', ',', '?', '!', ':', ';', '-', '_', '(', ')', '[', ']', '{', '}',
    '"', "'", '`', '/', '\\', '|', '@', '#', '$', '%', '^', '&', '*',
    '+', '=', '<', '>', '~', '\n', '\t', ' ', ''
}

# Prompts
PROMPT_GSM = """You are a math problem solver. Solve the given math problem step by step. Show your complete reasoning and calculations. At the end, write your final answer after '####' like this: #### [your final numerical answer]

Question: """

PROMPT_WINO = "Complete the following sentence by choosing the correct option.\n\nSentence: "


# ═══════════════════════════════════════════════════════════════════════════════
# Token importance filtering
# ═══════════════════════════════════════════════════════════════════════════════

def is_important_token(token_str):
    """
    Determine if a token is "important" for task-specific analysis.
    Important tokens: numbers, mathematical symbols, content words
    Not important: stopwords, punctuation-only, whitespace
    """
    token_lower = token_str.lower().strip()
    
    # Empty or whitespace only
    if not token_lower or token_lower.isspace():
        return False
    
    # Stopword
    if token_lower in STOPWORDS:
        return False
    
    # Single punctuation character (but keep mathematical operators in context)
    if len(token_lower) == 1 and not token_lower.isalnum():
        return False
    
    # Numbers are always important (math-specific)
    if any(c.isdigit() for c in token_str):
        return True
    
    # Mathematical terms/operators
    math_terms = {'plus', 'minus', 'times', 'divided', 'equals', 'sum', 'total',
                  'multiply', 'add', 'subtract', 'calculate', 'solve', 'answer',
                  'equation', 'formula', 'result', 'value', 'number', 'percent',
                  'fraction', 'ratio', 'average', 'mean', 'median', 'product'}
    if token_lower in math_terms:
        return True
    
    # Content words (at least 3 chars, not all punctuation)
    if len(token_lower) >= 3 and any(c.isalpha() for c in token_lower):
        return True
    
    return False


def get_important_token_indices(tokenizer, input_ids, last_n=200):
    """
    Get indices of important tokens in the last N tokens.
    Returns: list of indices (relative to the last N tokens)
    """
    seq_len = input_ids.shape[1]
    start_idx = max(0, seq_len - last_n)
    actual_n = seq_len - start_idx
    
    important_indices = []
    for i in range(actual_n):
        token_id = input_ids[0, start_idx + i].item()
        token_str = tokenizer.decode([token_id])
        if is_important_token(token_str):
            important_indices.append(i)
    
    return important_indices, actual_n


# ═══════════════════════════════════════════════════════════════════════════════
# Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_last_n_tokens_at_layers(model, tokenizer, text, layers, n_tokens, device):
    """
    Extract hidden states for last N tokens at specified layers.
    
    Returns:
        dict: {layer_idx: np.array of shape (n_tokens, hidden_dim)}
        important_indices: list of indices for important tokens
        actual_n: actual number of tokens extracted
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    seq_len = inputs["input_ids"].shape[1]
    
    # Get important token indices
    important_indices, actual_n = get_important_token_indices(
        tokenizer, inputs["input_ids"], last_n=n_tokens
    )
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    result = {}
    start_idx = max(0, seq_len - n_tokens)
    
    for L in layers:
        # hidden_states[L+1] = output of layer L
        hs = outputs.hidden_states[L + 1][0]  # (seq_len, hidden_dim)
        # Take last N tokens
        last_n_hs = hs[start_idx:].float().cpu().numpy()  # (actual_n, hidden_dim)
        result[L] = last_n_hs
    
    return result, important_indices, actual_n


# ═══════════════════════════════════════════════════════════════════════════════
# Pairwise distance computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_pairwise_distances_important(hidden_states, important_indices):
    """
    Compute pairwise L2 distances between important tokens only.
    
    Args:
        hidden_states: np.array of shape (n_tokens, hidden_dim)
        important_indices: list of indices for important tokens
    
    Returns:
        np.array of pairwise distances (upper triangle)
    """
    if len(important_indices) < 2:
        return np.array([])
    
    # Extract only important tokens
    important_hs = hidden_states[important_indices]  # (n_important, hidden_dim)
    n = important_hs.shape[0]
    
    # Compute pairwise distances (upper triangle only)
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(important_hs[i] - important_hs[j])
            dists.append(d)
    
    return np.array(dists)


def compute_all_pairwise_distances(hidden_states, important_indices):
    """
    Compute ALL pairwise distances (including same token pairs across samples).
    For cross-sample analysis, we store the important token representations.
    """
    if len(important_indices) < 1:
        return np.array([])
    
    important_hs = hidden_states[important_indices]
    return important_hs  # Return the vectors for cross-sample computation


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_gsm8k_samples(n_samples):
    """Load GSM8K questions."""
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    samples = []
    for i, item in enumerate(dataset):
        if i >= n_samples:
            break
        text = PROMPT_GSM + item["question"] + "\nAnswer:"
        samples.append(text)
    return samples


def load_winogrande_samples(n_samples):
    """Load Winogrande questions."""
    dataset = load_dataset("allenai/winogrande", "winogrande_debiased", split="validation")
    samples = []
    for i, item in enumerate(dataset):
        if i >= n_samples:
            break
        sentence = item["sentence"]
        option1 = item["option1"]
        option2 = item["option2"]
        
        text = PROMPT_WINO + sentence + f"\n1. {option1}\n2. {option2}\nAnswer:"
        samples.append(text)
    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# Main experiment
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(args):
    print("=" * 70)
    print("Task-Specific Layer Representation Experiment")
    print("=" * 70)
    print(f"Model: {MODEL_ID}")
    print(f"Layers: {LAYERS_TO_ANALYZE}")
    print(f"Samples per dataset: {args.n_samples}")
    print(f"Tokens per sample: {args.n_tokens}")
    print(f"Max comparisons: {MAX_COMPARISONS:,}")
    print("=" * 70)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    print(f"Model loaded. Layers: {len(model.model.layers)}")
    
    # Load datasets
    print("\nLoading datasets...")
    gsm_samples = load_gsm8k_samples(args.n_samples)
    wino_samples = load_winogrande_samples(args.n_samples)
    print(f"GSM8K samples: {len(gsm_samples)}")
    print(f"Winogrande samples: {len(wino_samples)}")
    
    # Storage for all important token representations
    # {layer: [list of (n_important, hidden_dim) arrays per sample]}
    gsm_representations = {L: [] for L in LAYERS_TO_ANALYZE}
    wino_representations = {L: [] for L in LAYERS_TO_ANALYZE}
    
    gsm_important_counts = []
    wino_important_counts = []
    
    # Extract representations for GSM8K
    print("\n" + "=" * 70)
    print("Extracting GSM8K representations...")
    print("=" * 70)
    for idx, text in enumerate(tqdm(gsm_samples, desc="GSM8K")):
        hidden_dict, important_idx, actual_n = extract_last_n_tokens_at_layers(
            model, tokenizer, text, LAYERS_TO_ANALYZE, args.n_tokens, device
        )
        gsm_important_counts.append(len(important_idx))
        
        for L in LAYERS_TO_ANALYZE:
            if len(important_idx) > 0:
                important_hs = hidden_dict[L][important_idx]
                gsm_representations[L].append(important_hs)
    
    # Extract representations for Winogrande
    print("\n" + "=" * 70)
    print("Extracting Winogrande representations...")
    print("=" * 70)
    for idx, text in enumerate(tqdm(wino_samples, desc="Winogrande")):
        hidden_dict, important_idx, actual_n = extract_last_n_tokens_at_layers(
            model, tokenizer, text, LAYERS_TO_ANALYZE, args.n_tokens, device
        )
        wino_important_counts.append(len(important_idx))
        
        for L in LAYERS_TO_ANALYZE:
            if len(important_idx) > 0:
                important_hs = hidden_dict[L][important_idx]
                wino_representations[L].append(important_hs)
    
    print(f"\nGSM8K important tokens per sample: mean={np.mean(gsm_important_counts):.1f}, "
          f"min={np.min(gsm_important_counts)}, max={np.max(gsm_important_counts)}")
    print(f"Winogrande important tokens per sample: mean={np.mean(wino_important_counts):.1f}, "
          f"min={np.min(wino_important_counts)}, max={np.max(wino_important_counts)}")
    
    # Compute pairwise distances
    print("\n" + "=" * 70)
    print("Computing pairwise distances...")
    print("=" * 70)
    
    results = {}
    
    for L in LAYERS_TO_ANALYZE:
        print(f"\nLayer {L}:")
        
        # Concatenate all important tokens for each dataset
        gsm_all_tokens = np.vstack(gsm_representations[L])  # (total_gsm_tokens, hidden_dim)
        wino_all_tokens = np.vstack(wino_representations[L])  # (total_wino_tokens, hidden_dim)
        
        print(f"  GSM8K total important tokens: {gsm_all_tokens.shape[0]}")
        print(f"  Winogrande total important tokens: {wino_all_tokens.shape[0]}")
        
        # Total possible pairs
        n_gsm = gsm_all_tokens.shape[0]
        n_wino = wino_all_tokens.shape[0]
        total_gsm_pairs = n_gsm * (n_gsm - 1) // 2
        total_wino_pairs = n_wino * (n_wino - 1) // 2
        
        print(f"  GSM8K possible pairs: {total_gsm_pairs:,}")
        print(f"  Winogrande possible pairs: {total_wino_pairs:,}")
        
        # Sample pairs (random sampling for efficiency)
        n_gsm_sample = min(MAX_COMPARISONS, total_gsm_pairs)
        n_wino_sample = min(MAX_COMPARISONS, total_wino_pairs)
        
        print(f"  Sampling {n_gsm_sample:,} GSM8K pairs...")
        gsm_dists = sample_pairwise_distances(gsm_all_tokens, n_gsm_sample)
        
        print(f"  Sampling {n_wino_sample:,} Winogrande pairs...")
        wino_dists = sample_pairwise_distances(wino_all_tokens, n_wino_sample)
        
        results[L] = {
            'gsm': gsm_dists,
            'wino': wino_dists,
            'gsm_stats': {
                'mean': np.mean(gsm_dists),
                'std': np.std(gsm_dists),
                'median': np.median(gsm_dists),
                'min': np.min(gsm_dists),
                'max': np.max(gsm_dists)
            },
            'wino_stats': {
                'mean': np.mean(wino_dists),
                'std': np.std(wino_dists),
                'median': np.median(wino_dists),
                'min': np.min(wino_dists),
                'max': np.max(wino_dists)
            }
        }
        
        # Print stats
        print(f"\n  GSM8K distances: mean={results[L]['gsm_stats']['mean']:.4f}, "
              f"std={results[L]['gsm_stats']['std']:.4f}, "
              f"median={results[L]['gsm_stats']['median']:.4f}")
        print(f"  Winogrande distances: mean={results[L]['wino_stats']['mean']:.4f}, "
              f"std={results[L]['wino_stats']['std']:.4f}, "
              f"median={results[L]['wino_stats']['median']:.4f}")
        
        # Statistical test (KS test for distribution difference)
        ks_stat, ks_pval = stats.ks_2samp(gsm_dists, wino_dists)
        results[L]['ks_stat'] = ks_stat
        results[L]['ks_pval'] = ks_pval
        print(f"  KS test: statistic={ks_stat:.4f}, p-value={ks_pval:.2e}")
    
    # Create plots
    print("\n" + "=" * 70)
    print("Creating plots...")
    print("=" * 70)
    
    create_comparison_plots(results, args)
    
    print("\nDone! Plots saved to current directory.")
    return results


def sample_pairwise_distances(vectors, n_samples):
    """
    Randomly sample n_samples pairwise L2 distances from the vector set.
    Uses random pair sampling to avoid O(n²) computation.
    """
    n = vectors.shape[0]
    
    if n < 2:
        return np.array([])
    
    total_pairs = n * (n - 1) // 2
    
    if n_samples >= total_pairs:
        # Compute all pairs
        dists = []
        for i in range(n):
            diffs = vectors[i + 1:] - vectors[i]
            dists.extend(np.sqrt((diffs ** 2).sum(axis=1)).tolist())
        return np.array(dists)
    
    # Random sampling of pairs
    dists = np.zeros(n_samples, dtype=np.float32)
    
    # Generate random pairs
    np.random.seed(42)  # For reproducibility
    idx_i = np.random.randint(0, n, size=n_samples)
    idx_j = np.random.randint(0, n, size=n_samples)
    
    # Ensure i != j
    same_mask = idx_i == idx_j
    while same_mask.any():
        idx_j[same_mask] = np.random.randint(0, n, size=same_mask.sum())
        same_mask = idx_i == idx_j
    
    # Compute distances
    for k in range(n_samples):
        dists[k] = np.linalg.norm(vectors[idx_i[k]] - vectors[idx_j[k]])
    
    return dists


def compute_kde(data, x_grid, bandwidth='scott'):
    """Compute KDE using scipy for smooth distribution curve."""
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(data, bw_method=bandwidth)
    return kde(x_grid)


def create_comparison_plots(results, args):
    """
    Create two plots (one per layer) showing GSM8K vs Winogrande distance distributions.
    Uses percentile-based x-limits and KDE for smooth Gaussian-like curves.
    """
    # Individual plots for each layer
    for L in LAYERS_TO_ANALYZE:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        gsm_dists = results[L]['gsm']
        wino_dists = results[L]['wino']
        
        # Use percentile-based limits to exclude outliers (10th to 90th percentile)
        all_dists = np.concatenate([gsm_dists, wino_dists])
        x_min = np.percentile(all_dists, 10)
        x_max = np.percentile(all_dists, 90)
        
        # More bins for smoother histogram (200 bins)
        bins = np.linspace(x_min, x_max, 200)
        
        # Histograms with light fill
        ax.hist(gsm_dists, bins=bins, alpha=0.35, label='GSM8K (Math)', 
                color='#e74c3c', density=True, edgecolor='none')
        ax.hist(wino_dists, bins=bins, alpha=0.35, label='Winogrande (Commonsense)', 
                color='#3498db', density=True, edgecolor='none')
        
        # KDE curves for smooth Gaussian-like overlay
        x_grid = np.linspace(x_min, x_max, 500)
        
        # Filter data within range for KDE
        gsm_filtered = gsm_dists[(gsm_dists >= x_min) & (gsm_dists <= x_max)]
        wino_filtered = wino_dists[(wino_dists >= x_min) & (wino_dists <= x_max)]
        
        gsm_kde = compute_kde(gsm_filtered, x_grid)
        wino_kde = compute_kde(wino_filtered, x_grid)
        
        ax.plot(x_grid, gsm_kde, color='#c0392b', linewidth=2.5, label='GSM8K KDE')
        ax.plot(x_grid, wino_kde, color='#2980b9', linewidth=2.5, label='Winogrande KDE')
        
        # Add vertical lines for means
        gsm_mean = results[L]['gsm_stats']['mean']
        wino_mean = results[L]['wino_stats']['mean']
        ax.axvline(gsm_mean, color='#c0392b', linestyle='--', linewidth=2, alpha=0.8)
        ax.axvline(wino_mean, color='#2980b9', linestyle='--', linewidth=2, alpha=0.8)
        
        # Stats box
        stats_text = (
            f"GSM8K: μ={gsm_mean:.2f}, σ={results[L]['gsm_stats']['std']:.2f}\n"
            f"Winogrande: μ={wino_mean:.2f}, σ={results[L]['wino_stats']['std']:.2f}\n"
            f"Δμ = {abs(gsm_mean - wino_mean):.2f}\n"
            f"KS stat = {results[L]['ks_stat']:.4f}\n"
            f"p-value = {results[L]['ks_pval']:.2e}"
        )
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.set_xlabel('Pairwise L2 Distance', fontsize=14)
        ax.set_ylabel('Density', fontsize=14)
        ax.set_xlim(x_min, x_max)
        ax.set_title(f'Layer {L}: Pairwise Token Distance Distribution\n'
                     f'GSM8K (Math) vs Winogrande (Commonsense) — {args.n_samples} samples, ~1M comparisons',
                     fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = f'gsm_wino_layer{L}_distances.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    # Combined figure (2 rows)
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    
    for idx, L in enumerate(LAYERS_TO_ANALYZE):
        ax = axes[idx]
        
        gsm_dists = results[L]['gsm']
        wino_dists = results[L]['wino']
        
        # Percentile-based limits (10th to 90th)
        all_dists = np.concatenate([gsm_dists, wino_dists])
        x_min = np.percentile(all_dists, 10)
        x_max = np.percentile(all_dists, 90)
        
        bins = np.linspace(x_min, x_max, 200)
        
        ax.hist(gsm_dists, bins=bins, alpha=0.35, label='GSM8K (Math)', 
                color='#e74c3c', density=True, edgecolor='none')
        ax.hist(wino_dists, bins=bins, alpha=0.35, label='Winogrande (Commonsense)', 
                color='#3498db', density=True, edgecolor='none')
        
        # KDE curves
        x_grid = np.linspace(x_min, x_max, 500)
        gsm_filtered = gsm_dists[(gsm_dists >= x_min) & (gsm_dists <= x_max)]
        wino_filtered = wino_dists[(wino_dists >= x_min) & (wino_dists <= x_max)]
        
        gsm_kde = compute_kde(gsm_filtered, x_grid)
        wino_kde = compute_kde(wino_filtered, x_grid)
        
        ax.plot(x_grid, gsm_kde, color='#c0392b', linewidth=2.5, label='GSM8K KDE')
        ax.plot(x_grid, wino_kde, color='#2980b9', linewidth=2.5, label='Winogrande KDE')
        
        gsm_mean = results[L]['gsm_stats']['mean']
        wino_mean = results[L]['wino_stats']['mean']
        ax.axvline(gsm_mean, color='#c0392b', linestyle='--', linewidth=2, alpha=0.8)
        ax.axvline(wino_mean, color='#2980b9', linestyle='--', linewidth=2, alpha=0.8)
        
        # Stats
        stats_text = (
            f"Δμ = {abs(gsm_mean - wino_mean):.2f}\n"
            f"KS = {results[L]['ks_stat']:.4f}"
        )
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax.set_xlabel('Pairwise L2 Distance', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_xlim(x_min, x_max)
        ax.set_title(f'Layer {L}', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('Task-Specific Layer Representations:\n'
                 'GSM8K (Math) vs Winogrande (Commonsense) Pairwise Token Distances',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('gsm_wino_layers_combined.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: gsm_wino_layers_combined.png")
    
    # Difference plot: Layer 22 vs Layer 23
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # For each dataset, plot the difference between layer distributions
    colors = ['#e74c3c', '#3498db']
    labels = ['GSM8K', 'Winogrande']
    datasets = ['gsm', 'wino']
    
    for i, (dataset, label, color) in enumerate(zip(datasets, labels, colors)):
        l22_mean = results[22][f'{dataset}_stats']['mean']
        l23_mean = results[23][f'{dataset}_stats']['mean']
        l22_std = results[22][f'{dataset}_stats']['std']
        l23_std = results[23][f'{dataset}_stats']['std']
        
        x = [22, 23]
        y = [l22_mean, l23_mean]
        yerr = [l22_std, l23_std]
        
        ax.errorbar(x, y, yerr=yerr, marker='o', markersize=12, capsize=8, 
                    capthick=2, linewidth=2, label=label, color=color)
    
    ax.set_xlabel('Layer', fontsize=14)
    ax.set_ylabel('Mean Pairwise Distance', fontsize=14)
    ax.set_title('Layer-wise Mean Distance: GSM8K vs Winogrande\n'
                 '(Error bars = 1 std dev)', fontsize=14)
    ax.set_xticks([22, 23])
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gsm_wino_layer_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: gsm_wino_layer_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task-specific layer analysis")
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of samples per dataset")
    parser.add_argument("--n_tokens", type=int, default=200,
                        help="Number of last tokens to analyze per sample")
    args = parser.parse_args()
    
    run_experiment(args)