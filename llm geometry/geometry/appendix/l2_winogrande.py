"""
Winogrande: Within-Group Last-Token L2 Distance — Base vs Pruned (−L22,23)

Usage:
    python exp_wino_distance.py --n_samples 100
"""
import os
import argparse

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

DROP_LAYERS = {22, 23}
MODEL_PATH = os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct')

PROMPT_WINO = "Complete the following sentence by choosing the correct option.\n\nSentence: "
PROMPT_SUFFIX = "\nAnswer:"


def extract_last_token_all_layers(model, tokenizer, text, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    n_layers = len(model.model.layers)
    v = np.zeros((n_layers, model.config.hidden_size), dtype=np.float32)
    for L in range(n_layers):
        v[L] = outputs.hidden_states[L + 1][0, -1, :].float().cpu().numpy()
    return v


def within_group_mean_l2(vecs):
    n = vecs.shape[0]
    if n < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(n):
        diffs = vecs[i + 1:] - vecs[i]
        total += np.sqrt((diffs ** 2).sum(axis=1)).sum()
        count += len(diffs)
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--output_dir", type=str,
                        default=os.environ.get('TAPIOCA_WINO_OUTPUT', './runs/wino_distance'))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Winogrande
    wino_ds = load_dataset("winogrande", "winogrande_xl", split="validation")
    n = min(args.n_samples, len(wino_ds))

    texts = []
    for i in range(n):
        r = wino_ds[i]
        texts.append(f"{PROMPT_WINO}{r['sentence']}\n"
                     f"Option 1: {r['option1']}\nOption 2: {r['option2']}{PROMPT_SUFFIX}")

    print(f"Winogrande: {n} samples")

    # Extract for both models
    all_metrics = {}

    for model_tag, should_drop in [('base', False), ('pruned', True)]:
        print(f"\n{'='*60}")
        print(f"{'PRUNED (−L22,23)' if should_drop else 'BASE'} MODEL")
        print(f"{'='*60}")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16).to(device)
        if should_drop:
            orig = model.model.layers
            model.model.layers = nn.ModuleList([
                l for i, l in enumerate(orig) if i not in DROP_LAYERS
            ])
        model.eval()
        n_layers = len(model.model.layers)
        print(f"  Layers: {n_layers}")

        vecs = []
        for text in tqdm(texts, desc=model_tag):
            vecs.append(extract_last_token_all_layers(model, tokenizer, text, device))
        vecs = np.array(vecs)

        dists = np.zeros(n_layers)
        for L in range(n_layers):
            dists[L] = within_group_mean_l2(vecs[:, L, :])
        all_metrics[model_tag] = dists

        print(f"  L0={dists[0]:.2f}, L{n_layers-1}={dists[-1]:.2f}")

        del model; torch.cuda.empty_cache()

    # Plot
    n_base = len(all_metrics['base'])
    n_pruned = len(all_metrics['pruned'])
    base_x = np.arange(n_base)
    pruned_x = np.array([i for i in range(n_base) if i not in DROP_LAYERS])[:n_pruned]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#fafafa')

    ax.plot(base_x, all_metrics['base'], 'o-', color='#1a1a2e', lw=2.5,
            markersize=4, label='Base (32 layers)', alpha=0.9)
    ax.plot(pruned_x, all_metrics['pruned'][:len(pruned_x)], 's--',
            color='#e63946', lw=2.5, markersize=4,
            label='Pruned (−L22,23)', alpha=0.9)

    for dl in sorted(DROP_LAYERS):
        ax.axvline(dl, color='#ff8c00', ls=':', lw=2, alpha=0.7)

    ax.set_xlabel('Layer (0-indexed)', fontsize=12, fontfamily='serif')
    ax.set_ylabel('Mean L2 Distance', fontsize=12, fontfamily='serif')
    ax.set_title(f'Winogrande (n={n}): Within-Group Last-Token L2 Distance\n'
                 f'Base vs Pruned (−L22,23)',
                 fontsize=13, fontfamily='serif', fontweight='bold', color='#1a1a1a')
    ax.legend(fontsize=10, prop={'family': 'serif'}, frameon=True,
              facecolor='white', edgecolor='#ddd')
    ax.set_xticks(np.arange(0, n_base, 2))
    ax.grid(True, alpha=0.15, color='#ccc', lw=0.3)
    for sp in ax.spines.values(): sp.set_color('#ccc'); sp.set_linewidth(0.5)
    ax.tick_params(labelsize=9, colors='#555')

    plt.tight_layout()
    path = os.path.join(args.output_dir, 'winogrande_base_vs_pruned.png')
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nPlot saved: {path}")

    np.savez(os.path.join(args.output_dir, "wino_distance_data.npz"),
             base=all_metrics['base'], pruned=all_metrics['pruned'])
    print("Done!")


if __name__ == "__main__":
    main()