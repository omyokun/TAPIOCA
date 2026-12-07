"""
Generic Last-Token L2 Distance — Base vs Pruned
=================================================
Computes within-group mean pairwise L2 distance of last-token
representations across all layers, then plots base vs pruned.

No prompt wrapping — raw questions only.

Usage:
    python exp_distance.py --dataset gsm8k --drop_layers 22 23 --n_samples 100
    python exp_distance.py --dataset gsm8k --drop_layers 4 9 --n_samples 100
    python exp_distance.py --dataset arc_easy --drop_layers 22 23 --n_samples 100
    python exp_distance.py --dataset arc_challenge --drop_layers 22 23 --n_samples 100
    python exp_distance.py --dataset winogrande --drop_layers 22 23 --n_samples 100
    python exp_distance.py --dataset boolq --drop_layers 22 23 --n_samples 100
    python exp_distance.py --dataset hellaswag --drop_layers 22 23 --n_samples 100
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

MODEL_PATH = os.environ.get('TAPIOCA_APPENDIX_MODEL', './models/appendix_model')


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders — raw text, no prompt
# ═══════════════════════════════════════════════════════════════════════════════

def load_texts(dataset_name, n_samples):
    if dataset_name == 'gsm8k':
        ds = load_dataset("openai/gsm8k", "main", split="test")
        n = min(n_samples, len(ds))
        return [ds[i]["question"] for i in range(n)], n

    elif dataset_name == 'arc_easy':
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        n = min(n_samples, len(ds))
        texts = []
        for i in range(n):
            q = ds[i]["question"]
            choices = ds[i]["choices"]
            choice_str = " ".join([f"({l}) {t}" for l, t in
                                    zip(choices["label"], choices["text"])])
            texts.append(f"{q} {choice_str}")
        return texts, n

    elif dataset_name == 'arc_challenge':
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        n = min(n_samples, len(ds))
        texts = []
        for i in range(n):
            q = ds[i]["question"]
            choices = ds[i]["choices"]
            choice_str = " ".join([f"({l}) {t}" for l, t in
                                    zip(choices["label"], choices["text"])])
            texts.append(f"{q} {choice_str}")
        return texts, n

    elif dataset_name == 'winogrande':
        ds = load_dataset("winogrande", "winogrande_xl", split="validation")
        n = min(n_samples, len(ds))
        texts = [f"{ds[i]['sentence']} Option 1: {ds[i]['option1']} Option 2: {ds[i]['option2']}"
                 for i in range(n)]
        return texts, n

    elif dataset_name == 'boolq':
        ds = load_dataset("google/boolq", split="validation")
        n = min(n_samples, len(ds))
        texts = [f"{ds[i]['passage']} {ds[i]['question']}" for i in range(n)]
        return texts, n

    elif dataset_name == 'hellaswag':
        ds = load_dataset("Rowan/hellaswag", split="validation")
        n = min(n_samples, len(ds))
        texts = [ds[i]["ctx"] for i in range(n)]
        return texts, n

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Supported: gsm8k, arc_easy, arc_challenge, winogrande, boolq, hellaswag")


# ═══════════════════════════════════════════════════════════════════════════════
# Core functions
# ═══════════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="gsm8k, arc_easy, arc_challenge, winogrande, boolq, hellaswag")
    parser.add_argument("--drop_layers", type=int, nargs="+", required=True,
                        help="Layer indices to drop (0-indexed)")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    drop_set = set(args.drop_layers)
    drop_str = ",".join(str(d) for d in sorted(drop_set))

    if args.output_dir is None:
        args.output_dir = f"./runs/{args.dataset}_L{drop_str.replace(',','_')}"
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}, Drop: L{drop_str}, Samples: {args.n_samples}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts, n = load_texts(args.dataset, args.n_samples)
    print(f"Loaded {n} samples")

    all_metrics = {}

    for model_tag, should_drop in [('base', False), ('pruned', True)]:
        print(f"\n{'='*60}")
        print(f"{'PRUNED (−L' + drop_str + ')' if should_drop else 'BASE'} MODEL")
        print(f"{'='*60}")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16).to(device)
        if should_drop:
            orig = model.model.layers
            model.model.layers = nn.ModuleList([
                l for i, l in enumerate(orig) if i not in drop_set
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

    # ── Plot ──────────────────────────────────────────────────────────────
    n_base = len(all_metrics['base'])
    n_pruned = len(all_metrics['pruned'])
    base_x = np.arange(n_base)
    pruned_x = np.array([i for i in range(n_base) if i not in drop_set])[:n_pruned]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#fafafa')

    ax.plot(base_x, all_metrics['base'], 'o-', color='#1a1a2e', lw=2.5,
            markersize=4, label='Base (32 layers)', alpha=0.9)
    ax.plot(pruned_x, all_metrics['pruned'][:len(pruned_x)], 's--',
            color='#e63946', lw=2.5, markersize=4,
            label=f'Pruned (−L{drop_str})', alpha=0.9)

    for dl in sorted(drop_set):
        ax.axvline(dl, color='#ff8c00', ls=':', lw=2, alpha=0.7)

    ax.set_xlabel('Layer (0-indexed)', fontsize=12, fontfamily='serif')
    ax.set_ylabel('Mean L2 Distance', fontsize=12, fontfamily='serif')
    ax.set_title(f'{args.dataset} (n={n}): Within-Group Last-Token L2 Distance\n'
                 f'Base vs Pruned (−L{drop_str})',
                 fontsize=13, fontfamily='serif', fontweight='bold', color='#1a1a1a')
    ax.legend(fontsize=10, prop={'family': 'serif'}, frameon=True,
              facecolor='white', edgecolor='#ddd')
    ax.set_xticks(np.arange(0, n_base, 2))
    ax.grid(True, alpha=0.15, color='#ccc', lw=0.3)
    for sp in ax.spines.values():
        sp.set_color('#ccc'); sp.set_linewidth(0.5)
    ax.tick_params(labelsize=9, colors='#555')

    plt.tight_layout()
    fname = f'{args.dataset}_base_vs_pruned_L{drop_str.replace(",","_")}'
    path = os.path.join(args.output_dir, f'{fname}.png')
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nPlot saved: {path}")

    np.savez(os.path.join(args.output_dir, f'{fname}_data.npz'),
             base=all_metrics['base'], pruned=all_metrics['pruned'])
    print("Done!")


if __name__ == "__main__":
    main()