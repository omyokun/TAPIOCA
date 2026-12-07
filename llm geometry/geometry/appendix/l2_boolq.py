"""
BoolQ: Within-Group Last-Token L2 Distance — Base vs Pruned

Usage:
    python l2_boolq.py --n_samples 100
    python l2_boolq.py --n_samples 200 --drop_layers 14 16 20 26 29
"""

import os
import argparse

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["HF_DATASETS_CACHE"] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

DEFAULT_DROP_LAYERS = [14, 16, 20, 26, 29]
MODEL_PATH = os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged')

PROMPT_BOOLQ = "Answer the following yes/no question based on the passage.\n\nPassage: "
PROMPT_SUFFIX = "\nAnswer:"


def format_drop_label(drop_layers):
    if not drop_layers:
        return "none"
    return ",".join(f"L{x}" for x in sorted(drop_layers))


def extract_last_token_all_layers(model, tokenizer, text, device, max_length=512):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states[1:]
    n_layers = len(hidden_states)
    hidden_size = model.config.hidden_size

    vec = np.zeros((n_layers, hidden_size), dtype=np.float32)
    for layer_idx, h in enumerate(hidden_states):
        vec[layer_idx] = h[0, -1, :].float().cpu().numpy()

    return vec


def within_group_mean_l2(vecs):
    n = vecs.shape[0]
    if n < 2:
        return 0.0

    total = 0.0
    count = 0
    for i in range(n - 1):
        diffs = vecs[i + 1 :] - vecs[i]
        total += np.linalg.norm(diffs, axis=1).sum()
        count += diffs.shape[0]

    return total / count


def build_boolq_texts(n_samples):
    boolq_ds = load_dataset("google/boolq", split="validation")
    n = min(n_samples, len(boolq_ds))

    texts = []
    for i in range(n):
        row = boolq_ds[i]
        text = (
            f"{PROMPT_BOOLQ}{row['passage']}\n\n"
            f"Question: {row['question']}"
            f"{PROMPT_SUFFIX}"
        )
        texts.append(text)

    return texts, n


def load_model(model_path, device, drop_layers=None):
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
    )

    if drop_layers:
        original_layers = model.model.layers
        model.model.layers = nn.ModuleList(
            [layer for idx, layer in enumerate(original_layers) if idx not in drop_layers]
        )

    model = model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument(
        "--drop_layers",
        type=int,
        nargs="*",
        default=DEFAULT_DROP_LAYERS,
        help="0-indexed transformer layers to remove for the pruned model",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=MODEL_PATH,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.environ.get('TAPIOCA_BOOLQ_OUTPUT', './runs/boolq_distance'),
    )
    args = parser.parse_args()

    drop_layers = sorted(set(args.drop_layers))
    drop_label = format_drop_label(drop_layers)

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Drop layers: {drop_layers if drop_layers else 'none'}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts, n = build_boolq_texts(args.n_samples)
    print(f"BoolQ validation samples: {n}")

    all_metrics = {}

    for model_tag, should_drop in [("base", False), ("pruned", True)]:
        print(f"\n{'=' * 60}")
        print(f"{'PRUNED' if should_drop else 'BASE'} MODEL")
        print(f"{'=' * 60}")

        model = load_model(
            model_path=args.model_path,
            device=device,
            drop_layers=drop_layers if should_drop else None,
        )

        n_layers = len(model.model.layers)
        print(f"Layers: {n_layers}")

        vecs = []
        for text in tqdm(texts, desc=model_tag):
            vecs.append(extract_last_token_all_layers(model, tokenizer, text, device))
        vecs = np.array(vecs)

        dists = np.zeros(n_layers, dtype=np.float32)
        for layer_idx in range(n_layers):
            dists[layer_idx] = within_group_mean_l2(vecs[:, layer_idx, :])

        all_metrics[model_tag] = dists
        print(f"L0 = {dists[0]:.2f}, L{n_layers - 1} = {dists[-1]:.2f}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_base = len(all_metrics["base"])
    n_pruned = len(all_metrics["pruned"])

    base_x = np.arange(n_base)
    pruned_x = np.array([i for i in range(n_base) if i not in drop_layers])[:n_pruned]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")

    ax.plot(
        base_x,
        all_metrics["base"],
        "o-",
        color="#1a1a2e",
        lw=2.5,
        markersize=4,
        label=f"Base ({n_base} layers)",
        alpha=0.9,
    )
    ax.plot(
        pruned_x,
        all_metrics["pruned"][: len(pruned_x)],
        "s--",
        color="#e63946",
        lw=2.5,
        markersize=4,
        label=f"Pruned (-{drop_label})",
        alpha=0.9,
    )

    for dropped_layer in drop_layers:
        ax.axvline(dropped_layer, color="#ff8c00", ls=":", lw=2, alpha=0.7)

    ax.set_xlabel("Layer (0-indexed)", fontsize=12, fontfamily="serif")
    ax.set_ylabel("Mean L2 Distance", fontsize=12, fontfamily="serif")
    ax.set_title(
        f"BoolQ (n={n}): Within-Group Last-Token L2 Distance\n"
        f"Base vs Pruned (-{drop_label})",
        fontsize=13,
        fontfamily="serif",
        fontweight="bold",
        color="#1a1a1a",
    )
    ax.legend(
        fontsize=10,
        prop={"family": "serif"},
        frameon=True,
        facecolor="white",
        edgecolor="#ddd",
    )
    ax.set_xticks(np.arange(0, n_base, 2))
    ax.grid(True, alpha=0.15, color="#ccc", lw=0.3)

    for spine in ax.spines.values():
        spine.set_color("#ccc")
        spine.set_linewidth(0.5)

    ax.tick_params(labelsize=9, colors="#555")

    plt.tight_layout()

    png_path = os.path.join(args.output_dir, "boolq_base_vs_pruned.png")
    pdf_path = os.path.join(args.output_dir, "boolq_base_vs_pruned.pdf")
    npz_path = os.path.join(args.output_dir, "boolq_distance_data.npz")

    plt.savefig(png_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close()

    np.savez(
        npz_path,
        base=all_metrics["base"],
        pruned=all_metrics["pruned"],
        drop_layers=np.array(drop_layers, dtype=np.int32),
    )

    print(f"\nPlot saved: {png_path}")
    print(f"Data saved: {npz_path}")
    print("Done!")


if __name__ == "__main__":
    main()
