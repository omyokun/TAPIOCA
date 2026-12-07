#!/usr/bin/env python3
"""
Plot more informative diagnostics for learned W matrices.

Why this script exists:
Raw singular values of W are often clustered near 1 because transformer blocks
are close to identity maps. To reveal differences between layers, we instead
look at:
  1. singular values of Delta = W - I
  2. on-data norm gain ||Wx|| / ||x||
  3. on-data update size ||(W-I)x|| / ||x||
  4. cosine similarity cos(x, Wx)
  5. cross-layer summary bars

Saves one multi-panel PNG per layer plus one cross-layer summary figure.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C


EPS = 1e-12


def parse_args():
    parser = argparse.ArgumentParser(description="Plot W action diagnostics for all learned layers.")
    parser.add_argument("--w_dir", type=str, default=str(C.W_DIR), help="Directory containing W_layer_*.pt")
    parser.add_argument(
        "--matrix_prefix",
        type=str,
        default="W_layer",
        help="Matrix filename prefix before _<layer>.pt, e.g. W_layer or W_closedform_layer",
    )
    parser.add_argument(
        "--matrix_label",
        type=str,
        default="W",
        help="Human-readable matrix label for plot titles, e.g. W or W closed-form",
    )
    parser.add_argument(
        "--activations_dir",
        type=str,
        default=str(C.ACTIVATIONS_DIR),
        help="Directory containing layer_*.pt activation files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(C.ROOT / "w_operator_action_diagnostics"),
        help="Directory to save diagnostic plots",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=None,
        help="Specific layers to analyze. If omitted, all W_layer_*.pt files are used.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=8192,
        help="Maximum activation rows per layer for on-data diagnostics",
    )
    parser.add_argument(
        "--num_bins",
        type=int,
        default=80,
        help="Histogram bins per subplot",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=C.RANDOM_SEED,
        help="Seed for activation subsampling",
    )
    return parser.parse_args()


def to_float(x) -> float:
    return float(x)


def matrix_path(w_dir: Path, matrix_prefix: str, layer: int) -> Path:
    return w_dir / f"{matrix_prefix}_{layer}.pt"


def discover_layers(w_dir: Path, matrix_prefix: str) -> list[int]:
    layers = []
    pattern = re.compile(rf"^{re.escape(matrix_prefix)}_(\d+)\.pt$")
    for path in w_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            layers.append(int(match.group(1)))
    return sorted(layers)


def tensor_stats(values: torch.Tensor) -> dict:
    values = values.detach().float().cpu()
    qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=values.dtype)
    qv = torch.quantile(values, qs)
    return {
        "mean": to_float(values.mean()),
        "std": to_float(values.std(unbiased=False)),
        "min": to_float(values.min()),
        "max": to_float(values.max()),
        "p05": to_float(qv[0]),
        "p25": to_float(qv[1]),
        "median": to_float(qv[2]),
        "p75": to_float(qv[3]),
        "p95": to_float(qv[4]),
    }


def effective_rank(z: torch.Tensor) -> float:
    z = z.float()
    z = z - z.mean(dim=0, keepdim=True)
    gram = z @ z.T
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0)
    probs = eigvals / eigvals.sum().clamp_min(EPS)
    mask = probs > 0
    entropy = -(probs[mask] * torch.log(probs[mask])).sum()
    return to_float(torch.exp(entropy))


def sample_xy(path: Path, sample_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    x = data["x"].float()
    y = data["y"].float()
    total = x.shape[0]
    if total > sample_size:
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randperm(total, generator=gen)[:sample_size]
        x = x[idx]
        y = y[idx]
    return x, y, total


def compute_layer_diagnostics(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[dict, dict]:
    w = w.float()
    eye = torch.eye(w.shape[0], dtype=w.dtype)
    delta = w - eye

    s_delta = torch.linalg.svdvals(delta).detach().cpu()
    s_delta, _ = torch.sort(s_delta, descending=True)

    wx = x @ w.T
    dx = x @ delta.T

    x_norm = x.norm(dim=-1).clamp_min(1e-8)
    y_norm = y.norm(dim=-1).clamp_min(1e-8)
    wx_norm = wx.norm(dim=-1).clamp_min(1e-8)
    dx_norm = dx.norm(dim=-1).clamp_min(1e-8)

    gain = (wx_norm / x_norm).cpu()
    update_ratio = (dx_norm / x_norm).cpu()
    cos_x_wx = ((x * wx).sum(dim=-1) / (x_norm * wx_norm)).clamp(-1, 1).cpu()
    cos_wx_y = ((wx * y).sum(dim=-1) / (wx_norm * y_norm)).clamp(-1, 1).cpu()

    eff_rank_x = effective_rank(x[: min(1024, x.shape[0])])
    eff_rank_wx = effective_rank(wx[: min(1024, wx.shape[0])].cpu())

    scalar_metrics = {
        "delta_singular_values": {
            "max": to_float(s_delta.max()),
            "median": to_float(torch.median(s_delta)),
            "min": to_float(s_delta.min()),
            "stable_rank": to_float(s_delta.pow(2).sum() / s_delta.max().pow(2).clamp_min(EPS)),
            "top10_energy_frac": to_float(s_delta[: min(10, s_delta.numel())].pow(2).sum() / s_delta.pow(2).sum().clamp_min(EPS)),
            "top50_energy_frac": to_float(s_delta[: min(50, s_delta.numel())].pow(2).sum() / s_delta.pow(2).sum().clamp_min(EPS)),
        },
        "gain": tensor_stats(gain),
        "update_ratio": tensor_stats(update_ratio),
        "cos_x_Wx": tensor_stats(cos_x_wx),
        "cos_Wx_y": tensor_stats(cos_wx_y),
        "effective_rank": {
            "x": eff_rank_x,
            "Wx": eff_rank_wx,
            "ratio_Wx_over_x": eff_rank_wx / max(eff_rank_x, EPS),
        },
    }
    arrays = {
        "delta_singular_values": s_delta,
        "gain": gain,
        "update_ratio": update_ratio,
        "cos_x_Wx": cos_x_wx,
        "cos_Wx_y": cos_wx_y,
    }
    return scalar_metrics, arrays


def plot_hist(ax, values: np.ndarray, bins: int, color: str, xlabel: str, title: str):
    hist, edges = np.histogram(values, bins=bins)
    widths = np.diff(edges)
    ax.bar(edges[:-1], hist, width=widths, align="edge", color=color, edgecolor="black", linewidth=0.3, alpha=0.85)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)


def main():
    args = parse_args()
    w_dir = Path(args.w_dir)
    activations_dir = Path(args.activations_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    layers = args.layers if args.layers is not None else discover_layers(w_dir, args.matrix_prefix)
    if not layers:
        raise FileNotFoundError(f"No {args.matrix_prefix}_*.pt files found in {w_dir}")

    print(f"Matrix directory: {w_dir}")
    print(f"Matrix prefix:    {args.matrix_prefix}")
    print(f"Activation dir:   {activations_dir}")
    print(f"Output dir:       {output_dir}")
    print(f"Layers found:     {layers}")

    summary = {
        "w_dir": str(w_dir),
        "matrix_prefix": args.matrix_prefix,
        "matrix_label": args.matrix_label,
        "activations_dir": str(activations_dir),
        "output_dir": str(output_dir),
        "layers": [],
        "missing": [],
    }

    cross_layer = {
        "layer": [],
        "delta_stable_rank": [],
        "update_ratio_median": [],
        "gain_median": [],
        "cos_x_Wx_median": [],
        "cos_Wx_y_median": [],
        "effective_rank_ratio": [],
    }

    for layer in layers:
        w_path = matrix_path(w_dir, args.matrix_prefix, layer)
        act_path = activations_dir / f"layer_{layer}.pt"
        if not w_path.exists() or not act_path.exists():
            summary["missing"].append(
                {"layer": layer, "w_exists": w_path.exists(), "activations_exists": act_path.exists()}
            )
            continue

        print(f"Analyzing layer {layer}")
        w = torch.load(w_path, map_location="cpu", weights_only=True).float()
        x, y, total_rows = sample_xy(act_path, args.sample_size, args.seed + layer)
        metrics, arrays = compute_layer_diagnostics(w, x, y)

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        delta_sv = arrays["delta_singular_values"].numpy()
        plot_hist(
            axes[0, 0],
            np.log10(delta_sv + 1e-12),
            bins=args.num_bins,
            color="#4c78a8",
            xlabel="log10 singular values of (W - I)",
            title="Update Spectrum",
        )

        gain = arrays["gain"].numpy()
        plot_hist(
            axes[0, 1],
            gain,
            bins=args.num_bins,
            color="#f58518",
            xlabel="||Wx|| / ||x||",
            title="On-Data Norm Gain",
        )
        axes[0, 1].axvline(1.0, linestyle="--", color="#d62728", linewidth=1.0)

        update_ratio = arrays["update_ratio"].numpy()
        plot_hist(
            axes[1, 0],
            update_ratio,
            bins=args.num_bins,
            color="#54a24b",
            xlabel="||(W - I)x|| / ||x||",
            title="Relative Update Size",
        )

        cos_x_wx = arrays["cos_x_Wx"].numpy()
        plot_hist(
            axes[1, 1],
            cos_x_wx,
            bins=args.num_bins,
            color="#b279a2",
            xlabel="cos(x, Wx)",
            title="Direction Preservation",
        )
        axes[1, 1].axvline(1.0, linestyle="--", color="#d62728", linewidth=1.0)

        fig.suptitle(f"Layer {layer}: {args.matrix_label} Action Diagnostics", fontsize=14)
        summary_text = (
            f"Delta stable rank: {metrics['delta_singular_values']['stable_rank']:.2f}\n"
            f"Median gain: {metrics['gain']['median']:.3f}\n"
            f"Median update: {metrics['update_ratio']['median']:.3f}\n"
            f"Median cos(x, Wx): {metrics['cos_x_Wx']['median']:.4f}\n"
            f"Median cos(Wx, y): {metrics['cos_Wx_y']['median']:.4f}\n"
            f"Eff-rank ratio Wx/x: {metrics['effective_rank']['ratio_Wx_over_x']:.3f}\n"
            f"Rows sampled: {x.shape[0]} / {total_rows}"
        )
        fig.text(
            0.985,
            0.50,
            summary_text,
            ha="right",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.95, "edgecolor": "#cccccc"},
        )
        fig.tight_layout(rect=[0.02, 0.02, 0.92, 0.96])

        plot_path = output_dir / f"layer_{layer}_diagnostics.png"
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        layer_record = {
            "layer": layer,
            "w_path": str(w_path),
            "activation_path": str(act_path),
            "plot_path": str(plot_path),
            "metrics": metrics,
        }
        summary["layers"].append(layer_record)

        cross_layer["layer"].append(layer)
        cross_layer["delta_stable_rank"].append(metrics["delta_singular_values"]["stable_rank"])
        cross_layer["update_ratio_median"].append(metrics["update_ratio"]["median"])
        cross_layer["gain_median"].append(metrics["gain"]["median"])
        cross_layer["cos_x_Wx_median"].append(metrics["cos_x_Wx"]["median"])
        cross_layer["cos_Wx_y_median"].append(metrics["cos_Wx_y"]["median"])
        cross_layer["effective_rank_ratio"].append(metrics["effective_rank"]["ratio_Wx_over_x"])

        torch.save(arrays["delta_singular_values"], output_dir / f"layer_{layer}_delta_singular_values.pt")
        torch.save(arrays["gain"], output_dir / f"layer_{layer}_gain.pt")
        torch.save(arrays["update_ratio"], output_dir / f"layer_{layer}_update_ratio.pt")
        torch.save(arrays["cos_x_Wx"], output_dir / f"layer_{layer}_cos_x_Wx.pt")

    if not summary["layers"]:
        raise RuntimeError(
            "No layers were analyzed. Check that matching matrix files and activation files both exist."
        )

    if cross_layer["layer"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        layers_np = np.array(cross_layer["layer"])

        axes[0, 0].bar(layers_np, np.array(cross_layer["delta_stable_rank"]), color="#4c78a8")
        axes[0, 0].set_title("Delta Stable Rank")
        axes[0, 0].set_xlabel("Layer")
        axes[0, 0].set_ylabel("Stable rank of (W - I)")

        axes[0, 1].bar(layers_np, np.array(cross_layer["update_ratio_median"]), color="#54a24b")
        axes[0, 1].set_title("Median Relative Update Size")
        axes[0, 1].set_xlabel("Layer")
        axes[0, 1].set_ylabel("median ||(W-I)x|| / ||x||")

        axes[1, 0].bar(layers_np, np.array(cross_layer["gain_median"]), color="#f58518")
        axes[1, 0].axhline(1.0, linestyle="--", color="#d62728", linewidth=1.0)
        axes[1, 0].set_title("Median On-Data Gain")
        axes[1, 0].set_xlabel("Layer")
        axes[1, 0].set_ylabel("median ||Wx|| / ||x||")

        axes[1, 1].bar(layers_np, np.array(cross_layer["effective_rank_ratio"]), color="#b279a2")
        axes[1, 1].axhline(1.0, linestyle="--", color="#d62728", linewidth=1.0)
        axes[1, 1].set_title("Effective-Rank Ratio")
        axes[1, 1].set_xlabel("Layer")
        axes[1, 1].set_ylabel("eff-rank(Wx) / eff-rank(x)")

        for ax in axes.flat:
            ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

        fig.suptitle(f"Cross-Layer {args.matrix_label} Diagnostics", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(output_dir / "cross_layer_summary.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved diagnostics to {output_dir}")


if __name__ == "__main__":
    main()
