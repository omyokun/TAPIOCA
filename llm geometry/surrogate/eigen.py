#!/usr/bin/env python3
"""
Research-style analysis for learned W matrices.

For each saved W_layer_*.pt, this script studies:
  1. Operator geometry via singular values
  2. Residual update geometry via Delta = W - I
  3. On-data behavior on saved activations
  4. Effective-rank / covariance change on the activation manifold
  5. Polar decomposition (rotation-like vs stretch-like)
  6. Eigenvalue summaries and non-normality

It saves machine-readable JSON plus a concise Markdown summary.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch

import config as C


EPS = 1e-12


@dataclass
class LayerArtifacts:
    layer: int
    w_path: Path
    activation_path: Optional[Path]


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze learned W matrices.")
    parser.add_argument("--w_dir", type=str, default=str(C.W_DIR), help="Directory containing W_layer_*.pt")
    parser.add_argument(
        "--activations_dir",
        type=str,
        default=str(C.ACTIVATIONS_DIR),
        help="Directory containing layer_*.pt activation files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(C.ROOT / "analysis_results"),
        help="Where to save metrics and summary files",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=list(C.TARGET_LAYERS),
        help="Specific layers to analyze",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for linear algebra work",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=8192,
        help="Max activation rows to use for on-data metrics per layer",
    )
    parser.add_argument(
        "--cov_sample_size",
        type=int,
        default=1024,
        help="Rows to use for effective-rank / covariance metrics",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Chunk size for on-data batched evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=C.RANDOM_SEED,
        help="Random seed for activation subsampling",
    )
    return parser.parse_args()


def as_float(x) -> float:
    return float(x)


def tensor_stats(values: torch.Tensor) -> Dict[str, float]:
    values = values.detach().float().cpu()
    qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=values.dtype)
    quantiles = torch.quantile(values, qs)
    return {
        "mean": as_float(values.mean()),
        "std": as_float(values.std(unbiased=False)),
        "min": as_float(values.min()),
        "max": as_float(values.max()),
        "p05": as_float(quantiles[0]),
        "p25": as_float(quantiles[1]),
        "median": as_float(quantiles[2]),
        "p75": as_float(quantiles[3]),
        "p95": as_float(quantiles[4]),
    }


def energy_concentration(svals: torch.Tensor, topk: Iterable[int]) -> Dict[str, float]:
    energy = svals.pow(2)
    total = energy.sum().clamp_min(EPS)
    out = {}
    for k in topk:
        use_k = min(k, energy.numel())
        out[f"top{use_k}_energy_frac"] = as_float(energy[:use_k].sum() / total)
    return out


def stable_rank_from_svals(svals: torch.Tensor) -> float:
    return as_float(svals.pow(2).sum() / svals.max().pow(2).clamp_min(EPS))


def summarize_singular_values(svals: torch.Tensor) -> Dict[str, float]:
    svals = svals.detach().float().cpu()
    log_s = torch.log(svals.clamp_min(EPS))
    in_band_2 = ((svals >= 0.98) & (svals <= 1.02)).float().mean()
    in_band_5 = ((svals >= 0.95) & (svals <= 1.05)).float().mean()
    return {
        "max": as_float(svals.max()),
        "min": as_float(svals.min()),
        "median": as_float(torch.median(svals)),
        "mean": as_float(svals.mean()),
        "mean_log": as_float(log_s.mean()),
        "std_log": as_float(log_s.std(unbiased=False)),
        "frac_gt_1.01": as_float((svals > 1.01).float().mean()),
        "frac_gt_1.05": as_float((svals > 1.05).float().mean()),
        "frac_gt_1.10": as_float((svals > 1.10).float().mean()),
        "frac_lt_0.99": as_float((svals < 0.99).float().mean()),
        "frac_lt_0.95": as_float((svals < 0.95).float().mean()),
        "frac_lt_0.90": as_float((svals < 0.90).float().mean()),
        "frac_in_0.98_1.02": as_float(in_band_2),
        "frac_in_0.95_1.05": as_float(in_band_5),
        "stable_rank": stable_rank_from_svals(svals),
        "condition_number": as_float(svals.max() / svals.min().clamp_min(EPS)),
        **energy_concentration(svals, topk=[5, 10, 20, 50]),
    }


def summarize_eigenvalues(eigvals: torch.Tensor) -> Dict[str, float]:
    eigvals = eigvals.detach().cpu()
    eig_abs = eigvals.abs()
    eig_real = eigvals.real
    eig_imag = eigvals.imag.abs()
    return {
        "spectral_radius": as_float(eig_abs.max()),
        "mean_abs": as_float(eig_abs.mean()),
        "median_abs": as_float(torch.median(eig_abs)),
        "frac_abs_lt_1.0": as_float((eig_abs < 1.0).float().mean()),
        "frac_abs_in_0.95_1.05": as_float(((eig_abs >= 0.95) & (eig_abs <= 1.05)).float().mean()),
        "frac_real_gt_1.0": as_float((eig_real > 1.0).float().mean()),
        "frac_nontrivial_imag": as_float((eig_imag > 1e-5).float().mean()),
    }


def effective_rank_stats(z: torch.Tensor) -> Dict[str, float]:
    """
    Estimate covariance-spectrum properties from a sample matrix z of shape (n, d)
    using the smaller Gram matrix z z^T.
    """
    z = z.float()
    n = z.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 samples for effective-rank stats.")
    z = z - z.mean(dim=0, keepdim=True)
    gram = (z @ z.T) / max(n - 1, 1)
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0)
    trace = eigvals.sum().clamp_min(EPS)
    p = eigvals / trace
    nz = p > 0
    entropy = -(p[nz] * torch.log(p[nz])).sum()
    return {
        "trace": as_float(trace),
        "participation_ratio": as_float(trace.pow(2) / eigvals.pow(2).sum().clamp_min(EPS)),
        "entropy_effective_rank": as_float(torch.exp(entropy)),
        "top1_var_frac": as_float(eigvals[-1] / trace),
        "top5_var_frac": as_float(eigvals[-min(5, n):].sum() / trace),
        "top10_var_frac": as_float(eigvals[-min(10, n):].sum() / trace),
        "nonzero_rank_estimate": int((eigvals > 1e-9).sum().item()),
    }


def sample_activations(path: Path, sample_size: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    data = torch.load(path, map_location="cpu")
    x = data["x"].float()
    y = data["y"].float()
    total_n = x.shape[0]
    if total_n > sample_size:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(total_n, generator=g)[:sample_size]
        x = x[idx]
        y = y[idx]
    return x, y, total_n


def compute_operator_metrics(w: torch.Tensor, device: str) -> Tuple[Dict, Dict[str, torch.Tensor]]:
    t0 = time.time()
    w = w.float().to(device)
    d = w.shape[0]
    eye = torch.eye(d, device=device, dtype=w.dtype)
    delta = w - eye

    u, svals, vh = torch.linalg.svd(w, full_matrices=False)
    delta_svals = torch.linalg.svdvals(delta)
    eigvals = torch.linalg.eigvals(w)

    q = u @ vh
    v = vh.mT
    p = (v * svals.unsqueeze(0)) @ v.mT

    w_fro = torch.linalg.matrix_norm(w, ord="fro").clamp_min(EPS)
    delta_fro = torch.linalg.matrix_norm(delta, ord="fro")
    commutator = w.mT @ w - w @ w.mT
    non_normality = torch.linalg.matrix_norm(commutator, ord="fro") / w_fro.pow(2)

    polar_q_dist = torch.linalg.matrix_norm(q - eye, ord="fro") / math.sqrt(d)
    polar_p_dist = torch.linalg.matrix_norm(p - eye, ord="fro") / math.sqrt(d)

    metrics = {
        "shape": list(w.shape),
        "operator_runtime_sec": as_float(time.time() - t0),
        "fro_norm": as_float(w_fro),
        "delta_fro_norm": as_float(delta_fro),
        "delta_to_identity_fro_ratio": as_float(delta_fro / math.sqrt(d)),
        "singular_values": summarize_singular_values(svals),
        "delta_singular_values": {
            **summarize_singular_values(delta_svals),
            **energy_concentration(delta_svals.detach().float().cpu(), topk=[5, 10, 20, 50]),
        },
        "eigenvalues": summarize_eigenvalues(eigvals),
        "non_normality": as_float(non_normality),
        "polar": {
            "Q_distance_to_I": as_float(polar_q_dist),
            "P_distance_to_I": as_float(polar_p_dist),
            "Q_over_P_distance_ratio": as_float(polar_q_dist / max(as_float(polar_p_dist), EPS)),
        },
    }
    tensors = {
        "singular_values": svals.detach().cpu(),
        "delta_singular_values": delta_svals.detach().cpu(),
        "eigenvalues_real_imag": torch.stack([eigvals.real.detach().cpu(), eigvals.imag.detach().cpu()], dim=1),
    }
    return metrics, tensors


def compute_on_data_metrics(
    w: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    cov_sample_size: int,
    chunk_size: int,
    device: str,
) -> Dict:
    w = w.float().to(device)
    delta = w - torch.eye(w.shape[0], device=device, dtype=w.dtype)
    x = x.float()
    y = y.float()

    gain_w_list = []
    gain_true_list = []
    delta_gain_list = []
    cos_x_wx_list = []
    cos_wx_y_list = []
    cos_x_y_list = []
    mse_list = []
    rel_err_list = []

    for start in range(0, x.shape[0], chunk_size):
        xb = x[start : start + chunk_size].to(device)
        yb = y[start : start + chunk_size].to(device)
        wx = xb @ w.T
        dx = xb @ delta.T

        x_norm = xb.norm(dim=-1).clamp_min(1e-8)
        y_norm = yb.norm(dim=-1).clamp_min(1e-8)
        wx_norm = wx.norm(dim=-1).clamp_min(1e-8)
        dx_norm = dx.norm(dim=-1).clamp_min(1e-8)

        gain_w_list.append((wx_norm / x_norm).detach().cpu())
        gain_true_list.append((y_norm / x_norm).detach().cpu())
        delta_gain_list.append((dx_norm / x_norm).detach().cpu())

        cos_x_wx_list.append(((xb * wx).sum(dim=-1) / (x_norm * wx_norm)).detach().cpu())
        cos_wx_y_list.append(((wx * yb).sum(dim=-1) / (wx_norm * y_norm)).detach().cpu())
        cos_x_y_list.append(((xb * yb).sum(dim=-1) / (x_norm * y_norm)).detach().cpu())

        mse_list.append((wx - yb).pow(2).mean(dim=-1).detach().cpu())
        rel_err_list.append(((wx - yb).norm(dim=-1) / y_norm).detach().cpu())

    gain_w = torch.cat(gain_w_list)
    gain_true = torch.cat(gain_true_list)
    delta_gain = torch.cat(delta_gain_list)
    cos_x_wx = torch.cat(cos_x_wx_list).clamp(-1, 1)
    cos_wx_y = torch.cat(cos_wx_y_list).clamp(-1, 1)
    cos_x_y = torch.cat(cos_x_y_list).clamp(-1, 1)
    mse = torch.cat(mse_list)
    rel_err = torch.cat(rel_err_list)

    cov_n = min(cov_sample_size, x.shape[0])
    x_cov = x[:cov_n]
    y_cov = y[:cov_n]
    wx_cov = x_cov @ w.detach().cpu().T

    cov_x = effective_rank_stats(x_cov)
    cov_y = effective_rank_stats(y_cov)
    cov_wx = effective_rank_stats(wx_cov)

    return {
        "num_sampled_points": int(x.shape[0]),
        "gain_W": tensor_stats(gain_w),
        "gain_true_layer": tensor_stats(gain_true),
        "gain_delta": tensor_stats(delta_gain),
        "cos_x_Wx": tensor_stats(cos_x_wx),
        "cos_Wx_y": tensor_stats(cos_wx_y),
        "cos_x_y": tensor_stats(cos_x_y),
        "mse_per_row": tensor_stats(mse),
        "relative_error_norm": tensor_stats(rel_err),
        "covariance": {
            "x": cov_x,
            "y": cov_y,
            "Wx": cov_wx,
            "Wx_vs_x_entropy_rank_ratio": as_float(
                cov_wx["entropy_effective_rank"] / max(cov_x["entropy_effective_rank"], EPS)
            ),
            "y_vs_x_entropy_rank_ratio": as_float(
                cov_y["entropy_effective_rank"] / max(cov_x["entropy_effective_rank"], EPS)
            ),
            "Wx_vs_x_participation_ratio": as_float(
                cov_wx["participation_ratio"] / max(cov_x["participation_ratio"], EPS)
            ),
            "y_vs_x_participation_ratio": as_float(
                cov_y["participation_ratio"] / max(cov_x["participation_ratio"], EPS)
            ),
            "Wx_vs_x_trace_ratio": as_float(cov_wx["trace"] / max(cov_x["trace"], EPS)),
            "y_vs_x_trace_ratio": as_float(cov_y["trace"] / max(cov_x["trace"], EPS)),
        },
    }


def delta_low_rank(delta_metrics: Dict, dim: int) -> bool:
    stable_rank = delta_metrics["stable_rank"]
    top20_energy = delta_metrics.get("top20_energy_frac", 0.0)
    return (stable_rank <= max(32.0, 0.03 * dim)) or (top20_energy >= 0.80)


def interpret_layer(layer_metrics: Dict) -> Dict:
    sv = layer_metrics["operator"]["singular_values"]
    dsv = layer_metrics["operator"]["delta_singular_values"]
    eig = layer_metrics["operator"]["eigenvalues"]
    polar = layer_metrics["operator"]["polar"]
    non_normality = layer_metrics["operator"]["non_normality"]
    dim = layer_metrics["operator"]["shape"][0]
    on_data = layer_metrics.get("on_data")

    data_available = on_data is not None
    low_rank_delta = delta_low_rank(dsv, dim)

    score = {
        "near_identity_feature_editor": 0,
        "selective_amplifier": 0,
        "compressive_or_denoising": 0,
        "mixer_or_rotator": 0,
        "shear_like": 0,
    }
    evidence: Dict[str, List[str]] = {k: [] for k in score}

    if sv["frac_in_0.95_1.05"] >= 0.80:
        score["near_identity_feature_editor"] += 1
        evidence["near_identity_feature_editor"].append(
            f"{sv['frac_in_0.95_1.05']:.1%} of singular values lie in [0.95, 1.05]."
        )
    if low_rank_delta:
        score["near_identity_feature_editor"] += 1
        score["selective_amplifier"] += 1
        evidence["near_identity_feature_editor"].append(
            f"Delta looks low-rank-ish: stable rank {dsv['stable_rank']:.2f}, top-20 energy {dsv['top20_energy_frac']:.1%}."
        )
        evidence["selective_amplifier"].append(
            f"Delta is concentrated in a small subspace: stable rank {dsv['stable_rank']:.2f}, top-20 energy {dsv['top20_energy_frac']:.1%}."
        )
    if sv["max"] >= 1.15:
        score["selective_amplifier"] += 1
        evidence["selective_amplifier"].append(f"Top singular value is {sv['max']:.3f}, so some direction is clearly amplified.")
    if sv["frac_gt_1.10"] <= 0.15:
        score["selective_amplifier"] += 1
        evidence["selective_amplifier"].append(
            f"Only {sv['frac_gt_1.10']:.1%} of singular values exceed 1.10, so expansion is selective rather than global."
        )
    if sv["frac_lt_0.99"] >= 0.60:
        score["compressive_or_denoising"] += 1
        evidence["compressive_or_denoising"].append(
            f"{sv['frac_lt_0.99']:.1%} of singular values are below 0.99."
        )
    if eig["frac_abs_in_0.95_1.05"] >= 0.80 and non_normality >= 0.15:
        score["shear_like"] += 2
        evidence["shear_like"].append(
            f"Eigenvalue magnitudes look mild ({eig['frac_abs_in_0.95_1.05']:.1%} in [0.95,1.05]) but non-normality is high at {non_normality:.3f}."
        )
    if sv["frac_in_0.95_1.05"] >= 0.80 and polar["Q_over_P_distance_ratio"] >= 1.20:
        score["mixer_or_rotator"] += 1
        evidence["mixer_or_rotator"].append(
            f"Singular values stay near 1 while the rotation-like factor dominates stretch: Q/P distance ratio {polar['Q_over_P_distance_ratio']:.2f}."
        )

    if data_available:
        gain_w = on_data["gain_W"]
        cos_wx_y = on_data["cos_Wx_y"]
        cos_x_wx = on_data["cos_x_Wx"]
        cov = on_data["covariance"]

        if abs(gain_w["median"] - 1.0) <= 0.05:
            score["near_identity_feature_editor"] += 1
            evidence["near_identity_feature_editor"].append(
                f"Median on-data gain ||Wx||/||x|| is {gain_w['median']:.3f}, close to 1."
            )
            score["mixer_or_rotator"] += 1
            evidence["mixer_or_rotator"].append(
                f"Median on-data gain stays near 1 at {gain_w['median']:.3f}."
            )
        if cos_wx_y["median"] >= 0.98:
            score["near_identity_feature_editor"] += 1
            evidence["near_identity_feature_editor"].append(
                f"Median cos(Wx, y) is {cos_wx_y['median']:.4f}, so W tracks the true layer output closely."
            )
        if gain_w["median"] < 0.98:
            score["compressive_or_denoising"] += 1
            evidence["compressive_or_denoising"].append(
                f"Median on-data gain is {gain_w['median']:.3f}, indicating contraction on typical activations."
            )
        if cov["Wx_vs_x_entropy_rank_ratio"] < 0.95:
            score["compressive_or_denoising"] += 1
            evidence["compressive_or_denoising"].append(
                f"Effective rank falls to {cov['Wx_vs_x_entropy_rank_ratio']:.3f}x of the input manifold."
            )
        if cos_x_wx["median"] < 0.95 and polar["Q_over_P_distance_ratio"] >= 1.20:
            score["mixer_or_rotator"] += 1
            evidence["mixer_or_rotator"].append(
                f"Median cos(x, Wx) is {cos_x_wx['median']:.4f}, so W changes direction substantially while polar Q dominates."
            )
        if gain_w["p95"] > 1.10:
            score["selective_amplifier"] += 1
            evidence["selective_amplifier"].append(
                f"The 95th percentile of ||Wx||/||x|| is {gain_w['p95']:.3f}, showing strong expansion on some activations."
            )

    ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    primary_label, primary_score = ranked[0]
    matched_hypotheses = [
        {"label": label, "score": pts, "evidence": evidence[label]}
        for label, pts in ranked
        if pts > 0
    ]
    return {
        "primary_label": primary_label,
        "primary_score": primary_score,
        "matched_hypotheses": matched_hypotheses,
        "notes": (
            "These labels are heuristic summaries rather than hard proofs. "
            "Use them together with the saved metrics."
        ),
    }


def find_artifacts(w_dir: Path, activations_dir: Path, layers: List[int]) -> List[LayerArtifacts]:
    artifacts = []
    for layer in layers:
        w_path = w_dir / f"W_layer_{layer}.pt"
        act_path = activations_dir / f"layer_{layer}.pt"
        artifacts.append(
            LayerArtifacts(
                layer=layer,
                w_path=w_path,
                activation_path=act_path if act_path.exists() else None,
            )
        )
    return artifacts


def save_json(path: Path, payload: Dict):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def build_markdown_summary(summary: Dict) -> str:
    lines = []
    lines.append("# W Matrix Research Summary")
    lines.append("")
    lines.append("This report studies whether each learned `W` behaves like a near-identity editor, selective amplifier, compressive/denoising map, mixer/rotator, or shear-like operator.")
    lines.append("")
    lines.append("## Layers")
    lines.append("")
    for layer in summary["layers"]:
        op = layer["operator"]["singular_values"]
        label = layer["interpretation"]["primary_label"]
        score = layer["interpretation"]["primary_score"]
        lines.append(f"### Layer {layer['layer']}")
        lines.append("")
        lines.append(f"- Primary interpretation: `{label}` (score {score})")
        lines.append(
            f"- Singular values: max {op['max']:.3f}, median {op['median']:.3f}, min {op['min']:.3f}, in [0.95,1.05] {op['frac_in_0.95_1.05']:.1%}"
        )
        lines.append(
            f"- Delta stable rank: {layer['operator']['delta_singular_values']['stable_rank']:.2f}, top-20 energy {layer['operator']['delta_singular_values']['top20_energy_frac']:.1%}"
        )
        lines.append(
            f"- Non-normality: {layer['operator']['non_normality']:.3f}, Q/P distance ratio {layer['operator']['polar']['Q_over_P_distance_ratio']:.2f}"
        )
        if layer.get("on_data") is not None:
            gain = layer["on_data"]["gain_W"]
            cos = layer["on_data"]["cos_Wx_y"]
            cov = layer["on_data"]["covariance"]
            lines.append(
                f"- On-data gain median: {gain['median']:.3f} (p05 {gain['p05']:.3f}, p95 {gain['p95']:.3f}); median cos(Wx, y): {cos['median']:.4f}"
            )
            lines.append(
                f"- Effective-rank ratio Wx/x: entropy {cov['Wx_vs_x_entropy_rank_ratio']:.3f}, participation {cov['Wx_vs_x_participation_ratio']:.3f}"
            )
        else:
            lines.append("- On-data metrics: activation file not found, so this layer has operator-only analysis.")
        lines.append("- Evidence:")
        for matched in layer["interpretation"]["matched_hypotheses"][:3]:
            lines.append(f"  - `{matched['label']}` (score {matched['score']}): " + " ".join(matched["evidence"][:2]))
        lines.append("")
    return "\n".join(lines)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    w_dir = Path(args.w_dir)
    activations_dir = Path(args.activations_dir)
    output_dir = Path(args.output_dir)
    spectra_dir = output_dir / "spectra"
    output_dir.mkdir(parents=True, exist_ok=True)
    spectra_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "created_at_unix": time.time(),
        "device": args.device,
        "w_dir": str(w_dir),
        "activations_dir": str(activations_dir),
        "output_dir": str(output_dir),
        "sample_size": args.sample_size,
        "cov_sample_size": args.cov_sample_size,
        "layers": [],
        "missing_w": [],
    }

    for artifact in find_artifacts(w_dir, activations_dir, args.layers):
        if not artifact.w_path.exists():
            summary["missing_w"].append({"layer": artifact.layer, "path": str(artifact.w_path)})
            continue

        print(f"\n{'=' * 72}")
        print(f"Analyzing layer {artifact.layer}")
        print(f"{'=' * 72}")

        layer_out_dir = output_dir / f"layer_{artifact.layer}"
        layer_out_dir.mkdir(parents=True, exist_ok=True)

        w = torch.load(artifact.w_path, map_location="cpu").float()
        operator_metrics, tensors = compute_operator_metrics(w, device=args.device)

        layer_metrics = {
            "layer": artifact.layer,
            "w_path": str(artifact.w_path),
            "activation_path": str(artifact.activation_path) if artifact.activation_path else None,
            "operator": operator_metrics,
            "on_data": None,
        }

        if artifact.activation_path is not None:
            x, y, total_n = sample_activations(
                artifact.activation_path,
                sample_size=args.sample_size,
                seed=args.seed + artifact.layer,
            )
            print(f"Using {x.shape[0]:,} sampled activations from {total_n:,} total rows.")
            layer_metrics["on_data"] = compute_on_data_metrics(
                w=w,
                x=x,
                y=y,
                cov_sample_size=args.cov_sample_size,
                chunk_size=args.chunk_size,
                device=args.device,
            )
            layer_metrics["on_data"]["total_activation_rows"] = total_n
        else:
            print("Activation file not found; running operator-only analysis.")

        layer_metrics["interpretation"] = interpret_layer(layer_metrics)
        save_json(layer_out_dir / "metrics.json", layer_metrics)
        summary["layers"].append(layer_metrics)

        torch.save(tensors["singular_values"], spectra_dir / f"layer_{artifact.layer}_singular_values.pt")
        torch.save(tensors["delta_singular_values"], spectra_dir / f"layer_{artifact.layer}_delta_singular_values.pt")
        torch.save(tensors["eigenvalues_real_imag"], spectra_dir / f"layer_{artifact.layer}_eigenvalues_real_imag.pt")

        print(f"Primary interpretation: {layer_metrics['interpretation']['primary_label']}")
        if layer_metrics["on_data"] is not None:
            gain_med = layer_metrics["on_data"]["gain_W"]["median"]
            cos_med = layer_metrics["on_data"]["cos_Wx_y"]["median"]
            print(f"Median ||Wx||/||x|| = {gain_med:.3f}   Median cos(Wx, y) = {cos_med:.4f}")

    save_json(output_dir / "summary.json", summary)
    with open(output_dir / "summary.md", "w") as f:
        f.write(build_markdown_summary(summary))

    print("\nSaved:")
    print(f"  {output_dir / 'summary.json'}")
    print(f"  {output_dir / 'summary.md'}")
    print(f"  {spectra_dir}")


if __name__ == "__main__":
    main()