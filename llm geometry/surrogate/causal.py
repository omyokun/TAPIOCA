#!/usr/bin/env python3
"""
Evaluate a layer-wise inverse intervention with lm-eval on MMLU High School Mathematics.

Experiment:
  1. Load a fine-tuned model.
  2. Load the learned linear approximation W for a chosen layer.
  3. Compute W^{-1} (or pseudo-inverse fallback if requested / needed).
  4. During forward pass, replace that layer's output y with W^{-1}(y).
  5. Pass the transformed hidden states to the next layer.
  6. Evaluate baseline and intervention accuracy using lm-eval on
     `mmlu_high_school_mathematics`.

This script also records consistency diagnostics to ensure the hooked output
matches the original tensor shape/device/dtype expected by downstream layers.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import site
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C

os.environ["HF_DATASETS_CACHE"] = C.HF_DATASETS_CACHE
os.environ.setdefault("HF_DATASETS_OFFLINE", "1") if C.HF_DATASETS_OFFLINE else "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1") if C.HF_HUB_OFFLINE else "0"


def bootstrap_lm_eval():
    """
    Try hard to locate a user-installed lm_eval package inside the cluster's
    lmeval environment if it is not already importable.
    """
    try:
        import lm_eval  # type: ignore
        from lm_eval.models.huggingface import HFLM  # type: ignore
        return lm_eval, HFLM
    except ModuleNotFoundError:
        pass

    candidate_roots = []
    env_user_base = os.environ.get("LM_EVAL_USER_BASE")
    if env_user_base:
        candidate_roots.append(Path(env_user_base))
    py_user_base = os.environ.get("PYTHONUSERBASE")
    if py_user_base:
        candidate_roots.append(Path(py_user_base))
    hf_root = Path(os.environ.get('LM_EVAL_USER_BASE', './environments/lm_eval'))
    candidate_roots.append(hf_root)

    candidate_site_paths = []
    for root in candidate_roots:
        if not root.exists():
            continue
        for site_pkg in root.glob("lib/python*/site-packages"):
            candidate_site_paths.append(site_pkg)
        if (root / "site-packages").exists():
            candidate_site_paths.append(root / "site-packages")

    # Add any matching site-packages paths ahead of time.
    for site_pkg in candidate_site_paths:
        site_pkg_str = str(site_pkg)
        if site_pkg_str not in sys.path:
            sys.path.insert(0, site_pkg_str)

    try:
        import lm_eval  # type: ignore
        from lm_eval.models.huggingface import HFLM  # type: ignore
        return lm_eval, HFLM
    except ModuleNotFoundError as e:
        searched = [str(p) for p in candidate_site_paths]
        raise ModuleNotFoundError(
            "Could not import lm_eval even after bootstrapping. "
            f"Searched site-packages paths: {searched}. sys.path head: {sys.path[:8]}"
        ) from e


lm_eval, HFLM = bootstrap_lm_eval()


def parse_args():
    parser = argparse.ArgumentParser(description="Inverse-layer intervention with lm-eval.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged'),
        help="Path to the fine-tuned model to evaluate",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct'),
        help="Tokenizer path",
    )
    parser.add_argument(
        "--w_dir",
        type=str,
        default=str(C.W_DIR),
        help="Directory containing learned W matrices",
    )
    parser.add_argument("--layer", type=int, default=None, help="Target layer index whose W is inverted")
    parser.add_argument(
        "--layers",
        type=int,
        nargs="*",
        default=None,
        help="Optional list of target layers.",
    )
    parser.add_argument(
        "--multi_layer_mode",
        type=str,
        choices=["joint", "sweep"],
        default="joint",
        help=(
            "How to handle multiple layers. "
            "'joint' applies all inverse interventions in the same forward pass and runs one eval. "
            "'sweep' runs one separate eval per layer."
        ),
    )
    parser.add_argument(
        "--matrix_kind",
        type=str,
        choices=["trained", "closedform"],
        default="trained",
        help="Whether to use W_layer_<l>.pt or W_closedform_layer_<l>.pt",
    )
    parser.add_argument(
        "--matrix_path",
        type=str,
        default="",
        help="Optional explicit matrix path. Overrides --w_dir and --matrix_kind.",
    )
    parser.add_argument(
        "--inverse_mode",
        type=str,
        choices=["auto", "inv", "pinv"],
        default="auto",
        help="How to form the inverse matrix",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="mmlu_high_school_mathematics",
        help="lm-eval task name",
    )
    parser.add_argument(
        "--num_fewshot",
        type=int,
        default=5,
        help="Few-shot count for lm-eval. MMLU is commonly run 5-shot.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="lm-eval batch size",
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Optional lm-eval limit for quick debugging",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Evaluation device",
    )
    parser.add_argument(
        "--model_dtype",
        type=str,
        default=C.MODEL_DTYPE,
        help="Model dtype for loading the model, e.g. bfloat16 / float16 / float32",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(C.ROOT / "inverse_layer_lmeval_results"),
        help="Output directory for saved results",
    )
    parser.add_argument(
        "--skip_baseline",
        action="store_true",
        help="Skip the baseline lm-eval run and evaluate only the inverse intervention",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Pass trust_remote_code=True to transformers",
    )
    parser.add_argument("--seed", type=int, default=C.RANDOM_SEED, help="Random seed")
    return parser.parse_args()


def ensure_jsonable(obj: Any):
    if isinstance(obj, dict):
        return {str(k): ensure_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [ensure_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [ensure_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def resolve_matrix_path_for_layer(args, layer: int) -> Path:
    if args.matrix_path:
        if len(resolve_layers(args)) != 1:
            raise ValueError("--matrix_path can only be used with a single target layer.")
        return Path(args.matrix_path)
    prefix = "W_layer" if args.matrix_kind == "trained" else "W_closedform_layer"
    return Path(args.w_dir) / f"{prefix}_{layer}.pt"


def resolve_layers(args) -> list[int]:
    if args.layers:
        layers = sorted(dict.fromkeys(args.layers))
    elif args.layer is not None:
        layers = [args.layer]
    else:
        raise ValueError("Provide either --layer or --layers.")
    return layers


def extract_accuracy(results: Dict, task_name: str) -> Optional[float]:
    task_results = results.get("results", {}).get(task_name, {})
    for key, value in task_results.items():
        if key.startswith("acc"):
            return float(value)
    return None


def build_lm(model, tokenizer, args):
    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )


def run_lmeval(model, tokenizer, args, tag: str) -> Dict:
    print(f"\n{'=' * 80}")
    print(f"Running lm-eval: {tag}")
    print(f"Task: {args.task}")
    print(f"Few-shot: {args.num_fewshot}")
    print(f"Batch size: {args.batch_size}")
    print(f"Limit: {args.limit}")
    print(f"{'=' * 80}\n")

    lm = build_lm(model, tokenizer, args)
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[args.task],
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        batch_size=args.batch_size,
        device=args.device,
    )
    acc = extract_accuracy(results, args.task)
    print(f"{tag} accuracy: {acc}")
    return results


def compute_inverse(w: torch.Tensor, mode: str) -> tuple[torch.Tensor, str]:
    w64 = w.double()
    if mode == "pinv":
        return torch.linalg.pinv(w64).float(), "pinv"
    if mode == "inv":
        return torch.linalg.inv(w64).float(), "inv"
    try:
        return torch.linalg.inv(w64).float(), "inv"
    except RuntimeError:
        return torch.linalg.pinv(w64).float(), "pinv_fallback"


class InverseLayerIntervention:
    def __init__(self, layer_id: int, w_inv: torch.Tensor):
        self.layer_id = layer_id
        self.w_inv_cpu = w_inv.float().cpu()
        self.w_inv_device: Optional[torch.Tensor] = None
        self.call_count = 0
        self.diagnostics: Dict[str, Any] = {
            "layer": layer_id,
            "call_count": 0,
            "first_call": {},
        }

    def __call__(self, module, inputs, output):
        hidden_in = inputs[0]
        hidden_out = output[0] if isinstance(output, tuple) else output

        if self.w_inv_device is None or self.w_inv_device.device != hidden_out.device:
            self.w_inv_device = self.w_inv_cpu.to(hidden_out.device)

        transformed = (hidden_out.float() @ self.w_inv_device.T).to(hidden_out.dtype)

        self.call_count += 1
        self.diagnostics["call_count"] = self.call_count

        if self.call_count == 1:
            in_norm = hidden_in.norm(dim=-1).clamp_min(1e-8)
            out_norm = hidden_out.norm(dim=-1).clamp_min(1e-8)
            rec_norm = transformed.norm(dim=-1).clamp_min(1e-8)
            rel_reconstruction = ((transformed - hidden_in).norm(dim=-1) / in_norm).mean().item()
            rel_output_gain = (out_norm / in_norm).mean().item()
            rel_inverse_gain = (rec_norm / in_norm).mean().item()

            self.diagnostics["first_call"] = {
                "input_shape": list(hidden_in.shape),
                "output_shape": list(hidden_out.shape),
                "transformed_shape": list(transformed.shape),
                "input_dtype": str(hidden_in.dtype),
                "output_dtype": str(hidden_out.dtype),
                "transformed_dtype": str(transformed.dtype),
                "input_device": str(hidden_in.device),
                "output_device": str(hidden_out.device),
                "transformed_device": str(transformed.device),
                "relative_reconstruction_error_mean": rel_reconstruction,
                "output_over_input_norm_mean": rel_output_gain,
                "inverse_output_over_input_norm_mean": rel_inverse_gain,
            }

            print(f"[hook layer {self.layer_id}] input shape: {tuple(hidden_in.shape)}")
            print(f"[hook layer {self.layer_id}] output shape: {tuple(hidden_out.shape)}")
            print(f"[hook layer {self.layer_id}] transformed shape: {tuple(transformed.shape)}")
            print(f"[hook layer {self.layer_id}] mean ||y||/||x||: {rel_output_gain:.4f}")
            print(f"[hook layer {self.layer_id}] mean ||W^-1 y||/||x||: {rel_inverse_gain:.4f}")
            print(f"[hook layer {self.layer_id}] mean relative reconstruction error ||W^-1 y - x||/||x||: {rel_reconstruction:.4f}")

        if transformed.shape != hidden_out.shape:
            raise RuntimeError(
                f"Inverse intervention changed tensor shape from {tuple(hidden_out.shape)} to {tuple(transformed.shape)}"
            )

        if isinstance(output, tuple):
            return (transformed,) + output[1:]
        return transformed


def run_single_layer_intervention(
    model,
    tokenizer,
    args,
    layer: int,
    run_root: Path,
    baseline_acc: Optional[float],
):
    args.layer = layer
    matrix_path = resolve_matrix_path_for_layer(args, layer)
    if not matrix_path.exists():
        raise FileNotFoundError(f"Matrix file not found: {matrix_path}")

    layer_output_dir = run_root / f"layer_{layer}_{args.matrix_kind}_inverse_eval"
    layer_output_dir.mkdir(parents=True, exist_ok=True)

    n_layers = len(model.model.layers)
    if not (0 <= layer < n_layers):
        raise ValueError(f"Layer {layer} out of range; model has {n_layers} layers.")

    w = torch.load(matrix_path, map_location="cpu", weights_only=True).float()
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"Expected a square matrix at {matrix_path}, got shape {tuple(w.shape)}")

    hidden_size = model.config.hidden_size
    if w.shape[0] != hidden_size:
        raise ValueError(
            f"Matrix hidden size mismatch: matrix is {tuple(w.shape)}, model hidden_size is {hidden_size}"
        )

    cond_number = float(torch.linalg.cond(w.double()).item())
    w_inv, inverse_mode_used = compute_inverse(w, args.inverse_mode)
    inv_residual = float(
        torch.linalg.matrix_norm(w @ w_inv - torch.eye(w.shape[0]), ord="fro").item() / math.sqrt(w.shape[0])
    )
    print(f"\n{'-' * 80}")
    print(f"Layer {layer}")
    print(f"Matrix path: {matrix_path}")
    print(f"Matrix condition number: {cond_number:.4e}")
    print(f"Inverse mode used:       {inverse_mode_used}")
    print(f"||W W^-1 - I||_F / sqrt(d): {inv_residual:.4e}")

    intervention = InverseLayerIntervention(layer_id=layer, w_inv=w_inv)
    handle = model.model.layers[layer].register_forward_hook(intervention)

    try:
        inverse_results = run_lmeval(model, tokenizer, args, tag=f"inverse_intervention_layer_{layer}")
    finally:
        handle.remove()

    with open(layer_output_dir / "inverse_results.json", "w") as f:
        json.dump(ensure_jsonable(inverse_results), f, indent=2)

    inverse_acc = extract_accuracy(inverse_results, args.task)
    summary = {
        "args": vars(args),
        "layer": layer,
        "matrix_path": str(matrix_path),
        "inverse_mode_used": inverse_mode_used,
        "matrix_condition_number": cond_number,
        "inverse_residual_fro_over_sqrt_d": inv_residual,
        "hook_diagnostics": intervention.diagnostics,
        "baseline_accuracy": baseline_acc,
        "inverse_accuracy": inverse_acc,
        "accuracy_delta": (inverse_acc - baseline_acc) if (baseline_acc is not None and inverse_acc is not None) else None,
    }

    with open(layer_output_dir / "summary.json", "w") as f:
        json.dump(ensure_jsonable(summary), f, indent=2)

    with open(layer_output_dir / "summary.txt", "w") as f:
        f.write("Inverse Layer lm-eval Experiment\n")
        f.write(f"Layer: {layer}\n")
        f.write(f"Matrix kind: {args.matrix_kind}\n")
        f.write(f"Task: {args.task}\n")
        f.write(f"Few-shot: {args.num_fewshot}\n")
        f.write(f"Condition number: {cond_number:.6e}\n")
        f.write(f"Inverse mode used: {inverse_mode_used}\n")
        f.write(f"Inverse residual ||W W^-1 - I||_F / sqrt(d): {inv_residual:.6e}\n")
        f.write(f"Baseline accuracy: {baseline_acc}\n")
        f.write(f"Inverse accuracy: {inverse_acc}\n")
        f.write(f"Accuracy delta: {summary['accuracy_delta']}\n")
        f.write("\nHook diagnostics:\n")
        f.write(json.dumps(ensure_jsonable(intervention.diagnostics), indent=2))
        f.write("\n")

    print(f"Saved layer results to {layer_output_dir}")
    return summary


def build_layer_intervention(
    model,
    args,
    layer: int,
):
    matrix_path = resolve_matrix_path_for_layer(args, layer)
    if not matrix_path.exists():
        raise FileNotFoundError(f"Matrix file not found: {matrix_path}")

    n_layers = len(model.model.layers)
    if not (0 <= layer < n_layers):
        raise ValueError(f"Layer {layer} out of range; model has {n_layers} layers.")

    w = torch.load(matrix_path, map_location="cpu", weights_only=True).float()
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError(f"Expected a square matrix at {matrix_path}, got shape {tuple(w.shape)}")

    hidden_size = model.config.hidden_size
    if w.shape[0] != hidden_size:
        raise ValueError(
            f"Matrix hidden size mismatch for layer {layer}: matrix is {tuple(w.shape)}, model hidden_size is {hidden_size}"
        )

    cond_number = float(torch.linalg.cond(w.double()).item())
    w_inv, inverse_mode_used = compute_inverse(w, args.inverse_mode)
    inv_residual = float(
        torch.linalg.matrix_norm(w @ w_inv - torch.eye(w.shape[0]), ord="fro").item() / math.sqrt(w.shape[0])
    )

    print(f"\n{'-' * 80}")
    print(f"Layer {layer}")
    print(f"Matrix path: {matrix_path}")
    print(f"Matrix condition number: {cond_number:.4e}")
    print(f"Inverse mode used:       {inverse_mode_used}")
    print(f"||W W^-1 - I||_F / sqrt(d): {inv_residual:.4e}")

    intervention = InverseLayerIntervention(layer_id=layer, w_inv=w_inv)
    summary = {
        "layer": layer,
        "matrix_path": str(matrix_path),
        "inverse_mode_used": inverse_mode_used,
        "matrix_condition_number": cond_number,
        "inverse_residual_fro_over_sqrt_d": inv_residual,
    }
    return intervention, summary


def run_joint_layer_intervention(
    model,
    tokenizer,
    args,
    layers: list[int],
    run_root: Path,
    baseline_acc: Optional[float],
):
    interventions = []
    handles = []
    layer_summaries = []

    for layer in layers:
        intervention, summary = build_layer_intervention(model, args, layer)
        handle = model.model.layers[layer].register_forward_hook(intervention)
        interventions.append(intervention)
        handles.append(handle)
        layer_summaries.append(summary)

    try:
        inverse_results = run_lmeval(
            model,
            tokenizer,
            args,
            tag=f"joint_inverse_intervention_layers_{'_'.join(str(l) for l in layers)}",
        )
    finally:
        for handle in handles:
            handle.remove()

    inverse_acc = extract_accuracy(inverse_results, args.task)
    joint_dir = run_root / f"joint_layers_{'_'.join(str(l) for l in layers)}_{args.matrix_kind}_inverse_eval"
    joint_dir.mkdir(parents=True, exist_ok=True)

    with open(joint_dir / "inverse_results.json", "w") as f:
        json.dump(ensure_jsonable(inverse_results), f, indent=2)

    for summary, intervention in zip(layer_summaries, interventions):
        summary["hook_diagnostics"] = intervention.diagnostics

    joint_summary = {
        "args": vars(args),
        "mode": "joint",
        "layers": layers,
        "baseline_accuracy": baseline_acc,
        "inverse_accuracy": inverse_acc,
        "accuracy_delta": (inverse_acc - baseline_acc) if (baseline_acc is not None and inverse_acc is not None) else None,
        "layer_summaries": layer_summaries,
    }

    with open(joint_dir / "summary.json", "w") as f:
        json.dump(ensure_jsonable(joint_summary), f, indent=2)

    with open(joint_dir / "summary.txt", "w") as f:
        f.write("Joint Inverse Layer lm-eval Experiment\n")
        f.write(f"Layers: {layers}\n")
        f.write(f"Matrix kind: {args.matrix_kind}\n")
        f.write(f"Task: {args.task}\n")
        f.write(f"Few-shot: {args.num_fewshot}\n")
        f.write(f"Baseline accuracy: {baseline_acc}\n")
        f.write(f"Inverse accuracy: {inverse_acc}\n")
        f.write(f"Accuracy delta: {joint_summary['accuracy_delta']}\n\n")
        f.write("Per-layer diagnostics:\n")
        f.write(json.dumps(ensure_jsonable(layer_summaries), indent=2))
        f.write("\n")

    print(f"Saved joint results to {joint_dir}")
    return joint_summary, joint_dir


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    layers = resolve_layers(args)
    if args.matrix_path and len(layers) != 1:
        raise ValueError("--matrix_path can only be used with a single target layer.")

    if len(layers) == 1:
        run_root = Path(args.output_dir)
    else:
        layer_tag = "_".join(str(l) for l in layers)
        mode_tag = "joint" if args.multi_layer_mode == "joint" else "sweep"
        run_root = Path(args.output_dir) / f"{mode_tag}_layers_{layer_tag}_{args.matrix_kind}_inverse_eval"
    run_root.mkdir(parents=True, exist_ok=True)

    print(f"Model path:     {args.model_path}")
    print(f"Tokenizer path: {args.tokenizer_path}")
    print(f"Layers:         {layers}")
    print(f"Matrix kind:    {args.matrix_kind}")
    print(f"Multi-layer mode: {args.multi_layer_mode}")
    print(f"Task:           {args.task}")
    print(f"Output dir:     {run_root}")
    print(f"Device:         {args.device}")
    print(f"HF cache:       {os.environ['HF_DATASETS_CACHE']}")
    print(f"HF offline:     datasets={os.environ['HF_DATASETS_OFFLINE']} hub={os.environ['HF_HUB_OFFLINE']}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=getattr(torch, args.model_dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    baseline_results = None
    if not args.skip_baseline:
        baseline_results = run_lmeval(model, tokenizer, args, tag="baseline")
        with open(run_root / "baseline_results.json", "w") as f:
            json.dump(ensure_jsonable(baseline_results), f, indent=2)
    baseline_acc = extract_accuracy(baseline_results, args.task) if baseline_results is not None else None

    if len(layers) > 1 and args.multi_layer_mode == "joint":
        joint_summary, joint_dir = run_joint_layer_intervention(
            model=model,
            tokenizer=tokenizer,
            args=args,
            layers=layers,
            run_root=run_root,
            baseline_acc=baseline_acc,
        )
        with open(run_root / "joint_summary.json", "w") as f:
            json.dump(ensure_jsonable(joint_summary), f, indent=2)

        print("\nSaved:")
        print(f"  {run_root / 'baseline_results.json'}" if baseline_results is not None else "  baseline skipped")
        print(f"  {run_root / 'joint_summary.json'}")
        print(f"  {joint_dir}")
    else:
        all_layer_summaries = []
        for layer in layers:
            layer_summary = run_single_layer_intervention(
                model=model,
                tokenizer=tokenizer,
                args=args,
                layer=layer,
                run_root=run_root,
                baseline_acc=baseline_acc,
            )
            all_layer_summaries.append(layer_summary)

        sweep_summary = {
            "args": vars(args),
            "mode": "sweep" if len(layers) > 1 else "single",
            "layers": layers,
            "baseline_accuracy": baseline_acc,
            "results": all_layer_summaries,
        }

        with open(run_root / "sweep_summary.json", "w") as f:
            json.dump(ensure_jsonable(sweep_summary), f, indent=2)

        with open(run_root / "sweep_summary.csv", "w") as f:
            f.write("layer,matrix_kind,inverse_mode_used,condition_number,inverse_residual,baseline_accuracy,inverse_accuracy,accuracy_delta\n")
            for row in all_layer_summaries:
                f.write(
                    f"{row['layer']},{args.matrix_kind},{row['inverse_mode_used']},"
                    f"{row['matrix_condition_number']},{row['inverse_residual_fro_over_sqrt_d']},"
                    f"{row['baseline_accuracy']},{row['inverse_accuracy']},{row['accuracy_delta']}\n"
                )

        print("\nSaved:")
        print(f"  {run_root / 'baseline_results.json'}" if baseline_results is not None else "  baseline skipped")
        print(f"  {run_root / 'sweep_summary.json'}")
        print(f"  {run_root / 'sweep_summary.csv'}")
        for row in all_layer_summaries:
            layer_dir = run_root / f"layer_{row['layer']}_{args.matrix_kind}_inverse_eval"
            print(f"  {layer_dir}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
