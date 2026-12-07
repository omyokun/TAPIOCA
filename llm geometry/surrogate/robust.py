#!/usr/bin/env python3
"""
Robustness controls for inverse-matrix layer interventions with lm-eval.

For a chosen set of layers, this script:
  1. Loads each learned linear approximation W.
  2. Computes its inverse W^{-1}.
  3. Builds alternative control matrices:
       - inverse
       - random_rotation
       - shuffled_singular_vectors
       - upper_triangular_random
       - lower_triangular_random
  4. Applies each transform matrix to the output of the chosen layer(s) and
     passes the transformed output onward to the next layer(s).
  5. Evaluates each intervention on lm-eval's mmlu_high_school_mathematics.

The goal is to test whether the actual inverse is special relative to other
matrix controls.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C

os.environ["HF_DATASETS_CACHE"] = C.HF_DATASETS_CACHE
os.environ.setdefault("HF_DATASETS_OFFLINE", "1") if C.HF_DATASETS_OFFLINE else "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1") if C.HF_HUB_OFFLINE else "0"


def bootstrap_lm_eval():
    try:
        import lm_eval  # type: ignore
        from lm_eval.models.huggingface import HFLM  # type: ignore
        return lm_eval, HFLM
    except ModuleNotFoundError:
        pass

    candidate_roots = []
    for env_name in ["LM_EVAL_USER_BASE", "PYTHONUSERBASE"]:
        value = os.environ.get(env_name)
        if value:
            candidate_roots.append(Path(value))
    candidate_roots.append(Path(os.environ.get('LM_EVAL_USER_BASE', './environments/lm_eval')))

    candidate_site_paths = []
    for root in candidate_roots:
        if not root.exists():
            continue
        candidate_site_paths.extend(root.glob("lib/python*/site-packages"))
        if (root / "site-packages").exists():
            candidate_site_paths.append(root / "site-packages")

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


TRANSFORM_CHOICES = [
    "inverse",
    "random_rotation",
    "shuffled_singular_vectors",
    "upper_triangular_random",
    "lower_triangular_random",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Robustness controls for inverse-matrix interventions.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged'),
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=os.environ.get('TAPIOCA_LLAMA_BASE', './models/Llama-3.1-8B-Instruct'),
    )
    parser.add_argument("--w_dir", type=str, default=str(C.W_DIR))
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument(
        "--matrix_kind",
        type=str,
        choices=["trained", "closedform"],
        default="trained",
    )
    parser.add_argument("--matrix_path", type=str, default="")
    parser.add_argument(
        "--inverse_mode",
        type=str,
        choices=["auto", "inv", "pinv"],
        default="auto",
    )
    parser.add_argument(
        "--transforms",
        type=str,
        nargs="*",
        default=list(TRANSFORM_CHOICES),
        choices=TRANSFORM_CHOICES,
        help="Control transforms to evaluate, one at a time.",
    )
    parser.add_argument("--task", type=str, default="mmlu_high_school_mathematics")
    parser.add_argument("--num_fewshot", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model_dtype", type=str, default=C.MODEL_DTYPE)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(C.ROOT / "matrix_transform_robustness_results"),
    )
    parser.add_argument("--skip_baseline", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--seed", type=int, default=C.RANDOM_SEED)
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


def resolve_layers(args) -> list[int]:
    if args.layers:
        return sorted(dict.fromkeys(args.layers))
    if args.layer is not None:
        return [args.layer]
    raise ValueError("Provide either --layer or --layers.")


def resolve_matrix_path_for_layer(args, layer: int) -> Path:
    if args.matrix_path:
        if len(resolve_layers(args)) != 1:
            raise ValueError("--matrix_path can only be used with a single layer.")
        return Path(args.matrix_path)
    prefix = "W_layer" if args.matrix_kind == "trained" else "W_closedform_layer"
    return Path(args.w_dir) / f"{prefix}_{layer}.pt"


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


def match_fro_norm(mat: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    ref_norm = torch.linalg.matrix_norm(ref, ord="fro").clamp_min(1e-12)
    mat_norm = torch.linalg.matrix_norm(mat, ord="fro").clamp_min(1e-12)
    return mat * (ref_norm / mat_norm)


def random_orthogonal(dim: int, generator: torch.Generator) -> torch.Tensor:
    a = torch.randn(dim, dim, generator=generator)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1
    q = q * signs.unsqueeze(0)
    return q.float()


def random_signs(length: int, generator: torch.Generator) -> torch.Tensor:
    signs = torch.randint(0, 2, (length,), generator=generator, dtype=torch.int64)
    return (signs * 2 - 1).float()


def build_control_matrix(
    inverse_matrix: torch.Tensor,
    transform_name: str,
    seed: int,
) -> torch.Tensor:
    dim = inverse_matrix.shape[0]
    generator = torch.Generator().manual_seed(seed)

    if transform_name == "inverse":
        return inverse_matrix.clone()

    if transform_name == "random_rotation":
        return random_orthogonal(dim, generator)

    if transform_name == "shuffled_singular_vectors":
        u, s, vh = torch.linalg.svd(inverse_matrix.float(), full_matrices=False)
        perm_u = torch.randperm(s.numel(), generator=generator)
        perm_v = torch.randperm(s.numel(), generator=generator)
        sign_u = random_signs(s.numel(), generator)
        sign_v = random_signs(s.numel(), generator)
        u_new = u[:, perm_u] * sign_u.unsqueeze(0)
        vh_new = sign_v.unsqueeze(1) * vh[perm_v, :]
        return u_new @ torch.diag(s) @ vh_new

    if transform_name == "upper_triangular_random":
        mat = torch.triu(torch.randn(dim, dim, generator=generator))
        return match_fro_norm(mat, inverse_matrix)

    if transform_name == "lower_triangular_random":
        mat = torch.tril(torch.randn(dim, dim, generator=generator))
        return match_fro_norm(mat, inverse_matrix)

    raise ValueError(f"Unknown transform: {transform_name}")


def matrix_stats(mat: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    svals = torch.linalg.svdvals(mat.double()).float()
    ref_norm = torch.linalg.matrix_norm(ref, ord="fro").clamp_min(1e-12)
    diff = torch.linalg.matrix_norm(mat - ref, ord="fro") / ref_norm
    return {
        "fro_norm": float(torch.linalg.matrix_norm(mat, ord="fro").item()),
        "operator_norm": float(torch.linalg.matrix_norm(mat, ord=2).item()),
        "min_singular_value": float(svals.min().item()),
        "max_singular_value": float(svals.max().item()),
        "condition_number": float((svals.max() / svals.min().clamp_min(1e-12)).item()),
        "relative_fro_diff_vs_inverse": float(diff.item()),
    }


class MatrixLayerIntervention:
    def __init__(self, layer_id: int, transform_matrix: torch.Tensor, label: str):
        self.layer_id = layer_id
        self.label = label
        self.matrix_cpu = transform_matrix.float().cpu()
        self.matrix_device: Optional[torch.Tensor] = None
        self.call_count = 0
        self.diagnostics: Dict[str, Any] = {
            "layer": layer_id,
            "transform": label,
            "call_count": 0,
            "first_call": {},
        }

    def __call__(self, module, inputs, output):
        hidden_in = inputs[0]
        hidden_out = output[0] if isinstance(output, tuple) else output

        if self.matrix_device is None or self.matrix_device.device != hidden_out.device:
            self.matrix_device = self.matrix_cpu.to(hidden_out.device)

        transformed = (hidden_out.float() @ self.matrix_device.T).to(hidden_out.dtype)
        self.call_count += 1
        self.diagnostics["call_count"] = self.call_count

        if self.call_count == 1:
            in_norm = hidden_in.norm(dim=-1).clamp_min(1e-8)
            out_norm = hidden_out.norm(dim=-1).clamp_min(1e-8)
            trans_norm = transformed.norm(dim=-1).clamp_min(1e-8)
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
                "output_over_input_norm_mean": float((out_norm / in_norm).mean().item()),
                "transformed_over_input_norm_mean": float((trans_norm / in_norm).mean().item()),
            }
            print(
                f"[hook layer {self.layer_id} | {self.label}] "
                f"mean ||M y||/||x|| = {self.diagnostics['first_call']['transformed_over_input_norm_mean']:.4f}"
            )

        if transformed.shape != hidden_out.shape:
            raise RuntimeError(
                f"Matrix intervention changed tensor shape from {tuple(hidden_out.shape)} to {tuple(transformed.shape)}"
            )

        if isinstance(output, tuple):
            return (transformed,) + output[1:]
        return transformed


def prepare_layer_reference(model, args, layer: int):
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

    w_inv, inverse_mode_used = compute_inverse(w, args.inverse_mode)
    return {
        "layer": layer,
        "matrix_path": str(matrix_path),
        "inverse_mode_used": inverse_mode_used,
        "inverse_matrix": w_inv.float(),
        "inverse_stats": matrix_stats(w_inv.float(), w_inv.float()),
    }


def run_transform_eval(
    model,
    tokenizer,
    args,
    layers: list[int],
    transform_name: str,
    references: Dict[int, Dict[str, Any]],
    run_root: Path,
    baseline_acc: Optional[float],
):
    interventions = []
    handles = []
    per_layer = []

    for idx, layer in enumerate(layers):
        ref = references[layer]
        transform_matrix = build_control_matrix(
            ref["inverse_matrix"],
            transform_name=transform_name,
            seed=args.seed + 1000 * layer + 37 * (idx + 1) + 7919 * TRANSFORM_CHOICES.index(transform_name),
        )
        intervention = MatrixLayerIntervention(layer, transform_matrix, transform_name)
        handle = model.model.layers[layer].register_forward_hook(intervention)
        interventions.append(intervention)
        handles.append(handle)
        per_layer.append(
            {
                "layer": layer,
                "matrix_path": ref["matrix_path"],
                "inverse_mode_used": ref["inverse_mode_used"],
                "transform_name": transform_name,
                "transform_stats": matrix_stats(transform_matrix, ref["inverse_matrix"]),
            }
        )

    try:
        results = run_lmeval(
            model,
            tokenizer,
            args,
            tag=f"{transform_name}_layers_{'_'.join(str(l) for l in layers)}",
        )
    finally:
        for handle in handles:
            handle.remove()

    accuracy = extract_accuracy(results, args.task)
    transform_dir = run_root / f"transform_{transform_name}"
    transform_dir.mkdir(parents=True, exist_ok=True)
    with open(transform_dir / "results.json", "w") as f:
        json.dump(ensure_jsonable(results), f, indent=2)

    for item, intervention in zip(per_layer, interventions):
        item["hook_diagnostics"] = intervention.diagnostics

    summary = {
        "transform_name": transform_name,
        "layers": layers,
        "baseline_accuracy": baseline_acc,
        "accuracy": accuracy,
        "accuracy_delta": (accuracy - baseline_acc) if (baseline_acc is not None and accuracy is not None) else None,
        "per_layer": per_layer,
    }

    with open(transform_dir / "summary.json", "w") as f:
        json.dump(ensure_jsonable(summary), f, indent=2)
    return summary


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    layers = resolve_layers(args)

    layer_tag = "_".join(str(l) for l in layers)
    run_root = Path(args.output_dir) / f"layers_{layer_tag}_{args.matrix_kind}_controls"
    run_root.mkdir(parents=True, exist_ok=True)

    print(f"Model path:     {args.model_path}")
    print(f"Tokenizer path: {args.tokenizer_path}")
    print(f"Layers:         {layers}")
    print(f"Matrix kind:    {args.matrix_kind}")
    print(f"Transforms:     {args.transforms}")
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
        dtype=getattr(torch, args.model_dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)
    model.eval()

    references = {layer: prepare_layer_reference(model, args, layer) for layer in layers}
    with open(run_root / "reference_inverse_stats.json", "w") as f:
        json.dump(ensure_jsonable(references), f, indent=2)

    baseline_results = None
    if not args.skip_baseline:
        baseline_results = run_lmeval(model, tokenizer, args, tag="baseline")
        with open(run_root / "baseline_results.json", "w") as f:
            json.dump(ensure_jsonable(baseline_results), f, indent=2)
    baseline_acc = extract_accuracy(baseline_results, args.task) if baseline_results is not None else None

    transform_summaries = []
    for transform_name in args.transforms:
        summary = run_transform_eval(
            model=model,
            tokenizer=tokenizer,
            args=args,
            layers=layers,
            transform_name=transform_name,
            references=references,
            run_root=run_root,
            baseline_acc=baseline_acc,
        )
        transform_summaries.append(summary)

    comparison = {
        "args": vars(args),
        "layers": layers,
        "baseline_accuracy": baseline_acc,
        "transform_results": transform_summaries,
    }

    with open(run_root / "comparison_summary.json", "w") as f:
        json.dump(ensure_jsonable(comparison), f, indent=2)

    with open(run_root / "comparison_summary.csv", "w") as f:
        f.write("transform,baseline_accuracy,accuracy,accuracy_delta\n")
        for row in transform_summaries:
            f.write(f"{row['transform_name']},{row['baseline_accuracy']},{row['accuracy']},{row['accuracy_delta']}\n")

    print("\nSaved:")
    print(f"  {run_root / 'baseline_results.json'}" if baseline_results is not None else "  baseline skipped")
    print(f"  {run_root / 'reference_inverse_stats.json'}")
    print(f"  {run_root / 'comparison_summary.json'}")
    print(f"  {run_root / 'comparison_summary.csv'}")
    for row in transform_summaries:
        transform_dir = run_root / f"transform_{row['transform_name']}"
        print(f"  {transform_dir}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
