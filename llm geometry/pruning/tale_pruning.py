#!/usr/bin/env python3
"""Greedy TALE pruning only. Outputs original zero-based layer indices.

Each round evaluates every eligible additional removal on the same MMLU
examples. Accept the best if accuracy >= original baseline - threshold_drop.
These scores are selection-set scores, not held-out generalization scores.
No weights are saved; the original checkpoint is never modified.
"""
import os
os.environ.setdefault("HF_DATASETS_CACHE", os.environ.get('HF_DATASETS_CACHE', './data/hf_cache'))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Set
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, BitsAndBytesConfig
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM

SCRIPT_VERSION = "2026-10-28-tale-only-v1"
MODEL_PATH = os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged')

def _noop_compile(model=None, *args, **kwargs):
    return (lambda x: x) if model is None else model
torch.compile = _noop_compile
torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True

def _set_layer_idx(layer, new_idx: int):
    if hasattr(layer, 'layer_idx'):
        layer.layer_idx = new_idx
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):
        layer.self_attn.layer_idx = new_idx
    if hasattr(layer, 'attention') and hasattr(layer.attention, 'layer_idx'):
        layer.attention.layer_idx = new_idx


def modify_model_layers(model, delete_indices: Set[int], original_layers=None):
    if hasattr(model, '_tale_get_layers'):
        current_layers = model._tale_get_layers()
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        current_layers = model.model.layers
    else:
        raise ValueError("Model architecture not supported")

    if original_layers is None:
        original_layers = list(current_layers)

    kept_layers = [layer for i, layer in enumerate(original_layers)
                   if i not in delete_indices]
    for new_idx, layer in enumerate(kept_layers):
        _set_layer_idx(layer, new_idx)

    new_layers = nn.ModuleList(kept_layers)
    if hasattr(model, '_tale_set_layers'):
        model._tale_set_layers(new_layers)
    else:
        model.model.layers = new_layers
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(new_layers)
    return original_layers


def restore_model_layers(model, original_layers):
    for i, layer in enumerate(original_layers):
        _set_layer_idx(layer, i)
    if hasattr(model, '_tale_set_layers'):
        model._tale_set_layers(nn.ModuleList(original_layers))
    else:
        model.model.layers = nn.ModuleList(original_layers)
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(original_layers)

def load_model_and_layers(model_path, tokenizer_path, use_4bit=False):
    print(f"\nLoading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    adapter_config_path = os.path.join(model_path, 'adapter_config.json')
    is_lora_adapter = os.path.exists(adapter_config_path)
    if is_lora_adapter:
        with open(adapter_config_path) as f:
            adapter_config = json.load(f)
        base_model_path = adapter_config.get('base_model_name_or_path')
        if not os.path.exists(base_model_path):
            base_model_path = tokenizer_path
        print(f"LoRA adapter detected; base model: {base_model_path}")
    else:
        base_model_path = model_path

    config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    if hasattr(config, 'quantization_config'):
        del config.quantization_config

    if use_4bit:
        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                        bnb_4bit_compute_dtype=torch.bfloat16,
                                        bnb_4bit_use_double_quant=False)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path, config=config, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True, low_cpu_mem_usage=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path, config=config, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True, low_cpu_mem_usage=True)

    if is_lora_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, model_path)
        try:
            model = model.merge_and_unload()
        except Exception as e:
            print(f"Could not merge adapter: {e}")

    model.eval()
    if hasattr(model, 'config'):
        model.config.use_cache = False

    # locate the layer list (same candidate paths as mmlu_tale.py)
    candidate_paths = ["base_model.model.model.layers", "model.model.layers",
                       "base_model.model.layers", "model.layers",
                       "transformer.h", "model.transformer.h"]

    def get_attr_path(obj, path):
        try:
            for attr in path.split('.'):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            return None

    def set_attr_path(obj, path, value):
        parts = path.split('.')
        for attr in parts[:-1]:
            obj = getattr(obj, attr)
        setattr(obj, parts[-1], value)

    layer_path, layers_obj = None, None
    for path in candidate_paths:
        candidate = get_attr_path(model, path)
        if candidate is not None and hasattr(candidate, '__len__'):
            layers_obj, layer_path = candidate, path
            break
    if layers_obj is None:
        raise ValueError(f"Could not find layers. Model type: {type(model).__name__}")

    model._tale_layer_path = layer_path
    model._tale_get_layers = lambda: get_attr_path(model, layer_path)
    model._tale_set_layers = lambda new_layers: set_attr_path(model, layer_path, new_layers)

    original_layers = list(layers_obj)
    print(f"Found {len(original_layers)} layers at: {layer_path}")
    return model, tokenizer, original_layers


def evaluate(model, tokenizer, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model.config.use_cache = False
    model.eval()
    lm = HFLM(pretrained=model, backend="causal", tokenizer=tokenizer,
              batch_size=args.batch_size)
    started = time.monotonic()
    with torch.inference_mode():
        result = evaluator.simple_evaluate(
            model=lm, tasks=[args.task], num_fewshot=args.num_fewshot,
            limit=args.limit or None, batch_size=args.batch_size,
            random_seed=args.seed, numpy_random_seed=args.seed,
            torch_random_seed=args.seed, fewshot_random_seed=args.seed,
            log_samples=False)
    metrics = result["results"][args.task]
    value = metrics.get("acc,none", metrics.get("acc"))
    if value is None or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
        raise RuntimeError(f"Missing or invalid raw accuracy: {metrics}")
    return float(value), time.monotonic() - started


def save_progress(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def greedy_prune(model, tokenizer, original_layers, args, output):
    count = len(original_layers)
    if args.skip_first_n + args.skip_last_n >= count:
        raise ValueError("Protected layer counts leave no eligible layers")
    eligible = list(range(args.skip_first_n, count - args.skip_last_n))
    result = dict(script_version=SCRIPT_VERSION, status="running",
                  settings=vars(args), original_num_layers=count,
                  eligible_layers=eligible, dropped_layers=[], removal_order=[],
                  iteration_results=[], accuracy_metric="acc",
                  index_convention="original zero-based transformer block indices")
    save_progress(output, result)
    dropped = set()
    try:
        restore_model_layers(model, original_layers)
        baseline, seconds = evaluate(model, tokenizer, args)
        threshold = baseline - args.threshold_drop
        result.update(baseline_accuracy=baseline, baseline_eval_seconds=seconds,
                      threshold_accuracy=threshold, pruned_accuracy=baseline)
        save_progress(output, result)
        print(f"Baseline={baseline:.6f}; fixed threshold={threshold:.6f}", flush=True)
        while set(eligible) - dropped:
            round_result = dict(iteration=len(result["iteration_results"]) + 1,
                                dropped_before=sorted(dropped), candidates=[], accepted=False)
            result["iteration_results"].append(round_result)
            for candidate in sorted(set(eligible) - dropped):
                # Keep at least one block if protections were overridden.
                if len(dropped) + 1 >= count:
                    continue
                try:
                    modify_model_layers(model, dropped | {candidate}, original_layers)
                    accuracy, seconds = evaluate(model, tokenizer, args)
                finally:
                    restore_model_layers(model, original_layers)
                    torch.cuda.empty_cache()
                round_result["candidates"].append(dict(layer=candidate, accuracy=accuracy,
                                                       eval_seconds=seconds))
                save_progress(output, result)
                print(f"Round {round_result['iteration']}: add removal {candidate}: "
                      f"accuracy={accuracy:.6f} ({seconds:.1f}s)", flush=True)
            if not round_result["candidates"]:
                result["stop_reason"] = "at_least_one_layer_required"
                break
            best = max(round_result["candidates"], key=lambda item: (item["accuracy"], -item["layer"]))
            # Tolerance prevents floating-point subtraction rejecting exact equality.
            accepted = best["accuracy"] >= threshold - 1e-12
            round_result.update(best_layer=best["layer"], best_accuracy=best["accuracy"],
                                accepted=accepted)
            if not accepted:
                result["stop_reason"] = "best_candidate_below_threshold"
                save_progress(output, result)
                break
            dropped.add(best["layer"])
            result["removal_order"].append(best["layer"])
            result.update(dropped_layers=sorted(dropped), pruned_accuracy=best["accuracy"])
            round_result["dropped_after"] = sorted(dropped)
            save_progress(output, result)
            print(f"Accepted {best['layer']}; dropped={sorted(dropped)}", flush=True)
        else:
            result["stop_reason"] = "eligible_layers_exhausted"
        if dropped:
            modify_model_layers(model, dropped, original_layers)
            final_accuracy, seconds = evaluate(model, tokenizer, args)
            result.update(pruned_accuracy=final_accuracy, final_eval_seconds=seconds)
        result.update(num_layers_dropped=len(dropped), remaining_num_layers=count-len(dropped),
                      final_passes_threshold=result["pruned_accuracy"] >= threshold - 1e-12,
                      status="complete")
        save_progress(output, result)
        output.with_name("dropped_layers.txt").write_text(
            ",".join(map(str, sorted(dropped))) + "\n")
        print(f"FINAL original layer indices to drop: {sorted(dropped)}", flush=True)
        print(f"Baseline={baseline:.6f}; final={result['pruned_accuracy']:.6f}; "
              f"threshold={threshold:.6f}; results={output}", flush=True)
        if not result["final_passes_threshold"]:
            raise RuntimeError("Final verification fell below threshold; inspect pruning.json")
        return result
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_progress(output, result)
        raise
    finally:
        restore_model_layers(model, original_layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--tokenizer_path", default=None)
    parser.add_argument("--task", default="mmlu_high_school_mathematics")
    parser.add_argument("--num_fewshot", type=int, default=2)
    parser.add_argument("--limit", type=int, default=200, help="First N test examples; 0 = all")
    parser.add_argument("--threshold_drop", type=float, default=0.08,
                        help="Absolute accuracy drop from original baseline (0.08 = 8 points)")
    parser.add_argument("--skip_first_n", type=int, default=3)
    parser.add_argument("--skip_last_n", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    if not 0 <= args.threshold_drop <= 1:
        parser.error("threshold_drop must be between 0 and 1")
    if min(args.limit, args.num_fewshot, args.skip_first_n, args.skip_last_n, args.seed) < 0:
        parser.error("Counts and seed must be nonnegative")
    if args.batch_size < 1:
        parser.error("batch_size must be positive")
    if not Path(args.model_path).is_dir():
        parser.error(f"Model directory does not exist: {args.model_path}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "pruning.json").exists():
        parser.error("Output already contains pruning.json; choose a fresh output directory")
    print(f"TALE pruning only | {SCRIPT_VERSION} | {vars(args)}", flush=True)
    model, tokenizer, layers = load_model_and_layers(
        args.model_path, args.tokenizer_path or args.model_path, args.use_4bit)
    greedy_prune(model, tokenizer, layers, args, out / "pruning.json")


if __name__ == "__main__":
    main()
