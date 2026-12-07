#!/usr/bin/env python3
"""
TALE (Layer Dropping) Script using lm-eval-harness
Patched version with KV-cache fixes for newer transformers.

Key changes from the original:
  1) When layers are removed, the remaining layers' `layer_idx` attributes are
     re-indexed to match their new positions, and restored on cleanup. This
     prevents `IndexError: list index out of range` in `cache_utils.py`.
  2) `model.config.use_cache = False` is enforced before evaluation, so the
     KV cache (which is sized to len(model.layers)) is never built. Belt-and-
     suspenders against any other place that indexes by original layer_idx.
"""

import os

# Set cache directory and offline mode
os.environ['HF_DATASETS_CACHE'] = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Handle memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Disable torch.compile - it's very slow for 120B models
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

# CRITICAL: Monkey-patch torch.compile BEFORE importing transformers
import torch
_original_compile = torch.compile
def _noop_compile(model=None, *args, **kwargs):
    """No-op replacement for torch.compile"""
    if model is None:
        return lambda x: x
    return model
torch.compile = _noop_compile

# Also disable dynamo
torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True
print("torch.compile disabled via monkey-patch", flush=True)

import json
import time
import datetime
import argparse
from typing import Set, Dict, Tuple, Optional

import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    HAS_LMEVAL = True
except ImportError:
    HAS_LMEVAL = False
    print("Warning: lm_eval not found")

from datasets import load_dataset


# ============================================================================ #
#                         LAYER MODIFICATION (PATCHED)
# ============================================================================ #

def _set_layer_idx(layer, new_idx: int):
    """Update the layer_idx attribute everywhere it might live on a decoder layer."""
    if hasattr(layer, 'layer_idx'):
        layer.layer_idx = new_idx
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):
        layer.self_attn.layer_idx = new_idx
    # Some architectures put it on attention sub-modules
    if hasattr(layer, 'attention') and hasattr(layer.attention, 'layer_idx'):
        layer.attention.layer_idx = new_idx


def modify_model_layers(model, delete_indices: Set[int], original_layers=None):
    """
    Modify model layers in-place (no deep copy).
    Returns original layers for restoration.
    
    PATCH: After removing layers, re-index the remaining layers so their
    `layer_idx` attribute matches their new position in the ModuleList.
    Without this, the KV cache (sized to the new layer count) crashes when
    a remaining layer tries to access its old layer_idx.
    """
    if hasattr(model, '_tale_get_layers'):
        current_layers = model._tale_get_layers()
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        current_layers = model.model.layers
    else:
        raise ValueError("Model architecture not supported")

    if original_layers is None:
        original_layers = list(current_layers)

    # Build the new (kept) list
    kept_layers = [
        layer for i, layer in enumerate(original_layers)
        if i not in delete_indices
    ]

    # PATCH 1: re-index layer_idx on the kept layers so they're contiguous 0..N-1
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
    """
    Restore original layers after evaluation.
    
    PATCH: Reset layer_idx on every original layer back to its true position,
    in case a previous modify_model_layers() call rewrote them.
    """
    # PATCH 1: restore original layer_idx values before putting layers back
    for i, layer in enumerate(original_layers):
        _set_layer_idx(layer, i)

    if hasattr(model, '_tale_set_layers'):
        model._tale_set_layers(nn.ModuleList(original_layers))
    else:
        model.model.layers = nn.ModuleList(original_layers)

    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(original_layers)


# ============================================================================ #
#                         LM-EVAL EVALUATION (PATCHED)
# ============================================================================ #

def evaluate_with_lmeval(
    model,
    tokenizer,
    task_name: str = "mmlu_high_school_mathematics",
    num_fewshot: int = 5,
    limit: Optional[int] = None,
    batch_size: int = 4,
) -> Tuple[float, float]:
    """
    Evaluate model using lm-evaluation-harness.
    
    PATCH 2: Force use_cache=False so no KV cache is allocated. lm-eval only
    does scoring (loglikelihood), not generation, so the cache provides no
    speedup here and removing it eliminates a class of layer_idx bugs.
    """
    # PATCH 2: disable KV cache for eval
    if hasattr(model, 'config'):
        model.config.use_cache = False
    # PEFT / wrapped models may have an inner config too
    if hasattr(model, 'base_model') and hasattr(model.base_model, 'config'):
        model.base_model.config.use_cache = False

    lm = HFLM(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        batch_size=batch_size,
    )

    start_time = time.time()

    results = evaluator.simple_evaluate(
        model=lm,
        tasks=[task_name],
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
    )

    eval_time = time.time() - start_time
    accuracy = extract_accuracy(results, task_name)

    return accuracy, eval_time


def extract_accuracy(results: Dict, task_name: str) -> float:
    """Extract accuracy from lm-eval results."""
    try:
        if 'results' in results:
            task_results = results['results'].get(task_name, {})
        else:
            task_results = results.get(task_name, {})

        possible_keys = [
            'acc,none', 'acc', 'acc_norm,none', 'acc_norm',
            'accuracy', 'accuracy,none'
        ]

        for key in possible_keys:
            if key in task_results:
                return task_results[key]

        print(f"Warning: Could not find accuracy. Available keys: {list(task_results.keys())}")
        return 0.0

    except Exception as e:
        print(f"Error extracting accuracy: {e}")
        return 0.0


# ============================================================================ #
#                         TALE ALGORITHM
# ============================================================================ #

def greedy_layer_dropping(
    model_path: str,
    tokenizer_path: str,
    task_name: str = "mmlu_high_school_mathematics",
    num_fewshot: int = 5,
    limit: Optional[int] = None,
    threshold_drop: float = 0.08,
    skip_first_n_layers: int = 3,
    skip_last_n_layers: int = 1,
    batch_size: int = 4,
    skip_baseline: bool = False,
    baseline_accuracy: float = None,
    use_4bit: bool = True,
) -> Tuple[Set[int], Dict, float]:
    """Greedy algorithm to find best layers to drop."""

    print(f"\nLoading model from: {model_path}")
    print(f"Loading tokenizer from: {tokenizer_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Check GPUs available
    num_gpus = torch.cuda.device_count()
    print(f"Number of GPUs available: {num_gpus}")
    total_memory = 0
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        total_memory += props.total_memory / 1e9
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    print(f"Total GPU memory: {total_memory:.1f} GB")

    from transformers import AutoConfig

    print(f"\nChecking if model path is a LoRA adapter...")
    adapter_config_path = os.path.join(model_path, 'adapter_config.json')
    is_lora_adapter = os.path.exists(adapter_config_path)

    if is_lora_adapter:
        print(f"Detected LoRA adapter at: {model_path}")

        with open(adapter_config_path) as f:
            adapter_config = json.load(f)

        base_model_path = adapter_config.get('base_model_name_or_path')
        print(f"Base model: {base_model_path}")

        if not os.path.exists(base_model_path):
            print(f"Base model path not accessible, using tokenizer_path as base: {tokenizer_path}")
            base_model_path = tokenizer_path
    else:
        print(f"Loading as full model (not adapter)")
        base_model_path = model_path

    # Load base model config and strip MXFP4 for BnB compatibility (only relevant for gpt-oss)
    config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    if hasattr(config, 'quantization_config'):
        print("Stripping quantization_config from base model config...")
        del config.quantization_config

    # Llama-8B fits comfortably in bf16 on a single A100/H100. No CPU offload needed.
    print(f"\nLoading model in bf16 across {num_gpus} GPUs...")

    if use_4bit:
        print("Using 4-bit quantization (BnB nf4)")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            config=config,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
    else:
        print("Loading in bf16 (no quantization)")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            config=config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            low_cpu_mem_usage=True,
        )

    # Apply LoRA adapter if detected
    if is_lora_adapter:
        print(f"\nApplying LoRA adapter from: {model_path}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, model_path)

        print("Merging adapter weights into base model...")
        try:
            model = model.merge_and_unload()
            print("Adapter merged successfully")
        except Exception as e:
            print(f"Could not merge (will use as adapter): {e}")

    model.eval()

    # PATCH 2: disable KV cache globally
    if hasattr(model, 'config'):
        model.config.use_cache = False

    print(f"Model loaded successfully!")

    if hasattr(model, 'hf_device_map'):
        devices_used = set(model.hf_device_map.values())
        print(f"Model sharded across devices: {sorted(devices_used, key=str)}")

    # Find layers
    print(f"\nModel type: {type(model).__name__}")

    layer_path = None
    layers_obj = None

    candidate_paths = [
        "base_model.model.model.layers",
        "model.model.layers",
        "base_model.model.layers",
        "model.layers",
        "transformer.h",
        "model.transformer.h",
    ]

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

    for path in candidate_paths:
        candidate = get_attr_path(model, path)
        if candidate is not None and hasattr(candidate, '__len__'):
            layers_obj = candidate
            layer_path = path
            break

    if layers_obj is None:
        raise ValueError(f"Could not find layers. Model type: {type(model).__name__}")

    print(f"Found layers at: {layer_path}")
    original_layer_count = len(layers_obj)
    original_layers = list(layers_obj)

    model._tale_layer_path = layer_path
    model._tale_get_layers = lambda: get_attr_path(model, layer_path)
    model._tale_set_layers = lambda new_layers: set_attr_path(model, layer_path, new_layers)

    print(f"Model has {original_layer_count} layers")
    print(f"Skipping first {skip_first_n_layers} and last {skip_last_n_layers} layers")

    available_layers = set(range(skip_first_n_layers, original_layer_count - skip_last_n_layers))
    print(f"Testable layers: {sorted(available_layers)}")

    # Baseline evaluation
    if skip_baseline and baseline_accuracy is not None:
        print("\n" + "="*60)
        print("SKIPPING baseline evaluation (using pre-computed value)")
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("Getting baseline accuracy (full model)...")
        print("="*60)

        baseline_accuracy, baseline_time = evaluate_with_lmeval(
            model, tokenizer, task_name, num_fewshot, limit, batch_size
        )

        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print(f"Baseline time: {baseline_time:.2f}s")

    threshold_accuracy = baseline_accuracy - threshold_drop
    print(f"Threshold: {threshold_accuracy:.4f} (baseline - {threshold_drop*100:.1f}%)")

    permanently_dropped = set()
    iteration = 1
    all_results = {}

    print("\n" + "="*80)
    print("STARTING GREEDY LAYER DROPPING")
    print("="*80)

    while True:
        print(f"\n{'='*20} ITERATION {iteration} {'='*20}")
        print(f"Dropped so far: {sorted(permanently_dropped) if permanently_dropped else 'None'}")

        testable = available_layers - permanently_dropped
        if not testable:
            print("No more layers to test.")
            break

        print(f"Testing {len(testable)} layer configurations...")

        iteration_results = {}

        for layer_to_test in tqdm(sorted(testable), desc=f"Iteration {iteration}"):
            current_drop = permanently_dropped.union({layer_to_test})

            modify_model_layers(model, current_drop, original_layers)

            accuracy, eval_time = evaluate_with_lmeval(
                model, tokenizer, task_name, num_fewshot, limit, batch_size
            )

            restore_model_layers(model, original_layers)
            torch.cuda.empty_cache()

            iteration_results[layer_to_test] = accuracy
            print(f"  Layer {layer_to_test:2d}: accuracy = {accuracy:.4f} (time: {eval_time:.1f}s)")

        best_layer, best_accuracy = max(iteration_results.items(), key=lambda x: x[1])

        print(f"\nBest: layer {best_layer} (accuracy: {best_accuracy:.4f})")

        if best_accuracy >= threshold_accuracy:
            print(f"Above threshold, adding layer {best_layer} to drop list")
            permanently_dropped.add(best_layer)
            all_results[f"Iteration_{iteration}"] = {
                'best_layer': best_layer,
                'best_accuracy': best_accuracy,
                'all_results': dict(iteration_results),
                'dropped_so_far': list(sorted(permanently_dropped))
            }
            iteration += 1
        else:
            print(f"Below threshold ({best_accuracy:.4f} < {threshold_accuracy:.4f}), stopping")
            break

    print(f"\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Baseline: {baseline_accuracy:.4f}")
    print(f"Dropped layers: {sorted(permanently_dropped)}")
    print(f"Compression: {len(permanently_dropped)}/{original_layer_count} layers ({len(permanently_dropped)/original_layer_count*100:.1f}%)")

    if permanently_dropped:
        print("\nFinal evaluation with optimized model...")
        modify_model_layers(model, permanently_dropped, original_layers)
        final_acc, final_time = evaluate_with_lmeval(
            model, tokenizer, task_name, num_fewshot, limit, batch_size
        )
        print(f"Final accuracy: {final_acc:.4f}")
        print(f"Accuracy drop: {baseline_accuracy - final_acc:.4f}")
        restore_model_layers(model, original_layers)

    del model
    torch.cuda.empty_cache()

    return permanently_dropped, all_results, baseline_accuracy


# ============================================================================ #
#                              MAIN
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description="TALE Layer Dropping with lm-eval")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--task_name", type=str, default="mmlu_high_school_mathematics")
    parser.add_argument("--num_fewshot", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold_drop", type=float, default=0.08)
    parser.add_argument("--skip_first_n", type=int, default=3)
    parser.add_argument("--skip_last_n", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_path", type=str, default="./tale_lmeval_results.json")
    parser.add_argument("--skip_baseline", action="store_true")
    parser.add_argument("--baseline_accuracy", type=float, default=None)
    parser.add_argument("--no_4bit", action="store_true",
                        help="Disable 4-bit quantization (use bf16 instead)")

    args = parser.parse_args()

    use_4bit = not args.no_4bit

    print("\n" + "="*80)
    print("TALE LAYER DROPPING (patched)")
    print("="*80)
    print(f"Model: {args.model_path}")
    print(f"Task: {args.task_name}")
    print(f"Few-shot: {args.num_fewshot}")
    print(f"Limit: {args.limit}")
    print(f"4-bit quantization: {use_4bit}")
    print(f"Skip first {args.skip_first_n} layers, last {args.skip_last_n} layers")

    dropped_layers, iteration_results, baseline_acc = greedy_layer_dropping(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        task_name=args.task_name,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        threshold_drop=args.threshold_drop,
        skip_first_n_layers=args.skip_first_n,
        skip_last_n_layers=args.skip_last_n,
        batch_size=args.batch_size,
        skip_baseline=args.skip_baseline,
        baseline_accuracy=args.baseline_accuracy,
        use_4bit=use_4bit,
    )

    results = {
        'model_path': args.model_path,
        'task_name': args.task_name,
        'num_fewshot': args.num_fewshot,
        'limit': args.limit,
        'threshold_drop': args.threshold_drop,
        'baseline_accuracy': baseline_acc,
        'dropped_layers': list(sorted(dropped_layers)),
        'num_layers_dropped': len(dropped_layers),
        'iteration_results': iteration_results,
    }

    # Make sure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    with open(args.output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {args.output_path}")
    print("\nTALE completed!")


if __name__ == "__main__":
    main()