#!/usr/bin/env python3
"""
TALE worker: runs assigned candidate layer evaluations on 1 GPU.

Loads the MXFP4 base model + LoRA adapter ONCE, then iterates over the
candidates assigned to this array task. Each candidate is evaluated with
`permanently_dropped union {candidate}` applied to the model layers.

Inputs:
  --manifest <path>      JSON manifest with task assignments
  --task_id <int>        which task slot in the manifest this is
  --output_dir <path>    where to write per-candidate result JSONs

Output (one file per candidate):
  <output_dir>/iter_<N>/layer_<X>.json
  {"layer": X, "accuracy": 0.4321, "eval_time": 123.4, "status": "ok"}
"""

import os
# Hard-disable torch.compile and dynamo BEFORE importing torch
os.environ.setdefault('TORCH_COMPILE_DISABLE', '1')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import sys
import json
import time
import argparse
import traceback
from pathlib import Path
from typing import Set, List

import torch
import torch.nn as nn

# Monkey-patch torch.compile (gpt-oss code uses @torch.compile decorators)
_original_compile = torch.compile
def _noop_compile(model=None, *args, **kwargs):
    if model is None:
        return lambda x: x
    return model
torch.compile = _noop_compile
torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True

from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM


# ============================================================================ #
#                         LAYER MODIFICATION
# ============================================================================ #

def get_layers_obj(model):
    """Find the layers ModuleList. Handles PEFT-wrapped and plain models."""
    candidate_paths = [
        "base_model.model.model.layers",
        "model.model.layers",
        "base_model.model.layers",
        "model.layers",
    ]
    for path in candidate_paths:
        obj = model
        try:
            for attr in path.split('.'):
                obj = getattr(obj, attr)
            if hasattr(obj, '__len__'):
                return obj, path
        except AttributeError:
            continue
    raise ValueError(f"Could not find layers on model type {type(model).__name__}")


def set_layers_obj(model, path, value):
    """Set layers at a dotted path."""
    parts = path.split('.')
    obj = model
    for attr in parts[:-1]:
        obj = getattr(obj, attr)
    setattr(obj, parts[-1], value)


def apply_layer_drops(model, layer_path, original_layers, drop_indices: Set[int]):
    """Apply layer drops in-place. drop_indices are indices in the ORIGINAL list."""
    new_layers = nn.ModuleList([
        layer for i, layer in enumerate(original_layers)
        if i not in drop_indices
    ])
    set_layers_obj(model, layer_path, new_layers)
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(new_layers)


def restore_layers(model, layer_path, original_layers):
    """Restore the full original layer list."""
    set_layers_obj(model, layer_path, nn.ModuleList(original_layers))
    if hasattr(model, 'config'):
        model.config.num_hidden_layers = len(original_layers)


# ============================================================================ #
#                         EVALUATION
# ============================================================================ #

def run_eval(model, tokenizer, task_name, num_fewshot, limit, batch_size):
    """Run one lm-eval pass. Returns (accuracy, eval_time_seconds)."""
    lm = HFLM(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        batch_size=batch_size,
    )
    t0 = time.time()
    results = evaluator.simple_evaluate(
        model=lm,
        tasks=[task_name],
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
    )
    eval_time = time.time() - t0

    task_results = results.get('results', {}).get(task_name, {})
    for key in ['acc,none', 'acc', 'acc_norm,none', 'acc_norm', 'accuracy', 'accuracy,none']:
        if key in task_results:
            return float(task_results[key]), eval_time
    print(f"WARNING: no accuracy key found. Available: {list(task_results.keys())}", flush=True)
    return 0.0, eval_time


# ============================================================================ #
#                         MODEL LOADING
# ============================================================================ #

def load_model_and_tokenizer(model_path: str, tokenizer_path: str):
    """Load MXFP4 base model on cuda:0, apply LoRA if model_path is an adapter."""
    print(f"[loader] tokenizer from {tokenizer_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    adapter_cfg = os.path.join(model_path, 'adapter_config.json')
    is_lora = os.path.exists(adapter_cfg)

    if is_lora:
        with open(adapter_cfg) as f:
            base_path = json.load(f).get('base_model_name_or_path')
        if not base_path or not os.path.exists(base_path):
            base_path = tokenizer_path
        print(f"[loader] LoRA detected. base={base_path}", flush=True)
    else:
        base_path = model_path
        print(f"[loader] full model (no adapter)", flush=True)

    print(f"[loader] loading base with Mxfp4Config(dequantize=False) on cuda:0", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        quantization_config=Mxfp4Config(dequantize=False),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map='cuda:0',
    )
    print(f"[loader] base loaded in {time.time()-t0:.1f}s, "
          f"GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    if is_lora:
        from peft import PeftModel
        print(f"[loader] applying LoRA from {model_path}", flush=True)
        t0 = time.time()
        model = PeftModel.from_pretrained(model, model_path)
        # Don't merge — merging into MXFP4 forces dequant of touched layers.
        # Keep as PEFT wrapper; per-eval overhead is small.
        print(f"[loader] adapter applied in {time.time()-t0:.1f}s, "
              f"GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    model.eval()
    return model, tok


# ============================================================================ #
#                         MAIN
# ============================================================================ #

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=str, required=True)
    p.add_argument('--task_id', type=int, required=True)
    p.add_argument('--output_dir', type=str, required=True)
    args = p.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)

    iteration = manifest['iteration']
    permanently_dropped = set(manifest['permanently_dropped'])
    task_name = manifest['task_name']
    num_fewshot = manifest['num_fewshot']
    limit = manifest.get('limit')
    batch_size = manifest['batch_size']
    model_path = manifest['model_path']
    tokenizer_path = manifest['tokenizer_path']

    my_assignment = None
    for assn in manifest['task_assignments']:
        if assn['task_id'] == args.task_id:
            my_assignment = assn
            break
    if my_assignment is None:
        print(f"ERROR: no assignment for task_id={args.task_id}", flush=True)
        sys.exit(1)

    candidates: List[int] = my_assignment['candidates']
    print(f"[task {args.task_id}] iteration={iteration}, "
          f"perm_dropped={sorted(permanently_dropped)}, "
          f"my_candidates={candidates}", flush=True)

    output_dir = Path(args.output_dir) / f"iter_{iteration}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[task {args.task_id}] GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    model, tokenizer = load_model_and_tokenizer(model_path, tokenizer_path)

    layers_obj, layer_path = get_layers_obj(model)
    original_layers = list(layers_obj)
    n_layers = len(original_layers)
    print(f"[task {args.task_id}] layers at '{layer_path}', count={n_layers}", flush=True)

    for cand in candidates:
        out_file = output_dir / f"layer_{cand}.json"
        # Idempotent: skip if already done successfully
        if out_file.exists():
            try:
                with open(out_file) as f:
                    existing = json.load(f)
                if existing.get('status') == 'ok':
                    print(f"[task {args.task_id}] layer {cand}: already done "
                          f"(acc={existing.get('accuracy')}), skipping", flush=True)
                    continue
            except Exception:
                pass

        drop_set = permanently_dropped | {cand}
        print(f"[task {args.task_id}] layer {cand}: dropping {sorted(drop_set)} "
              f"({len(drop_set)} layers, {n_layers-len(drop_set)} remaining)", flush=True)

        result = {
            'layer': cand,
            'iteration': iteration,
            'permanently_dropped': sorted(permanently_dropped),
            'drop_set': sorted(drop_set),
        }

        try:
            apply_layer_drops(model, layer_path, original_layers, drop_set)
            torch.cuda.empty_cache()

            acc, eval_time = run_eval(
                model, tokenizer, task_name, num_fewshot, limit, batch_size
            )
            result['accuracy'] = acc
            result['eval_time'] = eval_time
            result['status'] = 'ok'
            print(f"[task {args.task_id}] layer {cand}: acc={acc:.4f} "
                  f"time={eval_time:.1f}s", flush=True)

        except Exception as e:
            result['status'] = 'failed'
            result['error'] = str(e)
            result['traceback'] = traceback.format_exc()
            print(f"[task {args.task_id}] layer {cand}: FAILED — {e}", flush=True)
            print(traceback.format_exc(), flush=True)

        finally:
            restore_layers(model, layer_path, original_layers)
            torch.cuda.empty_cache()

        tmp = out_file.with_suffix('.json.tmp')
        with open(tmp, 'w') as f:
            json.dump(result, f, indent=2)
        tmp.replace(out_file)

    print(f"[task {args.task_id}] done", flush=True)


if __name__ == '__main__':
    main()