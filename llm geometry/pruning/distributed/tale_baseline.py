#!/usr/bin/env python3
"""
TALE baseline: one-off evaluation of the full (unmodified) model.
Writes baseline accuracy to <output_dir>/baseline.json.
"""

import os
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

import torch
import torch.nn as nn

_original_compile = torch.compile
def _noop_compile(model=None, *args, **kwargs):
    if model is None:
        return lambda x: x
    return model
torch.compile = _noop_compile
torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True

# Reuse worker functions
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tale_worker import load_model_and_tokenizer, run_eval, get_layers_obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', type=str, required=True)
    p.add_argument('--tokenizer_path', type=str, required=True)
    p.add_argument('--task_name', type=str, default='mmlu_high_school_mathematics')
    p.add_argument('--num_fewshot', type=int, default=5)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--output_dir', type=str, required=True)
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / 'baseline.json'

    print(f"[baseline] GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model_path, args.tokenizer_path)

    layers_obj, layer_path = get_layers_obj(model)
    n_layers = len(layers_obj)
    print(f"[baseline] layers at '{layer_path}', count={n_layers}", flush=True)

    result = {
        'task_name': args.task_name,
        'num_fewshot': args.num_fewshot,
        'limit': args.limit,
        'batch_size': args.batch_size,
        'num_layers': n_layers,
        'model_path': args.model_path,
        'tokenizer_path': args.tokenizer_path,
    }

    try:
        acc, eval_time = run_eval(
            model, tokenizer, args.task_name, args.num_fewshot,
            args.limit, args.batch_size
        )
        result['baseline_accuracy'] = acc
        result['eval_time'] = eval_time
        result['status'] = 'ok'
        print(f"[baseline] accuracy={acc:.4f} time={eval_time:.1f}s", flush=True)
    except Exception as e:
        result['status'] = 'failed'
        result['error'] = str(e)
        result['traceback'] = traceback.format_exc()
        print(f"[baseline] FAILED — {e}", flush=True)
        print(traceback.format_exc(), flush=True)

    tmp = out_file.with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(result, f, indent=2)
    tmp.replace(out_file)
    print(f"[baseline] wrote {out_file}", flush=True)


if __name__ == '__main__':
    main()