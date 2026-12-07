#!/usr/bin/env python3
"""New orchestration helper: evaluate a fixed drop set using preserved TALE functions.
No layer selection is performed on the evaluation task. Indices are original zero-based.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_path', required=True)
    p.add_argument('--tokenizer_path', required=True)
    p.add_argument('--drop_layers', type=int, nargs='*', default=[])
    p.add_argument('--task', required=True)
    p.add_argument('--num_fewshot', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_4bit', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; select a fresh filename.')
    if min(args.num_fewshot, args.limit, args.seed) < 0 or args.batch_size < 1:
        p.error('Invalid counts.')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pruning'))
    from tale_pruning import load_model_and_layers, modify_model_layers, restore_model_layers, evaluate
    model, tokenizer, layers = load_model_and_layers(args.model_path, args.tokenizer_path, args.use_4bit)
    drops = set(args.drop_layers)
    if any(i < 0 or i >= len(layers) for i in drops) or len(drops) >= len(layers):
        p.error('Drop indices must be valid and leave at least one block.')
    try:
        baseline, baseline_seconds = evaluate(model, tokenizer, args)
        modify_model_layers(model, drops, layers)
        accuracy, seconds = evaluate(model, tokenizer, args)
    finally:
        restore_model_layers(model, layers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(vars(args)); settings['output'] = str(args.output)
    args.output.write_text(json.dumps(dict(settings=settings, index_base=0,
        baseline_accuracy=baseline, fixed_drop_accuracy=accuracy,
        baseline_seconds=baseline_seconds, evaluation_seconds=seconds), indent=2) + '\n')


if __name__ == '__main__':
    main()
