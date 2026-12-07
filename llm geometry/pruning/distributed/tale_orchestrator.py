#!/usr/bin/env python3
"""
TALE orchestrator: runs on login node, manages the greedy search.

For each iteration:
  1. Read state.json (baseline, permanently_dropped so far)
  2. Build manifest: assign candidates to N workers, ~K candidates each
  3. Submit SLURM array job (sbatch --array=0-(N-1) tale_array.sh ...)
  4. Poll for all per-candidate result files to appear
  5. Resubmit any failed/missing candidates as a smaller array
  6. Pick best candidate; if accuracy >= baseline - threshold, add to dropped set
  7. Else stop.

Idempotent: if interrupted, re-running picks up from state.json.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from typing import Set, List, Dict, Optional


# ============================================================================ #
#                         STATE MANAGEMENT
# ============================================================================ #

def load_state(state_file: Path) -> Dict:
    if state_file.exists():
        with open(state_file) as f:
            return json.load(f)
    return {}


def save_state(state_file: Path, state: Dict):
    tmp = state_file.with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(state, f, indent=2)
    tmp.replace(state_file)


# ============================================================================ #
#                         MANIFEST BUILDING
# ============================================================================ #

def build_manifest(
    iteration: int,
    permanently_dropped: Set[int],
    candidates: List[int],
    candidates_per_worker: int,
    config: Dict,
) -> Dict:
    """Split candidates across workers, each getting ~candidates_per_worker."""
    n_workers = max(1, (len(candidates) + candidates_per_worker - 1) // candidates_per_worker)

    # Distribute as evenly as possible
    assignments = [[] for _ in range(n_workers)]
    for i, cand in enumerate(candidates):
        assignments[i % n_workers].append(cand)

    return {
        'iteration': iteration,
        'permanently_dropped': sorted(permanently_dropped),
        'task_assignments': [
            {'task_id': i, 'candidates': sorted(cands)}
            for i, cands in enumerate(assignments)
        ],
        **config,  # task_name, num_fewshot, limit, batch_size, model_path, tokenizer_path
    }


# ============================================================================ #
#                         SLURM SUBMISSION
# ============================================================================ #

def submit_array(
    array_script: str,
    n_tasks: int,
    max_concurrent: int,
    manifest_path: str,
    output_dir: str,
    log_dir: str,
    job_name: str,
) -> str:
    """Submit a SLURM array job. Returns job ID."""
    array_spec = f"0-{n_tasks-1}%{max_concurrent}"
    cmd = [
        'sbatch',
        f'--array={array_spec}',
        f'--job-name={job_name}',
        f'--output={log_dir}/%x_%A_%a.out',
        f'--error={log_dir}/%x_%A_%a.err',
        '--export=ALL,'
        f'TALE_MANIFEST={manifest_path},'
        f'TALE_OUTPUT_DIR={output_dir}',
        array_script,
    ]
    print(f"[orch] submitting: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[orch] sbatch failed: {result.stderr}", flush=True)
        sys.exit(1)
    # Parse "Submitted batch job 12345"
    job_id = result.stdout.strip().split()[-1]
    print(f"[orch] submitted job {job_id} ({n_tasks} tasks, %{max_concurrent} concurrent)", flush=True)
    return job_id


def is_job_active(job_id: str) -> bool:
    """Check if a SLURM job is still pending or running."""
    result = subprocess.run(
        ['squeue', '-j', job_id, '-h', '-o', '%T'],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return False
    states = [s.strip() for s in result.stdout.strip().split('\n') if s.strip()]
    active_states = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'REQUEUED'}
    return any(s in active_states for s in states)


# ============================================================================ #
#                         RESULT COLLECTION
# ============================================================================ #

def collect_results(iter_dir: Path, expected_layers: List[int]) -> Dict[int, Dict]:
    """Read per-candidate result files. Returns {layer: result_dict}."""
    results = {}
    for layer in expected_layers:
        f = iter_dir / f"layer_{layer}.json"
        if f.exists():
            try:
                with open(f) as fh:
                    results[layer] = json.load(fh)
            except Exception as e:
                print(f"[orch] could not read {f}: {e}", flush=True)
    return results


def find_missing_or_failed(
    results: Dict[int, Dict], expected: List[int]
) -> List[int]:
    """Return layers that are missing or have status != 'ok'."""
    bad = []
    for layer in expected:
        if layer not in results:
            bad.append(layer)
        elif results[layer].get('status') != 'ok':
            bad.append(layer)
    return bad


# ============================================================================ #
#                         MAIN LOOP
# ============================================================================ #

def run_iteration(
    iteration: int,
    state: Dict,
    config: Dict,
    paths: Dict,
    cli_args,
) -> Dict:
    """Run one iteration of the greedy search. Returns updated state."""
    permanently_dropped = set(state['permanently_dropped'])
    n_layers = state['num_layers']

    # Compute candidates for this iteration
    available = set(range(cli_args.skip_first_n, n_layers - cli_args.skip_last_n))
    candidates = sorted(available - permanently_dropped)

    if not candidates:
        print(f"[orch] no candidates left, stopping", flush=True)
        state['status'] = 'no_candidates'
        return state

    print(f"\n[orch] === ITERATION {iteration} ===", flush=True)
    print(f"[orch] permanently_dropped: {sorted(permanently_dropped)}", flush=True)
    print(f"[orch] candidates this iteration: {candidates} ({len(candidates)} total)", flush=True)

    # Build manifest
    manifest = build_manifest(
        iteration=iteration,
        permanently_dropped=permanently_dropped,
        candidates=candidates,
        candidates_per_worker=cli_args.candidates_per_worker,
        config=config,
    )
    n_tasks = len(manifest['task_assignments'])
    print(f"[orch] {n_tasks} workers, candidates_per_worker={cli_args.candidates_per_worker}", flush=True)

    manifest_path = Path(paths['manifest_dir']) / f"manifest_iter_{iteration}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"[orch] manifest written to {manifest_path}", flush=True)

    iter_dir = Path(paths['output_dir']) / f"iter_{iteration}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    # Submit array job
    job_id = submit_array(
        array_script=paths['array_script'],
        n_tasks=n_tasks,
        max_concurrent=cli_args.max_concurrent,
        manifest_path=str(manifest_path),
        output_dir=paths['output_dir'],
        log_dir=paths['log_dir'],
        job_name=f"tale-iter{iteration}",
    )

    # Poll for completion (job ends OR all results present)
    print(f"[orch] polling for completion...", flush=True)
    poll_interval = cli_args.poll_interval
    while True:
        time.sleep(poll_interval)
        results = collect_results(iter_dir, candidates)
        n_done = sum(1 for r in results.values() if r.get('status') == 'ok')
        n_failed = sum(1 for r in results.values() if r.get('status') == 'failed')
        n_missing = len(candidates) - len(results)
        active = is_job_active(job_id)
        print(f"[orch]   ok={n_done}, failed={n_failed}, missing={n_missing}, "
              f"job_active={active}", flush=True)
        if not active:
            break
        if len(results) == len(candidates) and n_failed == 0:
            print(f"[orch]   all done early, job will exit soon", flush=True)
            break

    # Final collection
    results = collect_results(iter_dir, candidates)
    missing = find_missing_or_failed(results, candidates)

    # Resubmit failures up to N times
    for retry in range(cli_args.max_retries):
        if not missing:
            break
        print(f"[orch] retry {retry+1}: resubmitting {len(missing)} layers: {missing}", flush=True)
        retry_manifest = build_manifest(
            iteration=iteration,
            permanently_dropped=permanently_dropped,
            candidates=missing,
            candidates_per_worker=cli_args.candidates_per_worker,
            config=config,
        )
        retry_path = Path(paths['manifest_dir']) / f"manifest_iter_{iteration}_retry{retry+1}.json"
        with open(retry_path, 'w') as f:
            json.dump(retry_manifest, f, indent=2)
        retry_n_tasks = len(retry_manifest['task_assignments'])
        retry_job = submit_array(
            array_script=paths['array_script'],
            n_tasks=retry_n_tasks,
            max_concurrent=min(cli_args.max_concurrent, retry_n_tasks),
            manifest_path=str(retry_path),
            output_dir=paths['output_dir'],
            log_dir=paths['log_dir'],
            job_name=f"tale-iter{iteration}-retry{retry+1}",
        )
        while is_job_active(retry_job):
            time.sleep(poll_interval)
        results = collect_results(iter_dir, candidates)
        missing = find_missing_or_failed(results, candidates)

    if missing:
        print(f"[orch] WARNING: {len(missing)} layers still missing after retries: {missing}", flush=True)
        print(f"[orch] proceeding with {len(results) - len(missing)} successful results", flush=True)

    # Pick best
    ok_results = {l: r for l, r in results.items() if r.get('status') == 'ok'}
    if not ok_results:
        print(f"[orch] ERROR: no successful results in iteration {iteration}", flush=True)
        state['status'] = 'all_failed'
        return state

    best_layer = max(ok_results, key=lambda l: ok_results[l]['accuracy'])
    best_acc = ok_results[best_layer]['accuracy']
    threshold_acc = state['baseline_accuracy'] - cli_args.threshold_drop

    print(f"\n[orch] iteration {iteration} summary:", flush=True)
    for l in sorted(ok_results):
        print(f"  layer {l:2d}: acc={ok_results[l]['accuracy']:.4f} "
              f"time={ok_results[l].get('eval_time', 0):.1f}s", flush=True)
    print(f"[orch] best: layer {best_layer} acc={best_acc:.4f}", flush=True)
    print(f"[orch] threshold: {threshold_acc:.4f} (baseline {state['baseline_accuracy']:.4f} - {cli_args.threshold_drop})", flush=True)

    state.setdefault('iterations', []).append({
        'iteration': iteration,
        'candidates_evaluated': sorted(ok_results.keys()),
        'all_accuracies': {str(l): r['accuracy'] for l, r in ok_results.items()},
        'best_layer': best_layer,
        'best_accuracy': best_acc,
        'threshold_accuracy': threshold_acc,
        'accepted': best_acc >= threshold_acc,
    })

    if best_acc >= threshold_acc:
        permanently_dropped.add(best_layer)
        state['permanently_dropped'] = sorted(permanently_dropped)
        state['next_iteration'] = iteration + 1
        print(f"[orch] ACCEPTED layer {best_layer}, dropped set is now {sorted(permanently_dropped)}", flush=True)
    else:
        print(f"[orch] REJECTED layer {best_layer} (below threshold), stopping", flush=True)
        state['status'] = 'threshold_reached'

    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--state_file', type=str, required=True,
                   help='Path to state.json (created by baseline)')
    p.add_argument('--output_dir', type=str, required=True,
                   help='Where per-candidate JSONs are written')
    p.add_argument('--manifest_dir', type=str, required=True)
    p.add_argument('--log_dir', type=str, required=True)
    p.add_argument('--array_script', type=str, required=True)

    p.add_argument('--task_name', type=str, default='mmlu_high_school_mathematics')
    p.add_argument('--num_fewshot', type=int, default=5)
    p.add_argument('--limit', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--model_path', type=str, required=True)
    p.add_argument('--tokenizer_path', type=str, required=True)

    p.add_argument('--max_iterations', type=int, default=3)
    p.add_argument('--threshold_drop', type=float, default=0.08)
    p.add_argument('--skip_first_n', type=int, default=3)
    p.add_argument('--skip_last_n', type=int, default=1)
    p.add_argument('--candidates_per_worker', type=int, default=4)
    p.add_argument('--max_concurrent', type=int, default=8)
    p.add_argument('--poll_interval', type=int, default=60)
    p.add_argument('--max_retries', type=int, default=2)
    args = p.parse_args()

    state_file = Path(args.state_file)
    state = load_state(state_file)

    if 'baseline_accuracy' not in state:
        print(f"[orch] ERROR: state.json missing baseline_accuracy. Run baseline first.", flush=True)
        sys.exit(1)
    if 'num_layers' not in state:
        print(f"[orch] ERROR: state.json missing num_layers.", flush=True)
        sys.exit(1)

    state.setdefault('permanently_dropped', [])
    state.setdefault('next_iteration', 1)
    state.setdefault('status', 'in_progress')

    config = {
        'task_name': args.task_name,
        'num_fewshot': args.num_fewshot,
        'limit': args.limit,
        'batch_size': args.batch_size,
        'model_path': args.model_path,
        'tokenizer_path': args.tokenizer_path,
    }
    paths = {
        'output_dir': args.output_dir,
        'manifest_dir': args.manifest_dir,
        'log_dir': args.log_dir,
        'array_script': args.array_script,
    }
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    print(f"[orch] starting from iteration {state['next_iteration']}, "
          f"max_iterations={args.max_iterations}", flush=True)
    print(f"[orch] baseline accuracy: {state['baseline_accuracy']:.4f}", flush=True)
    print(f"[orch] permanently_dropped so far: {state['permanently_dropped']}", flush=True)

    while state['next_iteration'] <= args.max_iterations and state['status'] == 'in_progress':
        state = run_iteration(state['next_iteration'], state, config, paths, args)
        save_state(state_file, state)

    print(f"\n[orch] === FINAL ===", flush=True)
    print(f"[orch] status: {state['status']}", flush=True)
    print(f"[orch] permanently_dropped: {state['permanently_dropped']}", flush=True)
    print(f"[orch] {len(state['permanently_dropped'])}/{state['num_layers']} layers dropped "
          f"({100*len(state['permanently_dropped'])/state['num_layers']:.1f}%)", flush=True)


if __name__ == '__main__':
    main()