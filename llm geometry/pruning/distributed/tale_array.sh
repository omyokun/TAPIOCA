#!/usr/bin/env bash
# Portable replacement for the empty downloaded array launcher.
# Supply GPU/resource/account options to sbatch for your environment.
set -euo pipefail
: "${TALE_MANIFEST:?Set TALE_MANIFEST}"
: "${TALE_OUTPUT_DIR:?Set TALE_OUTPUT_DIR}"
: "${SLURM_ARRAY_TASK_ID:?Run as a Slurm array job}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$script_dir/tale_worker.py" --manifest "$TALE_MANIFEST" \
  --output_dir "$TALE_OUTPUT_DIR" --task_id "$SLURM_ARRAY_TASK_ID"
