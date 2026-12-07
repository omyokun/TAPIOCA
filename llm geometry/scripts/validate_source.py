#!/usr/bin/env python3
"""Dependency-free release checks; does not run scientific experiments."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[1]
errors = []
files = list(root.rglob('*.py'))
for path in files:
    try:
        compile(path.read_text(), str(path), 'exec')
    except (SyntaxError, ValueError) as exc:
        errors.append(f'{path.relative_to(root)}: {exc}')
for item in json.loads((root / 'docs/source_manifest.json').read_text()):
    path = root / item['destination']
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['curated_sha256']:
        errors.append(f'Manifest mismatch: {item["destination"]}')
for path in root.rglob('*'):
    if not path.is_file() or path.suffix not in ('.py', '.sh', '.json', '.md', '.txt', '.example'):
        continue
    content = path.read_text()
    if re.search(r'/(?:tmpdir|work/conteneurs|home/[^/]+/)|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}', content):
        errors.append(f'Nonportable path or possible token: {path.relative_to(root)}')
for path in root.rglob('*.sh'):
    result = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
    if result.returncode:
        errors.append(f'Shell syntax: {path.relative_to(root)}: {result.stderr}')
assert (root / 'surrogate/config.py').is_file()
assert (root / 'surrogate/train.py').is_file()
assert (root / 'pruning/distributed/tale_worker.py').is_file()
if errors:
    raise SystemExit('\n'.join(errors))
print(f'PASS: {len(files)} Python files compile; retained source hashes, shell syntax and portable-path/token scan passed.')
print('GPU/model/data integration and numerical reproduction were NOT tested.')
