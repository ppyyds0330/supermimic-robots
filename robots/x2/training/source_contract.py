"""Verify the isolated, pinned X2 training dependencies."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
TASK_ROOT = TRAINING_DIR.parent
PROJECT_ROOT = TASK_ROOT.parents[1]
SOURCE_ROOT = Path(os.environ.get('X2_SOURCE_ROOT', PROJECT_ROOT / '.deps' / 'x2')).resolve()


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify_source_tree(directory, expected_commit):
    snapshots = json.loads((TRAINING_DIR/'configs/source_snapshot.json').read_text(encoding='utf-8'))
    snapshot = snapshots[directory]
    if snapshot['commit'] != expected_commit:
        raise ValueError(f'Unexpected source revision: {directory}')
    provenance = json.loads((TRAINING_DIR/'configs/source_provenance.json').read_text(encoding='utf-8'))
    patch = TRAINING_DIR/'configs'/f'{directory}-final.patch'
    if file_sha256(patch) != provenance[directory]['diff_sha256']:
        raise ValueError(f'Unexpected paper recipe patch: {directory}')
    repository = SOURCE_ROOT/directory
    for record in snapshot['files']:
        path = (repository/record['path']).resolve()
        if not path.is_relative_to(repository.resolve()):
            raise ValueError('Source snapshot path escapes repository')
        if not path.is_file() or path.stat().st_size != record['bytes'] or file_sha256(path) != record['sha256']:
            raise ValueError(f'Source snapshot mismatch: {directory}/{record["path"]}')
    return len(snapshot['files'])


if __name__ == '__main__':
    recipe = json.loads((TRAINING_DIR/'paper_config.json').read_text(encoding='utf-8'))
    for directory, key in [('supermimic','supermimic'),('mjlab_research','mjlab')]:
        count = verify_source_tree(directory,recipe['sources'][key]['commit'])
        print(f'SOURCE_SNAPSHOT_VERIFIED {directory} {count}')
