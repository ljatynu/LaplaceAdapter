"""Resolve P2 values from the published configuration or pinned archive extensions."""
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath

ADDITIONAL_DATASETS = frozenset(('dtd', 'fgvc_aircraft', 'food101', 'oxford_pets', 'stanford_cars'))
BASE_SHA = '314c461a6bc75e8e60499e4041f4d4b8b4ebf6d2eabd8d0e26677c8cf4af9c6c'
SECOND_SHA = '0ea1e0dadc98cf490c427d2c4623e65fba9a4592ec85ccf4f57edf5ad6bfa96d'
FOOD_SHA = 'a67869857a024a4dfbb6e84a1c9dd81461e2420a94790f8f6621e1d1885acbad'


def _read(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Archived P2 registry checksum mismatch: ' + path.name)
    return json.loads(raw)


def archive_record(root, base_sha, key):
    """Look up one of the 87 additional RN50 values or three Food101 32-shot values."""
    if base_sha != BASE_SHA or key[0] not in ADDITIONAL_DATASETS or key[3] != 'RN50':
        raise ValueError('Unknown P2 base registry or task')
    tracking = root / 'execution_tracking'
    registry = (tracking / 'temperature_updates_20261031'
                / 'historical_temperature_registry_userconfirmed_v2_20261031.json')
    data = _read(registry, SECOND_SHA)
    if data['base_registry']['sha256'] != base_sha:
        raise ValueError('Inconsistent P2 base registry')
    digest = SECOND_SHA
    food32 = key[:2] == ('food101', 32)
    if food32:
        registry = (tracking / 'temperature_updates_user_20261104'
                    / 'Food_RN50_32shot_history_extension_userconfirmed_20261104.json')
        data = _read(registry, FOOD_SHA)
        if data['base_registry_SHA256'] != SECOND_SHA:
            raise ValueError('Inconsistent Food101 extension')
        digest = FOOD_SHA
    matches = [row for row in data['exact_backbone_records']
               if (row['dataset'], row['shot'], row['seed'], row['backbone']) == key]
    if len(matches) != 1:
        raise ValueError('Expected a unique archived RN50 temperature')
    row = matches[0]
    if (row['status'] != 'user_confirmed_notebook_historical_temperature'
            or row['value_verified'] is not True or row['historical_value_confirmed'] is not True
            or row['historical_selection_procedure_independently_verified'] is not False):
        raise ValueError('Expected a confirmed temperature with recorded provenance')
    if food32:
        # Relocate the archived absolute path without changing the digest or JSON pointer.
        source = row['source']
        name = PureWindowsPath(source['path']).name
        source['path'] = (registry.parent / name).relative_to(root).as_posix()
    return row, digest, registry


def published_record(path, key, backbone):
    """Validate the released table, without asserting access to historical search logs."""
    from laplace_portable.check_p2 import SHA256_LF, temperatures

    path = Path(path).expanduser().resolve()
    values = temperatures(path)
    dataset, shot, seed, _ = key
    task = (dataset, backbone, shot, seed)
    if task not in values:
        raise ValueError('No recorded P2 temperature for this task')
    value = float(values[task])
    ref = dict(dataset=dataset, backbone='RN50', shot=shot, seed=seed,
               temperature=value, status='published_P2_evaluation_temperature',
               meaning='Recorded RN50 evaluation scalar shared with ViT-B/16')
    verified = dict(path=path.name, sha256_lf=SHA256_LF, scalar_value=value,
                    published_csv_verified=True, source_file_SHA_and_pointer_reverified=False,
                    dataset=dataset, backbone=backbone, shot=shot, seed=seed)
    return ref, verified
