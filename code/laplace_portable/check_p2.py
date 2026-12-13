"""Check the published P2 configuration and optionally compare saved evaluations."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import itertools
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'P2_completed_evaluation_temperatures.csv'
SHA256_LF = '6fb22dc69530c51af8c87d580241d3c8212dd792bb1da10e1477cb4f657bf050'
DATASETS = ('caltech101', 'dtd', 'eurosat', 'fgvc_aircraft', 'food101', 'imagenet',
            'oxford_flowers', 'oxford_pets', 'stanford_cars', 'sun397', 'ucf101')
CONDITIONS = {'RN50': 'historical_shared', 'ViT-B/16': 'explicit_RN50_transfer'}
METHODS = {'LP', 'TipA', 'TipA-f', 'CrossModal', 'TaskRes_regular', 'LP++', 'CLAP', 'BA', 'LA'}


def key(row):
    return row['dataset'], row['backbone'], int(row['shot']), int(row['seed'])


def temperatures(path=CONFIG):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SHA256_LF:
        raise ValueError('The temperature file differs from the published P2 configuration')
    values = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        k = key(row)
        if (k in values or int(row['source_row_count']) != len(METHODS)
                or row['RN50_to_ViT_fixed_transfer'] != str(k[1] == 'ViT-B/16')):
            raise ValueError(f'Invalid P2 configuration at {k}')
        values[k] = Decimal(row['temperature'])
    expected = set(itertools.product(DATASETS, CONDITIONS, (1, 2, 4, 8, 16, 32), (1, 2, 3)))
    if values.keys() != expected:
        raise ValueError('P2 task grid mismatch')
    for (dataset, _, shot, seed), value in values.items():
        if value != values[dataset, 'RN50', shot, seed]:
            raise ValueError('RN50 transfer mismatch')
    return values


def check_results(values, path):
    seen = set()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['condition'] != 'P2':
                continue
            k = key(row)
            cell = k, row['method']
            if (k not in values or cell in seen or row['method'] not in METHODS
                    or Decimal(row['temperature']) != values[k]
                    or row['temperature_condition_original'] != CONDITIONS[k[1]]):
                raise ValueError(f'Unexpected, duplicate or inconsistent P2 result at {cell}')
            seen.add(cell)
    if len(seen) != len(values) * len(METHODS):
        raise ValueError('Missing P2 results')
    return len(seen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Optional raw_per_run.csv from the completed study')
    args = parser.parse_args()
    values = temperatures()
    result = {'configuration_rows': len(values), 'matched_backbone_pairs': len(values) // 2}
    if args.input is not None:
        result['matched_p2_results'] = check_results(values, args.input)
    print(json.dumps(result, indent=2))
