"""P2 temperature checks. No images, training or encoder execution are required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from laplace_portable.__main__ import read_config
from laplace_portable.check_p2 import CONFIG, CONDITIONS, temperatures
from revision_benchmark_v3 import temperature_policy as policy


def resolve(dataset, backbone, shot, seed, value, condition):
    weight = next(h for h, (name, _) in policy.WEIGHTS.items() if name == backbone)
    bank = {'metadata': {'backbone_weights_sha256': weight},
            'manifest': {'dataset': dataset, 'shot': shot, 'support_seed': seed}}
    return policy.resolve_fixed_temperature(bank, value, diagnostic=False, condition=condition)


class P2Tests(unittest.TestCase):
    def test_all_published_tasks(self):
        with patch.dict(os.environ, {'LAPLACE_P2_CSV': str(CONFIG)}):
            values = temperatures()
            self.assertEqual(len(values), 396)
            for key, value in values.items():
                cond = CONDITIONS[key[1]]
                result = resolve(*key, float(value), cond)
                self.assertEqual(result['reference_record']['temperature'], float(value))
                self.assertEqual(result['condition'], cond)
                self.assertEqual(result['is_RN50_to_ViT_transfer'], key[1] == 'ViT-B/16')
                self.assertTrue(result['source_verification']['published_csv_verified'])
                self.assertFalse(result['source_verification']['source_file_SHA_and_pointer_reverified'])
                self.assertFalse(result['new_temperature_fit_or_search_performed'])
                self.assertFalse(result['registry_used'])
                self.assertRaises(ValueError, resolve, *key, float(value)+0.01, cond)

    def test_no_silent_substitution(self):
        with patch.dict(os.environ, {'LAPLACE_P2_CSV': str(CONFIG)}):
            self.assertRaises(ValueError, resolve, 'food101','RN50',32,1,0.8,'historical_shared')
            self.assertRaises(ValueError, resolve, 'food101','ViT-B/16',32,1,0.85,'historical_shared')
            self.assertRaises(ValueError, resolve, 'food101','RN50',32,1,0.85,None)
            self.assertRaises(ValueError, resolve, 'food101','RN50',32,4,0.85,'historical_shared')
            self.assertEqual(resolve('food101','RN50',32,1,1.,'main_T1')['condition'],'main_T1')
            with TemporaryDirectory() as tmp:
                changed = Path(tmp) / 'changed.csv'
                changed.write_bytes(CONFIG.read_bytes().replace(b'0.85', b'0.80'))
                os.environ['LAPLACE_P2_CSV'] = str(changed)
                self.assertRaises(ValueError, resolve, 'food101','RN50',32,1,0.85,'historical_shared')

    def test_portable_configuration(self):
        example = CONFIG.parent/'portable'/'evaluate_P2.example.json'
        plan = read_config(example)
        self.assertEqual(Path(plan['environment_paths']['LAPLACE_P2_CSV']), CONFIG)
        data = json.loads(example.read_text(encoding='utf-8'))
        for field in ('temperature', 'temperature-condition'):
            with TemporaryDirectory() as tmp:
                invalid = Path(tmp)/'invalid.json'
                partial = dict(data, arguments=data['arguments'].copy())
                del partial['arguments'][field]
                invalid.write_text(json.dumps(partial), encoding='utf-8')
                self.assertRaises(ValueError, read_config, invalid)

    def test_archived_task_grid(self):
        root = os.environ.get('LAPLACE_TEST_P2_ARCHIVE')
        if not root:
            self.skipTest('Optional full P2 archive not supplied')
        import importlib
        from revision_benchmark_v3 import flowers_temperature_extension, imagenet_temperature_extension
        modules = (policy, flowers_temperature_extension, imagenet_temperature_extension)
        try:
            with patch.dict(os.environ, {'LAPLACE_RECORDS_ROOT': root}):
                os.environ.pop('LAPLACE_P2_CSV', None)
                for module in modules:
                    importlib.reload(module)
                for key, value in temperatures().items():
                    result = resolve(*key, float(value), CONDITIONS[key[1]])
                    self.assertTrue(result['registry_used'])
                    self.assertTrue(result['source_verification']['source_file_SHA_and_pointer_reverified'])
                    self.assertEqual(result['reference_record']['temperature'], float(value))
        finally:
            for module in modules:
                importlib.reload(module)
