import json
import tempfile
import unittest
from pathlib import Path
from highlights import cache_validation as cache, geometry


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.snapshot = Path(self.temp.name) / 'hub/models--example/snapshots/revision'
        self.snapshot.mkdir(parents=True)
        payloads = {'config.json': b'{}', 'tokenizer.json': b'{}',
                    'model.safetensors': b'synthetic-weights'}
        for name, data in payloads.items():
            (self.snapshot / name).write_bytes(data)
        self.files = {k: len(v) for k, v in payloads.items()}

    def test_missing_and_truncated_weights_are_not_hits(self):
        self.assertTrue(cache.verify_snapshot(self.snapshot, self.files)['complete'])
        weight = self.snapshot / 'model.safetensors'
        weight.write_bytes(b'short')
        self.assertFalse(cache.verify_snapshot(self.snapshot, self.files)['complete'])
        weight.unlink()
        self.assertIn('model.safetensors', cache.verify_snapshot(self.snapshot, self.files)['missing'])

    def test_index_cannot_reference_unlisted_shard(self):
        name = 'model.safetensors.index.json'
        data = json.dumps({'weight_map': {'layer': 'missing.safetensors'}}).encode()
        (self.snapshot / name).write_bytes(data)
        self.files[name] = len(data)
        self.assertIn(name, cache.verify_snapshot(self.snapshot, self.files)['missing'])

    def test_manifest_prefers_safetensors_and_requires_tokenizer(self):
        siblings = [{'rfilename': name, 'size': size} for name, size in self.files.items()]
        siblings.append({'rfilename': 'pytorch_model.bin', 'size': 100})
        self.assertNotIn('pytorch_model.bin', cache.inference_files(siblings))
        with self.assertRaises(cache.CacheError):
            cache.inference_files([x for x in siblings if x['rfilename'] != 'tokenizer.json'])

    def test_paths_cannot_escape(self):
        for name in ('../outside', '/absolute', 'a/../../outside', 'a\\outside'):
            with self.subTest(name=name), self.assertRaises(cache.CacheError):
                cache.filename(name)


class GeometryTests(unittest.TestCase):
    def test_original_contract_regressions(self):
        geometry.self_test()

    def test_worker_rejects_wrong_codec_grid(self):
        contract = geometry.resolve('16:9', '4K')
        with self.assertRaises(geometry.Unsupported):
            geometry.checked(contract, codec_stride=8)


if __name__ == '__main__':
    unittest.main()
