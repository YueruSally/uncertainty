"""Packaging regression checks only; this tests/ directory is excluded from ZIPs."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('full_repository_builder', ROOT/'build.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class CheckpointReferences(unittest.TestCase):
    def test_hash_map_and_nested_single_hash(self):
        a, b = 'a'*64, 'b'*64
        with tempfile.TemporaryDirectory() as tmp:
            c = builder.Collector(Path(tmp)/'out')
            seen = []
            c.add = lambda p, *args, **kwargs: seen.append(str(p))
            origin = Path(tmp)/'BUNDLE.json'
            c.references({'checkpoint_sha256': {'model.pt': a}, 'training_reports': [
                {'checkpoint': 'epoch_10.pt', 'checkpoint_sha256': b},
                {'checkpoint': '/home/research/epoch_20.pt', 'checkpoint_sha256': a},
            ]}, origin)
            self.assertIn(str(origin.parent/'model.pt'), seen)
            self.assertIn(str(origin.parent/'epoch_10.pt'), seen)
            self.assertIn('/home/research/epoch_20.pt', seen)
            self.assertEqual(c.archival_references[str(origin.parent/'epoch_10.pt')], {b: str(origin)})

    def test_nested_M_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = builder.Collector(Path(tmp)/'out'); seen = []
            c.add = lambda p, *args, **kwargs: seen.append(str(p))
            origin = Path(tmp)/'BUNDLE.json'
            c.references({'models': {'25': {'checkpoint_sha256': {'m25.pt': 'a'*64}},
                                     '50': {'checkpoint_sha256': {'m50.pt': 'b'*64}}}}, origin)
            self.assertEqual(set(seen), {str(origin.parent/'m25.pt'), str(origin.parent/'m50.pt')})

    def test_absent_or_unbound_archival_hash_has_no_invented_path(self):
        for record in ({}, {'checkpoint_sha256': None}, {'checkpoint_sha256': []},
                       {'checkpoint_sha256': 'a'*64},
                       {'checkpoint': 'model.pt', 'checkpoint_sha256': 'not-a-hash'}):
            self.assertEqual(builder.checkpoint_references(record), [])

    def test_actual_frozen_I_C_M_bundles(self):
        assets = ROOT.parent/'formal_icm_s0_v1/assets'
        with tempfile.TemporaryDirectory() as tmp:
            for component in 'ICM':
                c = builder.Collector(Path(tmp)/component); seen = []
                c.add = lambda p, *args, **kwargs: seen.append(str(p))
                bundle = assets/component/'BUNDLE.json'
                c.references(json.loads(bundle.read_text()), bundle)
                self.assertTrue(c.archival_references, component)
                self.assertTrue(any(p.endswith('.pt') for p in seen), component)

    def test_required_weight_hash_mismatch_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); weight = root/'model.pt'; weight.write_bytes(b'actual weight')
            c = builder.Collector(root/'out')
            c.eligible_external = lambda p: True
            c.add(weight, 'required active weight', '0'*64)
            c.drain()
            self.assertTrue(any('hash' in item['reason'].lower() for item in c.issues))


if __name__ == '__main__':
    unittest.main()
