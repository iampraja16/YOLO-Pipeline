import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import yaml
from src.data.splitter import GeoSegmentSplitter


class SplitPolicyTests(unittest.TestCase):
    def test_reformat_uses_all_images_without_test_split(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/reformat_cvat.py'
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            source.mkdir()
            (source / 'obj.names').write_text('car\n')
            for i in range(11):
                (source / f'{i}.jpg').write_bytes(b'image')
                (source / f'{i}.txt').write_text('0 .5 .5 .2 .2\n')
            output = Path(tmp) / 'output'
            command = [sys.executable, str(script), '--input', str(source), '--output', str(output)]
            subprocess.run(command, check=True, capture_output=True)
            train = {p.name for p in (output / 'train/images').iterdir()}
            val = {p.name for p in (output / 'valid/images').iterdir()}
            self.assertEqual((len(train), len(val)), (8, 3))
            self.assertFalse(train & val)
            self.assertEqual(len(train | val), 11)
            self.assertFalse((output / 'test').exists())
            self.assertNotIn('test', yaml.safe_load((output / 'data.yaml').read_text()))
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_geographic_default_is_eighty_twenty(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'manifest.yaml'
            manifest.write_text(yaml.safe_dump({'images': [
                {'filename': f'{i}.jpg', 'road_segment_id': str(i)} for i in range(10)
            ]}))
            splits = GeoSegmentSplitter(manifest).split()
            self.assertEqual({k: len(v) for k, v in splits.items()}, {'train': 8, 'val': 2})
