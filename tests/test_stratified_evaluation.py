import tempfile
import unittest
import json
import sys
from unittest.mock import Mock, patch
from pathlib import Path

import yaml
from ultralytics.data.utils import check_det_dataset
from scripts.evaluate_stratified import main, resolve_test_images, write_temp_data_yaml


class StratifiedEvaluationTests(unittest.TestCase):
    def test_configured_test_layout_and_yolo_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "test/images"
            images.mkdir(parents=True)
            (images / "night.jpg").touch()
            config = {"nc": 1, "names": ["car"], "test": "test/images"}
            source = root / "data.yaml"
            source.write_text(yaml.safe_dump(config))
            groups = resolve_test_images([{"filename": "night.jpg", "time_of_day": "night", "weather": "rain", "glare": "high"}], config, root)
            paths = next(iter(groups.values()))
            self.assertEqual(paths, [str((images / "night.jpg").resolve())])
            subset = write_temp_data_yaml(paths, str(source), "night", tmp)
            checked = check_det_dataset(subset, autodownload=False)
            self.assertTrue(checked["train"])
            self.assertEqual(checked["val"], str(root / "images.txt"))

    def test_missing_or_empty_subset_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                resolve_test_images([], {"test": "test/images"}, tmp)
            with self.assertRaises(FileNotFoundError):
                resolve_test_images([{"filename": "missing.jpg"}], {"test": "test/images"}, tmp)

    def test_failed_condition_writes_report_and_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "night.jpg").touch()
            (root / "env.yaml").write_text(yaml.safe_dump({"base_data_dir": tmp, "device": "cpu"}))
            (root / "data.yaml").write_text(yaml.safe_dump({"names": ["car"], "test": "."}))
            (root / "split.json").write_text(json.dumps({"images": [{"filename": "night.jpg"}]}))
            model = Mock()
            model.val.side_effect = RuntimeError("validation failed")
            argv = ["evaluate", "--model", "unused.pt", "--env", str(root / "env.yaml"),
                    "--data", str(root / "data.yaml"), "--split", str(root / "split.json"),
                    "--output", str(root / "report")]
            with patch.object(sys, "argv", argv), patch("ultralytics.YOLO", return_value=model):
                with self.assertRaisesRegex(RuntimeError, "evaluations failed"):
                    main()
            report = json.loads((root / "report/stratified_results.json").read_text())
            self.assertEqual(next(iter(report.values()))["error"], "validation failed")
            self.assertFalse(Path(model.val.call_args.kwargs["data"]).exists())


if __name__ == "__main__":
    unittest.main()
