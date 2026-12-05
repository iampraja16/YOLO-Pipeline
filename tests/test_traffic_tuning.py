import unittest

import torch  # Load DLLs before Albumentations on Windows.
import yaml

from scripts.tune_traffic import ROOT, trial_settings


class TrafficTuningTest(unittest.TestCase):
    def test_blur_trial_changes_only_motion_blur(self):
        path = ROOT / "configs/presets/traffic-night-finetune-v1.yaml"
        preset = yaml.safe_load(path.read_text(encoding="utf-8"))
        control = trial_settings(preset, True)
        without_blur = trial_settings(preset, False)

        chain = control.pop("augmentations")
        self.assertEqual([t.p for t in chain if type(t).__name__ == "MotionBlur"], [0.1])
        self.assertEqual(
            [repr(t) for t in chain if type(t).__name__ != "MotionBlur"],
            [repr(t) for t in without_blur.pop("augmentations")],
        )
        self.assertEqual(control, without_blur)
        self.assertTrue(preset["motion_blur"]["enabled"])
