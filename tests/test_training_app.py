import tempfile
import unittest
from pathlib import Path
from PIL import Image
import yaml
from src.app.augmentation import resolve
from src.app.runner import validate,write

class AppTests(unittest.TestCase):
    def test_defaults_have_no_augmentation_overrides(self):
        self.assertEqual(resolve({'mode':'ultralytics'}),{})
    def test_preset_preserves_existing(self):
        self.assertEqual(resolve({'mode':'preset'}),yaml.safe_load(Path('configs/augmentation.yaml').read_text()))
    def test_invalid_custom_rejected(self):
        for cfg in ({'unknown':True},{'gamma':{'p':2}},{'gamma':{'typo':1}}):
            with self.assertRaises(ValueError): resolve({'mode':'custom','config':cfg})
    def test_dataset_detection_and_segment(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for split in ('train','val'):
                (base/'images'/split).mkdir(parents=True)
                (base/'labels'/split).mkdir(parents=True)
                Image.new('RGB',(20,20)).save(base/'images'/split/'a.jpg')
                (base/'labels'/split/'a.txt').write_text('0 0.5 0.5 0.2 0.2')
            data=base/'data.yaml'; data.write_text(yaml.safe_dump(dict(names=['car'],train='images/train',val='images/val')))
            self.assertEqual(len(validate(data,'detect')[1]),2)
            with self.assertRaises(ValueError): validate(data,'segment')
            (base/'labels/train/a.txt').write_text('')
            with self.assertRaises(ValueError): validate(data,'detect')
            self.assertEqual(len(validate(data,'detect',True)[1]),2)
    def test_atomic_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'status.json'; write(path,{'state':'running'}); write(path,{'state':'completed'})
            self.assertIn('completed',path.read_text())
            self.assertFalse(path.with_suffix('.tmp').exists())
    def test_save_preset_validates_name_and_never_overwrites(self):
        from unittest.mock import patch
        from src.app.augmentation import save_preset
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            template=Path('configs/presets/traffic-counting-v1.yaml').read_bytes()
            (target/'traffic-counting-v1.yaml').write_bytes(template)
            with patch('src.app.augmentation.PRESETS',target):
                path=save_preset('night',{'gamma':{'enabled':True,'p':0.2}})
                self.assertTrue(path.is_file())
                with self.assertRaises(FileExistsError):save_preset('night',{})
                with self.assertRaises(ValueError):save_preset('../escape',{})

if __name__=='__main__': unittest.main()
