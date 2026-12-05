import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml
from PIL import Image
from src.app import projects, runner
class ProjectTests(unittest.TestCase):
    def test_merge_preserves_sources_and_split_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for source in ('old','new'):
                root=base/source
                for split in ('train','val'):
                    (root/'images'/split).mkdir(parents=True)
                    (root/'labels'/split).mkdir(parents=True)
                    Image.new('RGB',(10,10)).save(root/'images'/split/'same.jpg')
                    (root/'labels'/split/'same.txt').write_text('0 0.5 0.5 0.2 0.2')
                (root/'data.yaml').write_text(yaml.safe_dump(dict(names=['car'],train='images/train',val='images/val')))
            with patch.object(runner,'OUTPUT',base/'output'):
                result=projects.merge(base/'old/data.yaml',base/'new/data.yaml','traffic')
                data,manifest=runner.validate(result,'detect')
                self.assertEqual(len(manifest),4)
                self.assertTrue((base/'old/images/train/same.jpg').exists())
                cfg=yaml.safe_load((base/'new/data.yaml').read_text()); cfg['names']=['bus']
                (base/'new/data.yaml').write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):projects.merge(base/'old/data.yaml',base/'new/data.yaml','traffic')
    def test_latest_weights_legacy_and_new(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            old=base/'traffic/pretrain/run_001/weights/best.pt'; old.parent.mkdir(parents=True); old.touch()
            new=base/'traffic/run_new/weights/best.pt'; new.parent.mkdir(parents=True); new.touch()
            import os
            os.utime(old,(1,1)); os.utime(new,(2,2))
            with patch.object(runner,'OUTPUT',base):self.assertEqual(projects.latest_weights('traffic'),new)
    def test_invalid_project_and_existing_output_rejected(self):
        with self.assertRaises(ValueError):projects.create_project('../bad')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):projects.tool_command('reformat','traffic',tmp,tmp)
    def test_detection_uses_latest_by_default_and_accepts_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            latest=root/'latest.pt'; latest.touch()
            custom=root/'other model.pt'; custom.touch()
            with patch.object(projects,'latest_weights',return_value=latest) as newest:
                command=projects.tool_command('detection','traffic',tmp,str(root/'result'))
                self.assertEqual(command[command.index('--weights')+1],str(latest.resolve()))
                self.assertEqual(command[command.index('--conf')+1],'0.25')
                newest.assert_called_once_with('traffic')
                newest.reset_mock()
                command=projects.tool_command('detection','traffic',tmp,str(root/'result'),weights=str(custom))
                self.assertEqual(command[command.index('--weights')+1],str(custom.resolve()))
                newest.assert_not_called()
            invalid=root/'model.yaml'; invalid.touch()
            for path in (root/'missing.pt',invalid,root):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError,'checkpoint .pt'):
                    projects.tool_command('detection','traffic',tmp,str(root/'result'),weights=path)
            for conf in (0,0.6,1):
                command=projects.tool_command('detection','traffic',tmp,str(root/'result'),weights=custom,conf=conf)
                self.assertEqual(float(command[command.index('--conf')+1]),conf)
            for conf in (-0.1,1.1,'abc',None,float('nan'),float('inf')):
                with self.subTest(conf=conf), self.assertRaisesRegex(ValueError,'Confidence threshold'):
                    projects.tool_command('detection','traffic',tmp,str(root/'result'),weights=custom,conf=conf)
    def test_dataset_discovery_deduplicates_and_rejects_missing_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/'images/train').mkdir(parents=True)
            (base/'images/val').mkdir(parents=True)
            good=base/'data.yaml'
            good.write_text(yaml.safe_dump(dict(names=['car'],train='images/train',val='images/val')))
            (base/'bad.yaml').write_text('train: missing\nval: missing\nnames: [car]')
            with patch.object(runner,'OUTPUT',base/'output'):
                result=projects.discover_datasets(str(good),[base,base])
            self.assertEqual([path for path,_ in result],[str(good.resolve())])
            self.assertIn('1 kelas',result[0][1])
    def test_relocated_dataset_with_stale_path_and_parent_split(self):
        from src.app.dataset import load_dataset
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'datasets/tc-dataset-v3'
            (root/'train/images').mkdir(parents=True)
            (root/'valid/images').mkdir(parents=True)
            path=root/'data.yaml'
            path.write_text(yaml.safe_dump(dict(path=str(Path(tmp)/'datasets/pothole'),names=['car'],train='../train/images',val='../valid/images')))
            cfg,base=load_dataset(path)
            self.assertEqual(base,root.resolve())
            self.assertEqual(Path(cfg['train']),root.resolve()/'train/images')
            with patch.object(runner,'OUTPUT',Path(tmp)/'output'):
                found=projects.discover_datasets(roots=[Path(tmp)/'datasets'])
            self.assertEqual([item[0] for item in found],[str(path.resolve())])
    def test_invalid_dataset_reports_missing_split_location(self):
        from src.app.dataset import load_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.yaml'
            path.write_text('names: [car]\ntrain: train/images\nval: valid/images\n')
            with self.assertRaisesRegex(ValueError,'folder split tidak ditemukan.*train'):
                load_dataset(path)
    def test_browser_starts_at_server_datasets(self):
        with patch('src.app.projects.Path.is_dir',return_value=True):
            self.assertEqual(projects.browser_root(),Path('/home/jmto_lab/datasets'))
    def test_tool_discovery_accepts_images_without_yaml_and_ignores_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('raw','cvat/obj_train_data','.upload-incomplete'):
                folder=root/name; folder.mkdir(parents=True)
                Image.new('RGB',(10,10)).save(folder/'a.jpg')
            (root/'cvat/obj.names').write_text('car\n')
            with patch('src.app.projects.browser_root',return_value=root):
                detected=projects.discover_tool_sources('detection')
                self.assertIn(str(root/'raw'),[p for p,_ in detected])
                self.assertNotIn(str(root/'.upload-incomplete'),[p for p,_ in detected])
                reformatted=projects.discover_tool_sources('reformat')
                self.assertEqual([p for p,_ in reformatted],[str(root/'cvat')])
                output=projects.tool_output('reformat',None,root/'cvat')
                self.assertEqual(output.parent,root)
            with self.assertRaisesRegex(ValueError,'obj.names'):
                projects.check_tool_source('reformat',root/'raw')
    def test_dataset_display_rename_preserves_paths_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'tc-dataset-v3'; folder.mkdir()
            data=folder/'data.yaml'; data.write_text('names: [car]')
            with patch.object(runner,'ROOT',root):
                projects.rename_dataset(data,'Traffic versi 3')
                self.assertEqual(projects.dataset_name(data),'Traffic versi 3')
                self.assertEqual(projects.dataset_name(folder),'Traffic versi 3')
                self.assertTrue(data.is_file())
                with self.assertRaises(ValueError):projects.rename_dataset(data,'bad\nname')
    def test_internal_utilities_hidden_from_projects_but_history_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'traffic').mkdir()
            run=root/'_utilities/reformat_001'; run.mkdir(parents=True)
            runner.write(run/'status.json',{'state':'completed'})
            with patch.object(runner,'OUTPUT',root):
                self.assertEqual(projects.projects(),['traffic'])
                self.assertIn(run/'status.json',runner.history())
                with self.assertRaises(ValueError):projects.create_project('_utilities')
