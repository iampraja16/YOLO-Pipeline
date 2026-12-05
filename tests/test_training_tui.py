import unittest
from src.app.tui import TrainingApp, Menu, Form
from textual.widgets import Input
class TuiTests(unittest.IsolatedAsyncioTestCase):
    async def test_confidence_retries_invalid_values_and_allows_cancel(self):
        from unittest.mock import AsyncMock
        app=TrainingApp(); app.message=AsyncMock()
        app.form=AsyncMock(side_effect=[{'conf':'abc'},{'conf':'-0.1'},{'conf':'1.1'},{'conf':'nan'},{'conf':'0.6'},None])
        self.assertEqual(await app.choose_confidence(),0.6)
        self.assertEqual(app.message.await_count,4)
        self.assertEqual(app.form.call_args.args[1][0][2],'0.25')
        self.assertIsNone(await app.choose_confidence())

    async def test_model_picker_opens_browser_at_server_home_and_returns_selection_or_cancel(self):
        from unittest.mock import AsyncMock
        from src.app.tui import ModelBrowser
        app=TrainingApp(); app.menu=AsyncMock()
        for selected in ('/home/jmto_lab/model.pt',None):
            app.push_screen_wait=AsyncMock(return_value=selected)
            self.assertEqual(await app.choose_model(),selected)
            browser=app.push_screen_wait.call_args.args[0]
            self.assertIsInstance(browser,ModelBrowser)
            self.assertEqual(browser.root,'/home/jmto_lab')
        app.menu.assert_not_awaited()

    async def test_model_browser_keyboard_selects_only_pt(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from textual import work
        from textual.widgets import DirectoryTree
        from src.app import runner
        from src.app.tui import ModelBrowser
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'model.pt').touch(); (root/'notes.txt').touch()
            class BrowserApp(TrainingApp):
                @work
                async def flow(self):
                    self.selected=await self.push_screen_wait(ModelBrowser(str(root)))
            with patch.object(runner,'ROOT',root/'repo'):
                app=BrowserApp()
                async with app.run_test(size=(100,30)) as pilot:
                    await pilot.pause()
                    screen=app.screen; tree=screen.query_one(DirectoryTree)
                    tree.root.expand(); await pilot.pause()
                    nodes={Path(node.data.path).name:node for node in tree.root.children}
                    tree.move_cursor(nodes['notes.txt']); await pilot.press('enter'); await pilot.pause()
                    self.assertIs(app.screen,screen)
                    tree.move_cursor(nodes['model.pt']); await pilot.press('enter'); await pilot.pause()
                    self.assertEqual(app.selected,str(root/'model.pt'))

    async def test_detection_model_default_and_custom_reach_worker_and_review(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            latest=root/'latest.pt'; latest.touch()
            custom=root/'custom model.pt'; custom.touch()
            for selected in (latest,custom):
                with self.subTest(selected=selected):
                    app=TrainingApp(); app.report=lambda text: None
                    app.menu=AsyncMock(side_effect=[str(latest) if selected==latest else 'custom','yes'])
                    app.choose_model=AsyncMock(return_value=str(custom))
                    app.choose_tool_source=AsyncMock(return_value=tmp)
                    app.form=AsyncMock(return_value={'conf':'0.6'})
                    app.message=AsyncMock()
                    with patch('src.app.projects.latest_weights',return_value=latest), patch('src.app.projects.tool_output',return_value=root/'result'), patch('src.app.runner.launch_tool',return_value=root/'run') as launch:
                        await app.tool('detection','traffic')
                    options=app.menu.call_args_list[0].args[1]
                    self.assertEqual(options[0][0],str(latest))
                    self.assertIn('default',options[0][1])
                    self.assertIn('Model: '+str(selected.resolve()),app.menu.call_args_list[1].args[0])
                    self.assertIn('Confidence threshold: 0.6',app.menu.call_args_list[1].args[0])
                    launch.assert_called_once_with('detection','traffic',tmp,str(root/'result'),weights=str(selected.resolve()),conf=0.6)

    async def test_detection_model_cancel_and_custom_without_latest(self):
        from unittest.mock import AsyncMock, patch
        app=TrainingApp()
        app.menu=AsyncMock(side_effect=['custom',None])
        app.choose_model=AsyncMock(return_value=None)
        app.choose_tool_source=AsyncMock()
        with patch('src.app.projects.latest_weights',side_effect=ValueError('No model')), patch('src.app.runner.launch_tool') as launch:
            self.assertEqual(await app.tool('detection','traffic'),'back')
        self.assertEqual(app.menu.call_args.args[1],[('custom','Jelajahi')])
        app.choose_tool_source.assert_not_awaited()
        launch.assert_not_called()

    async def test_main_menu_keyboard_and_cancel(self):
        async with TrainingApp().run_test(size=(100,30)) as pilot:
            await pilot.pause()
            self.assertIsInstance(pilot.app.screen,Menu)
            self.assertEqual(pilot.app.screen.heading,'Menu utama')
            self.assertEqual([label for _,label in pilot.app.screen.options], ['Training','Log','Detect','Reformat','Keluar'])
            await pilot.press('escape')
    async def test_form_enter_and_required_fields(self):
        app=TrainingApp()
        async with app.run_test(size=(100,30)) as pilot:
            await pilot.pause()
            screen=Form('Test',[('name','Nama','')])
            await app.push_screen(screen)
            await pilot.press('enter')
            self.assertIs(app.screen,screen)
            screen.query_one(Input).value='traffic'
            await pilot.press('escape')
            self.assertIsInstance(app.screen,Menu)

    async def test_training_opens_project_picker_and_back(self):
        async with TrainingApp().run_test(size=(100,30)) as pilot:
            await pilot.pause()
            await pilot.press('enter')
            await pilot.pause()
            self.assertEqual(pilot.app.screen.heading,'Training - pilih proyek')
            await pilot.press('escape')
            await pilot.pause()
            self.assertEqual(pilot.app.screen.heading,'Menu utama')

    async def test_reformat_opens_form_without_project(self):
        async with TrainingApp().run_test(size=(100,30)) as pilot:
            await pilot.pause()
            await pilot.press('down','down','down','enter')
            await pilot.pause()
            self.assertIsInstance(pilot.app.screen,Menu)
            self.assertEqual(pilot.app.screen.heading,'Folder input')
    async def test_dataset_picker_lists_existing_and_upload(self):
        from unittest.mock import patch, AsyncMock
        app=TrainingApp()
        with patch('src.app.projects.discover_datasets',return_value=[('/data/traffic/data.yaml','Traffic (3 kelas)')]):
            app.report=lambda text: None
            app.menu=AsyncMock(return_value='/data/traffic/data.yaml')
            selected=await app.choose_dataset('Dataset')
            self.assertEqual(selected,'/data/traffic/data.yaml')
            options=app.menu.call_args.args[1]
            self.assertIn(('upload','+ Upload dataset baru'),options)
            self.assertEqual(options[0][0],selected)
    async def test_back_walks_training_pages_to_project_then_home(self):
        from unittest.mock import patch
        with patch('src.app.projects.projects',return_value=['traffic']):
            async with TrainingApp().run_test(size=(100,30)) as pilot:
                await pilot.pause()
                await pilot.press('enter'); await pilot.pause()
                await pilot.press('enter'); await pilot.pause()
                self.assertEqual(pilot.app.screen.heading,'Augmentasi')
                await pilot.press('enter'); await pilot.pause()
                self.assertEqual(pilot.app.screen.heading,'Jenis training')
                await pilot.press('escape'); await pilot.pause()
                self.assertEqual(pilot.app.screen.heading,'Augmentasi')
                await pilot.press('escape'); await pilot.pause()
                self.assertEqual(pilot.app.screen.heading,'Training - pilih proyek')
                await pilot.press('escape'); await pilot.pause()
                self.assertEqual(pilot.app.screen.heading,'Menu utama')

    async def test_wizard_replays_answers_and_discards_only_previous_step(self):
        from src.app.tui import Wizard, GoBack
        from unittest.mock import AsyncMock
        nav=Wizard(); ask=AsyncMock(side_effect=['default',None,'preset'])
        self.assertEqual(await nav.ask(ask,'augmentation'),'default')
        with self.assertRaises(GoBack): await nav.ask(ask,'stage')
        nav.cursor=0
        self.assertEqual(await nav.ask(ask,'augmentation'),'preset')
        nav.cursor=0
        self.assertEqual(await nav.ask(ask,'augmentation'),'preset')
        self.assertEqual(ask.await_count,3)
    async def test_modify_loads_selected_preset_into_editor(self):
        from unittest.mock import AsyncMock
        from src.app.tui import Wizard, GoBack
        from src.app.augmentation import PRESETS
        import yaml
        name='traffic-counting-v1'
        text=(PRESETS/(name+'.yaml')).read_text(encoding='utf-8')
        app=TrainingApp()
        app.menu=AsyncMock(side_effect=['modify',name,None])
        app.form=AsyncMock(return_value={'name':'traffic-test','yaml':text})
        with self.assertRaises(GoBack): await app.training_steps('traffic',Wizard())
        title,fields=app.form.call_args.args
        self.assertEqual(title,'Modifikasi preset')
        self.assertEqual(fields[0][2],name+'-custom')
        self.assertEqual(yaml.safe_load(fields[1][2]),yaml.safe_load(text))
        options=app.menu.call_args_list[0].args[1]
        self.assertIn(('modify','Modifikasi preset'),options)
        self.assertIn(('add','Tambah preset'),options)
    async def test_upload_refresh_lists_server_folders(self):
        from unittest.mock import AsyncMock, patch
        app=TrainingApp()
        app.report=lambda text: None
        app.menu=AsyncMock(side_effect=['upload','refresh','/datasets/raw'])
        with patch('src.app.projects.discover_tool_sources',return_value=[('/datasets/raw','raw')]) as discover, patch('src.app.projects.check_tool_source',return_value=__import__('pathlib').Path('/datasets/raw')):
            chosen=await app.choose_tool_source('detection')
            self.assertEqual(chosen,str(__import__('pathlib').Path('/datasets/raw')))
            discover.assert_called_once_with('detection')
            self.assertEqual(app.menu.call_args.args[0],'Pilih folder')
    async def test_f2_renames_selected_dataset_and_returns_to_list(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from textual import work
        from src.app import runner, projects
        from src.app.tui import DatasetMenu
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dataset=root/'traffic'; dataset.mkdir()
            path=dataset/'data.yaml'; path.touch()
            class RenameApp(TrainingApp):
                @work
                async def flow(self):
                    self.result=await self.menu('Dataset',[(str(path),'traffic')],rename=True)
            with patch.object(runner,'ROOT',root):
                app=RenameApp()
                async with app.run_test(size=(100,30)) as pilot:
                    await pilot.pause()
                    await pilot.press('f2'); await pilot.pause()
                    self.assertIsInstance(app.screen,Form)
                    app.screen.query_one(Input).value='Traffic baru'
                    await pilot.press('enter'); await pilot.pause()
                    self.assertIsInstance(app.screen,DatasetMenu)
                    self.assertIn('Traffic baru',app.screen.options[0][1])
                    self.assertEqual(projects.dataset_name(path),'Traffic baru')
                    await pilot.press('enter'); await pilot.pause()
                    self.assertEqual(app.result,str(path))
    async def test_utility_log_shows_output_without_training_actions(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        from src.app import runner
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'traffic/detection_123'; run.mkdir(parents=True)
            runner.write(run/'task.json',{'kind':'detection'})
            runner.write(run/'status.json',{'state':'completed','output':'cvat-output','exit_code':0})
            (run/'train.log').write_text('Inference finished')
            app=TrainingApp(); app.menu=AsyncMock(side_effect=[str(run),None,None])
            with patch.object(runner,'history',return_value=[run/'status.json']):
                await app.runs()
            title,options=app.menu.call_args_list[1].args
            self.assertIn('cvat-output',title)
            self.assertIn('Inference finished',title)
            self.assertEqual([key for key,_ in options],['refresh','back'])
    async def test_finetuning_accepts_premerged_dataset_without_merging_again(self):
        from unittest.mock import AsyncMock, patch
        from pathlib import Path
        import yaml
        from src.app.tui import Wizard
        app=TrainingApp()
        app.menu=AsyncMock(side_effect=['default','fine','merged','detect','no','on','start'])
        app.form=AsyncMock(return_value={'epochs':'10','batch':'16','imgsz':'640'})
        app.choose_dataset=AsyncMock(return_value='/datasets/merged/data.yaml')
        app.message=AsyncMock(); app.report=lambda text: None
        captured={}
        def launch(path):
            captured.update(yaml.safe_load(Path(path).read_text()))
            return Path('/output/traffic/run_001')
        with patch('src.app.projects.latest_weights',return_value=Path('/weights/best.pt')), patch('src.app.projects.merge') as merge, patch('src.app.runner.launch',side_effect=launch):
            await app.training_steps('traffic',Wizard())
        merge.assert_not_called()
        app.choose_dataset.assert_awaited_once_with('Pilih dataset gabungan')
        self.assertEqual(captured['data'],'/datasets/merged/data.yaml')
        self.assertEqual(captured['stage'],'finetune')
        self.assertEqual(captured['weights'],str(Path('/weights/best.pt')))
        self.assertEqual(captured['tuning'],{'enabled':True})
