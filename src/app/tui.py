"""Small, sequential keyboard menus for headless training."""
import asyncio
import json
import tempfile
from pathlib import Path
import yaml
from textual import work
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.containers import VerticalScroll, Horizontal
from textual.widgets import Header, Footer, Label, ListView, ListItem, Input, Button, Static, TextArea, DirectoryTree
from . import runner, projects
from .augmentation import preset_directory, resolve, save_preset

class Menu(Screen):
    BINDINGS=[('escape','back','Kembali')]
    def __init__(self,title,options):
        super().__init__(); self.heading=title; self.options=options
    def compose(self):
        yield Label(self.heading,classes='heading')
        yield ListView(*(ListItem(Label(label,markup=False)) for key,label in self.options),id='choices')
        yield Footer()
    def on_mount(self): self.query_one(ListView).focus()
    def on_list_view_selected(self,event): self.dismiss(self.options[event.list_view.index][0])
    def action_back(self): self.dismiss(None)

class DatasetMenu(Menu):
    BINDINGS=[('escape','back','Kembali'),('f2','rename','Rename dataset')]
    def action_rename(self):
        index=self.query_one(ListView).index
        if index is None:return
        key=self.options[index][0]
        if isinstance(key,str) and Path(key).is_absolute():
            self.dismiss(('rename',key))

class Form(Screen):
    BINDINGS=[('escape','back','Kembali')]
    def __init__(self,title,fields):
        super().__init__(); self.heading=title; self.fields=fields
    def compose(self):
        yield Label(self.heading,classes='heading')
        with VerticalScroll():
            for key,label,value in self.fields:
                yield Label(label)
                if key=='yaml': yield TextArea(value,id=key)
                else: yield Input(str(value),id=key)
            yield Static('',id='error')
            with Horizontal():
                yield Button('Lanjut',id='next',variant='primary')
                yield Button('Kembali',id='back')
        yield Footer()
    def on_mount(self): self.query_one('#'+self.fields[0][0]).focus()
    def on_input_submitted(self): self.submit()
    def submit(self):
        values={key:(self.query_one('#'+key,TextArea).text if key=='yaml' else self.query_one('#'+key,Input).value.strip()) for key,_,_ in self.fields}
        if any(not value for value in values.values()):
            self.query_one('#error',Static).update('Isi semua kolom terlebih dahulu.'); return
        self.saved_values=values
        self.dismiss(values)
    def on_button_pressed(self,event):
        if event.button.id=='next': self.submit()
        else: self.action_back()
    def action_back(self):
        self.saved_values={key:(self.query_one('#'+key,TextArea).text if key=='yaml' else self.query_one('#'+key,Input).value) for key,_,_ in self.fields}
        self.dismiss(None)

class DatasetBrowser(Screen):
    BINDINGS=[('escape','back','Kembali')]
    def compose(self):
        yield Label('Pilih file dataset YAML - buka folder dengan Enter',classes='heading')
        yield DirectoryTree(str(projects.browser_root()),id='files')
        yield Footer()
    def on_mount(self): self.query_one(DirectoryTree).focus()
    def on_directory_tree_file_selected(self,event):
        if event.path.suffix.lower() in ('.yaml','.yml'): self.dismiss(str(event.path))
    def action_back(self): self.dismiss(None)

class ModelBrowser(Screen):
    BINDINGS=[('escape','back','Kembali')]
    def __init__(self,root='/home/jmto_lab'):
        super().__init__(); self.root=root
    def compose(self):
        yield Label('Pilih file model .pt - buka folder dan pilih file dengan Enter',classes='heading')
        yield DirectoryTree(self.root,id='files')
        yield Footer()
    def on_mount(self): self.query_one(DirectoryTree).focus()
    def on_directory_tree_file_selected(self,event):
        if event.path.suffix.lower()=='.pt': self.dismiss(str(event.path))
    def action_back(self): self.dismiss(None)

class FolderBrowser(Screen):
    BINDINGS=[('escape','back','Kembali')]
    def compose(self):
        yield Label('Pilih folder: buka dengan panah, lalu tekan Pilih folder',classes='heading')
        yield DirectoryTree(str(projects.browser_root()),id='files')
        yield Button('Pilih folder',id='select-folder',variant='primary')
        yield Footer()
    def on_mount(self): self.query_one(DirectoryTree).focus()
    def on_button_pressed(self,event):
        tree=self.query_one(DirectoryTree)
        node=tree.cursor_node
        if node and node.data and Path(node.data.path).is_dir(): self.dismiss(str(node.data.path))
    def action_back(self): self.dismiss(None)

class GoBack(Exception):
    pass

class Wizard:
    """Replay prior answers without reopening pages; Back discards one answer."""
    def __init__(self):
        self.answers=[]
        self.saved_presets={}
        self.cursor=0
    async def ask(self,call,*args):
        if self.cursor < len(self.answers):
            answer=self.answers[self.cursor]
        else:
            answer=await call(*args)
            if answer is None:
                if self.answers: self.answers.pop()
                raise GoBack()
            self.answers.append(answer)
        self.cursor+=1
        return answer

class TrainingApp(App):
    TITLE='YOLO Training'
    CSS='Screen {padding: 1 3;} .heading {text-style: bold; margin-bottom: 1; max-height: 60%; overflow-y: auto;} ListView {height: auto; max-height: 80%;} Input {margin-bottom: 1;} TextArea {height: 18;} Button {margin: 1;} #error {color: red;} #status {height: 1fr; overflow-y: auto;}'
    BINDINGS=[('ctrl+q','quit','Keluar / detach')]
    def compose(self):
        yield Header()
        yield Static('Siap. Pilih aksi dari menu utama.',id='status',markup=False)
        yield Footer()
    def on_mount(self): self.flow()
    async def menu(self,title,options,rename=False):
        while True:
            selected=await self.push_screen_wait((DatasetMenu if rename else Menu)(title,options))
            if not isinstance(selected,tuple) or selected[0]!='rename':return selected
            path=selected[1]
            screen=Form('Rename dataset (nama tampilan)',[('name','Nama dataset',projects.dataset_name(path))])
            values=await self.push_screen_wait(screen)
            if values:
                try:
                    name=projects.rename_dataset(path,values['name'])
                    options=[(key,(name+' | '+key) if key==path else label) for key,label in options]
                except (ValueError,OSError) as exc:await self.message('Rename gagal',str(exc))
    async def form(self,title,fields):
        if not hasattr(self,'_form_values'): self._form_values={}
        previous=self._form_values.get(title,{})
        fields=[(key,label,previous.get(key,value)) for key,label,value in fields]
        screen=Form(title,fields)
        result=await self.push_screen_wait(screen)
        self._form_values[title]=screen.saved_values
        return result
    def report(self,text): self.query_one('#status',Static).update(text)
    async def message(self,title,text):
        self.report(text)
        await self.menu(title+'\n\n'+text,[('ok','Kembali ke menu')])
    async def choose_project(self, create=False):
        options=[(p,p) for p in projects.projects()]
        if create: options.append(('+','+ Buat proyek baru'))
        if not options:
            await self.message('Proyek', 'Belum ada proyek. Buat melalui menu Training.')
            return None
        project=await self.menu('Training - pilih proyek' if create else 'Detect - pilih proyek model', options)
        if project=='+':
            values=await self.form('Proyek baru',[('name','Nama proyek','')])
            if not values: return await self.choose_project(create)
            return projects.create_project(values['name'])
        return project
    @work
    async def flow(self):
        while True:
            action=await self.menu('Menu utama',[
                ('train','Training'), ('runs','Log'),
                ('detection','Detect'), ('reformat','Reformat'), ('quit','Keluar')])
            if action in (None,'quit'):
                self.exit()
                return
            try:
                if action=='train':
                    while True:
                        project=await self.choose_project(create=True)
                        if project is None: break
                        if await self.training(project) != 'back': break
                elif action=='runs':
                    await self.runs()
                elif action=='detection':
                    while True:
                        project=await self.choose_project()
                        if project is None: break
                        if await self.tool(action,project) != 'back': break
                else:
                    await self.tool(action,None)
            except Exception as exc:
                await self.message('GAGAL - proses tidak berhasil',str(exc))
    async def choose_dataset(self,title,preferred=''):
        while True:
            self.report('Memindai dataset existing...')
            datasets=await asyncio.to_thread(projects.discover_datasets,preferred)
            options=datasets+[('upload','+ Upload dataset baru'),('browse','Jelajahi'),('refresh','Scan ulang')]
            selected=await self.menu(title+(' - belum ada dataset' if not datasets else ''),options,rename=True)
            if selected is None: return None
            if selected=='refresh': continue
            if selected=='upload':
                destination=runner.ROOT/'datasets'
                destination.mkdir(exist_ok=True)
                import os, shlex
                user=os.environ.get('USER','USER')
                connection=os.environ.get('SSH_CONNECTION','').split()
                host=connection[2] if len(connection)>=3 else 'SERVER'
                text=(f'Upload dari terminal laptop lain ke server ini.\n'
                      f'scp -r /path/dataset {user}@{host}:{shlex.quote(str(destination))}/\n\n'
                      'Folder harus berisi data.yaml dan images/labels. Untuk export CVAT, gunakan Reformat dahulu.\n'
                      'TUI server tidak dapat membuka file picker laptop secara langsung.')
                action=await self.menu('Upload dataset\n'+text,[('refresh','Sudah upload - scan ulang'),('back','Kembali')])
                continue
            if selected=='browse':
                selected=await self.push_screen_wait(DatasetBrowser())
                if selected is None: continue
                from .dataset import load_dataset
                try:
                    await asyncio.to_thread(load_dataset,selected)
                except (ValueError,OSError,yaml.YAMLError) as exc:
                    await self.message('Dataset tidak dapat dibuka',str(exc))
                    continue
            return selected
    async def training(self,project):
        nav=Wizard()
        while True:
            nav.cursor=0
            try:
                return await self.training_steps(project,nav)
            except GoBack:
                if nav.cursor==0: return 'back'
            except Exception as exc:
                await self.message('GAGAL - periksa isian',str(exc))
                if nav.answers: nav.answers.pop()

    async def training_steps(self,project,nav):
        mode=await nav.ask(self.menu,'Augmentasi',[('default','Default Ultralytics'),('preset','Pilih preset tersimpan'),('modify','Modifikasi preset'),('add','Tambah preset')])
        if mode is None: return
        aug={'mode':'ultralytics'}
        preset_name=None
        if mode=='preset':
            name=await nav.ask(self.menu,'Pilih preset',[(p.stem,p.stem) for p in sorted(preset_directory().glob('*.yaml'))])
            if name is None:return
            aug={'mode':'preset','name':name}
        elif mode in ('modify','add'):
            name=''
            text=(preset_directory()/'traffic-counting-v1.yaml').read_text(encoding='utf-8')
            if mode=='modify':
                selected=await nav.ask(self.menu,'Pilih preset untuk dimodifikasi',[(p.stem,p.stem) for p in sorted(preset_directory().glob('*.yaml'))])
                text=(preset_directory()/(selected+'.yaml')).read_text(encoding='utf-8')
                name=selected+'-custom'
            values=await nav.ask(self.form,'Modifikasi preset' if mode=='modify' else 'Tambah preset',[
                ('name','Nama preset baru (preset asli tetap tersimpan)',name),
                ('yaml','Konfigurasi augmentasi YAML',text)])
            preset_name=values['name']
            import re
            if not re.fullmatch(r'[A-Za-z0-9_-]+',preset_name):
                raise ValueError('Nama preset hanya boleh huruf, angka, _ dan -')
            if (preset_directory()/(preset_name+'.yaml')).exists() and preset_name not in nav.saved_presets:
                raise ValueError('Nama preset sudah ada. Gunakan nama baru.')
            aug={'mode':'custom','config':yaml.safe_load(values['yaml'])}
            if preset_name in nav.saved_presets and nav.saved_presets[preset_name]!=aug['config']:
                raise ValueError('Preset telah tersimpan. Gunakan nama baru untuk perubahan berikutnya.')
        resolve(aug)
        stage=await nav.ask(self.menu,'Jenis training',[('first','Training pertama'),('fine','Fine-tuning')])
        dataset_mode=None
        if stage=='fine':
            weights=str(projects.latest_weights(project))
            dataset_mode=await nav.ask(self.menu,'Dataset fine-tuning',[
                ('merged','Sudah digabung - pilih dataset gabungan'),
                ('merge','Belum digabung - merge dataset lama + baru')])
            if dataset_mode=='merged':
                data=await nav.ask(self.choose_dataset,'Pilih dataset gabungan')
            else:
                old=await nav.ask(self.choose_dataset,'Pilih dataset lama',projects.latest_dataset(project))
                new=await nav.ask(self.choose_dataset,'Pilih dataset baru')
                if Path(old).resolve()==Path(new).resolve(): raise ValueError('Dataset lama dan baru harus berbeda')
                data=new
        else:
            data=await nav.ask(self.choose_dataset,'Pilih dataset training')
            if data is None:return
            values=await nav.ask(self.form,'Model awal',[('weights','Model awal / path weights','yolo11n.pt')])
            if not values:return
            weights=values['weights']
        task=await nav.ask(self.menu,'Task model',[('detect','Detection (bounding box)'),('segment','Segmentation (polygon)')])
        if task is None:return
        values=await nav.ask(self.form,'Pengaturan training',[('epochs','Epochs','100'),('batch','Batch size (atau -1 = auto)','16'),('imgsz','Image size','640')])
        if not values:return
        params={k:int(v) for k,v in values.items()}
        if params['epochs']<1 or params['imgsz']<32 or params['batch']==0 or params['batch'] < -1: raise ValueError('Parameter training tidak valid')
        background=await nav.ask(self.menu,'Label kosong / tidak ada',[('no','Tolak — harus ada anotasi'),('yes','Izinkan sebagai gambar background')])
        if background is None:return
        cfg=dict(project=project,stage='finetune' if stage=='fine' else 'pretrain',data=data,weights=weights,task=task,augmentation=aug,allow_background=background=='yes',train=dict(params,warmup_epochs=min(3,params['epochs']-1)))
        if stage=='fine' and task=='detect':
            auto_tune=await nav.ask(self.menu,'Cara menjalankan fine-tuning',[
                ('off','Langsung training'),
                ('on','Auto-tune LR dan motion blur jika aktif (3–4 percobaan × 30 epoch)')])
            if auto_tune=='on':
                cfg['tuning']={'enabled':True}
        confirm=await nav.ask(self.menu,'Review sebelum training\n'+yaml.safe_dump(cfg,sort_keys=False),[('start','Validasi dataset & mulai training'),('cancel','Batalkan')])
        if confirm!='start':return
        if preset_name and preset_name not in nav.saved_presets:
            save_preset(preset_name,aug['config'])
            nav.saved_presets[preset_name]=aug['config']
        if dataset_mode=='merge':
            self.report('Menggabungkan dataset...')
            cfg['data']=await asyncio.to_thread(projects.merge,old,new,project)
        self.report('MEMVALIDASI — memeriksa dataset dan konfigurasi…')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'experiment.yaml'; path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
            run=await asyncio.to_thread(runner.launch,path)
        await self.message('Training dikirim',f'Run: {run}\nBuka Log untuk memastikan worker berjalan. Training tetap hidup saat TUI ditutup.')
    async def runs(self,project=None):
        while True:
            paths=[p for p in runner.history() if project is None or runner.project_name(p.parent)==project]
            if not paths:
                await self.message('Histori','Belum ada histori job.')
                return
            selected=await self.menu('Pilih run',[(str(p.parent),runner.project_name(p.parent)+' / '+(p.parent.parent.name+' / ' if p.parent.parent.name in ('pretrain','finetune') else '')+p.parent.name+' ['+runner.job_kind(p.parent)+'] - '+runner.status(p.parent)['state']) for p in paths])
            if selected is None:return
            run=Path(selected)
            while True:
                state=runner.status(run); details=json.dumps(state,indent=2)
                for name in ('metrics.json','train.log'):
                    path=run/name
                    if path.exists():
                        with path.open('rb') as stream:
                            stream.seek(max(0,path.stat().st_size-2500)); details+='\n'+stream.read().decode(errors='replace')
                options=[('refresh','Refresh status / log')]
                if runner.job_kind(run)=='training':options.extend([('stop','Stop setelah checkpoint'),('resume','Lanjutkan run')])
                options.append(('back','Kembali'))
                action=await self.menu(run.name+'\n'+details,options)
                if action in (None,'back'):break
                try:
                    if action=='stop':
                        if state['state']!='running':raise ValueError('Run tidak sedang berjalan')
                        (run/'stop').touch()
                    elif action=='resume': await asyncio.to_thread(runner.launch,None,run)
                except Exception as exc: await self.message('GAGAL',str(exc))
    async def choose_tool_source(self,action):
        while True:
            choice=await self.menu('Folder input', [('existing','Pilih folder existing'),('upload','Upload dari Windows'),('browse','Jelajahi')])
            if choice is None:return None
            if choice=='upload':
                upload_action=await self.menu('Upload dari Windows\nJalankan upload-dataset.ps1 di PowerShell laptop.\nPilih folder melalui dialog. Setelah berhasil, pilih Scan ulang.', [('refresh','Scan ulang'),('back','Kembali')])
                if upload_action!='refresh':continue
                choice='existing'
            if choice=='existing':
                self.report('Memindai folder...')
                sources=await asyncio.to_thread(projects.discover_tool_sources,action)
                source=await self.menu('Pilih folder',sources+[('refresh','Scan ulang')],rename=True)
                if source is None or source=='refresh':continue
            else:
                source=await self.push_screen_wait(FolderBrowser())
                if source is None:continue
            try:
                return str(await asyncio.to_thread(projects.check_tool_source,action,source))
            except ValueError as exc: await self.message('Folder tidak sesuai',str(exc))

    async def choose_model(self):
        return await self.push_screen_wait(ModelBrowser())

    async def choose_confidence(self):
        while True:
            values=await self.form('Detect - pengaturan',[('conf','Confidence threshold (0-1)','0.25')])
            if values is None:return None
            try:
                conf=float(values['conf'])
                if not 0 <= conf <= 1:raise ValueError()
                return conf
            except ValueError:
                await self.message('Confidence tidak valid','Masukkan angka antara 0 dan 1, misalnya 0.5.')

    async def tool(self,action,project):
        while True:
            weights=None
            conf=0.25
            if action=='detection':
                options=[]
                try:
                    latest=str(projects.latest_weights(project))
                    options.append((latest,'Model terbaru (default) | '+latest))
                except ValueError:
                    pass
                options.append(('custom','Jelajahi'))
                weights=await self.menu('Detect - pilih model',options)
                if weights is None:return 'back'
                if weights=='custom':
                    weights=await self.choose_model()
                    if weights is None:continue
            source=await self.choose_tool_source(action)
            if source is None:
                if action=='detection':continue
                return 'back'
            if action=='detection':
                conf=await self.choose_confidence()
                if conf is None:continue
            output=str(projects.tool_output(action,project,source))
            try:
                command=projects.tool_command(action,project,source,output,weights=weights,conf=conf)
                if action=='detection':weights=command[command.index('--weights')+1]
            except Exception as exc:
                await self.message('GAGAL - periksa input',str(exc))
                continue
            summary=f'Input: {source}\nOutput: {output}'
            if action=='detection':summary+='\nModel: '+weights+f'\nConfidence threshold: {conf}'
            answer=await self.menu('Jalankan proses?\n'+summary,[('yes','Jalankan'),('no','Kembali')])
            if answer=='yes':break
        self.report('Memulai job '+action+'...')
        run=await asyncio.to_thread(runner.launch_tool,action,project,source,output,weights=weights,conf=conf)
        await self.message('Job dikirim',f'Run: {run.name}\nOutput: {output}\nBuka Log untuk status dan progres. Ctrl+Q aman setelah job dikirim; worker berjalan terpisah.')
