import argparse
import json
from pathlib import Path
from . import runner

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('tui'); sub.add_parser('runs')
    train=sub.add_parser('train'); train.add_argument('--config',required=True)
    for name in ('status','stop','resume','evaluate'):
        s=sub.add_parser(name); s.add_argument('run_id')
        if name=='evaluate': s.add_argument('--split',choices=['val','test'],default='val')
    s=sub.add_parser('worker'); s.add_argument('path'); s.add_argument('--resume',action='store_true')
    s=sub.add_parser('tool-worker'); s.add_argument('path')
    a=p.parse_args()
    try:
        if a.command=='tui':
            from .tui import TrainingApp
            TrainingApp().run()
        elif a.command=='train': print(runner.launch(a.config))
        elif a.command=='tool-worker': runner.tool_worker(Path(a.path))
        elif a.command=='worker': runner.worker(Path(a.path),a.resume)
        elif a.command=='runs':
            for path in runner.history(): print(path.parent.name,runner.status(path.parent))
        else:
            run=runner.locate(a.run_id)
            if a.command=='status': print(json.dumps(runner.status(run),indent=2))
            elif a.command=='resume': print(runner.launch(None,run))
            elif a.command=='stop':
                if runner.job_kind(run)!='training': raise ValueError('Stop checkpoint hanya tersedia untuk training')
                if runner.status(run)['state']!='running': raise ValueError('Run is not running')
                (run/'stop').touch()
            elif a.command=='evaluate':
                from ultralytics import YOLO
                model=YOLO(run/'weights/best.pt')
                result=model.val(data=str(run/'data.yaml'),split=a.split,project=str(run/'evaluation'),name=a.split)
                runner.write(run/(a.split+'_metrics.json'),result.results_dict)
    except (ValueError,FileNotFoundError) as exc: p.exit(1,str(exc)+'\n')
if __name__=='__main__': main()
