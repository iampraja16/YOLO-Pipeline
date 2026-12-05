"""Detached utility jobs retain history independently of their caller."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.app import runner

class UtilityJobTests(unittest.TestCase):
    def test_launch_persists_history_and_starts_detached_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(runner,'OUTPUT',root/'output'), patch.object(runner,'ROOT',root), patch.object(runner.sys,'platform','linux'), patch('src.app.projects.check_tool_source'), patch('src.app.projects.tool_command',return_value=['python','infer.py','--weights','custom model.pt','--source','folder with spaces']) as command, patch.object(runner.subprocess,'run') as execute:
                run=runner.launch_tool('detection','traffic','source','destination',weights='custom model.pt',conf=0.6)
                command.assert_called_once_with('detection','traffic','source','destination',weights='custom model.pt',conf=0.6)
                task=json.loads((run/'task.json').read_text())
                self.assertEqual(task['command'][task['command'].index('--weights')+1],'custom model.pt')
                self.assertEqual(task['kind'],'detection')
                self.assertIn(run/'status.json',runner.history())
                self.assertEqual(runner.job_kind(run),'detection')
                self.assertEqual(json.loads((run/'status.json').read_text())['state'],'starting')
                args=execute.call_args.args[0]
                self.assertEqual(args[:3],['tmux','new-session','-d'])
                self.assertIn('tool-worker',args[-1])
                self.assertIn('train.log',args[-1])

    def test_completed_and_failed_exit_codes_are_retained(self):
        for code,expected in ((0,'completed'),(2,'failed')):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)
                runner.write(run/'task.json',dict(kind='reformat',output='destination',command=['python','convert.py']))
                with patch.object(runner.subprocess,'run',return_value=subprocess.CompletedProcess([],code)):
                    runner.execute_tool(run)
                state=json.loads((run/'status.json').read_text())
                self.assertEqual(state['state'],expected)
                self.assertEqual(state['exit_code'],code)
                self.assertEqual(state['output'],'destination')

    def test_spawn_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            with patch.dict(os.environ, {'YOLO_WEB_TMUX_SOCKET': '/run/yolo-tmux/worker.sock'}), patch.object(
                runner.subprocess, 'run', side_effect=OSError('tmux unavailable'),
            ) as execute:
                with self.assertRaises(OSError):runner.spawn_worker(run,['python','worker'])
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(execute.call_args.args[0][:5], ['tmux', '-S', '/run/yolo-tmux/worker.sock', '-N', 'new-session'])
            self.assertEqual(json.loads((run/'status.json').read_text())['state'],'failed')

    def test_worker_exception_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            runner.write(run/'task.json',dict(kind='detection',output='out',command=['missing']))
            with patch.object(runner.subprocess,'run',side_effect=OSError('missing executable')):
                with self.assertRaises(OSError):runner.execute_tool(run)
            state=json.loads((run/'status.json').read_text())
            self.assertEqual(state['state'],'failed')
            self.assertIn('missing executable',state['error'])
