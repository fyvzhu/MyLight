"""Startup failures must release only the launcher's own children/executor."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import tempfile
import unittest
import run


class LauncherTests(unittest.TestCase):
    def setup_case(self,folder):
        case=folder/'cases/unicorn';case.mkdir(parents=True)
        args=SimpleNamespace(methods=['unicorn'],parallel=1,until=1,budget=4,
            local_check=True,smoke=True,device='cpu',study=folder,seed=0)
        return case,args

    def test_submit_failure_still_shuts_executor(self):
        with tempfile.TemporaryDirectory(dir=run.HERE/'results') as folder:
            case,args=self.setup_case(Path(folder));pool=Mock()
            pool.submit.side_effect=RuntimeError('submission failed')
            with patch.object(run,'prepare',return_value={}),patch.object(run,'prepare_case',return_value=case), \
                    patch.object(run,'ThreadPoolExecutor',return_value=pool):
                with self.assertRaisesRegex(RuntimeError,'submission failed'):run.execute(args)
            pool.shutdown.assert_called_once_with(wait=True)

    def test_reader_start_failure_still_reaps_child(self):
        class Inline:
            def __init__(self,**kw):pass
            def submit(self,fn,arg):return fn(arg)
            def shutdown(self,**kw):pass
        with tempfile.TemporaryDirectory(dir=run.HERE/'results') as folder:
            case,args=self.setup_case(Path(folder));child=Mock(pid=12345)
            child.poll.return_value=None
            thread=Mock();thread.start.side_effect=RuntimeError('reader failed')
            with patch.object(run,'prepare',return_value={}),patch.object(run,'prepare_case',return_value=case), \
                    patch.object(run,'environment',return_value={}),patch.object(run,'ThreadPoolExecutor',Inline), \
                    patch.object(run.subprocess,'Popen',return_value=child),patch.object(run.threading,'Thread',return_value=thread):
                with self.assertRaisesRegex(RuntimeError,'reader failed'):run.execute(args)
            child.send_signal.assert_called()
            child.wait.assert_called()


if __name__=='__main__':unittest.main()
