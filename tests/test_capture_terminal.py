"""Real subprocesses verify byte preservation and bounded process-group cleanup."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('terminal_recorder',ROOT/'tools/capture_terminal.py')
recorder=importlib.util.module_from_spec(spec);spec.loader.exec_module(recorder)
spec=importlib.util.spec_from_file_location('publication_capture_gate',ROOT/'tools/validate_publication.py')
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
pytestmark=pytest.mark.unit


def invocation(tmp_path, command):
    return [sys.executable,str(ROOT/'tools/capture_terminal.py'),'--root',str(tmp_path),
            '--part','0','--label','subprocess-check','--termination-grace','.15','--',*command]


def artifact(tmp_path):
    folder=next((tmp_path/'results/part00/terminal').iterdir())
    return folder,json.loads((folder/'capture.json').read_text())


def test_raw_bytes_failures_and_literal_fences_are_preserved(tmp_path):
    raw=b'first\rprogress\r\ninvalid=\xff\n```\nactual final line\n'
    completed=subprocess.run(invocation(tmp_path,[sys.executable,'-c',f'import os;os.write(1,{raw!r});raise SystemExit(7)']),
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=5)
    folder,metadata=artifact(tmp_path)
    assert completed.returncode==7 and metadata['exit_code']==7 and metadata['status']=='failed'
    assert (folder/'output.log').read_bytes()==raw
    assert metadata['output_sha256']==hashlib.sha256(raw).hexdigest()
    excerpt=(folder/'article-excerpt.md').read_text()
    outputs=[body for language,body in gate._fenced_blocks(excerpt) if language=='text']
    assert len(outputs)==1 and '```' in outputs[0]
    assert gate._is_recorded_excerpt(gate._terminal_lines(outputs[0]),recorder.terminal_lines(raw))


def test_launch_failure_is_recorded_without_fabricated_child_output(tmp_path):
    completed=subprocess.run(invocation(tmp_path,[str(tmp_path/'missing-program')]),capture_output=True,timeout=5)
    folder,metadata=artifact(tmp_path)
    assert completed.returncode==127 and metadata['pid'] is None and not metadata['started_process']
    assert metadata['termination_reason']=='launch_error' and 'FileNotFoundError' in metadata['launcher_error']
    assert (folder/'output.log').read_bytes()==b''
    assert 'no stdout or stderr' in (folder/'article-excerpt.md').read_text()


def test_excerpt_count_is_exact_and_counts_toward_budget():
    raw=''.join(f'actual measurement {i}\n' for i in range(100)).encode()
    metadata={'label':'test','started_at':'now','exit_code':0,'capture_id':'test','cwd':'/tmp',
              'command_display':'python example.py','part':0,'output_sha256':hashlib.sha256(raw).hexdigest()}
    excerpt=recorder.render_excerpt(metadata,raw,36)
    body=next(body for language,body in gate._fenced_blocks(excerpt) if language=='text')
    assert len(body.splitlines())==36
    assert '65 recorded lines omitted' in body
    assert gate._is_recorded_excerpt(body.splitlines(),raw.decode().splitlines())


def test_interrupt_before_popen_assignment_does_not_raise_unbound_error(tmp_path,monkeypatch):
    def interrupt(*args,**kwargs):raise KeyboardInterrupt()
    monkeypatch.setattr(recorder.subprocess,'Popen',interrupt)
    assert recorder.main(['--root',str(tmp_path),'--part','0','--label','pre-spawn','--','unused'])==130
    folder,metadata=artifact(tmp_path)
    assert metadata['status']=='interrupted' and metadata['pid'] is None


@pytest.mark.skipif(os.name!='posix',reason='POSIX process-group cleanup')
def test_interrupt_drains_cleanup_and_escalates_ignored_signals(tmp_path):
    heartbeat=tmp_path/'heartbeat'
    child_code="import signal,time,pathlib;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);p=pathlib.Path("+repr(str(heartbeat))+");\nwhile True:p.write_text(str(time.time()));time.sleep(.02)"
    parent_code="import signal,subprocess,sys,time;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);p=subprocess.Popen([sys.executable,'-c',"+repr(child_code)+"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);print('READY grandchild='+str(p.pid),flush=True);time.sleep(60)"
    process=subprocess.Popen(invocation(tmp_path,[sys.executable,'-c',parent_code]),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    metadata=None
    try:
        deadline=time.monotonic()+5
        while not heartbeat.exists() and time.monotonic()<deadline:time.sleep(.02)
        assert heartbeat.exists()
        folder,metadata=artifact(tmp_path)
        os.kill(process.pid,signal.SIGINT)
        output,_=process.communicate(timeout=5)
        folder,metadata=artifact(tmp_path)
        assert process.returncode==130 and metadata['status']=='interrupted'
        assert metadata['termination_actions']==['SIGINT','SIGTERM','SIGKILL']
        assert metadata['child_returncode']==-signal.SIGKILL
        assert b'READY grandchild=' in (folder/'output.log').read_bytes()
        unchanged=heartbeat.read_text();time.sleep(.1)
        assert heartbeat.read_text()==unchanged
    finally:
        if process.poll() is None:process.kill();process.wait(timeout=2)
        if metadata and metadata.get('pid'):
            try:os.killpg(metadata['pid'],signal.SIGKILL)
            except ProcessLookupError:pass


@pytest.mark.skipif(os.name!='posix',reason='POSIX signal forwarding')
def test_sigterm_preserves_child_shutdown_output(tmp_path):
    child="import signal,time,sys;signal.signal(signal.SIGTERM,lambda *args:(print('actual cleanup finished',flush=True),sys.exit(0)));print('ready for shutdown',flush=True);time.sleep(60)"
    process=subprocess.Popen(invocation(tmp_path,[sys.executable,'-c',child]),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    deadline=time.monotonic()+5
    try:
        while time.monotonic()<deadline:
            candidates=list((tmp_path/'results/part00/terminal').glob('*/output.log'))
            if candidates and b'ready for shutdown' in candidates[0].read_bytes():break
            time.sleep(.02)
        else:pytest.fail('child never became ready')
        os.kill(process.pid,signal.SIGTERM)
        process.communicate(timeout=5)
        folder,metadata=artifact(tmp_path)
        assert process.returncode==143 and metadata['status']=='interrupted' and metadata['child_returncode']==0
        assert b'actual cleanup finished' in (folder/'output.log').read_bytes()
    finally:
        if process.poll() is None:process.kill();process.wait(timeout=2)
