"""The publication gate requires an actual faithful, relevant terminal capture."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('publication_gate',ROOT/'tools/validate_publication.py')
gate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
pytestmark=pytest.mark.unit


@pytest.fixture
def real_capture(tmp_path):
    capture_id='20261117T000000Z_environment_abcdef'
    folder=tmp_path/'results/part00/terminal'/capture_id
    folder.mkdir(parents=True)
    argv=[sys.executable,'-m','drm.cli','probe']
    start=datetime.now(timezone.utc).isoformat()
    process=subprocess.Popen(argv,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    raw,_=process.communicate()
    assert process.returncode==0
    metadata={'capture_id':capture_id,'part':0,'label':'environment','argv':argv,
              'command_display':shlex.join(argv),'cwd':str(ROOT),'pid':process.pid,
              'started_at':start,'finished_at':datetime.now(timezone.utc).isoformat(),
              'exit_code':process.returncode,'status':'complete','output_sha256':hashlib.sha256(raw).hexdigest()}
    (folder/'capture.json').write_text(json.dumps(metadata))
    (folder/'output.log').write_bytes(raw)
    lines=gate._terminal_lines(raw.decode())
    output='\n'.join(lines[:7])
    excerpt=f'# Terminal capture: environment\n\nCapture ID: `{capture_id}`.\n\n```bash\n{metadata["command_display"]}\n```\n\n```text\n{output}\n```\n\nSHA-256: `{metadata["output_sha256"]}`.\n'
    (folder/'article-excerpt.md').write_text(excerpt)
    return tmp_path,folder,metadata,excerpt


def test_terminal_gate_accepts_real_probe_with_article_steps(real_capture):
    root,folder,metadata,article=real_capture
    errors=[]
    captures=gate.check_terminal_captures(root,0,article,errors)
    assert not errors
    assert len(captures)==1 and captures[0]['verified'] and captures[0]['successful']


def test_terminal_gate_rejects_tampered_full_transcript(real_capture):
    root,folder,metadata,article=real_capture
    with (folder/'output.log').open('a') as stream:stream.write('invented speed: 999999 tokens/s\n')
    errors=[]
    gate.check_terminal_captures(root,0,article,errors)
    assert any('SHA-256 mismatch' in error for error in errors)
    assert any('missing successful' in error for error in errors)


def test_terminal_gate_rejects_fabricated_saved_excerpt(real_capture):
    root,folder,metadata,article=real_capture
    (folder/'article-excerpt.md').write_text(article.replace('```text\n','```text\nAll GPU experiments passed at 999999 tokens/s\n'))
    errors=[]
    gate.check_terminal_captures(root,0,article,errors)
    assert any('not faithful' in error for error in errors)


def test_terminal_gate_requires_command_output_not_just_capture_link(real_capture):
    root,folder,metadata,article=real_capture
    errors=[]
    gate.check_terminal_captures(root,0,f'Capture ID: `{metadata["capture_id"]}`.',errors)
    assert any('command is not shown' in error for error in errors)
    assert any('lacks a faithful' in error for error in errors)


def test_terminal_gate_does_not_treat_failure_as_success(real_capture):
    root,folder,metadata,article=real_capture
    metadata.update(exit_code=1,status='failed')
    (folder/'capture.json').write_text(json.dumps(metadata))
    errors=[]
    result=gate.check_terminal_captures(root,0,article,errors)
    assert result[0]['successful'] is False
    assert any('missing successful' in error for error in errors)


def test_terminal_relevance_requires_actual_episode_command(tmp_path):
    assert not gate._capture_relevant(tmp_path,6,{'argv':['python','-c','print("passed")'],'cwd':str(tmp_path)})
    assert gate._capture_relevant(ROOT,6,{'argv':['python','-m','pytest','tests/test_06_blocks_and_bert.py'],'cwd':str(ROOT)})
    assert not gate._capture_relevant(tmp_path,6,{'argv':['python','-m','pytest','tests/test_03_embeddings.py'],'cwd':str(tmp_path)})
    assert gate._capture_relevant(ROOT,0,{'argv':['python','-m','pytest','-q'],'cwd':str(ROOT)})
    assert not gate._capture_relevant(ROOT,0,{'argv':['python','-m','pytest','-k','unrelated'],'cwd':str(ROOT)})


def test_relevance_rejects_echo_and_collection_but_accepts_env_launchers():
    for argv in (['echo','-m','pytest','tests/test_06_blocks_and_bert.py'],
                 ['python','-c','print("passed")','-m','pytest','tests/test_06_blocks_and_bert.py'],
                 ['python','-m','pytest','--collect-only','tests/test_06_blocks_and_bert.py']):
        assert not gate._capture_relevant(ROOT,6,{'argv':argv,'cwd':str(ROOT)})
    assert gate._capture_relevant(ROOT,6,{'argv':['env','OMP_NUM_THREADS=1','python','-m','pytest',
                                                 'tests/test_06_blocks_and_bert.py'],'cwd':str(ROOT)})
    assert gate._capture_relevant(ROOT,7,{'argv':['env','TIKTOKEN_CACHE_DIR=data/cache/tiktoken','python',
                                                 'tools/check_tokenizer_parity.py'],'cwd':str(ROOT)})


def test_excerpt_requires_exact_interior_omission_count():
    source=['start measurement','unfavorable actual result','another real measurement','finish measurement']
    assert not gate._is_recorded_excerpt([source[0],source[-1]],source)
    assert gate._is_recorded_excerpt([source[0],'[… 2 recorded lines omitted; full output.log retained …]',source[-1]],source)
    assert not gate._is_recorded_excerpt([source[0],'[… 3 recorded lines omitted; full output.log retained …]',source[-1]],source)


def test_echoed_article_command_does_not_replace_actual_step(real_capture):
    root,folder,metadata,article=real_capture
    article=article.replace(metadata['command_display'],'echo '+metadata['command_display'])
    errors=[]
    gate.check_terminal_captures(root,0,article,errors)
    assert any('command is not shown' in error for error in errors)


def test_saved_excerpt_command_cannot_be_replaced(real_capture):
    root,folder,metadata,article=real_capture
    (folder/'article-excerpt.md').write_text(article.replace(metadata['command_display'],'echo invented-command'))
    errors=[]
    gate.check_terminal_captures(root,0,article,errors)
    assert any('saved excerpt command differs' in error for error in errors)


def test_invalid_capture_config_yaml_does_not_crash_gate(tmp_path):
    (tmp_path/'broken.yaml').write_text('part: [unterminated')
    assert not gate._capture_relevant(tmp_path,0,{'argv':['python','-m','drm','run','--config','broken.yaml'],'cwd':str(tmp_path)})
