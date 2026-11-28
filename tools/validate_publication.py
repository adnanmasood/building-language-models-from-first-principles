#!/usr/bin/env python3
"""Read-only publication gate. Exit 0 only when every selected core package is ready.

`--report` prints JSON; it does not waive gates or alter any file. All eleven
parts are checked by default. `--part N` is an episode diagnostic, not permission
to start the daily series before the whole-series gate is satisfied.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
from typing import Any

PENDING = re.compile(r'\[[^\]\n]{0,80}\b(?:PENDING|TODO|TBD)\b[^\]\n]*\]', re.I)
RUN_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
RUN_REF = re.compile(r'results/runs/([A-Za-z0-9][A-Za-z0-9_.-]*)|\brun_id\s*[:=]\s*[`\"\']?([A-Za-z0-9][A-Za-z0-9_.-]*)')
READY_FIGURE_STATES = {'rendered', 'verified', 'complete', 'ready', 'published'}
REQUIRED_GATES = ('gemini_draft_complete','required_measurements_complete','figures_rendered','technical_review_complete','publication_ready')
CAPTURE_REF = re.compile(r'results/part(\d{2})/terminal/([A-Za-z0-9][A-Za-z0-9_.-]*)|\bcapture[_ ]id\s*[:=]\s*[`\"\']?([A-Za-z0-9][A-Za-z0-9_.-]*)', re.I)
OMITTED = re.compile(r'^\[… (\d+) recorded lines omitted; full output\.log retained …\]$')


def _terminal_lines(text: str) -> list[str]:
    return re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text).splitlines()


def _fenced_blocks(text: str) -> list[tuple[str,str]]:
    return [(match.group(2), match.group(3)) for match in re.finditer(
        r'^(`{3,}|~{3,})([^\n]*)\n(.*?)^\1[ \t]*$', text, re.M|re.S)]


def _command_shown(command, blocks):
    return any(re.search(r'(?m)^(?:\$[ \t]+)?'+re.escape(command)+r'[ \t]*$',body) for body in blocks)


def _is_recorded_excerpt(lines: list[str], recorded: list[str]) -> bool:
    """Displayed spans are contiguous; every interior omission has its exact count."""
    while lines and not lines[0].strip(): lines=lines[1:]
    while lines and not lines[-1].strip(): lines=lines[:-1]
    if not any(len(line.strip())>=8 and re.search(r'[A-Za-z0-9]',line)
               for line in lines if not OMITTED.fullmatch(line.strip())):
        return False
    for start in range(len(recorded)):
        position=start
        for line in lines:
            gap=OMITTED.fullmatch(line.strip())
            if gap:
                position+=int(gap.group(1))
                if position>len(recorded):break
            elif position<len(recorded) and recorded[position]==line:
                position+=1
            else:break
        else:return True
    return False


def _executable_argv(argv):
    """Unwrap supported launchers without treating echoed -m strings as execution."""
    argv=list(argv)
    if argv and Path(argv[0]).name=='env':
        argv=argv[1:]
        while argv and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=',argv[0]):argv=argv[1:]
        if argv[:1]==['--']:argv=argv[1:]
    if len(argv)>=2 and Path(argv[0]).name=='uv' and argv[1]=='run':
        argv=argv[2:]
        if argv[:1]==['--']:argv=argv[1:]
    if argv and re.fullmatch(r'python(?:\d+(?:\.\d+)*)?',Path(argv[0]).name):
        remaining=argv[1:]
        while remaining and remaining[0] in {'-u','-B','-I','-E','-s','-S'}:remaining=remaining[1:]
        if remaining[:1]==['-m'] and len(remaining)>=2:
            return remaining[1],remaining[2:],'module'
        if remaining and not remaining[0].startswith('-'):
            return remaining[0],remaining[1:],'script'
        return '',[],''
    return (Path(argv[0]).name,argv[1:],'binary') if argv else ('',[],'')


def _capture_relevant(root: Path, n: int, metadata: dict[str,Any]) -> bool:
    """Recognize the executed project command, not an arbitrary success/label."""
    program,args,kind=_executable_argv(metadata['argv'])
    is_drm=program in {'drm','drm.cli'} and kind in {'binary','module'}
    schedule=program=='drm.episodes.schedules' and kind=='module'
    if ((is_drm and 'run' in args) or schedule) and '--config' in args:
        try:
            value=args[args.index('--config')+1]
            path=Path(value) if Path(value).is_absolute() else Path(metadata['cwd'])/value
            if not path.resolve().is_relative_to(root.resolve()):return False
            import yaml
            try:config=yaml.safe_load(path.read_text())
            except yaml.YAMLError:return False
            return isinstance(config,dict) and config.get('part')==n and (not schedule or n==10)
        except (IndexError,OSError,ValueError,ImportError):return False
    if n==0 and ((is_drm and 'probe' in args) or (program=='nvidia-smi' and kind=='binary')):
        return True
    if kind=='script':
        path=Path(program) if Path(program).is_absolute() else Path(metadata['cwd'])/program
        scripts={'check_tokenizer_parity.py':{7},'check_published_parity.py':{6,7},'check_harness_adapter.py':{10}}
        if path.resolve().parent==(root/'tools').resolve() and path.is_file() and n in scripts.get(path.name,set()):return True
    if program=='pytest' and kind in {'binary','module'}:
        if any(arg in {'--collect-only','--co','--help','--version','--fixtures','--fixtures-per-test'} for arg in args):return False
        groups={1:'early',2:'early',3:'early',4:'early',5:'mid',6:'mid',7:'mid',8:'pretraining',9:'pretraining',10:'pretraining'}
        skip=False
        for value in args:
            if skip:skip=False;continue
            if value in {'-k','-m','--ignore','--deselect','--override-ini','-o','-c','--rootdir','--confcutdir'}:skip=True;continue
            if value.startswith('-'):continue
            path=Path(value.split('::',1)[0])
            if not path.is_absolute():path=Path(metadata['cwd'])/path
            if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():continue
            filename=path.name
            if re.match(fr'test_{n:02d}(?:_|\.)',filename):return True
            if n in groups and filename==f'test_{groups[n]}_experiments.py':return True
            if n==0 and filename in {'test_data_shards.py','test_01_bpb_exact.py'}:return True
        full_suite_flags={'-q','-qq','-v','-vv','-ra','-rA','--disable-warnings','--strict-markers','--tb=short','tests','tests/'}
        if Path(metadata['cwd']).resolve()==root.resolve() and (root/'tests').is_dir() and all(a in full_suite_flags for a in args):return True
    if is_drm and any(action in args for action in ('evaluate','sample','export','benchmark')):
        for value in args:
            match=re.search(r'results/runs/(ep\d{2}_[A-Za-z0-9_.-]+)',value)
            if match and match.group(1).startswith(f'ep{n:02d}_') and (root/'results/runs'/match.group(1)).is_dir():return True
    return False


def check_terminal_captures(root: Path, n: int, manuscript: str, errors: list[str]) -> list[dict[str,Any]]:
    """Require a cited, successful, relevant real capture plus in-article steps."""
    folder=root/f'results/part{n:02d}/terminal'
    references={p.name for p in folder.iterdir() if p.is_dir() and p.name in manuscript} if folder.is_dir() else set()
    for match in CAPTURE_REF.finditer(manuscript):
        if match.group(1) is not None and int(match.group(1))!=n:
            continue  # Other-episode references may provide context but cannot satisfy this gate.
        references.add(match.group(2) or match.group(3))
    blocks=_fenced_blocks(manuscript)
    code_blocks=[body for language,body in blocks]
    output_blocks=[_terminal_lines(body) for language,body in blocks if language.strip().lower() in ('text','console','output','terminal','')]
    verified=[]
    for capture_id in sorted(references):
        label=f'terminal capture {capture_id}'
        directory=safe_path(folder,capture_id)
        if not RUN_ID.fullmatch(capture_id) or directory is None or not directory.is_dir():
            errors.append(f'{label}: missing or unsafe capture directory');continue
        initial_errors=len(errors)
        metadata=read_json(directory/'capture.json',errors,label)
        if not isinstance(metadata,dict):continue
        if metadata.get('capture_id')!=capture_id or metadata.get('part')!=n:
            errors.append(f'{label}: capture ID or part mismatch')
        argv=metadata.get('argv')
        valid_argv=isinstance(argv,list) and bool(argv) and bool(argv[0]) and all(isinstance(v,str) for v in argv)
        if not valid_argv:errors.append(f'{label}: missing exact command argv')
        elif metadata.get('command_display')!=shlex.join(argv):errors.append(f'{label}: display command differs from argv')
        cwd=metadata.get('cwd')
        if not isinstance(cwd,str) or not Path(cwd).is_absolute():errors.append(f'{label}: missing absolute working directory')
        not_started=metadata.get('started_process') is False and metadata.get('termination_reason')=='launch_error' and bool(metadata.get('launcher_error'))
        if not not_started and (not isinstance(metadata.get('pid'),int) or isinstance(metadata.get('pid'),bool) or metadata['pid']<=0):
            errors.append(f'{label}: missing recorded process ID')
        try:
            start=datetime.fromisoformat(metadata['started_at']);finish=datetime.fromisoformat(metadata['finished_at'])
            if start.tzinfo is None or finish.tzinfo is None or finish<start:raise ValueError('invalid timestamp order/timezone')
        except (KeyError,TypeError,ValueError):errors.append(f'{label}: invalid capture timestamps')
        code=metadata.get('exit_code')
        valid_status=(metadata.get('status')=='complete' if code==0 else metadata.get('status') in {'failed','interrupted'})
        if not isinstance(code,int) or isinstance(code,bool) or not valid_status:
            errors.append(f'{label}: incomplete or inconsistent recorded exit status')
        try:
            output=(directory/'output.log').read_bytes()
            digest=hashlib.sha256(output).hexdigest()
            if metadata.get('output_sha256')!=digest:errors.append(f'{label}: full transcript SHA-256 mismatch')
            recorded=_terminal_lines(output.decode('utf-8',errors='replace'))
        except OSError:
            errors.append(f'{label}: missing full output.log');recorded=[];digest=None
        try:
            excerpt=(directory/'article-excerpt.md').read_text()
            if capture_id not in excerpt or not digest or digest not in excerpt:errors.append(f'{label}: excerpt omits capture identity or transcript hash')
            if valid_argv and not _command_shown(metadata['command_display'],[body for _,body in _fenced_blocks(excerpt)]):
                errors.append(f'{label}: saved excerpt command differs from recorded argv')
            excerpt_blocks=[body for language,body in _fenced_blocks(excerpt) if language.strip()=='text']
            silent=not recorded and 'The command produced no stdout or stderr.' in excerpt
            if not silent and (not excerpt_blocks or not all(_is_recorded_excerpt(_terminal_lines(block),recorded) for block in excerpt_blocks)):
                errors.append(f'{label}: saved excerpt is not faithful to full output.log')
        except OSError:errors.append(f'{label}: missing article-excerpt.md')
        if valid_argv and isinstance(cwd,str):
            relevant=_capture_relevant(root,n,metadata)
        else:relevant=False
        command_in_article=valid_argv and _command_shown(metadata['command_display'],code_blocks)
        output_in_article=any(_is_recorded_excerpt(block,recorded) for block in output_blocks)
        if relevant and code==0:
            if not command_in_article:errors.append(f'{label}: successful command is not shown in a manuscript code block')
            if not output_in_article:errors.append(f'{label}: manuscript lacks a faithful recorded output excerpt')
        verified.append({'capture_id':capture_id,'successful':code==0,'episode_relevant':relevant,
                         'verified':len(errors)==initial_errors,'command_in_article':bool(command_in_article),
                         'output_in_article':output_in_article,'output_sha256':metadata.get('output_sha256')})
    if not any(c['verified'] and c['successful'] and c['episode_relevant'] and c['command_in_article'] and c['output_in_article'] for c in verified):
        errors.append('missing successful episode-relevant terminal capture with verified transcript and in-article command/output steps')
    return verified


def prose_word_count(text: str) -> int:
    """Approximate prose count excluding fenced code, references, and captions."""
    text = re.sub(r'^\s*(```|~~~).*?^\s*\1\s*$', '', text, flags=re.M | re.S)
    text = re.split(r'^#{1,6}\s+(?:\d+[.)]?\s+)?(?:References|Bibliography)\s*$',text,maxsplit=1,flags=re.M|re.I)[0]
    lines=[]
    for line in text.splitlines():
        if re.match(r'^\s*(?:!\[|\[FIGURE|<!--|\*{0,2}(?:Figure\s+\d+[.:]|Caption:))',line,re.I):
            continue
        lines.append(line)
    text='\n'.join(lines)
    text=re.sub(r'`[^`]*`','',text)
    text=re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',text)
    return len(re.findall(r"\b[^\W_]+(?:['’\-][^\W_]+)*\b",text,flags=re.UNICODE))


def safe_path(root: Path, value: str) -> Path | None:
    try:
        path=(root/value).resolve()
        return path if path.is_relative_to(root.resolve()) else None
    except (ValueError, TypeError, OSError):
        return None


def read_json(path: Path, errors: list[str], label: str) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError,ValueError) as exc:
        errors.append(f'{label}: missing or invalid JSON ({exc})')
        return None


def valid_png(path: Path) -> bool:
    try:
        with path.open('rb') as handle: header=handle.read(24)
        return len(header)==24 and header[:8]==b'\x89PNG\r\n\x1a\n' and header[12:16]==b'IHDR' and all(struct.unpack('>II',header[16:24]))
    except (OSError,struct.error):
        return False


def check_run(root: Path, run_id: str, errors: list[str], required_tiers: set[str] | None=None) -> None:
    if not RUN_ID.fullmatch(run_id):
        errors.append(f'invalid run ID: {run_id!r}')
        return
    run=root/'results/runs'/run_id
    if not run.is_dir():
        errors.append(f'run reference has no real directory: {run_id}')
        return
    env=read_json(run/'env.json',errors,f'run {run_id} environment')
    if isinstance(env,dict) and env.get('run_id',run_id)!=run_id:
        errors.append(f'run {run_id}: environment run_id mismatch')
    config_path=next((run/name for name in ('config.json','config.yaml','config.yml') if (run/name).is_file()),None)
    config={}
    if config_path is None:
        errors.append(f'run {run_id}: missing saved configuration')
    elif config_path.suffix=='.json':
        loaded=read_json(config_path,errors,f'run {run_id} config')
        if isinstance(loaded,dict):config=loaded
    else:
        try:
            import yaml
            config=yaml.safe_load(config_path.read_text()) or {}
            if not isinstance(config,dict):raise ValueError('config is not a mapping')
        except (ImportError,OSError,ValueError) as exc:
            errors.append(f'run {run_id}: cannot inspect YAML configuration ({exc})')
    status=read_json(run/'status.json',errors,f'run {run_id} status')
    if isinstance(status,dict) and status.get('status')!='complete':
        errors.append(f'run {run_id}: run status is not complete')
    tier=config.get('tier')
    for requirement in required_tiers or set():
        allowed={'spark':{'spark'},'lesson':{'lesson','spark'},'lesson_or_spark_as_recorded':{'lesson','spark'},'hardware_pilot':{'lesson','spark'}}.get(requirement)
        if allowed is not None and tier not in allowed:
            errors.append(f'run {run_id}: tier {tier!r} cannot satisfy figure requirement {requirement!r}')
    metrics=[]
    if (run/'metrics.jsonl').is_file():
        try:
            for lineno,line in enumerate((run/'metrics.jsonl').read_text().splitlines(),1):
                if not line.strip():continue
                metric=json.loads(line)
                if not isinstance(metric,dict):raise ValueError(f'line {lineno} is not an object')
                metrics.append(metric)
        except (OSError,ValueError) as exc:errors.append(f'run {run_id}: invalid metrics.jsonl ({exc})')
    if (run/'metrics.json').is_file():
        metric=read_json(run/'metrics.json',errors,f'run {run_id} metrics')
        if isinstance(metric,dict):metrics.append(metric)
        elif metric is not None:errors.append(f'run {run_id}: metrics.json is not an object')
    if not metrics:errors.append(f'run {run_id}: missing or empty metric artifacts')
    for metric in metrics:
        if metric.get('run_id',run_id)!=run_id:errors.append(f'run {run_id}: metrics run_id mismatch')
        if metric.get('tier',tier)!=tier:errors.append(f'run {run_id}: metrics/config tier mismatch')
        if tier=='fidelity':
            if metric.get('all_passed') is False or metric.get('passed') is False or any(isinstance(model,dict) and model.get('passed') is False for model in metric.get('models',[])):
                errors.append(f'run {run_id}: recorded fidelity check failed')


def check_part(root: Path, n: int, gates: dict[str,Any]) -> dict[str,Any]:
    errors=[];warnings=[];directory=root/f'articles/part{n:02d}'
    for gate in REQUIRED_GATES:
        if gates.get(gate) is not True:errors.append(f'production gate is not complete: {gate}')
    manuscript=directory/'article.md';count=None;text=''
    if not manuscript.is_file():errors.append('missing Gemini-authored article.md')
    else:
        text=manuscript.read_text();count=prose_word_count(text)
        minimum,maximum=(2500,3500) if n==0 else (5000,7000)
        if not minimum<=count<=maximum:errors.append(f'approximate prose word count {count} outside {minimum}–{maximum}')
        pending=PENDING.findall(text)
        if pending:errors.append(f'manuscript has unresolved pending markers: {pending[:5]}')
    checklist=directory/'publication-checklist.md'
    if not checklist.is_file():errors.append('missing publication checklist')
    else:
        checktext=checklist.read_text()
        if re.search(r'^\s*-\s*\[\s\]',checktext,re.M):errors.append('publication checklist contains unchecked gates')
        if re.search(r'\bNOT READY\b',checktext,re.I):errors.append('publication checklist remains NOT READY')
    manifest=read_json(directory/'figure-manifest.json',errors,'figure manifest')
    run_ids=set();run_requirements={};figures=[]
    if isinstance(manifest,dict):
        if manifest.get('part')!=n:errors.append('figure manifest part number mismatch')
        if manifest.get('publication_day')!=n+1:errors.append('figure manifest publication day mismatch')
        figures=manifest.get('figures',[])
        if not isinstance(figures,list) or not figures:errors.append('figure manifest contains no valid figure list');figures=[]
        ids=[f.get('id') for f in figures if isinstance(f,dict)]
        if len(ids)!=len(set(ids)):errors.append('duplicate figure IDs')
        for figure in figures:
            if not isinstance(figure,dict):errors.append('invalid figure object');continue
            fid=figure.get('id','unknown')
            if figure.get('publication_allowed') is not True:errors.append(f'{fid}: publication_allowed is not true')
            if figure.get('status') not in READY_FIGURE_STATES:errors.append(f'{fid}: not rendered/verified')
            filename=figure.get('filename','')
            path=safe_path(directory,filename) if filename else None
            if path is None or not path.is_file():errors.append(f'{fid}: missing or unsafe image file')
            elif path.suffix.lower()=='.png' and not valid_png(path):errors.append(f'{fid}: invalid/empty PNG')
            if 'editable_svg' in figure.get('method','') and path is not None and not path.with_suffix('.svg').is_file():
                errors.append(f'{fid}: missing editable SVG source')
            if not figure.get('alt_text'):errors.append(f'{fid}: missing alt text')
            caption=figure.get('caption',figure.get('caption_draft',''))
            if not caption or PENDING.search(caption):errors.append(f'{fid}: missing or pending caption')
            references=figure.get('run_ids',[])
            if not isinstance(references,list):errors.append(f'{fid}: run_ids must be a list');references=[]
            if figure.get('kind') in ('empirical_plot','technical_diagram_and_empirical_plot') and not references:
                errors.append(f'{fid}: empirical figure has no run references')
            for rid in references:
                if isinstance(rid,str):
                    run_ids.add(rid)
                    run_requirements.setdefault(rid,set()).add(figure.get('required_run_tier','none'))
                else:errors.append(f'{fid}: non-string run ID')
    for match in RUN_REF.finditer(text):run_ids.add(match.group(1) or match.group(2))
    results=root/f'results/part{n:02d}/results.md'
    if not results.is_file():errors.append('missing episode evidence summary results.md')
    else:
        result_text=results.read_text()
        if PENDING.search(result_text):errors.append('episode evidence summary has pending markers')
        for match in RUN_REF.finditer(result_text):run_ids.add(match.group(1) or match.group(2))
    for run_id in sorted(run_ids):check_run(root,run_id,errors,run_requirements.get(run_id))
    terminal_captures=check_terminal_captures(root,n,text,errors)
    # Each final chapter needs a dedicated recorded Argon High session and original response archive.
    session_path=root/f'authoring/sessions/part{n:02d}.json'
    session=read_json(session_path,errors,'Gemini session record')
    if isinstance(session,dict):
        if session.get('part')!=n:errors.append('Gemini session part mismatch')
        if session.get('verified_model') not in ('Gemini Argon High','Argon High'):errors.append('Gemini Argon High mode is not verified')
        if not session.get('mode_verified_at'):errors.append('missing model-verification timestamp')
        if not str(session.get('chat_url','')).startswith('https://gemini.google.com/'):errors.append('missing Gemini chat URL')
        if session.get('finalized') is not True:errors.append('Gemini session manuscript is not finalized')
        archives=session.get('response_archive_files',[])
        if not archives:errors.append('no original Gemini response archive')
        for archive in archives:
            p=safe_path(root,archive)
            if p is None or not p.is_file():errors.append(f'missing/unsafe Gemini response archive: {archive}')
    tag=f'ep{n:02d}'
    try:
        found=subprocess.run(['git','-C',str(root),'rev-parse','--verify',f'refs/tags/{tag}'],capture_output=True,text=True,timeout=5)
        if found.returncode:errors.append(f'missing verified release tag {tag}')
    except (OSError,subprocess.TimeoutExpired) as exc:errors.append(f'cannot verify code tag {tag}: {exc}')
    return dict(part=n,publication_day=n+1,ready=not errors,prose_word_count=count,figure_count=len(figures),run_ids=sorted(run_ids),terminal_captures=terminal_captures,errors=errors,warnings=warnings)


def validate(root: Path, selected: list[int] | None=None) -> dict[str,Any]:
    errors=[]
    status=read_json(root/'authoring/production-status.json',errors,'production status')
    entries=status.get('episodes',[]) if isinstance(status,dict) else []
    if not isinstance(entries,list):entries=[];errors.append('production episodes is not a list')
    gates={e.get('part'):e for e in entries if isinstance(e,dict)}
    if set(gates)!=set(range(11)):errors.append('production status must contain all eleven unique parts')
    if len(entries)!=11:errors.append('production status must have exactly eleven episode entries')
    if selected is None and (not isinstance(status,dict) or status.get('all_core_packages_ready') is not True):
        errors.append('whole-series launch gate is not complete')
    parts=[check_part(root,n,gates.get(n,{})) for n in (selected if selected is not None else range(11))]
    return dict(schema_version=1,mode='episode_diagnostic' if selected is not None else 'whole_series',root=str(root.resolve()),ready=not errors and all(p['ready'] for p in parts),global_errors=errors,episodes=parts,notes=['Read-only check; no status or checklist is changed.','Word counts are approximate and exclude fenced code, reference sections, and labeled captions.','Artifact presence and recorded gates do not replace technical/scientific review.','An episode diagnostic cannot authorize launch before all eleven core packages are ready.'])


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report',action='store_true',help='print complete JSON report (exit status still enforces readiness)')
    parser.add_argument('--part',type=int,choices=range(11),help='diagnose only one episode')
    args=parser.parse_args(argv)
    report=validate(args.root.resolve(),None if args.part is None else [args.part])
    if args.report:print(json.dumps(report,indent=2,ensure_ascii=False))
    else:
        print('PUBLICATION READY' if report['ready'] else 'PUBLICATION NOT READY')
        for error in report['global_errors']:print(f'- {error}')
        for item in report['episodes']:
            print(f'Part {item["part"]:02d}: {"ready" if item["ready"] else str(len(item["errors"]))+" unresolved gates"}; prose words={item["prose_word_count"]}')
            for error in item['errors'][:4]:print(f'  - {error}')
        print('Use --report for all evidence and gate failures.')
    return 0 if report['ready'] else 1

if __name__=='__main__':raise SystemExit(main())
