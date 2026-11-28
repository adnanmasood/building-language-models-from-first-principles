"""One bounded authorized study launch; sequential gates, no recurring automation."""
import json
from pathlib import Path
import subprocess
import sys
import time
from drm.train.target_budget import atomic_json

ROOT = Path('results/part08')


def command(label, argv):
    return [sys.executable, 'tools/capture_terminal.py', '--part', '8', '--label', label, '--',
            sys.executable, *argv]


def status(stage, **fields):
    record = {'stage': stage, 'unix_time': time.time(), **fields}
    atomic_json(ROOT/'pipeline.json', record)
    print(json.dumps(record), flush=True)


def run(label, argv):
    status(label, state='running', command=[sys.executable, *argv])
    result = subprocess.run(command(label, argv), check=False)
    if result.returncode:
        status(label, state='failed', returncode=result.returncode,
               action='preserve checkpointed progress and inspect evidence; no automatic protocol changes')
        raise SystemExit(result.returncode)


def main():
    from part08_experiments import settings
    identity = settings()
    for mode, artifact in [('resume-check','resume-check/resume-check.json'), ('pilot','pilot/pilot.json')]:
        path = ROOT/artifact
        if path.exists():
            prior = json.loads(path.read_text())
            assert prior['status'] == 'passed' and prior['identity'] == identity
        else:
            run(mode, ['tools/part08_experiments.py', mode])
    campaign = ROOT/'training/campaign.json'
    if not campaign.exists():
        argv = ['tools/part08_experiments.py','train']
        status('training', state='running', command=[sys.executable, *argv])
        training = subprocess.Popen(command('training', argv))
        # Launch training first; package the completed gates concurrently using
        # CPU only, without modifying active data, source or training outputs.
        if not (ROOT/'exports/early-v1/TRANSFER.json').exists():
            export = subprocess.run(command('early-export',
                ['tools/export_part08.py','--stage','early','--name','early-v1']), check=False)
            if export.returncode:
                print(json.dumps({'early_export_failed': export.returncode,
                    'training_continues': True, 'action': 'retain failure capture for review'}), flush=True)
        result = training.wait()
        if result:
            status('training', state='failed', returncode=result, resume_required=True)
            raise SystemExit(result)
    completed = json.loads(campaign.read_text())
    assert completed['status'] == 'article_milestone_complete' and completed['identity'] == identity
    assert completed['targets'] == 500039680 and not completed['full_campaign_complete']
    evaluation = ROOT/'evaluation/evaluation.json'
    if not evaluation.exists() or json.loads(evaluation.read_text())['status'] != 'complete':
        run('final-evaluation', ['tools/evaluate_part08.py'])
    run('final-verification', ['tools/verify_part08_results.py'])
    if not (ROOT/'exports/final-v1/TRANSFER.json').exists():
        run('final-export', ['tools/export_part08.py','--stage','final','--name','final-v1'])
    status('complete', state='complete', article_study_complete=True, full_campaign_complete=False,
           transfer=json.loads((ROOT/'exports/final-v1/TRANSFER.json').read_text())['sha256'])


if __name__ == '__main__':
    main()
