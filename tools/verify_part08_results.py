"""Final acceptance: exact budget, complete evidence, full evaluations and hashes."""
import json
import math
from pathlib import Path
import torch
from drm.data.shard import file_sha256
from drm.part08 import lr_for, HORIZON, STOP_UPDATE, TARGETS_PER_UPDATE, FixedStream
from drm.train.checkpoint import load_checkpoint
from drm.train.target_budget import atomic_json
from part08_experiments import ROOT, settings


def read(path):
    return json.loads(Path(path).read_text())


def main():
    torch.set_num_threads(2)
    identity = settings()
    deps = read('provenance/production-dependencies.json')
    assert deps['source_files'] == identity['source_files']
    for gate in ['resume-check/resume-check.json', 'pilot/pilot.json']:
        result = read(ROOT/gate)
        assert result['status'] == 'passed' and result['identity'] == identity
    training = ROOT/'training'
    campaign = read(training/'campaign.json')
    assert campaign['identity'] == identity and campaign['status'] == 'article_milestone_complete'
    assert campaign['completed_updates'] == STOP_UPDATE and campaign['targets'] == 500039680
    assert campaign['full_horizon_updates'] == HORIZON and campaign['full_campaign_complete'] is False
    rows = [json.loads(line) for line in (training/'updates.jsonl').open()]
    assert len(rows) == STOP_UPDATE
    for step, row in enumerate(rows, 1):
        assert row['step'] == step and row['valid_targets'] == TARGETS_PER_UPDATE
        assert row['committed_candidate_targets'] == step*TARGETS_PER_UPDATE
        assert row['learning_rate'] == lr_for(step-1) and row['finite_checks_passed']
        assert math.isfinite(row['loss']) and math.isfinite(row['gradient_norm_before_clip'])
        assert row['effective_batch'] == 64 and row['microbatch']*row['accumulation'] == 64
    inventory = []
    for path in sorted((training/'checkpoints').glob('*.pt')):
        receipt = read(path.with_suffix('.json'))
        assert path.stat().st_size == receipt['bytes'] and file_sha256(path) == receipt['sha256']
        state = load_checkpoint(path)
        assert state['config'] == identity and state['targets'] == state['step']*TARGETS_PER_UPDATE
        assert state['data_state']['cursor'] == state['targets'] and state['data_state']['epochs'] == 0
        assert state['scheduler']['horizon'] == HORIZON
        assert state['scheduler']['next_update_lr'] == lr_for(state['step'])
        assert sum(v.numel() for k,v in state['model'].items() if k != 'lm_head.weight') == 125226240
        assert all(torch.isfinite(v).all().item() for v in state['model'].values())
        inventory.append(receipt)
        del state
    milestones = {r['step'] for r in inventory if r['milestone']}
    assert milestones == {763, 2289, 3815}
    final = campaign['checkpoint']
    assert final == read(training/'latest.json') and final in inventory
    assert final['ledger_sha256'] == file_sha256(training/'updates.jsonl')
    assert final['ledger_bytes'] == (training/'updates.jsonl').stat().st_size
    manifest = Path('data/train-full-horizon/manifest.json')
    stream = FixedStream(manifest)
    assert stream.offsets[-1]-1 >= HORIZON*TARGETS_PER_UPDATE
    evaluation = read(ROOT/'evaluation/evaluation.json')
    assert evaluation['status'] == 'complete' and evaluation['training_identity'] == identity
    assert {r['model'] for r in evaluation['cases']} == {'part08-500m','published-gpt2'}
    for result in evaluation['cases']:
        folder = ROOT/'evaluation'/result['model']
        ledger = folder/'hellaswag-rows.jsonl'
        assert file_sha256(ledger) == result['hellaswag']['per_example_sha256']
        values = [json.loads(line) for line in ledger.open()]
        assert [r['index'] for r in values] == list(range(10042))
        assert all(len(r['log_likelihoods']) == 4 and all(math.isfinite(x) for x in r['log_likelihoods'])
                   and max(r['input_lengths']) <= 1024 for r in values)
        assert result['hellaswag']['accuracy'] == sum(r['correct'] for r in values)/10042
        assert result['hellaswag']['normalized_accuracy'] == sum(r['normalized_correct'] for r in values)/10042
        for corpus, documents, source_bytes in [('fineweb',970,4648929), ('tinystories',1278,999513)]:
            score = result['heldout'][corpus]
            assert score['documents'] == documents and score['source_bytes'] == source_bytes
            assert score['bpb'] == score['nll_nats']/math.log(2)/source_bytes and math.isfinite(score['bpb'])
            assert score['source_sha256'] == file_sha256(f'data/heldout/{corpus}/documents.jsonl')
        assert result['heldout']['fineweb']['targets'] == 1000085
        samples = read(folder/'samples.json')
        assert len(samples) == 10 and file_sha256(folder/'samples.json') == result['samples_sha256']
        for sample in samples:
            for mode in ['greedy','sampled']:
                assert len(sample[mode]['token_ids']) == 64 and sample[mode]['seed'] == 42
    result = {'status': 'passed', 'article_study_complete': True, 'full_campaign_complete': False,
        'updates': STOP_UPDATE, 'targets': STOP_UPDATE*TARGETS_PER_UPDATE,
        'full_schedule_horizon_updates': HORIZON, 'source_files': identity['source_files'],
        'data_manifest_sha256': file_sha256(manifest), 'all_retained_shards_rehashed': True,
        'campaign_sha256': file_sha256(training/'campaign.json'),
        'evaluation_sha256': file_sha256(ROOT/'evaluation/evaluation.json'),
        'training_ledger_sha256': file_sha256(training/'updates.jsonl'),
        'checkpoint_inventory': inventory, 'evaluation_cases': evaluation['cases']}
    atomic_json(ROOT/'final-verification.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_files','checkpoint_inventory']}), flush=True)


if __name__ == '__main__':
    main()
