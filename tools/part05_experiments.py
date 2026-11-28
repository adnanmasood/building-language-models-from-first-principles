"""Auditable Part 5 fixtures, close-parameter retrieval, and matched timing."""
import argparse
import copy
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from drm.data.memory_task import memory_gap
from drm.models.attention import AttentionLM, causal_mask, explicit_attention
from drm.models.rnn import RecurrentLM

GAPS = [5, 15, 30, 60, 120]
SEEDS = [42, 43, 44]
PARAMS = {'rnn': 5698, 'lstm': 5740, 'qkv': 5588}
OPT = dict(lr=.02, betas=(.9, .999), eps=1e-8, weight_decay=.01,
           foreach=False, fused=False)
SOURCE_FILES = ['tools/part05_experiments.py', 'src/drm/models/attention.py',
                'src/drm/models/attention_teaching.py', 'src/drm/models/rnn.py',
                'src/drm/models/base.py', 'src/drm/data/memory_task.py']


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_hash(state):
    return hashlib.sha256(''.join(k + tensor_hash(v) for k, v in sorted(state.items())).encode()).hexdigest()


def make_model(name, seed=42):
    torch.manual_seed(seed)
    model = (AttentionLM(12, d_model=34, context_length=122, stage='qkv') if name == 'qkv'
             else RecurrentLM(12, d_emb=8, hidden_size=65 if name == 'rnn' else 32, cell_type=name))
    assert sum(p.numel() for p in model.parameters()) == PARAMS[name]
    return model


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), **OPT)


def update(model, opt, inputs, targets):
    opt.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits[:, -1], targets[:, -1])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach(), norm.detach()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def provenance(mode):
    return {'protocol': 'part05-' + mode + '-v1', 'status': 'running',
            'source_sha256': {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in SOURCE_FILES},
            'environment': {'torch': torch.__version__, 'platform': platform.platform(),
                            'cuda': torch.version.cuda, 'cpu_threads': torch.get_num_threads(),
                            'interop_threads': torch.get_num_interop_threads(),
                            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}


def fixtures(output):
    torch.manual_seed(42)
    x = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.], [1., 1., 0., 0.]], dtype=torch.float64)
    wq = torch.eye(4, dtype=torch.float64)
    wk = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.]], dtype=torch.float64)
    wv = torch.diag(torch.tensor([1., 2., 1., 2.], dtype=torch.float64))
    q, k, v = x @ wq, x @ wk, x @ wv
    raw = q @ k.T
    scores = raw / 2
    mask = causal_mask(3, 3)
    result, weights = explicit_attention(q, k, v, mask=mask)
    avg = mask.double() / mask.sum(-1, keepdim=True)
    data = provenance('fixtures')
    data.update(worked_qkv={key: value.tolist() for key, value in
        dict(x=x, wq=wq, wk=wk, wv=wv, q=q, k=k, v=v, raw_scores=raw,
             scaled_scores=scores, visible_mask=mask, weights=weights, output=result,
             average_weights=avg, average_output=avg @ x).items()}, scaling=[])
    for dim in [4, 16, 64]:
        query = torch.randn(4096, 1, dim, dtype=torch.float64)
        keys = torch.randn(4096, 16, dim, dtype=torch.float64)
        dots = (query * keys).sum(-1)
        row = {'dimension': dim, 'rows': 4096, 'keys_per_row': 16}
        for label, values in [('unscaled', dots), ('scaled', dots / math.sqrt(dim))]:
            logs = values.log_softmax(-1)
            row[label + '_score_variance'] = values.var(unbiased=True).item()
            row[label + '_mean_entropy_nats'] = (-(logs.exp() * logs).sum(-1)).mean().item()
        data['scaling'].append(row)
        print(f"dimension={dim:2d} variance unscaled={row['unscaled_score_variance']:.6f} scaled={row['scaled_score_variance']:.6f} entropy unscaled={row['unscaled_mean_entropy_nats']:.6f} scaled={row['scaled_mean_entropy_nats']:.6f}", flush=True)
    data['scaling_protocol'] = {'seed': 42, 'dtype': 'float64', 'distribution': 'independent standard-normal queries and keys; one query shared across 16 keys per row', 'entropy_units': 'nats', 'maximum_entropy': math.log(16)}
    p = torch.tensor([2, 0, 1])
    unmasked, _ = explicit_attention(q, k, v)
    permuted, _ = explicit_attention(q[p], k[p], v[p])
    causal_permuted, _ = explicit_attention(q[p], k[p], v[p], mask=mask)
    data['permutation'] = {'permutation': p.tolist(), 'unmasked_max_abs_error': (permuted-unmasked[p]).abs().max().item(), 'fixed_causal_mask_max_abs_difference': (causal_permuted-result[p]).abs().max().item()}
    torch.testing.assert_close(permuted, unmasked[p], rtol=1e-12, atol=1e-12)
    assert data['permutation']['fixed_causal_mask_max_abs_difference'] > .1
    torch.testing.assert_close(weights.sum(-1), torch.ones(3, dtype=torch.float64))
    assert torch.count_nonzero(weights[~mask]) == 0
    data.update(status='complete', parameters=PARAMS, chance_accuracy=.2)
    write(output, data)
    print('PASS: QKV, averaging, scaling and permutation fixtures; parameter counts 5698 / 5740 / 5588', flush=True)


def retrieval(output, smoke=False):
    data = provenance('retrieval')
    seeds, gaps, steps = ([42], [5], 2) if smoke else (SEEDS, GAPS, 200)
    data.update(smoke=smoke, config={'seeds': seeds, 'gaps': gaps, 'steps': steps, 'batch': 32,
        'evaluation_examples': 256, 'vocab': 12, 'dtype': 'float32', 'optimizer': OPT,
        'gradient_clip_norm': 1.0, 'chance_accuracy': .2, 'objective': 'final-position-only cross entropy'}, cases=[])
    for seed in seeds:
        for gap in gaps:
            batches = [memory_gap(32, gap, 12, seed * 100000 + step) for step in range(steps)]
            evx, evy = memory_gap(256, gap, 12, 9000000 + seed * 1000 + gap)
            batch_hash = hashlib.sha256(''.join(tensor_hash(x)+tensor_hash(y) for x,y in batches).encode()).hexdigest()
            for architecture in PARAMS:
                model = make_model(architecture, seed)
                initial_hash = state_hash(model.state_dict())
                opt = optimizer(model)
                losses = []
                for bx, by in batches:
                    loss, norm = update(model, opt, bx, by)
                    assert torch.isfinite(loss) and torch.isfinite(norm)
                    losses.append(loss.item())
                model.eval()
                with torch.no_grad():
                    logits = torch.cat([model(chunk)[:, -1] for chunk in evx.split(32)])
                    preds = logits.argmax(-1)
                    correct = preds.eq(evy[:, -1])
                    probes = []
                    if architecture == 'qkv':
                        indices = [0]
                        failed = (~correct).nonzero().flatten()
                        if len(failed) and int(failed[0]) != 0:
                            indices.append(int(failed[0]))
                        for index in indices:
                            _, attention = model.attention(model.embedding(evx[index:index+1]), return_weights=True)
                            probes.append({'example_index': index, 'selection': 'first' if index == 0 else 'first_failure',
                                'tokens': evx[index].tolist(), 'target': int(evy[index,-1]), 'target_source_position': 0,
                                'prediction': int(preds[index]), 'correct': bool(correct[index]),
                                'target_probability': logits[index].softmax(-1)[evy[index,-1]].item(),
                                'attention_weights': attention[0,0].tolist()})
                row = dict(architecture=architecture, seed=seed, gap=gap, length=gap+2,
                    parameters=PARAMS[architecture], steps=steps, initial_state_sha256=initial_hash,
                    training_batches_sha256=batch_hash, evaluation_inputs_sha256=tensor_hash(evx),
                    evaluation_targets_sha256=tensor_hash(evy), evaluation_examples=256,
                    correct=int(correct.sum()), accuracy=correct.double().mean().item(),
                    evaluation_loss=F.cross_entropy(logits, evy[:,-1]).item(), losses=losses, probes=probes)
                data['cases'].append(row)
                write(output, data)
                checkpoint = output.parent / 'retrieval-checkpoints' / f'{architecture}-seed{seed}-gap{gap}.pt'
                checkpoint.parent.mkdir(exist_ok=True)
                torch.save({'state_dict': model.state_dict(), 'architecture': architecture, 'seed': seed, 'gap': gap, 'config': data['config']}, checkpoint)
                print(f'{architecture:4s} seed={seed} gap={gap:3d} correct={row["correct"]:3d}/256 accuracy={row["accuracy"]:.6f} final_train_loss={losses[-1]:.6f}', flush=True)
    data['status'] = 'complete'
    write(output, data)
    print(f'COMPLETE: {len(data["cases"])} retrieval cases', flush=True)


def numerical_gate(model, candidate='cuda'):
    """FP64 oracle checks; AdamW is checked against each device's clipped gradient."""
    x,y = memory_gap(2, 5, 12, 42)
    variants = {'cpu': copy.deepcopy(model), 'candidate': copy.deepcopy(model).to(candidate), 'oracle': copy.deepcopy(model).double()}
    saved = {}
    for label,m in variants.items():
        device = next(m.parameters()).device
        opt = optimizer(m)
        prediction = m(x.to(device))
        loss = F.cross_entropy(prediction[:,-1], y[:,-1].to(device))
        loss.backward()
        raw = {n:p.grad.detach().cpu().clone() for n,p in m.named_parameters()}
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        clipped = {n:p.grad.detach().cpu().clone() for n,p in m.named_parameters()}
        opt.step()
        saved[label] = dict(logits=prediction.detach().cpu(), loss=loss.detach().cpu(), raw=raw, clipped=clipped, state={n:p.detach().cpu().clone() for n,p in m.named_parameters()})
    diagnostics=[]
    for label in ['cpu','candidate']:
        torch.testing.assert_close(saved[label]['logits'].double(),saved['oracle']['logits'],rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(saved[label]['loss'].double(),saved['oracle']['loss'],rtol=2e-4,atol=2e-5)
        maximum=0.
        for name,p in model.named_parameters():
            torch.testing.assert_close(saved[label]['raw'][name].double(),saved['oracle']['raw'][name],rtol=1e-3,atol=2e-5)
            g=saved[label]['clipped'][name].double()
            expected=p.detach().double()*(1-OPT['lr']*OPT['weight_decay'])-OPT['lr']*g/(g.abs()+OPT['eps'])
            actual=saved[label]['state'][name].double()
            torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-7)
            maximum=max(maximum,(actual-expected).abs().max().item())
        diagnostics.append({'device_role':label,'adamw_formula_max_abs':maximum})
    return {'status':'passed','candidate_device':candidate,'oracle':'cpu float64','logit_loss_tolerance':{'rtol':2e-4,'atol':2e-5},'gradient_tolerance':{'rtol':1e-3,'atol':2e-5},'adamw_formula_tolerance':{'rtol':2e-6,'atol':2e-7},'diagnostics':diagnostics,
        'cpu_candidate_logits_max_abs':(saved['cpu']['logits']-saved['candidate']['logits']).abs().max().item(),
        'cpu_candidate_parameters_max_abs':max((saved['cpu']['state'][n]-saved['candidate']['state'][n]).abs().max().item() for n in saved['cpu']['state'])}


def benchmark(output, smoke=False):
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; refusing a CPU-only publication benchmark')
    gaps, devices, warmup, timed, repeats = ([5],['cpu'],1,2,1) if smoke else (GAPS,['cpu','cuda'],5,20,5)
    data = provenance('runtime')
    data.update(smoke=smoke, config={'gaps':gaps,'devices':devices,'batch':32,'dtype':'float32',
        'warmup':warmup,'timed':timed,'repeats':repeats,'seed':42,'optimizer':OPT,'gradient_clip_norm':1.,
        'scope':'zero_grad + forward + final-position loss + backward + clipping + AdamW',
        'tf32':False,'autocast':False,'compile':False,'data_preparation_timed':False},checks=[],cases=[])
    try:
        for architecture in PARAMS:
            canonical=make_model(architecture)
            initial=copy.deepcopy(canonical.state_dict())
            data['checks'].append(dict(architecture=architecture,**numerical_gate(canonical,'cpu' if smoke else 'cuda')))
            for device in devices:
                for gap in gaps:
                    x,y=memory_gap(32,gap,12,42000+gap,device)
                    row={'architecture':architecture,'device':device,'gap':gap,'length':gap+2,'batch':32,
                         'parameters':PARAMS[architecture],'initial_state_sha256':state_hash(initial),
                         'input_sha256':tensor_hash(x),'target_sha256':tensor_hash(y),'trials':[]}
                    for repeat in range(repeats):
                        model=copy.deepcopy(canonical).to(device)
                        model.load_state_dict(initial)
                        opt=optimizer(model)
                        for _ in range(warmup):update(model,opt,x,y)
                        if device=='cuda':torch.cuda.synchronize()
                        begin=time.perf_counter()
                        for _ in range(timed):loss,norm=update(model,opt,x,y)
                        if device=='cuda':torch.cuda.synchronize()
                        elapsed=time.perf_counter()-begin
                        assert elapsed>0 and torch.isfinite(loss) and torch.isfinite(norm)
                        row['trials'].append({'repeat':repeat,'elapsed_seconds':elapsed,'ms_per_update':elapsed/timed*1000,
                            'tokens_per_second':32*(gap+2)*timed/elapsed,'final_loss':loss.item(),
                            'final_gradient_norm_before_clip':norm.item()})
                        del model,opt
                    for key in ['ms_per_update','tokens_per_second']:
                        values=[x[key] for x in row['trials']]
                        row[key]={'median':statistics.median(values),'min':min(values),'max':max(values)}
                    data['cases'].append(row);write(output,data)
                    print(f'{architecture:4s} {device:4s} T={gap+2:3d} median={row["tokens_per_second"]["median"]:.2f} tokens/s latency={row["ms_per_update"]["median"]:.3f} ms/update',flush=True)
        data['status']='complete';write(output,data)
        print(f'COMPLETE: {len(data["cases"])} runtime cases, {repeats} repeats per case',flush=True)
    except BaseException as error:
        data.update(status='failed',error=repr(error));write(output,data);raise


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fixtures','retrieval','benchmark']);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.mode=='fixtures':fixtures(args.output)
    elif args.mode=='retrieval':retrieval(args.output,args.smoke)
    else:benchmark(args.output,args.smoke)


if __name__=='__main__':main()
