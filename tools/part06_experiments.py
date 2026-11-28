"""Part 6 matched-initialization GPT ablations and full-update runtime study."""
import argparse, hashlib, json, math, statistics, sys, time
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from drm.models.gpt import GPT,GPTConfig
from drm.models.base import Sampler
from drm.experiment import load_corpus
from drm.train.loop import DocumentSampler
from drm.data.pack import document_attention_mask
VARIANTS={'baseline':{},'no_residual':{'residual':False},'no_norm':{'norm':'none'},'postnorm':{'prenorm':False},'no_position':{'position':'none'},'no_mlp':{'use_mlp':False},'single_head':{'n_heads':1,'n_kv_heads':1},'sinusoidal':{'position':'sinusoidal'}}
OPT={'lr':.001,'betas':(.9,.999),'eps':1e-8,'foreach':False,'fused':False}

def sha(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def state_hash(state): return hashlib.sha256(''.join(k+sha(v) for k,v in sorted(state.items())).encode()).hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)
def config(vocab=337,smoke=False): return GPTConfig(vocab_size=vocab,context_length=128,d_model=32 if smoke else 256,n_layers=2 if smoke else 6,n_heads=8,dropout=0.)
def matched_models(cfg,seed):
    torch.manual_seed(seed);base=GPT(cfg);state=base.state_dict()
    for name,change in VARIANTS.items():
        torch.manual_seed(seed);model=GPT(replace(cfg,**change));current=model.state_dict()
        common={k:v.clone() for k,v in state.items() if k in current and v.shape==current[k].shape}
        model.load_state_dict(common,strict=False)
        assert all(torch.equal(model.state_dict()[k],v) for k,v in common.items())
        yield name,model,{'baseline_state_sha256':state_hash(state),'common_tensor_sha256':{k:sha(v) for k,v in common.items()},'common_tensor_count':len(common),'initial_state_sha256':state_hash(model.state_dict())}
def optimizer(model):
    decay=[];nodecay=[]
    for name,p in model.named_parameters():
        (decay if p.ndim>=2 and not name.endswith('bias') else nodecay).append(p)
    return torch.optim.AdamW([{'params':decay,'weight_decay':.01},{'params':nodecay,'weight_decay':0}],**OPT)
def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()
def update(model,opt,x,y):
    opt.zero_grad(set_to_none=True)
    logits=model(x,attn_mask=document_attention_mask(x,0))
    loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('Nonfinite optimization')
    opt.step();return loss.detach(),norm.detach()
def windows(tokenizer,docs,context=128,stride=64):
    out=[]
    for doc in docs:
        ids=[0]+tokenizer.encode(doc)+[0];n=len(ids)-1;scored=0
        while scored<n:
            end=min(n,context if scored==0 else scored+stride);begin=max(0,end-context)
            out.append((ids[begin:end],ids[begin+1:end+1],scored-begin));scored=end
    return out
@torch.no_grad()
def evaluate(model,win,byte_count,device,batch=32):
    model.eval();nll=0.;targets=0
    for start in range(0,len(win),batch):
        chunk=win[start:start+batch];length=max(len(w[0]) for w in chunk)
        x=torch.zeros(len(chunk),length,dtype=torch.long,device=device);y=torch.full_like(x,-100)
        for i,(a,b,first) in enumerate(chunk):
            x[i,:len(a)]=torch.tensor(a,device=device);y[i,first:len(b)]=torch.tensor(b[first:],device=device)
        logits=model(x).double();nll+=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='sum').item();targets+=int((y!=-100).sum())
    return {'bpb':nll/math.log(2)/byte_count,'nll_nats':nll,'bytes_scored':byte_count,'targets_scored':targets,'context':128,'stride':64,'forward_dtype':'float32','loss_dtype':'float64'}
def provenance(mode):
    files=list((ROOT/'src/drm').rglob('*.py'))+[Path(__file__).resolve()]
    return {'protocol':'part06-'+mode+'-v1','source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'torch':torch.__version__,'status':'running'}
def train(args):
    cfg={'tier':'lesson','data':{'train_jsonl':'data/tinystories/train.jsonl','validation_jsonl':'data/tinystories/heldout/documents.jsonl'}}
    texts,docs,tok,meta=load_corpus(cfg,ROOT)
    assert (len(texts),len(docs),tok.vocab_size,meta['validation_bytes'])==(2000,1278,337,999513)
    if args.smoke:texts=texts[:8];docs=docs[:2]
    encoded=[tok.encode(t) for t in texts];win=windows(tok,docs);byte_count=sum(len(t.encode()) for t in docs)
    steps=2 if args.smoke else 300; seeds=[42] if args.smoke else [42,43,44]
    data=provenance('training');data.update(config=asdict(config(smoke=args.smoke)),optimizer=OPT,corpus=meta,steps=steps,batch=16,seeds=seeds,cases=[],smoke=args.smoke,device=args.device)
    for seed in seeds:
        sampler=DocumentSampler(encoded,seed=seed,eot_id=0)
        batches=[sampler.next_batch(16,128) for _ in range(steps)]
        batch_hash=hashlib.sha256(''.join(sha(x)+sha(y) for x,y in batches).encode()).hexdigest()
        for name,model,init in matched_models(config(smoke=args.smoke),seed):
            model.to(args.device).train();opt=optimizer(model);history=[];total=0
            for step,(x,y) in enumerate(batches):
                ratio=.1+.9*.5*(1+math.cos(math.pi*step/max(1,steps-1)))
                for group in opt.param_groups:group['lr']=.001*ratio
                x=x.to(args.device);y=y.to(args.device);sync(args.device);t=time.perf_counter()
                loss,norm=update(model,opt,x,y);sync(args.device);elapsed=time.perf_counter()-t
                count=int((y!=-100).sum());total+=count
                history.append({'step':step+1,'loss':loss.item(),'grad_norm_before_clip':norm.item(),'clipped':norm.item()>1,'seconds':elapsed,'targets':count,'lr':.001*ratio})
                if (step+1)%100==0:print(f'{name} seed={seed} step={step+1} loss={loss.item():.6f}',flush=True)
            score=evaluate(model,win,byte_count,args.device)
            assert args.smoke or score['targets_scored']==999740
            samples=[]
            for prompt in ['Once upon a time','The little girl','One day, a dog']:
                ids=[0]+tok.encode(prompt);entry={'prompt':prompt}
                for label,temp in [('greedy',0.),('sampled',.8)]:
                    result=model.generate(ids,100,Sampler(temperature=temp,top_p=.95,seed=42))[len(ids):]
                    raw=b''.join(tok.id_to_bytes[i] for i in result if i!=0)
                    entry[label]={'text':raw.decode('utf-8',errors='replace'),'token_ids':result,'invalid_utf8':raw.decode('utf-8',errors='replace').encode()!=raw}
                samples.append(entry)
            row={'variant':name,'seed':seed,'params':sum(p.numel() for p in model.parameters()),'initialization':init,'batch_sha256':batch_hash,'tokens_seen':total,'evaluation':score,'history':history,'samples':samples}
            folder=args.output.parent/'checkpoints'/f'{name}-seed{seed}';folder.mkdir(parents=True,exist_ok=True)
            torch.save({'model':model.state_dict(),'config':asdict(model.config),'optimizer':opt.state_dict(),'step':steps,'batch_sha256':batch_hash},folder/'final.pt')
            data['cases'].append(row);write(args.output,data);print(f'COMPLETE {name} seed={seed} params={row["params"]} targets={total} BPB={score["bpb"]:.9f}',flush=True)
    data['status']='complete';write(args.output,data)
def runtime(args):
    data=provenance('runtime');data.update(batch=16,contexts=[32,64,128],warmup=5,timed=20,trials=5,cpu_threads=2,cpu_interop_threads=1,optimizer=OPT,smoke=args.smoke,cases=[])
    for context in ([32] if args.smoke else [32,64,128]):
        torch.manual_seed(100+context);x=torch.randint(1,337,(16,context));y=torch.randint(1,337,(16,context))
        for name,model,init in matched_models(config(smoke=args.smoke),42):
            if name not in ['baseline','single_head']:continue
            initial={k:v.clone() for k,v in model.state_dict().items()}
            # Independent FP64 oracle validates forward and one update's finite gradients.
            oracle=GPT(model.config).double();oracle.load_state_dict(initial)
            with torch.no_grad():reference=oracle(x).float();actual=model(x)
            err=(reference-actual).abs().max().item();assert err<1e-4
            for device in (['cpu'] if args.smoke else ['cpu','cuda']):
                gate=GPT(model.config).to(device);gate.load_state_dict(initial)
                with torch.no_grad():device_error=(gate(x.to(device)).cpu()-reference).abs().max().item()
                assert device_error<1e-4
                del gate
                runs=[]
                for trial in range(1 if args.smoke else 5):
                    m=GPT(model.config).to(device);m.load_state_dict(initial);m.train();opt=optimizer(m);bx=x.to(device);by=y.to(device)
                    for _ in range(1 if args.smoke else 5):update(m,opt,bx,by)
                    sync(device);start=time.perf_counter()
                    for _ in range(2 if args.smoke else 20):loss,norm=update(m,opt,bx,by)
                    sync(device);elapsed=time.perf_counter()-start;n=2 if args.smoke else 20
                    runs.append({'trial':trial,'seconds_per_update':elapsed/n,'tokens_per_second':16*context*n/elapsed,'final_loss':loss.item(),'final_grad_norm':norm.item()})
                row={'variant':name,'context':context,'device':device,'params':sum(p.numel() for p in model.parameters()),'input_sha256':sha(x),'target_sha256':sha(y),'initial_state_sha256':state_hash(initial),'fp64_oracle_max_abs':err,'device_fp64_oracle_max_abs':device_error,'trials':runs,'median_tokens_per_second':statistics.median(r['tokens_per_second'] for r in runs),'min_tokens_per_second':min(r['tokens_per_second'] for r in runs),'max_tokens_per_second':max(r['tokens_per_second'] for r in runs)}
                data['cases'].append(row);write(args.output,data);print(f'RUNTIME {name} T={context} {device} median={row["median_tokens_per_second"]:.1f} tok/s',flush=True)
    data['status']='complete';write(args.output,data)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','runtime']);p.add_argument('--device',default='cuda');p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    (train if a.mode=='train' else runtime)(a)
if __name__=='__main__':main()
