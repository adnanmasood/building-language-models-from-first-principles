"""Executable worked examples and architecture invariants for Part 6."""
import json, math, sys
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tools'))
from drm.models.positional import sinusoidal_positions
from drm.models.gpt import GPT,GPTConfig
from drm.models.transformer import TransformerBlock
from drm.data.pack import document_attention_mask
from drm.eval.bpb import evaluate_bpb
from drm.experiment import load_corpus
from part06_experiments import config,matched_models,evaluate,windows,write

def run():
    torch.set_num_threads(2);torch.manual_seed(42)
    p=sinusoidal_positions(4,4,dtype=torch.float64)
    expected=torch.tensor([[math.sin(t),math.cos(t),math.sin(t/100),math.cos(t/100)] for t in range(4)],dtype=torch.float64)
    torch.testing.assert_close(p,expected,atol=1e-15,rtol=1e-15)
    original=torch.arange(24).reshape(1,3,8);heads=original.reshape(1,3,2,4).transpose(1,2)
    merged=heads.transpose(1,2).contiguous().reshape(1,3,8);assert torch.equal(original,merged)
    x=torch.tensor([[1.,2.,3.,4.]],dtype=torch.float64);gamma=torch.tensor([1.,2.,1.,.5],dtype=torch.float64);beta=torch.tensor([0.,.1,-.2,.3],dtype=torch.float64)
    mean=x.mean(-1,keepdim=True);variance=x.var(-1,keepdim=True,unbiased=False);ln=(x-mean)/torch.sqrt(variance+1e-5)*gamma+beta
    torch.testing.assert_close(ln,F.layer_norm(x,(4,),gamma,beta,1e-5),atol=1e-14,rtol=1e-14)
    residual=TransformerBlock(8,2).double();z=torch.randn(1,3,8,dtype=torch.float64,requires_grad=True)
    for module in (residual.attn.out_proj,residual.mlp.down):
        with torch.no_grad():module.weight.zero_();module.bias.zero_()
    out=residual(z);torch.testing.assert_close(out,z,atol=0,rtol=0);out.sum().backward();assert torch.equal(z.grad,torch.ones_like(z))
    m=GPT(GPTConfig(31,16,24,2,3)).double().eval();tokens=torch.randint(1,31,(2,9));changed=tokens.clone();changed[:,5:]=(changed[:,5:]%30)+1
    torch.testing.assert_close(m(tokens)[:,:5],m(changed)[:,:5],atol=0,rtol=0)
    boundary=torch.tensor([[1,2,0,3,4,5]]);change=boundary.clone();change[:,:2]=7
    mask=document_attention_mask(boundary,0)
    torch.testing.assert_close(m(boundary,attn_mask=mask)[:,2:],m(change,attn_mask=mask)[:,2:],atol=0,rtol=0)
    counts={name:sum(p.numel() for p in model.parameters()) for name,model,_ in matched_models(config(),42)}
    assert counts==dict(baseline=4858112,no_residual=4858112,no_norm=4851456,postnorm=4857600,no_position=4825344,no_mlp=1701632,single_head=4858112,sinusoidal=4825344)
    tr,docs,tok,_=load_corpus({'tier':'smoke'},ROOT);small=GPT(GPTConfig(tok.vocab_size,128,16,2,2))
    a=evaluate_bpb(small,tok,docs,context_length=128,stride=64);b=evaluate(small,windows(tok,docs),sum(len(t.encode()) for t in docs),'cpu')
    assert abs(a['bpb']-b['bpb'])<1e-6 and a['targets_scored']==b['targets_scored']
    data={'status':'complete','sinusoidal':p.tolist(),'head_input':original.tolist(),'head_split':heads.tolist(),'layernorm':{'x':x.tolist(),'mean':mean.item(),'population_variance':variance.item(),'eps':1e-5,'gamma':gamma.tolist(),'beta':beta.tolist(),'output':ln.tolist()},'parameter_counts':counts,'checks':['sinusoidal float64 oracle','head split/merge identity','affine LayerNorm population variance','zero-branch residual identity and unit gradient','full GPT future perturbation','document boundary isolation','exact parameter counts','batched vs scalar BPB evaluator'],'evaluation_max_difference':abs(a['bpb']-b['bpb'])}
    write(ROOT/'results/part06/fixtures.json',data);print(json.dumps(data,indent=2))
if __name__=='__main__':run()
