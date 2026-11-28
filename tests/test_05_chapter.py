import sys
from pathlib import Path
import pytest
import torch
from drm.data.memory_task import memory_gap
from drm.models.attention import CausalSelfAttention, causal_mask, explicit_attention
from drm.models.attention_teaching import SingleHeadAttention

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from part05_experiments import make_model, PARAMS, numerical_gate

pytestmark=pytest.mark.unit


def test_single_head_teaching_shared_output_and_gradient_parity():
    torch.manual_seed(5)
    shared=CausalSelfAttention(4).double()
    teaching=SingleHeadAttention(4).double()
    teaching.load_state_dict(shared.state_dict())
    x=torch.randn(2,5,4,dtype=torch.float64,requires_grad=True)
    a,aw=shared(x,return_weights=True);b,bw=teaching(x,return_weights=True)
    torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(aw[:,0],bw,rtol=1e-12,atol=1e-12)
    ga=torch.autograd.grad(a.square().sum(),x,retain_graph=True)[0]
    gb=torch.autograd.grad(b.square().sum(),x)[0]
    torch.testing.assert_close(ga,gb,rtol=1e-12,atol=1e-12)


def test_additive_boolean_masks_and_single_token():
    torch.manual_seed(7)
    q,k,v=[torch.randn(2,3,4,dtype=torch.float64) for _ in range(3)]
    mask=causal_mask(3,3)
    additive=torch.zeros(3,3,dtype=torch.float64).masked_fill(~mask,-torch.inf)
    a,aw=explicit_attention(q,k,v,mask=mask);b,bw=explicit_attention(q,k,v,mask=additive)
    torch.testing.assert_close(a,b);torch.testing.assert_close(aw,bw)
    out,w=explicit_attention(q[:,:1],k[:,:1],v[:,:1],mask=causal_mask(1,1))
    torch.testing.assert_close(out,v[:,:1]);assert torch.equal(w,torch.ones_like(w))


def test_fixed_causal_mask_is_not_permutation_equivariant():
    x=torch.eye(3,dtype=torch.float64);p=torch.tensor([2,0,1]);mask=causal_mask(3,3)
    a,_=explicit_attention(x,x,x,mask=mask);b,_=explicit_attention(x[p],x[p],x[p],mask=mask)
    assert not torch.allclose(b,a[p])


@pytest.mark.parametrize('architecture',list(PARAMS))
def test_retrieval_model_counts_and_numerical_gate(architecture):
    model=make_model(architecture)
    assert model.num_params()==PARAMS[architecture]
    assert numerical_gate(model,'cpu')['status']=='passed'


def test_retrieval_data_contract():
    for gap in [5,15,30,60,120]:
        x,y=memory_gap(256,gap,12,42)
        x2,y2=memory_gap(256,gap,12,42)
        assert torch.equal(x,x2) and torch.equal(y,y2)
        assert x.shape==(256,gap+2)
        assert torch.all((x[:,0]>=2)&(x[:,0]<=6))
        assert torch.all((x[:,1:-1]>=7)&(x[:,1:-1]<=11))
        assert torch.all(y[:,:-1]==-100) and torch.equal(y[:,-1],x[:,0])
        assert torch.all(x[:,-1]==1)
