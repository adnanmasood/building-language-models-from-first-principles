"""Pinned BERT-Mini parity plus preregistered masked-token probes and PLL."""
import hashlib,json,math,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,BertForMaskedLM
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tools'))
from drm.models.load_bert import from_hf_bert
from drm.experiment import read_documents
from part06_experiments import write
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    ref=next(r for r in json.loads((ROOT/'data/cache/reference-checkpoints.json').read_text()) if 'bert' in r['repo'])
    assert ref['revision']=='387825ce42dbb39b87911cdf8e383ee3b25184f8'
    path=Path(ref['path']);model=BertForMaskedLM.from_pretrained(path,local_files_only=True,attn_implementation='eager').eval();ours=from_hf_bert(model).eval();tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    batches=[tok('The purpose of an experiment is to [MASK] a claim.',return_tensors='pt'),tok(['Attention uses queries, keys, and values.','def add(a, b):\n    return a + b\n'],padding=True,return_tensors='pt'),tok(['A little girl found a book.','A dog ran.'],['She began to read.','It came home.'],padding=True,return_tensors='pt')]
    parity=[]
    for i,b in enumerate(batches):
        expected=model(**b).logits;actual=ours(b['input_ids'], **{k:v for k,v in b.items() if k!='input_ids'});error=(expected-actual).abs().max().item();torch.testing.assert_close(actual,expected,atol=1e-4,rtol=0)
        parity.append({'case':i,'input_ids':b['input_ids'].tolist(),'attention_mask':b['attention_mask'].tolist(),'token_type_ids':b['token_type_ids'].tolist(),'max_abs_error':error})
    selected=[]
    for i,text in enumerate(read_documents(ROOT/'data/tinystories/heldout/documents.jsonl')):
        ids=tok.encode(text,add_special_tokens=False)
        if 3<=len(ids)<=126:selected.append((i,text,ids))
        if len(selected)==10:break
    assert len(selected)==10
    probes=[];totalnll=0.;total=0
    for index,text,ids in selected:
        full=[tok.cls_token_id]+ids+[tok.sep_token_id];pos=1+len(ids)//2;x=torch.tensor([full]);x[0,pos]=tok.mask_token_id
        logits=ours(x)[0,pos];logp=logits.double().log_softmax(-1);top=logp.topk(5).indices.tolist()
        nll=0.
        for start in range(1,len(ids)+1,16):
            positions=list(range(start,min(len(ids)+1,start+16)));masked=torch.tensor([full]*len(positions));masked[torch.arange(len(positions)),positions]=tok.mask_token_id
            ls=ours(masked)[torch.arange(len(positions)),positions].double();targets=torch.tensor([full[p] for p in positions]);nll+=F.cross_entropy(ls,targets,reduction='sum').item()
        totalnll+=nll;total+=len(ids)
        probes.append({'heldout_index':index,'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'wordpieces':len(ids),'mask_content_index':len(ids)//2,'target':tok.convert_ids_to_tokens(full[pos]),'top5':tok.convert_ids_to_tokens(top),'top1_correct':top[0]==full[pos],'top5_correct':full[pos] in top,'target_probability':logp[full[pos]].exp().item(),'pll_nll_nats':nll})
    result={'status':'complete','repo':ref['repo'],'revision':ref['revision'],'weight_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.suffix in ['.bin','.safetensors']},'dtype':'float32','reference_attention':'eager','tolerance':1e-4,'max_abs_logit_error':max(r['max_abs_error'] for r in parity),'parity':parity,'selection':'first 10 heldout documents in frozen order with 3..126 nonspecial WordPieces, before predictions, no truncation','probes':probes,'top1_correct':sum(r['top1_correct'] for r in probes),'top5_correct':sum(r['top5_correct'] for r in probes),'pll':{'targets':total,'nll_nats':totalnll,'mean_masked_nll_nats':totalnll/total,'pseudo_perplexity':math.exp(totalnll/total),'causal_bpb_comparable':False}}
    write(ROOT/'results/part06/bert.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['probes','parity','weight_sha256']},indent=2))
if __name__=='__main__':main()
