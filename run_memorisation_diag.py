import sys,os,json,numpy as np,torch,random
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import run_retrieval_eval as R
class A: pass
sc=R.Scorers('.',A()); c=sc.minilm()
fold_of=R.make_folds(len(sc.q_int),5)
from sras.models.selector import load_selector
ms=[load_selector(f'models/cv/supervised_fold{f}.pt',torch.device('cpu')).eval() for f in range(5)]
res={'heldout':[], 'train':[], 'minilm':[]}
for i,x in enumerate(sc.qa):
    if x['question'] not in sc.reward: continue
    cands=sc.reward[x['question']]; ids=[e['candidate_doc_id'] for e in cands]
    if x['doc_id'] not in ids: continue
    g=ids.index(x['doc_id']); gi=[sc.gidx[d] for d in ids]
    d=c['docs'][gi]
    base=(d@c['q']['int'][i]).numpy().argmax()==g
    res['minilm'].append(base)
    for tag,fm in (('heldout',ms[fold_of[i]]),('train',ms[(fold_of[i]+1)%5])):
        with torch.no_grad(): s=fm(c['q']['int'][i],d).numpy()
        res[tag].append(s.argmax()==g)
for k,v in res.items(): print(k,'top1 on 8-doc MiniLM-top8 pool: %.3f (n=%d)'%(np.mean(v),len(v)))

json.dump({k:[float(np.mean(v)),len(v)] for k,v in res.items()},open('results/memorisation_diag.json','w'))
