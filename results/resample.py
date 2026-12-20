"""Regenerate paired, within-state block draws from external evaluation rows.

No individual rows, block masses or OD flows are exported. The official
drawing tables use a fixed fit, not refitting within bootstrap replicates.
"""
from pathlib import Path
import argparse, csv
import numpy as np

GROUPS = ['all','0','1-10','11-50','51-100','101+','0-10','11+']
STATES = ('NY','FL','TX')
SEEDS = (42,314,2718)

def load(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def paired(rows, blocks, draws=5000):
    keys = sorted((v['state'],v['block']) for v in load(blocks))
    index = {p:i for i,p in enumerate(keys)}
    if len(keys)!=len(index):
        raise ValueError("Duplicated block")
    pairs = {}
    for row in load(rows):
        model = row['model']
        if model not in ('DG','SO3'):
            continue
        i = index[row['state'],row['block']]
        k = row['state'],row['id']
        meta = i,int(row['n10']),float(row['total'])
        check,values = pairs.setdefault(k,(meta,{}))
        seed = int(row['seed'])
        if meta!=check or meta[-1]<=0 or seed not in SEEDS or (model,seed) in values:
            raise ValueError("Inconsistent, duplicate or ineligible row")
        value=float(row['overlap'])
        if not 0<=value<=meta[-1]+1e-6:
            raise ValueError('Overlap outside flow bounds')
        values[model,seed]=value
    # The exact ordering and zero-mass blocks are part of this design.
    rng=np.random.default_rng(20261220)
    w=np.zeros((draws+1,len(keys)),dtype=np.int16)
    w[0]=1
    for state in STATES:
        idx=[i for i,k in enumerate(keys) if k[0]==state]
        n=len(idx)
        if not n: raise ValueError("All three states are required")
        w[1:,idx]=rng.multinomial(n,np.ones(n)/n,size=draws)
    stats=np.zeros((len(keys),len(GROUPS),2))
    for (i,n,total),values in pairs.values():
        if len(values)!=6: raise ValueError("Missing paired fit")
        difference=np.mean([values['SO3',s]-values['DG',s] for s in SEEDS])
        flags=[True,n==0,0<n<=10,10<n<=50,50<n<=100,n>100,n<=10,n>10]
        stats[i,flags,:]+=[difference,total]
    r=np.einsum('ij,jkl->ikl',w,stats,optimize=False)
    return np.divide(r[:,:,0],r[:,:,1],where=r[:,:,1]>0,out=np.full(r.shape[:2],np.nan))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows',required=True,type=Path)
    p.add_argument('--blocks',type=Path,default=Path(__file__).with_name('test_blocks.csv'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    v=paired(args.rows,args.blocks)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['draw']+GROUPS)
        writer.writerows([i,*[f'{z:.13g}' for z in row]] for i,row in enumerate(v))
    print('First row = point estimates. Other rows = paired block replicates in fractional CPC units.')
