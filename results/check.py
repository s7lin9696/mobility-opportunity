"""Recompute the uncertainty intervals and data behind Figures 4 and 5 offline."""
import csv
from itertools import product
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(name):
    with (HERE/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def same(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=2e-10,rtol=0)

def paired():
    raw=read('paired.csv')
    assert [int(r['draw']) for r in raw]==list(range(5001))
    values={k:np.array([float(r[k]) for r in raw]) for k in raw[0] if k!='draw'}
    values['low-other']=values['0-10']-values['11+']
    checks={v['group']:v for v in read('contrasts.csv') if v['scope']=='ALL'}
    assert values.keys()==checks.keys()
    for k,z in values.items():
        e=checks[k]
        assert np.isfinite(z).all() and int(e['usable'])==5000
        same([z[0],*np.quantile(z[1:],[.025,.975])],[e['estimate'],e['q025'],e['q975']])
    # Check by state, then aggregate all states within each fit.
    scores=read('scores.csv')
    for e in read('contrasts.csv'):
        if e['group']!='all':continue
        effects=[]
        for seed in ('42','314','2718'):
            def score(model):
                s=[r for r in scores if r['model']==model and r['seed']==seed and e['scope'] in ('ALL',r['state'])]
                return np.average([float(v['cpc']) for v in s],weights=[int(v['mass']) for v in s])
            effects.append(score('SO3')-score('DG'))
            same(effects[-1],e['seed'+seed])
        same(np.mean(effects),e['estimate'])
    return checks

def experts():
    source=read('expert_seeds.csv')
    for d in source:
        same(sum(float(d[k]) for k in ('p_lt10','p_10_25','p_ge25')),1)
    for d in read('bands.csv'):
        s=[r for r in source if all(d[k]==r[k] for k in ('state','group','slot'))]
        assert sorted(r['seed'] for r in s)==['2718','314','42']
        x=[float(r[d['metric']]) for r in s]
        same([np.mean(x),np.std(x,ddof=1)],[d['mean'],d['sd']])
    return {(d['group'],d['slot'],d['metric']):d['mean'] for d in read('bands.csv') if d['state']=='ALL'}

def systems():
    rows=read('times.csv')
    assert len(rows)==192
    times={};metrics={}
    for summary in read('summary.csv'):
        scale,arm=summary['scale'],summary['arm']
        s=sorted((r for r in rows if r['arm']==arm and r['scale']==scale),key=lambda x:int(x['rep']))
        assert [int(r['rep']) for r in s]==list(range(8))
        assert all(r['keys']==summary['keys'] and int(r['keys'])*20==int(r['output_bytes']) for r in s)
        if not arm.startswith('D'):assert [int(r['host']) for r in s]==[0,1]*4
        t=np.array([float(r['seconds']) for r in s])
        assert (t>0).all()
        times[scale,arm]=t
        rate=np.median(int(summary['keys'])/t/1e6)
        same([np.median(t),rate],[summary['median'],summary['Mkeys_s']])
        metrics[scale,arm]=rate
    # Same 8 repetitions for each pair. Resample within host strata.
    idx=np.array(list(product(range(4),repeat=8)))*2
    idx[:,4:]+=1
    for v in read('effects.csv'):
        s,a,b=v['scale'],v['a'],v['b']
        z=times[s,a]/times[s,b]
        lo,hi=np.quantile(np.median(z[idx],axis=1),[.025,.975])
        same([np.median(z),lo,hi,(z>1).sum()],[v['median'],v['low'],v['high'],v['wins']])
        if b=='D1':metrics[s,a,b]=np.median(z),lo,hi
    return metrics

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    effects,means,metrics=paired(),experts(),systems()
    a,b=read('../figures/figure4.csv'),read('../figures/figure5.csv')
    assert len(a)==20 and len(b)==36
    for v in a:
        if v['panel']=='A':
            e=effects[v['group']]
            same([v['value'],v['lower'],v['upper']],[100*float(e[k]) for k in ('estimate','q025','q975')])
        else:
            same(v['value'],100*float(means[v['group'],v['expert'],v['measure'].split()[0]]))
    for v in b:
        key=v['scale'],v['arm']
        if v['panel']=='A':same(v['median'],metrics[key])
        else:same([v['median'],v['lower'],v['upper']],metrics[key+('D1',)])
    print('Verified 5,000 spatial draws, expert means, 192 timed runs, paired intervals and 56 plotted records.')

if __name__=='__main__':main()
