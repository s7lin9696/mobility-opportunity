"""A new view of the published data. No model fitting, fonts or source edits required."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def rows(name):
    with (ROOT/'results'/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def compare(metric,models,states):
    # Aggregate by seed before averaging runs. State shares differ by metric.
    for j,model in enumerate(models):
        for i,state in enumerate(states):
            sel=[r for r in rows('scores.csv') if r['model']==model and state in ('ALL',r['state'])]
            values=[]
            for seed in sorted({r['seed'] for r in sel},key=int):
                data=[r for r in sel if r['seed']==seed]
                value=np.average([float(r[metric]) for r in data],
                                 weights=[int(r['n' if metric=='macro' else 'mass']) for r in data])
                values.append(value*(1 if metric=='nll' else 100))
            yield j,i,model,state,values

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metric',choices=['cpc','macro','nll'],default='cpc')
    p.add_argument('--models',nargs='+',choices=sorted({r['model'] for r in rows('scores.csv')}),default=['DG','SO3'])
    p.add_argument('--states',nargs='+',choices=['NY','FL','TX','ALL'],default=['NY','FL','TX','ALL'])
    p.add_argument('--accent',default='#c12433')
    p.add_argument('--width-mm',type=float,default=154)
    p.add_argument('--out',type=Path,default=Path('runs/comparison'))
    o=p.parse_args()
    if not 90<=o.width_mm<=420 or not 1<=len(o.models)<=4:
        p.error('Use 90–420 mm and one to four models.')
    if len(set(o.states))!=len(o.states) or len(set(o.models))!=len(o.models):
        p.error('Do not repeat a model or state.')
    o.out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(o.width_mm/25.4,1.6+max(.6,.27*len(o.models))*len(o.states)),layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dfdfdf',lw=.5)
    ax.set_yticks(range(len(o.states)),o.states)
    ax.set_ylim(len(o.states)-.5,-.5)
    ax.set_xlabel({'cpc':'Pooled CPC (%)','macro':'Macro CPC (%)','nll':'NLL (nats per unit of flow)'}[o.metric])
    colors=['#30343a','#5479a0','#9b8444'][:len(o.models)-1]+[o.accent]
    offsets=np.linspace(-.34,.34,len(o.models)) if len(o.models)>1 else [0]
    names={'SO3':'SO-3','SO2':'SO-2','DG':'Light DG','Rank':'Rank-DG','Joint':'Joint-DG'}
    with (o.out/'comparison.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scope','model','metric','mean','minimum_seed_score','maximum_seed_score','fits'])
        for j,i,model,state,values in compare(o.metric,o.models,o.states):
            y=i+offsets[j]
            ax.annotate(f'{np.mean(values):.3f}',(np.mean(values),y),xytext=(6,0),textcoords='offset points',va='center',fontsize=7.5,color=colors[j])
            ax.scatter(np.mean(values),y,s=23,c=colors[j],marker='os^D'[j],
                       label=names.get(model,model) if i==0 else None)
            writer.writerow([state,model,o.metric,np.mean(values),min(values),max(values),len(values)])

    ax.margins(x=0.30 if o.width_mm<120 else .16)
    ax.set_title('Means across fits by origin state',fontsize=8,color='#444444',loc='left')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.13),ncol=min(len(o.models),max(2,int(o.width_mm/34))))
    for ext in ['png','pdf','svg']:
        fig.savefig(o.out/('comparison.'+ext),dpi=350)
    plt.close(fig)
if __name__=='__main__':main()
