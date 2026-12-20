"""Recompute the four paper tables and export editable LaTeX outside the source tree."""
from pathlib import Path
from decimal import Decimal as D, ROUND_CEILING
from statistics import median, mean
import argparse, csv, sys, re, tempfile, subprocess, shutil, math

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('runs/tables'))
parser.add_argument('--pdf',action='store_true',help='Also compile with Tectonic')
args=parser.parse_args()
here=args.out
if here.resolve()==root/'tables':parser.error('Use a separate output folder')
here.mkdir(exist_ok=True,parents=True)
shutil.copyfile(root/'tables/style.tex',here/'style.tex')

def load(path):
    with (root/path).open(encoding='utf8') as f:return list(csv.DictReader(f))

def output(i,rows):
    with (root/f'tables/table{i}.csv').open(encoding='utf8') as src:
        header,*ref=csv.reader(src)
    if len(ref)!=len(rows):raise ValueError('Unexpected row count')
    for old,new in zip(ref,rows):
        assert len(old)==len(new)
        for a,b in zip(old,new):
            if isinstance(b,str):assert a==b
            else:assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-20),(a,b)
    with (here/f'table{i}.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)
    # Check the actual CSV, including record boundaries and quoted fields.
    with (here/f'table{i}.csv').open(encoding='utf8', newline='') as saved:
        parsed = list(csv.reader(saved, strict=True))
    if parsed != [header] + [list(map(str, row)) for row in rows]:
        raise ValueError(f'Table {i} CSV round-trip mismatch')

labels={'NY':'纽约州','FL':'佛罗里达州','TX':'得克萨斯州','ALL':'合计'}
t1=[]
split=load('data/split.csv')
for st in labels:
    subset=[v for v in split if st=='ALL' or v['state']==st]
    n,p,k,m=[sum(int(r[key]) for r in subset) for key in ('origins','pairs','positive','flow')]
    if st!='ALL':assert p==n*(n-1)
    t1.append([st,n,p,k,D(k)*100/p,m])
output(1,t1)
models={'MFG':'MFG','DG':'轻量 DG','Rank':'Rank-DG','Joint':'Joint-DG','Context':'Context','SO2':'SO-2','Score':'Score','SO3':'SO-3'}
source=load('results/scores.csv')
scores={}
for m in models:
    runs=[]
    for seed in (['0'] if m=='MFG' else ['42','314','2718']):
        g=[x for x in source if x['model']==m and x['seed']==seed]
        assert sorted(x['state'] for x in g)==['FL','NY','TX']
        def weighted(key,weight):
            return sum(float(v[key])*int(v[weight]) for v in g)/sum(int(v[weight]) for v in g)
        runs.append([weighted('cpc','mass'),weighted('macro','n'),weighted('nll','mass')])
    scores[m]=[mean(col) for col in zip(*runs)]
t2=[[k,c*100,a*100,q,(c-scores['DG'][0])*100] for k,(c,a,q) in scores.items()]
output(2,t2)
layout={'S0':'1×1×2','S1':'1×1×2','S2':'1×1×4','P2':'1×2×2','D0':'2×1×2','D1':'2×1×2'}
modes={arm:'直接计算' if arm in ('S0','D0') else '计算复用' for arm in layout}

times=load('results/times.csv')
t3=[]
for arm,config in layout.items():
    values=[]
    for scale in ('all','stress'):
        g=[r for r in times if r['arm']==arm and r['scale']==scale]
        assert sorted(int(r['rep']) for r in g)==list(range(8))
        values.append(median(float(r['seconds']) for r in g))
    t3.append([arm,config,modes[arm],*values])
output(3,t3)
names=['起讫点对选择概率','起讫点对估计流量','各起点的选择概率之和','各起点的估计流量之和']
refs=['单机参考概率','单机参考流量','1','给定的起点流出总量']
t4=[]

errors=load('results/errors.csv')
assert len(errors)==len({(v['scale'],v['rep'],v['rank']) for v in errors})==64
for j,k in enumerate(('p_error','flow_error','row_p_error','row_flow_error')):
    v=[D(r[k]) for r in errors]
    a=max(v)
    upper=a.quantize(D(10)**(a.adjusted()-2),rounding=ROUND_CEILING)
    t4.append([k,names[j],refs[j],a,upper,v.count(a)])
output(4,t4)
def sci(v):
    m,e=f'{v:.2E}'.split('E')
    return m+'×10'+e.replace('-','−')
body=[
    [[labels[k],f'{n:,}',f'{pairs:,}',f'{num:,}',f'{pct:.2f}',f'{total:,}'] for k,n,pairs,num,pct,total in t1],
    [[models[k],f'{c:.3f}',f'{a:.3f}',f'{nll:.4f}','—' if k=='DG' else f'{diff:+.3f}'.replace('-','−')] for k,c,a,nll,diff in t2],
    [[k,c,mode,f'{a:.3f}',f'{b:.3f}'] for k,c,mode,a,b in t3],
    [[k,base,sci(upper)] for _,k,base,_,upper,_ in t4]]

headers=[
    ['研究区域','普查区数量','候选点对数量','正流量点对数量','正流量点对占比（%）','估计人口流量合计'],
    ['模型','CPC（%）','起点等权 CPC（%）','NLL','ΔCPC（百分点）'],
    ['方案','配置','计算方式','三州验证','得克萨斯州全州压力测试'],
    ['核验项目','比较基准','最大绝对误差上界']]
# Chinese and Latin are typeset separately. Use a tabular serif face for numerals.
def cell(x):
    if '×10−' in x:
        m,e=x.split('×10−')
        return m+r'\,×\,10\textsuperscript{−'+e+'}'
    x=x.replace('×',r'\,×\,')
    x=re.sub(r'[一-鿿（）]+',lambda m:r'{\PaperChinese '+m.group()+'}',x)
    return x.replace('%',r'\%')
def fragment(i,width,height,font,gaps):
    h=17 if i!=4 else 15.5
    row_h=(height-h-1.44-sum(gaps.values()))/len(body[i-1])
    cols='l'+'c'*(len(headers[i-1])-1)
    lines=[r'% Generated from frozen measurements by build.py. See README.md for denominators.',
           r'\begingroup',r'\color{PaperInk}\PaperNumerals',r'\fontsize{%.2fbp}{11bp}\selectfont'%font,
           r'\renewcommand{\arraystretch}{0}',r'\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}',
           r'\setlength{\tabcolsep}{0pt}',r'\begin{tabular*}{\linewidth}{@{\hspace{2bp}\extracolsep{\fill}}'+cols+r'@{\hspace{2bp}}}',
           r'\toprule[.56bp]']
    for j,x in enumerate([headers[i-1]]+body[i-1]):
        hh=h if j==0 else row_h
        if j in gaps:lines.append(r'\addlinespace[%.4fbp]'%gaps[j])
        # Bold the total or the best displayed metric within this column.
        total=(i==1 and j==len(body[0]))
        sep=r'\rule[-%.4fbp]{0pt}{%.4fbp}'%(hh*.5-font*.335,hh)
        cells=[]
        for t,value in enumerate(x):
            f=cell(value)
            if j and i in (1,3) and ((i==1 and t>0) or (i==3 and t>=3)):
                box=[None,28,45,40,22,51][t] if i==1 else 25
                f=r'\makebox[%sbp][r]{'%box+f+'}'
            if j==0:f=r'{\bfseries '+f+'}'
            if j and ((i==2 and t>=1) or (i==3 and t>=3)):
                best=min if (i==3 or t==3) else max
                data=t2 if i==2 else t3
                if data[j-1][t]==best(row[t] for row in data):f=r'{\bfseries '+f+'}'
            if total:f=r'{\bfseries '+f+'}'
            cells.append(f)
        lines.append(sep+' & '.join(cells)+r' \\')
        if j==0:lines.append(r'\noalign{\color{PaperRule}\hrule height .32bp}')
    lines.extend([r'\bottomrule[.56bp]',r'\end{tabular*}',r'\endgroup'])
    (here/f'table{i}.tex').write_text('%\n'.join(lines)+'\n',encoding='utf-8')
    if args.pdf:
        tex=r'''\documentclass{article}
\input{style.tex}
\DeclareMathSizes{9bp}{9}{7}{5}
\DeclareMathSizes{8.25bp}{8}{7}{5}
\begin{document}
\pagestyle{empty}
\hoffset=-1in\voffset=-1in
\linewidth=%sbp
\setbox0=\hbox{\input{table%d.tex}\unskip}
\typeout{Actual box: \the\wd0, \the\ht0, \the\dp0}
\shipout\vbox{\special{papersize=%sbp,%sbp}\box0}
\end{document}
'''%(width,i,width,height)
        with tempfile.TemporaryDirectory() as d:
            tmp=Path(d)
            (tmp/'body.tex').write_text(tex)
            for name in ['style.tex',f'table{i}.tex']:(tmp/name).write_bytes((here/name).read_bytes())
            subprocess.run(['tectonic','--untrusted','--keep-logs','body.tex'],cwd=tmp,check=True)
            log=(tmp/'body.log').read_text()
            for l in log.splitlines():
                if any(x in l for x in ('Actual box:', 'Warning:', 'Missing character','Overfull')):print(i,l)
            assert not any(w in log for w in ('Overfull','Missing character','undefined references','LaTeX Font Warning:'))
            (here/f'table{i}.pdf').write_bytes((tmp/'body.pdf').read_bytes())
fragment(1,481.9,81.6,9.0,{4:1.7})
fragment(2,481.9,134.8,9.0,{5:2.5,8:1.0})
fragment(3,481.9,108.2,9.0,{5:2.5})
fragment(4,235,69.3,8.25,{3:1.4})

for i in range(1,5):
    assert (here/f'table{i}.tex').read_bytes()==(root/'tables'/f'table{i}.tex').read_bytes()
print('All four tables match the reference values and LaTeX.')
