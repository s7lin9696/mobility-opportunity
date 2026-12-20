"""Redraw the three geographic panels in the paper. Works offline."""
from pathlib import Path
import argparse, csv, hashlib, re, xml.etree.ElementTree as ET
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm

HERE=Path(__file__).resolve().parent
DATA=HERE/'source'
STATES={'NY':'纽约州','FL':'佛罗里达州','TX':'得克萨斯州'}
INK='#000000'
WHITE='#FFFFFF'
BANDS=['#8B008B','#0072BD','#00AD52']
MARK='#DB1818'
TEXT=INK
W,H=235,100

def read(name,sha):
    p=DATA/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    with p.open(encoding='utf8') as f: return list(csv.DictReader(f))

def load():
    rows=read('map_points.csv','a57a1019cc14256361616bbb72d27002a10949f462eee23ee9ea109649c25ec2')
    total=read('map_summary.csv','3c1a5ba6c7d10787137cb67a60aae02625935c55e2ca4e4415a17fc41a8b6a02')
    assert sum(int(x['ordered_pairs']) for x in total)==69221258
    assert len(rows)==len(set(x['id'] for x in rows))==14352
    data={}
    for s in STATES:
        sub=[x for x in rows if x['state']==s]
        t=next(r for r in total if r['state']==s)
        n=len(sub)
        assert n==int(t['tracts'])==1+int(t['choices']) and n*(n-1)==int(t['ordered_pairs'])
        xy=np.array([[float(x['east_km']),float(x['north_km'])] for x in sub])
        b=np.array([int(x['band']) for x in sub])
        i=[x['id'] for x in sub].index(t['origin'])
        assert (b==-1).sum()==1 and b[i]==-1 and np.all(xy[i]==0.)
        d=np.linalg.norm(xy,axis=1)
        assert min(abs(d-100).min(),abs(d-300).min())>.001
        other=(b!=-1)
        assert np.array_equal(np.searchsorted([100,300],d[other],side='right'),b[other])
        assert np.array_equal(np.bincount(b[other]),[int(t[k]) for k in ['lt100','ge100_lt300','ge300']])
        data[s]=xy,b,t
    return data

def render(out,font,dpi):
    out.mkdir(parents=True,exist_ok=True)
    fm.fontManager.addfont(str(font))
    cn=fm.FontProperties(fname=font)
    mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'mobility-so-map',
        'pdf.fonttype':42,'pdf.compression':9,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    def text(x,y,s,size=6.6,ch=False,weight='normal',color=INK,ha='center'):
        opts={'fontproperties':cn} if ch else {'fontfamily':'DejaVu Sans','weight':weight}
        ax.text(x,y,s,**opts,fontsize=size,ha=ha,va='center',color=color,zorder=10)
    def rule(x1,y1,x2,y2,c,lw):
        ax.plot([x1,x2],[y1,y2],color=c,linewidth=lw,solid_capstyle='butt',zorder=4)
    def star(x,y):
        ax.scatter(x,y,marker='*',s=39,facecolor=MARK,edgecolor=WHITE,linewidth=.55,zorder=6)
    data=load()
    for k,(st,name) in enumerate(STATES.items()):
        xy,b,t=data[st]
        cx=[37,117.5,198][k]
        w,h=np.ptp(xy,axis=0)
        scale=min(72/w,57/h)
        px,py=((xy-(xy.min(0)+xy.max(0))/2)*[scale,-scale]+[cx,40.6]).T
        text(cx-len(name)*4.1-1.3,5.1,'abc'[k]+')',8.2,ha='right')
        text(cx+5.6,5.1,name,8.2,ch=True)
        for j in (2,1,0):
            points=ax.scatter(px[b==j],py[b==j],s=.455,c=BANDS[j],linewidths=0,marker='o')
            points.set_gid(f'{st}_band{j}')
        i=np.flatnonzero(b==-1)[0]
        star(px[i],py[i])
        left=cx-34
        y=65.9
        line=200*scale
        rule(left,y,left+line,y,INK,.58)
        for xx in (left,left+line):rule(xx,y+.23,xx,y-1.84,INK,.58)
        text(left+line/2,y-6.3,'200 km',6.5,color=TEXT)
        text(cx-3,78.3,f"{int(t['choices']):,}",7.3,weight='bold',ha='right')
        text(cx-.5,78.3,'个候选地',6.8,ch=True,ha='left')
    rule(1,86,234,86,'#BABABA',.45)
    star(6.5,93.4)
    text(12,93.5,'示例起点',7,ch=True,ha='left')
    for x,j,s in [(60,0,'< 100 km'),(115,1,'[100, 300) km'),(190,2,'≥ 300 km')]:
        ax.scatter([x],[93.5],s=15,c=BANDS[j],linewidths=0,marker='o')
        text(x+5,93.5,s,6.9,ha='left')
    for ext in ['pdf','svg','png']:
        dest=out/('figure1.'+ext)
        fig.savefig(dest,format=ext,dpi=dpi,
            metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else None)
    plt.close(fig)
    # Keep one editable layer per state/band while reducing redundant SVG transform attributes.
    svg=out/'figure1.svg'
    ns='{http://www.w3.org/2000/svg}'
    ET.register_namespace('',ns[1:-1])
    ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    doc=ET.parse(svg)
    count=0
    for layer in doc.iter(ns+'g'):
        if '_band' not in layer.attrib.get('id',''):continue
        parent=next(child for child in layer if child.tag==ns+'g')
        marks=parent.findall(ns+'use')
        count+=len(marks)
        style=marks[0].attrib['style']
        parent.set('style',style)
        for el in marks:
            assert el.attrib.pop('style')==style
            for coord in ['x','y']:el.set(coord,'%.3f'%float(el.attrib[coord]))
    assert count==14349
    assert len(list(doc.iter(ns+'text')))>=12
    for label in doc.iter(ns+'text'):
        if any(ord(c)>0x3000 for c in label.text):
            label.set('style', re.sub(r"'DejaVu Sans'[^;]*",f"'{cn.get_name()}', 'STHeiti', 'PingFang SC', 'Noto Sans CJK SC', sans-serif",label.get("style")))
    doc.write(svg,encoding='utf-8',xml_declaration=True)
