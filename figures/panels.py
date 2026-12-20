"""Physical coordinates in PostScript points. Aggregate data only."""
from pathlib import Path
import re, csv, os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Circle
import xml.etree.ElementTree as ET
here=Path(__file__).resolve().parent
r=here.parent/'results'
def configure(folder,zh,palette,resolution):
    global out,font,red,workers,dpi
    out=folder
    dpi=resolution
    red=palette['accent']
    workers=palette['workers']
    os.environ.setdefault("SOURCE_DATE_EPOCH","1797764400")
    fm.fontManager.addfont(zh)
    font=fm.FontProperties(fname=zh)
    mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','font.size':8,
                     'svg.fonttype':'none','svg.hashsalt':'mobility-figs-1','pdf.fonttype':42,
                     'pdf.compression':9,'axes.unicode_minus':False,'lines.solid_capstyle':'round'})
ink='black';muted='#363636';pale='#d9d9d9';red='red';grey='#898989';white='white';fill='#eeeeee'
def canvas(w,h):
    global f,a,W,H
    W,H=w,h
    f=plt.figure(figsize=(w/72,h/72),dpi=144)
    a=f.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    a.axis('off')
def txt(x,y,s,z=8,col=ink,align='center',bold=False,rot=0):
    kw={'fontproperties':font} if any(0x2e80<=ord(c)<=0xffff for c in s) else {}
    return a.text(x,y,s,fontsize=z,va='center',ha=align,color=col,rotation=rot,weight='bold' if bold else 'normal',**kw)
def line(x,y,u,v,c=pale,w=.55,ls='-',order=1):
    a.plot([x,u],[y,v],color=c,lw=w,ls=ls,zorder=order)
def box(x,y,w,h,c,edge='none',lw=.5):
    a.add_patch(Rectangle((x,y),w,h,color=None,facecolor=c,edgecolor=edge,lw=lw,zorder=.8))
def dot(x,y,c,r=1.35,edge='none'):
    a.add_patch(Circle((x,y),r,facecolor=c,edgecolor=edge,lw=.6,zorder=3))
def arr(x,y,u,v,c=muted,w=.75,t=3.2):
    theta=np.arctan2(v-y,u-x);dx=t*np.cos(theta);dy=t*np.sin(theta)
    line(x,y,u-dx*.72,v-dy*.72,c,w)
    a.add_patch(Polygon([(u,v),(u-dx+dy*.49,v-dy-dx*.49),(u-dx-dy*.49,v-dy+dx*.49)],fc=c,ec='none',zorder=2))
def save(n):
    root=out/('figure'+str(n))
    f.canvas.draw()
    for obj in a.texts:
        bb=obj.get_window_extent().transformed(f.dpi_scale_trans.inverted())
        if min(bb.x0*72,bb.y0*72,W-bb.x1*72,H-bb.y1*72)<-.4:raise ValueError((n,obj.get_text(),bb))
    for ext in ['svg','pdf','png']:
        f.savefig(root.with_suffix('.'+ext),dpi=dpi,facecolor=white)
    svg=ET.parse(root.with_suffix('.svg'))
    ns='{http://www.w3.org/2000/svg}'
    ET.register_namespace('',ns[1:-1])
    ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    for label in svg.iter(ns+'text'):
        if any(0x2e80<=ord(c)<=0xffff for c in label.text or ''):
            label.set('style',re.sub(r"'DejaVu Sans'[^;]*",f"'{font.get_name()}', 'STHeiti', 'PingFang SC', 'Noto Sans CJK SC', sans-serif",label.get('style','')))
    svg.write(root.with_suffix('.svg'),encoding='utf-8',xml_declaration=True)
    assert svg.findall('.//{*}text') and not svg.findall('.//{*}image')
    plt.close(f)
def read(p):return list(csv.DictReader((r/p).open(encoding='utf-8')))
def write(name,headers,records):
    with (out/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(headers.split());writer.writerows(records)


def unit(x,y,w,h,s,z=7.2):
    a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=1.9',lw=.7,fc=fill,ec='#555555'))
    txt(x,y,s,z)

def fig2():
    # Like the authors' architecture panel, read from inputs (bottom)
    # to probabilities (top). Columns here are experts, not destinations.
    canvas(235,95)
    for k,x in enumerate([27,82,137],1):
        
        unit(x,61,47,13,'专家 '+str(k)+'  '+r'$s^{('+str(k)+')}$',7.5)
        arr(x,54.3,x,47)
        unit(x,40,47,13,'行 softmax',7.1)
        arr(x,33,x,20)
        txt(x+2.2,26,r'$p^{('+str(k)+')}$',8.2,ink,'left')
        arr(x,76,x,68)
    line(27,76,137,76,ink,.65)
    line(82,82,82,76,ink,.65)
    txt(82,88,'起讫属性、距离 → '+r'$h_{ij}$'+'   距离、排名、累计机会 → '+r'$v_{ij}$',6.85)
    # Only one shared h and a common opportunity vector.
    unit(82,10.4,157,18,'概率混合  '+r'$\widehat{p}_{ij}=\sum_e \alpha_{ie}\,p_{ij}^{(e)}$',8.0)
    arr(161,10,176,10)
    txt(205,10,r'$\widehat{F}_{ij}=O_i\widehat{p}_{ij}$',10)
    line(168,22,168,93,grey,.55,'--')
    txt(203,88,r'$[x_i\,;\,c_i]$',9)
    txt(203,76,'起点、10 km 邻域',6.8)
    arr(203,70,203,60)
    unit(203,52,59,15,'门控 softmax',7.25)
    arr(203,44,203,30)
    txt(208,37,r'$\alpha_i$',8.8,ink,'left')
    txt(203,25,'每起点一组权重',6.95)
    line(175,25,156,25,ink,.65);arr(156,25,156,19,ink,.65,3)
    save(2)

def fig3():
    canvas(235,101)
    txt(34,6,'A)  整行分片',8)
    txt(155,6,'B)  双节点并行推理',8)
    txt(34,19,'目的地',7,muted)
    for i in range(6):
        y=26+i*8.2
        col=[workers[0],workers[1]][i%2]
        txt(4.5,y+3.5,str(i),7,col)
        for j in range(6):
            x=10+j*8.2
            box(x,y,7.2,7.2,col if i!=j else '#e0e0e0')
            if i==j:line(x+1.8,y+5,x+5.2,y+1.8,muted,.48)
    txt(32,83,'灰格排除自身',6.8)
    txt(32,94,'按州内行号交错',6.8)
    line(64,15,64,97,grey,.5,'--')
    txt(151,18,'两端均读取完整地理名册与模型参数',7.2)
    for k,(y,col,idx) in enumerate([(34,workers[0],'0  2  4'),(76,workers[1],'1  3  5')]):
        txt(84,y-4.8,'节点 '+str(k),7.5,col)
        txt(84,y+4.8,idx,6.9,col)
        for j,(above,below) in enumerate([('共用排序','投影复用'),('整行归一','概率混合'),('本地写出','回读校验')]):
            x=124+j*45
            arr(x-25,y,x-18,y,ink,.64)
            unit(x,y,35,21,'')
            txt(x,y-4.7,above,7.05)
            txt(x,y+4.7,below,7.05)
    arr(77,44,77,65,ink,.7);arr(91,65,91,44,ink,.7)
    txt(106,51,'下发任务号  8 B',6.95,ink,'left')
    txt(106,60,'返回完成回执  48 B',6.95,ink,'left')
    txt(207,55,'合计 56 B',7.8)
    txt(151,94,'每批至多 16 行，结果保存在各端',7.15)
    save(3)
# Style reference: Simini et al. (2021), scikit-mobility/DeepGravity
# 8693536dac5046f7c484711b3665d73610d83e4b/plots.ipynb, decile plots.
# Preserve marker and grid conventions. NO decile aggregation or SD bars.
def frame(left,top,width,height):
    ax=f.add_axes([left/W,1-(top+height)/H,width/W,height/H])
    ax.tick_params(labelsize=7.8,length=2.8,pad=3,width=.65)
    for sp in ax.spines.values():sp.set_linewidth(.65)
    ax.set_axisbelow(True)
    ax.grid(alpha=.20,linewidth=.6,color='#888888')
    return ax
def labels(ax,xy,values):
    meth=ax.set_xticklabels if xy=='x' else ax.set_yticklabels
    meth(values,fontproperties=font,fontsize=7.8)
def legend_marker(x,y,s,c,m,w=7):
    a.plot(x,y,marker=m,color=c,ms=4.5,markeredgewidth=.45,markeredgecolor=c)
    txt(x+w,y,s,7.8,ink,'left')
def fig4():
    canvas(481.89,192)
    ax=frame(43,38,131,124)
    gs=['0','1-10','11-50','51-100','101+']
    rows={z['group']:z for z in read('contrasts.csv') if
          z['scope']=='ALL' and z['contrast']=='SO3-DG' and z['metric']=='CPC'}
    counts={z['group']:int(z['n']) for z in read('groups.csv') if z['scope']=='ALL'}
    assert sum(counts[g] for g in gs)==2863
    vals=[];records=[]
    for g in gs:
        d=rows[g]
        assert int(d['usable'])==5000
        m,l,u=map(lambda k:100*float(d[k]),['estimate','q025','q975'])
        vals.append([m,m-l,u-m])
        records.append(['A',g,counts[g],'','CPC difference (pp)',m,l,u])
    m,lo,hi=np.array(vals).T
    ax.errorbar(m,range(5),xerr=[lo,hi],color=red,marker='o',lw=1.1,ms=4,ls='none',capsize=2,capthick=.75)
    ax.set(xlim=(0,3),ylim=(4.6,-.6),xticks=range(4),yticks=range(5))
    labels(ax,'y',['0','1–10','11–50','51–100','≥101'])
    for i,v in enumerate(m):ax.text(v,i-.31,f'+{v:.3f}',ha='center',va='center',fontsize=7.25)
    txt(105,9,'A)  SO-3 相对轻量 DG 的改善',9.3)
    txt(108,26,'10 km 内候选区数量分组',7.9)
    txt(108,185,'CPC 增幅（百分点）',8.4)
    data={(z['group'],z['slot'],z['metric']):float(z['mean'])*100
          for z in read('bands.csv') if z['stage']=='fit' and z['state']=='ALL' and z['model']=='SO3'}
    x=np.arange(3)
    for panel,left,title,groups,metrics,ticks in [
        ('B',204,'专家的距离响应',['all']*3,['p_lt10','p_10_25','p_ge25'],['<10','[10, 25)','≥25']),
        ('C',357,'起点的门控权重',['0-10','11+'],['gate']*2,['0–10','≥11'])]:
        ax=frame(left,38,119,124)
        txt(left+59,9,panel+')  '+title,9.3)
        for e,(c,mk,ls) in enumerate([(red,'o','-'),('black','s','--'),('#919191','v','-')],1):
            j=left+9+(e-1)*39
            legend_marker(j,26,'专家 '+str(e),c,mk,5)
            y=[]
            for g,key in zip(groups,metrics):
                val=data[g,str(e),key]
                y.append(val)
                records.append([panel,g,counts[g],e,key+' (%)',val,'',''])
            if panel=='B': assert abs(sum(y)-100)<1e-6
            # Adjacent distance bands ordered as in the source notebook.
            # Separate markers slightly in C, where two means are nearly equal.
            d=0 if panel=='B' else [0,.052,-.052][e-1]
            ax.plot(np.arange(len(y))+d,y,color=c,lw=1.18,ls=ls,marker=mk,ms=4)
        ax.set(xlim=(-.25,len(ticks)-.75),ylim=(0,80 if panel=='B' else 60),xticks=np.arange(len(ticks)),
               yticks=np.arange(0,81 if panel=='B' else 61,20 if panel=='B' else 10))
        labels(ax,'x',ticks)
        txt(left+59,185,'距离（km）' if panel=='B' else '10 km 内候选区数量',8.4)
        txt(left-21,100,'概率（%）' if panel=='B' else '权重（%）',7.75,rot=90)
    for g in ('0-10','11+'):assert abs(sum(data[g,e,'gate'] for e in '123')-100)<1e-6
    write('figure4.csv','panel group origins expert measure value lower upper',records)
    save(4)

def fig5():
    canvas(481.89,168)
    trials=read('times.csv')
    sums={(z['arm'],z['scale']):z for z in read('summary.csv')}
    eff={(z['a'],z['scale']):z for z in read('effects.csv') if z['b']=='D1'}
    sc=['32','256','all','stress']; rows=[]
    def sec(arm,g):
        pairs={int(z['rep']):float(z['seconds']) for z in trials if z['arm']==arm and z['scale']==g and int(z['rep'])>=0}
        assert sorted(pairs)==list(range(8))
        return np.array([pairs[j] for j in range(8)])
    styles={'S0':('#d9d9d9','x'),'S1':('black','s'),'S2':('#777777','v'),
            'P2':('#454545','o'),'D0':('#a8a8a8','D'),'D1':(red,'o')}
    x=np.arange(4)
    for panel,left,arms in [('A',25,list(styles)),('B',275,['S1','S2','P2'])]:
        ax=frame(left,37,200,109)
        txt(left+100,8,('A)  吞吐量（百万点对 / 秒）' if panel=='A' else 'B)  配对加速比（参照耗时 / D1 耗时）'),9.25)
        if panel=='B':ax.axhline(1,ls='--',lw=.8,color='black')
        for j,arm in enumerate(arms):
            c,mk=styles[arm]
            estimate=[];err=[]
            for g in sc:
                n=int(sums[arm,g]['keys'])
                if panel=='A':
                    sample=n/sec(arm,g)/1e6
                    v=float(sums[arm,g]['Mkeys_s']);l=u=''
                else:
                    sample=sec(arm,g)/sec('D1',g)
                    v,l,u=[float(eff[arm,g][key]) for key in ('median','low','high')]
                    err.append([v-l,u-v])
                assert abs(v-np.median(sample))<1e-10
                rows.append([panel,g,n,arm,8,v,l,u])
                estimate.append(v)
            if panel=='A':
                # Discrete workloads, not a continuous sampling curve.
                xx=x+(j-2.5)*.131
                ax.bar(xx,estimate,width=.113,color=c,zorder=2)
                box(left+6+j*33,21,7,7,c)
                txt(left+17+j*33,24.5,arm,7.9,ink,'left')
            else:
                xx=x+(j-1)*.19
                ax.errorbar(xx,estimate,yerr=np.array(err).T,marker=mk,color=c if j!=2 else red,
                            ms=3.65,ls='none',lw=1.05,capsize=2.65,capthick=.8)
                legend_marker(left+23+j*59,24,arm+' / D1',c if j!=2 else red,mk)
        ax.set(xlim=(-.5,3.5),xticks=x,ylim=(0,5.6) if panel=='A' else (.75,2.15),
               yticks=range(6) if panel=='A' else [.8,1,1.2,1.4,1.6,1.8,2])
        labels(ax,'x',['32','256','三州','全州'])
    write('figure5.csv','panel scale keys arm reps median lower upper',rows)
    save(5)

