"""Generate the floats from the paper figure and table captions."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def esc(s):
    return s.replace('%',r'\%').replace('_',r'\_').replace('Δ',r'$\Delta$')
parts=[r'\newcommand{\InsertFigure}[1]{\csname insertF#1\endcsname}',
       r'\newcommand{\InsertTable}[1]{\csname insertT#1\endcsname}']
for k,(title,note) in json.loads((root/'captions.json').read_text()).items():
    fig=k.startswith('F')
    i=k[1:]
    env=('figure' if fig else 'table')+('*' if k in ['F4','F5','T1','T2','T3'] else '')
    location='!htb' if fig and len(env)==6 else '!tb'
    cap=r'\HeadLine{'+('图' if fig else '表')+r'\,'+i+r'\enspace '+esc(title)+'}'
    if fig:
        path='figures'+'/figure'+i
        main=r'\noindent\includegraphics[width=\linewidth]{../'+path+r'.pdf}\par\vspace{3bp}'+cap
    else:
        main=cap+r'\vspace{3bp}\noindent\input{../tables/table'+i+r'.tex}\par'
    if note:main+=r'\FootLine{'+esc(note)+'}'
    parts.append(r'\expandafter\def\csname insert'+k+r'\endcsname{\begin{'+env+'}['+location+']%\n'+main+'\n'+r'\end{'+env+'}}')
(root/'inserts.tex').write_text('\n'.join(parts)+'\n')
