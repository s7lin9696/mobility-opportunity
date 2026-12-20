"""Render any subset of Figures 1–5 into a new directory, using only aggregate tables."""
from pathlib import Path
import argparse, json, os
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.ft2font import FT2Font

def cjk_font(path=None):
    # Resolve installed font files through Matplotlib on each platform.
    faces = sorted(fm.fontManager.ttflist,
                   key=lambda f: (Path(f.fname).name != 'STHeiti Medium.ttc', f.fname))
    candidates = [path] if path else [
        item.fname for item in faces
        if Path(item.fname).name == 'STHeiti Medium.ttc' or any(token in item.name for token in
               ('Noto Sans CJK','Source Han Sans','Microsoft YaHei','SimHei','PingFang','WenQuanYi','Songti','Heiti'))]
    for file in candidates:
        if file and Path(file).is_file():
            cmap=FT2Font(str(file)).get_charmap()
            if all(ord(c) in cmap for c in '权重数量流量分片距离起点专家'):
                return str(file)
    raise SystemExit('No CJK font. Use --font FONT_FILE or set PAPER_CJK.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',type=int,nargs='+',choices=range(1,6),default=list(range(1,6)))
    p.add_argument('--font',default=os.getenv('PAPER_CJK'))
    p.add_argument('--dpi',type=int,help='PNG resolution (paper defaults: 900 for map, 540 otherwise)')
    p.add_argument('--out',type=Path,default=Path('runs/figures'))
    p.add_argument('--palette',type=Path,default=Path(__file__).with_name('paper.json'))
    p.add_argument('--accent',help='Override the highlight color, e.g. "#006E80"')
    args=p.parse_args()
    if args.dpi is not None and not 72<=args.dpi<=1600:
        p.error('Choose a PNG resolution between 72 and 1600 dpi')
    if args.out.resolve()==Path(__file__).resolve().parent:
        p.error('Select an output directory other than the original figures.')
    face=cjk_font(args.font)
    colors=json.loads(args.palette.read_text(encoding='utf8'))
    if args.accent: colors['accent']=args.accent
    if len(colors['distance'])!=3 or len(colors['workers'])!=2:
        p.error('Expected three distance bands and two workers')
    for c in [colors['accent'],colors['origin'],*colors['distance'],*colors['workers']]:
        mpl.colors.to_rgb(c)
    args.out.mkdir(exist_ok=True,parents=True)
    import draw_map, panels
    draw_map.BANDS=colors['distance']
    draw_map.MARK=colors['origin']
    panels.configure(args.out,face,colors,args.dpi or 540)
    for number in dict.fromkeys(args.only):
        if number==1:
            with mpl.rc_context():
                draw_map.render(args.out,Path(face),args.dpi or 900)
        else:
            {2:panels.fig2,3:panels.fig3,4:panels.fig4,5:panels.fig5}[number]()
        print('Figure',number,'→',args.out)
if __name__=='__main__':
    main()
