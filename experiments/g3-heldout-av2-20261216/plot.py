import sys,csv,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(sys.argv[1])
rows=list(csv.DictReader((p/'summary.csv').open()))
font=os.environ.get('CJK_FONT','C:/Windows/Fonts/msyh.ttc')
W,H=1800,605
img=Image.new('RGB',(W,H),'white')
d=ImageDraw.Draw(img)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>']
def line(a,b,c,e,k='#d3dfe7'):
    d.line((a,b,c,e),k,2)
    svg.append(f'<path d="M{a} {b} L{c} {e}" stroke="{k}" stroke-width="2"/>')
def txt(x,y,s,size=30,k='#243c55',a='mm'):
    d.text((x,y),s,fill=k,font=ImageFont.truetype(font,size),anchor=a)
    align={'m':'middle','l':'start','r':'end'}[a[0]]
    svg.append(f'<text x="{x}" y="{y+size*.34}" font-size="{size}" fill="{k}" text-anchor="{align}" font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif">{s}</text>')
for off,key,title,lo,step in [(0,'FD_m','动态前景误差 FD（m）',.12,.04),(900,'three_way_m','三类平均误差 Three-way（m）',.09,.008)]:
    txt(off+455,38,title,37)
    X=lambda t:off+139+140*t
    Y=lambda v:475-(v-lo)*91/step
    for j in range(5):
        y=Y(lo+j*step)
        line(X(0),y,X(5),y)
        txt(X(0)-17,y,f'{lo+j*step:.3f}',29,a='rm')
    for j in range(6):txt(X(j),511,str(j))
    txt(off+480,568,'平均耗时（秒 / 帧对）',32)
    for r,k in zip(rows,['#205896','#a74716','#00776a']):
        x,y=X(float(r['mean_s'])),Y(float(r[key]))
        d.ellipse((x-14,y-14,x+14,y+14),fill=k)
        svg.append(f'<circle cx="{x}" cy="{y}" r="14" fill="{k}"/>')
        dx,dy,a={'A_CG':(24,0,'lm'),'G3':(-22,0,'rm'),'B500_CG':(33,-104 if not off else -51,'rm')}[r['model']]
        txt(x+dx,y+dy,r['model']+'  %.4f'%float(r[key]),31,k,a)
img.save(p/'tradeoff.png')
(p/'tradeoff.svg').write_text('\n'.join(svg+['</svg>']),encoding='utf8')
img.resize((900,303)).save(p/'preview.png')
