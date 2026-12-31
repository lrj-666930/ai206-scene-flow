"""Fig. 15: derive all labels from 3-D vectors and redraw matched projections."""
import csv
import gzip
import math
from collections import defaultdict
from statistics import mean


def hull(points):
    def chain(seq):
        out = []
        for x, y in seq:
            while len(out) >= 2:
                a, b = out[-2]
                c, d = out[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                out.pop()
            out.append((x, y))
        return out[:-1]
    pts = sorted(set(points))
    return chain(pts) + chain(reversed(pts))


def draw(data, out, manifest):
    cases = list(csv.DictReader((data/'vehicles15.csv').open()))
    assert [r['panel'] for r in cases] == [f'{c}{i}' for i in range(1,7) for c in 'LR']
    assert len({(r['scene'],r['timestamp0'],r['instance_id']) for r in cases}) == 9
    pairs = {(r['scene'],r['a'],r['b']) for r in manifest}
    pts = defaultdict(list)
    with gzip.open(data/'points.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            pts[r['panel']].append(r)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1210" viewBox="0 0 1600 1210">',
           '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#152c42">']
    def label(x,y,text,size=21,anchor='start',color='#152c42'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{text}</text>')
    for col in range(4):
        label(20+col*400,32,['FastNSF','DynamicNSF'][col%2],24)
    for i,r in enumerate(cases):
        name = r['panel']
        assert (r['scene'],r['timestamp0'],r['timestamp1']) in pairs
        rows = pts[name]
        assert len(rows) == len({p['source_index'] for p in rows}) == int(r['n'])
        assert r['seed'] in ('42069','42070') and len(rows)>=40
        g,a,d = [[tuple(float(p[k+j]) for j in 'xyz') for p in rows] for k in 'gad']
        vals = [mean(math.hypot(*v) for v in flow) for flow in (g,a,d)]
        assert vals[0] >= 0.15
        vals += [mean(map(math.dist,g,flow)) for flow in (a,d)]
        for key,v in zip(('gt_m','fast_m','ours_m','fast_epe','ours_epe'),vals):
            assert abs(float(r[key])-v)<2e-6,(name,key,v)
            r[key]=f'{v:.8f}'
        hx,hy = (mean(v[j] for v in g) for j in (0,1))
        c,s = hx/math.hypot(hx,hy),hy/math.hypot(hx,hy)
        def project(p,v):
            x,y,z=v
            u,w=c*x+s*y,-s*x+c*y
            du,dv={'side':(u,z),'top':(u,w),'oblique':(.965*u+.263*w,.94*z+.34*(.965*w-.263*u))}[r['view']]
            return float(p['u'])+du,float(p['v'])+dv
        clouds=[[project(p,v) for p,v in zip(rows,flow)] for flow in (g,a,d)]
        xs,ys=zip(*sum(clouds,[]))
        scale=min(342/(max(xs)-min(xs)),103/(max(ys)-min(ys)))
        mx,my=(max(xs)+min(xs))/2,(max(ys)+min(ys))/2
        x0,y0=12+800*(i%2),47+193*(i//2)
        for j,color in enumerate(('#ce412d','#04775b')):
            left=x0+j*390
            svg.append(f'<rect x="{left}" y="{y0}" width="383" height="182" fill="#f5f7f9" stroke="{color}" stroke-width="1.5"/>')
            def xy(pt):
                return left+191+(pt[0]-mx)*scale,y0+90-(pt[1]-my)*scale
            for cloud,col in ((clouds[0],'#a8b7c5'),(clouds[j+1],color)):
                svg.append(f'<g fill="{col}">')
                for pt in cloud:
                    x,y=xy(pt)
                    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.35"/>')
                svg.append('</g>')
            path=' '.join('%.2f,%.2f'%xy(pt) for pt in hull(clouds[0]))
            svg.append(f'<polygon points="{path}" fill="none" stroke="#374d63" stroke-dasharray="5 4" stroke-width="1.4"/>')
            label(left+370,y0+171,f'{vals[j+1]:.2f} m',22,'end',color)
        label(x0+10,y0+24,name,16)
        label(x0+386,y0+24,f'Ground truth: {vals[0]:.2f} m',21,'middle','#af510c')
        print(name,r['instance_id'],r['seed'],*(f'{v:.2f}' for v in vals[:3]))
    (out/'F15.svg').write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')
    return cases
