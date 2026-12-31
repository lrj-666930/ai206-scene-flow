"""Per-item audit for the final DynamicNSF paper. Python 3.12, standard library."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys
sys.dont_write_bytecode = True
import zipfile

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
BASE = HERE.parent
ZIP = BASE.with_suffix('.zip')
PACKAGED = (BASE/'reference/validation10.csv').is_file()
if not __debug__:
    raise SystemExit("Run without -O")


def read(name):
    if '/' not in name:
        b = (DATA/name).read_bytes()
    elif PACKAGED:
        b = (BASE/name).read_bytes()
    else:
        with zipfile.ZipFile(ZIP) as z:
            b = z.read('DynamicNSF/'+name)
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))


def avg(rows, field):
    return mean(float(r[field]) for r in rows if r[field] != '')


def close(x, y, tol=1e-6):
    if not math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0):
        raise ValueError((x, y))


def trajectory():
    rows = read('trajectory.csv')
    assert [int(r['step_1_based']) for r in rows] == list(range(1,1001))
    def best(k, n):
        return min(range(n),key=lambda i:float(rows[i][k]))+1
    steps = [best('scene_loss',200),best('vehicle_epe_m',200),
             best('vehicle_epe_m',1000),best('scene_loss',1000)]
    assert steps == [130,131,334,992], steps
    for s,e in zip(steps,[.663164914,.499336869,.042744581,.125176176]):
        close(rows[s-1]['vehicle_epe_m'],e,1e-9)
    return [rows[s-1] for s in steps]


def scenes():
    raw = read('reference/validation10.csv')
    ref = read('reference/scenes.csv')
    assert len(raw)==len({(r['key'],r['seed'],r['arm']) for r in raw})==400
    result=[]
    for scene in sorted({r['scene'] for r in ref}):
        values=[]
        for arm in ['A','96x6']:
            runs=[r for r in raw if r['arm']==arm and r['key'].startswith(scene+'_')]
            assert len(runs)==20 and len({r['key'] for r in runs})==10
            assert {r['seed'] for r in runs}=={'42069','42070'}
            row,=[r for r in ref if r['scene']==scene and r['method']==arm]
            close(avg(runs,'dynamic'),row['dynamic_m'])
            values.append(float(row['dynamic_m']))
        result.append(dict(scene=scene,FastNSF_m=values[0],DynamicNSF_m=values[1],gain_m=values[0]-values[1]))
    assert len(result)==10 and sum(r['gain_m']>0 for r in result)==9
    return result


def sceneplot(tag, rows, out):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="390" viewBox="0 0 1040 390">',
         '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#16384e">']
    def text(x,y,t,anchor="middle"):
        svg.append(f'<text x="{x}" y="{y}" font-size="16" text-anchor="{anchor}">{t}</text>')
    def line(x,y,u,v,color):
        svg.append(f'<path d="M{x} {y}L{u} {v}" fill="none" stroke="{color}" stroke-width="1.5"/>')
    colors=['#153950','#b54b14']
    for j,m in enumerate(['FastNSF','DynamicNSF']):
        svg.append(f'<rect x="{410+j*135}" y="15" width="19" height="14" fill="{colors[j]}"/>')
        text(437+j*135,28,m,'start')
    text(12,28,'Dynamic EPE (m)','start')
    if tag=='F14':
        for i in range(7):
            y=336-i*46
            line(72,y,1008,y,'#ccd7df')
            text(57,y+5,f'{i/5:.1f}','end')
        for i,r in enumerate(rows):
            x=117+94*i
            text(x,365,r['scene'][:6])
            for j,k in enumerate(('FastNSF_m','DynamicNSF_m')):
                h=230*r[k]
                svg.append(f'<rect x="{x-28+j*30}" y="{336-h}" width="26" height="{h}" fill="{colors[j]}"/>')
    else:
        for i in range(7):
            x=135+i*115
            line(x,58,x,330,'#dce4ec')
            text(x,358,f'{i/5:.1f}')
        text(924,59,'Reduction (m)')
        for i,r in enumerate(rows):
            y=94+i*68
            text(21,y+5,r['scene'],'start')
            a,b=[135+575*r[k] for k in ('FastNSF_m','DynamicNSF_m')]
            line(a,y,b,y,'#8e9daa')
            svg.append(f'<rect x="{a-7}" y="{y-7}" width="14" height="14" fill="{colors[0]}"/>')
            svg.append(f'<circle cx="{b}" cy="{y}" r="5" fill="{colors[1]}"/>')
            text(924,y+5,format(r['gain_m'],'+.5f'))
    (out/(tag+'.svg')).write_text('\n'.join(svg+['</g></svg>']),encoding='utf8')


def results(tag, out):
    if tag in ('F2','F3'):
        i=int(tag[1])-2
        r=json.loads((DATA/'figure-evidence.json').read_text(encoding='utf8'))['failures'][i]
        assert r['instance_id']==[81,52][i] and r['dynamic_points']==[753,630][i]
        for k,v in zip(['mean_predicted_motion_m','mean_true_motion_m','mean_epe_m'],
                       [(.051008,1.999117,2.035479),(.030220,2.060110,2.030559)][i]):
            close(r[k],v)
        return [r]
    if tag=='F4':
        rows=read('vehicles.csv')
        assert len(rows)==14 and {(int(r['vehicle']),int(r['patience'])) for r in rows}=={
            (v,p) for v in [81,52] for p in [5,10,20,30,50,60,70]}
        return rows
    if tag=='F5':
        rows=read('patience.csv')
        assert len(rows)==5
        for r in rows:
            sub=[x for x in read('per-frame.csv') if x['patience']==r['patience']]
            assert len(sub)==31
            close(avg(sub,'optimization_s'),r['mean_optimization_s'])
            close(avg(sub,'fd_m'),r['fd_m'])
        return rows
    if tag=='F7':
        rows=read('results__vehicle_81__nearest_point_distances.csv')
        assert len(rows)==753
        cols=[k for k in rows[0] if 'distance' in k]
        values={k:sorted(float(r[k]) for r in rows) for k in cols}
        return [dict(cdf=(i+1)/753,**{k:v[i] for k,v in values.items()}) for i in range(753)]
    if tag=='F8':
        rows=read('results__D_controlled_geometry.csv')
        assert len(rows)==24 and all(abs(float(r['gt_nn_mean_m']))<1e-6 for r in rows)
        for v,target in [('81',.404),('52',.845)]:
            r,=[x for x in rows if x['direction'].startswith('GT') and x['vehicle']==v and float(x['translation_m'])==2]
            close(r['zero_nn_mean_m'],target,.00051)
        return rows
    if tag=='F9':
        rows=[]
        for i in (81,52):
            sub=read(f'results__vehicle_{i}__loss_slice.csv')
            assert len(sub)==71
            r,=[x for x in sub if float(x['alpha'])==1]
            close(r['epe_m'],0)
            rows.extend(sub)
        return rows
    if tag in ('F10','T4'):
        return trajectory()
    if tag in ('F14','F21'):
        rows=scenes()
        if tag=='F21':
            rows.sort(key=lambda r:r['gain_m'])
            rows=rows[:2]+rows[-2:]
            assert {r['scene'] for r in rows}=={'a060c4c1','280269f9','bbd19ca1','d5d6f11c'}
        sceneplot(tag,rows,out)
        return rows
    if tag=='F15':
        sys.path.insert(0,str(HERE))
        import vehicles
        return vehicles.draw(DATA,out,read('validation10.csv'))
    if tag=='T3':
        rows=read('per-sample.csv')
        assert len(rows)==212
        ref=json.loads((DATA/'summary.json').read_text(encoding='utf8'))['scores']
        data=[]
        for k,v in ref.items():
            x=avg(rows,k)*(100 if k.startswith('acc') else 1)
            close(x,v)
            data.append(dict(metric=k,measured=x))
        return data
    if tag in ('T7','T8'):
        group='validation10' if tag=='T7' else 'pairs'
        rows=read('reference/'+group+'.csv')
        ref=read('reference/'+group+'_summary.csv')
        assert len(rows)==(400 if tag=='T7' else 120)
        for r in ref:
            sub=[x for x in rows if x['arm']==r['method']]
            for k in ('dynamic','static','overall','seconds'):
                close(avg(sub,k),r['mean_s' if k=='seconds' else k+'_m'])
        return ref
    if tag=='T9':
        raw=read('docs/fastnsf/results/cross-scene-validation/decomposition.csv')
        total=sum(int(r['n']) for r in raw)
        assert total==854444
        result=[]
        for cat in ('BS','FS','FD','all'):
            sub=[r for r in raw if cat=='all' or r['category']==cat]
            n=sum(int(r['n']) for r in sub)
            a,b=[sum(float(r[k]) for r in sub)/n for k in ('s10','s50')]
            result.append(dict(category=cat,points=n,share=n/total,epe10=a,epe50=b,contribution=(b-a)*n/total))
        close(result[-1]['contribution'],.009807)
        return result
    exp='experiments/'
    local=exp+'s2-all2-20261220/'
    l6=exp+'l6-speed6-20261220/'
    if tag=='T10':
        return read(exp+'g3-heldout-av2-20261216/results/summary.csv')
    if tag=='T11':
        return [r for r in read(l6+'refit/summary.csv') if r['方法'] in ('G3','L4_old','L6_old')]
    if tag in ('T12','T13','T14','F17','F20'):
        p=read(local+'LocalP12/summary.csv')
        a=read(local+'LocalRelax/summary.csv')
        o=read(local+'Oracle_S2/summary.csv')
        if tag=='T13':
            return [dict(split=s,metric=k,original_mm=v,ALL2_mm=w,change_pct=(w/v-1)*100)
                    for s in ('test','heldout') for k in ('dynamic_mm','static_mm','overall_mm')
                    for v,w in [[float(r[k]) for r in a if r['split']==s and r['method'] in ('L6+S2','ALL2')]]]
        if tag=='T14':
            return o
        if tag=='F20':
            # Oracle_S2 and LocalRelax both have a C, with different meanings.
            bars=[]
            for source,method in ((o,'A'),(a,'ALL2'),(o,'B'),(o,'C')):
                row, = [r for r in source if r['split']=='heldout' and r['method']==method]
                bars.append(dict(method=method,overall_mm=row['overall_mm']))
            return bars
        sub=[r for r in p if r['split']=='heldout' and r['method'] in ('L6+S2','P1','P2','P2+')]
        if tag=='T12':
            return [dict(method=r['method'],dynamic_m=float(r['dynamic_mm'])/1000,static_m=float(r['static_mm'])/1000,
                         static_pct=r['static_frozen_pct'],dynamic_pct=r['dynamic_frozen_pct']) for r in sub]
        return [dict(method=r['method'],static_pct=r['static_frozen_pct'],dynamic_pct=r['dynamic_frozen_pct'])
                for r in sub[1:]+[x for x in a if x['method']=='ALL2' and x['split']=='heldout']]
    if tag=='F16':
        return [r for r in read(exp+'fastnsf-graph-controls-20261213/results/comparison.csv') if r['组别'] in ('A_CG','B500_CG','G3')]
    if tag=='F18':
        cg=read(exp+'fastnsf-mlp-gpu-20261213/artifacts/comparison.csv')
        return [dict(method=r['model'],mean_s=r['mean_seconds']) for r in cg if r['model'] in ('M1','G3')]+[
            dict(method=r['name'],mean_s=r['seconds']) for r in read(l6+'summary.csv') if r['split']=='combined' and r['name'] in ('L6','S2')]
    if tag=='F19':
        return [r for r in read(exp+'fastnsf-96x6/summary.csv') if r['scene']=='all' and r['method']!='A']
    if tag not in ('F1','F6','F11','F12','F13','T1','T2','T5','T6','T15'):
        raise ValueError(tag)


def main():
    order=[f'{k}{i}' for k,n in [('F',21),('T',15)] for i in range(1,n+1)]
    parser=argparse.ArgumentParser()
    parser.add_argument('items',nargs='*')
    parser.add_argument('--out',type=Path,default=Path('paper_results'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for line in (HERE/'checksums.txt').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    for tag in args.items or order:
        if tag not in order:
            parser.error('Use F1..F21 or T1..T15')
        rows=results(tag,args.out)
        if rows is not None:
            assert rows,tag
            with (args.out/(tag+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        img=DATA/(tag+'.png')
        if img.exists():
            (args.out/img.name).write_bytes(img.read_bytes())
        print(tag,'SVG + CSV' if tag in ('F14','F15','F21') else 'archive PNG' if rows is None else f'{len(rows)} rows',flush=True)


if __name__=='__main__':
    main()
