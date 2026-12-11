"""Measured CSVs, plots, and Chinese HTML/PDF report. No illustrative metrics."""
import argparse,base64,csv,html,json,pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape,A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

MODES=['A','B','M0','M1','M2','M3','M4']
LABELS={'A':'A original','B':'B fixed 500','M0':'M0 original MLP','M1':'M1 skip checks',
        'M2':'M2 batch probes','M3':'M3 budget MLP','M4':'M4 small MLP'}
COLORS=dict(zip(MODES,['#81919c','#a85636','#b77c22','#2b83aa','#087f8c','#773c91','#c55e79']))


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csvread(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row));w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)
def avg(rows,k):return float(np.mean([float(r[k]) for r in rows]))
def rate(n,d):return n/d if d else 0.
def pct(v):return f'{100*v:.1f}%'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--font',default='C:/Windows/Fonts/msyh.ttc');a=ap.parse_args()
    r,o=a.results,a.out;o.mkdir(parents=True,exist_ok=True)
    formal=csvread(r/'formal.csv')
    unique=[x for x in formal if x['repeat']=='0']
    index={(x['key'],x['seed'],x['mode']):x for x in unique}
    summary=[];outcomes=[];objects=[];decisions=[];incremental=[];check_counts=[]
    for x in unique:
        folder=r/'repeat_0'/'runs'/f'{x["key"]}_{x["seed"]}_{x["mode"]}'
        for ob in csvread(folder/'objects.csv'):
            objects.append(dict(key=x['key'],seed=x['seed'],mode=x['mode'],**ob))
        ds=read(folder/'decisions.json')
        check_counts.append(dict(key=x['key'],seed=x['seed'],mode=x['mode'],checks=len(ds),
            full_checks=sum('features' in d for d in ds),skipped_checks=sum('features' not in d for d in ds)))
        for d in ds:decisions.append(dict(key=x['key'],seed=x['seed'],mode=x['mode'],**d))
    for mode in MODES:
        rows=[x for x in formal if x['mode']==mode];us=[x for x in unique if x['mode']==mode]
        normal=extra=recoverable=rescued=damaged=triggered=unrecoverable=helped_unrecoverable=0
        for x in us:
            aa=index[(x['key'],x['seed'],'A')];bb=index[(x['key'],x['seed'],'B')];mm=index[(x['key'],x['seed'],'M0')]
            ae,be,e,me=map(float,[aa['epe_dynamic'],bb['epe_dynamic'],x['epe_dynamic'],mm['epe_dynamic']])
            norm=ae<=.2;rec=ae>.2 and be<=.2 and ae-be>=.1
            trig=int(x['steps'])>int(aa['steps'])
            normal+=norm;extra+=norm and trig;recoverable+=rec;rescued+=rec and e<=.2
            damaged+=e-me>.02;triggered+=trig
            unrec=ae>.2 and not rec;unrecoverable+=unrec;helped_unrecoverable+=unrec and ae-e>=.1
            outcomes.append(dict(key=x['key'],seed=x['seed'],mode=mode,normal=norm,recoverable=rec,
                rescued=rec and e<=.2,triggered=trig,damage_vs_M0=e-me>.02,delta_epe_vs_M0=e-me))
        times=np.array([float(x['total_seconds']) for x in rows])
        row=dict(mode=mode,unique_pairs=len({x['key'] for x in us}),pair_seed_runs=len(us),timed_runs=len(rows),
            epe_dynamic=avg(us,'epe_dynamic'),epe_all=avg(us,'epe_all'),epe_static=avg(us,'epe_static'),
            epe_all_point_weighted=float(sum(float(x['epe_all'])*int(x['points']) for x in us)/sum(int(x['points']) for x in us)),
            epe_dynamic_point_weighted=float(sum(float(x['epe_dynamic'])*int(x['dynamic_points']) for x in us)/sum(int(x['dynamic_points']) for x in us)),
            seconds=float(times.mean()),p50=float(np.quantile(times,.5)),p95=float(np.quantile(times,.95)),
            steps=avg(us,'steps'),check_seconds=avg(rows,'check_seconds'),normal_count=normal,
            normal_extra=extra,false_trigger_rate=rate(extra,normal),recoverable=recoverable,rescued=rescued,
            rescue_rate=rate(rescued,recoverable),trigger_rate=rate(triggered,len(us)),damaged_vs_M0=damaged,
            unrecoverable=unrecoverable,unrecoverable_helped=helped_unrecoverable)
        counts=[x for x in check_counts if x['mode']==mode]
        row.update(full_checks_mean=avg(counts,'full_checks'),skipped_checks_mean=avg(counts,'skipped_checks'))
        summary.append(row)
    S={x['mode']:x for x in summary}
    for prev,mode in [('M0','M1'),('M1','M2'),('M2','M3'),('M3','M4')]:
        incremental.append(dict(previous=prev,mode=mode,delta_seconds=S[mode]['seconds']-S[prev]['seconds'],
            speedup_vs_previous=1-S[mode]['seconds']/S[prev]['seconds'],
            speedup_vs_M0=1-S[mode]['seconds']/S['M0']['seconds'],
            delta_dynamic_epe=S[mode]['epe_dynamic']-S[prev]['epe_dynamic'],
            delta_steps=S[mode]['steps']-S[prev]['steps']))
    csvwrite(o/'summary.csv',summary);csvwrite(o/'incremental.csv',incremental)
    csvwrite(o/'check_counts.csv',check_counts)
    csvwrite(o/'per_pair.csv',formal);csvwrite(o/'per_object.csv',objects);csvwrite(o/'outcomes.csv',outcomes)
    csvwrite(o/'decisions.csv',[{**x,'features':json.dumps(x.get('features')),'predicted_gain':json.dumps(x.get('predicted_gain'))} for x in decisions])
    budget_counts=[]
    for mode in MODES[2:]:
        ds=[d for d in decisions if d['mode']==mode and d['action']!='committed_continue']
        for budget in [0,20,80,160]:
            count=sum((d.get('requested_budget',160 if d['action']=='continue' else 0))==budget for d in ds)
            budget_counts.append(dict(mode=mode,requested_budget=budget,count=count,decision_count=len(ds),fraction=rate(count,len(ds))))
    csvwrite(o/'budget_distribution.csv',budget_counts)
    sensitivity=[]
    for threshold in [.1,.2,.3]:
        for mode in MODES:
            nr=rescued=normal=extra=0
            for x in [x for x in unique if x['mode']==mode]:
                aa=index[(x['key'],x['seed'],'A')];bb=index[(x['key'],x['seed'],'B')]
                ae,be,e=map(float,[aa['epe_dynamic'],bb['epe_dynamic'],x['epe_dynamic']])
                rec=ae>threshold and be<=threshold and ae-be>=.1
                nr+=rec;rescued+=rec and e<=threshold;normal+=ae<=threshold
                extra+=ae<=threshold and int(x['steps'])>int(aa['steps'])
            sensitivity.append(dict(threshold=threshold,mode=mode,recoverable=nr,rescued=rescued,
                rescue_rate=rate(rescued,nr),normal=normal,extra=extra,false_trigger_rate=rate(extra,normal)))
    csvwrite(o/'sensitivity.csv',sensitivity)
    perseed=[]
    for seed in ['42069','42070']:
        for mode in MODES:
            xs=[x for x in formal if x['seed']==seed and x['mode']==mode]
            perseed.append(dict(seed=seed,mode=mode,epe_dynamic=avg(xs,'epe_dynamic'),seconds=avg(xs,'total_seconds')))
    csvwrite(o/'per_seed.csv',perseed)
    perrepeat=[]
    for repeat in ['0','1']:
        for mode in MODES:
            xs=[x for x in formal if x['repeat']==repeat and x['mode']==mode]
            perrepeat.append(dict(repeat=repeat,mode=mode,seconds=avg(xs,'total_seconds'),
                epe_dynamic=avg(xs,'epe_dynamic'),check_seconds=avg(xs,'check_seconds')))
    csvwrite(o/'per_repeat.csv',perrepeat)
    # Paired timing bootstrap: descriptive within this single test sequence.
    rng=np.random.default_rng(20261210);paired=[]
    for mode,reference in [(m,'M0') for m in MODES[3:]]+[('M2','M1')]:
        perframe=[]
        for key in sorted({x['key'] for x in formal}):
            ms=[x for x in formal if x['key']==key and x['mode']==mode]
            bs=[x for x in formal if x['key']==key and x['mode']==reference]
            perframe.append(avg(ms,'total_seconds')-avg(bs,'total_seconds'))
        boot=np.mean(rng.choice(perframe,(3000,len(perframe)),replace=True),axis=1)
        paired.append(dict(mode=mode,reference=reference,delta_seconds=float(np.mean(perframe)),lower=float(np.quantile(boot,.025)),
            upper=float(np.quantile(boot,.975)),scope='frame bootstrap within one sequence; temporal dependence not modeled'))
    csvwrite(o/'timing_uncertainty.csv',paired)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    figs=[]
    def save(fig,name,title,explanation):
        fig.tight_layout();fig.savefig(o/f'{name}.png',dpi=170,bbox_inches='tight');fig.savefig(o/f'{name}.svg',bbox_inches='tight');plt.close(fig)
        figs.append(dict(name=name,title=title,text=explanation))
    fig,ax=plt.subplots(figsize=(10,4.5))
    for mode in MODES:
        s=S[mode];ax.scatter(s['seconds'],s['epe_dynamic'],s=75,color=COLORS[mode])
        if mode=='M2':continue  # M1/M2 markers almost overlap at this plot scale.
        offset={'M0':(8,12),'M1':(8,-18),'M2':(-90,-18)}.get(mode,(8,5))
        ax.annotate('M1 / M2' if mode=='M1' else mode,(s['seconds'],s['epe_dynamic']),xytext=offset,textcoords='offset points')
    ax.set(xlabel='Mean total runtime per pair (s)',ylabel='Dynamic EPE (m)');ax.grid(alpha=.2)
    save(fig,'01_accuracy_time','图1：速度与动态误差',
        '横轴是实际每帧对总耗时，越靠左越快；纵轴是动态点平均误差，越靠下越准。各颜色代表不同方法：A原始早停，B固定500次，M0原版MLP，M1/M2工程优化，M3/M4预算与小网络实验。M1和M2在本图尺度下几乎重合，因此合并标注。M0、M1、M2误差相同而向左移动，说明省下的是开销；M3/M4反映改变决策后的速度与精度交换。单个点不能证明在所有预算下最优。')
    fig,ax=plt.subplots(figsize=(10,4.2));xs=np.arange(len(MODES))
    core=[S[m]['seconds']-S[m]['check_seconds'] for m in MODES];checks=[S[m]['check_seconds'] for m in MODES]
    ax.bar(xs,core,color='#a5bac9',label='Setup + optimization outside checks')
    ax.bar(xs,checks,bottom=core,color='#d28c44',label='All controller checks')
    ax.set_xticks(xs,MODES);ax.set_ylabel('Mean total runtime (s)');ax.legend();ax.grid(axis='y',alpha=.2)
    save(fig,'02_time_breakdown','图2：时间花在哪里',
        '横轴是实验方法，纵轴是每帧对平均秒数。蓝色是初始化、距离场构建及检查以外的优化工作；橙色是局部分组、特征、平移探测和小模型判断的合计耗时。橙色不是MLP网络自身的耗时。M1/M2主要期望缩短橙色部分；M3/M4还会改变实际迭代次数，从而改变蓝色部分。')
    fig,ax=plt.subplots(figsize=(10,4.2));data=[[int(x['steps']) for x in unique if x['mode']==m] for m in MODES]
    bp=ax.boxplot(data,tick_labels=MODES,patch_artist=True)
    for patch,m in zip(bp['boxes'],MODES):patch.set_facecolor(COLORS[m]);patch.set_alpha(.5)
    ax.set_ylabel('Actual forward iterations');ax.grid(axis='y',alpha=.2)
    save(fig,'03_iterations','图3：实际计算次数',
        '横轴是方法，纵轴是实际前向计算次数。每个样本是一帧对加一个初始化种子；两个计时重复不重复计入。箱中横线是中位数，箱体是中间50%的样本，须线表示常规分布范围，圆点是离主体较远的样本。M0/M1/M2的分布应完全相同；如果M3/M4更低，代表改变了计算预算。次数减少是否值得，还要结合图1误差及图4救回率判断。')
    fig,axs=plt.subplots(1,3,figsize=(11,3.7));selected=MODES[2:]
    for ax,key,title in zip(axs,['rescue_rate','false_trigger_rate','trigger_rate'],['Recoverable failures rescued','Originally successful cases extended','All cases extended']):
        ax.bar(selected,[S[m][key]*100 for m in selected],color=[COLORS[m] for m in selected])
        ax.set(title=title,ylabel='Percent (%)',ylim=(0,105));ax.grid(axis='y',alpha=.2)
    save(fig,'04_recovery_triggers','图4：省计算时有没有漏掉困难案例',
        '三幅图的横轴都是MLP方案，颜色与前图一致，纵轴都是百分比。左图越高越好：只统计原始早停失败而固定500次能救回的案例。中图越低越好：原本成功却仍被追加计算的比例，追加不必然是错误，但会花时间。右图表示全部案例中触发追加的比例，本身没有越高越好或越低越好的结论。成功阈值是动态EPE不超过0.2米，另附0.1/0.3米敏感性CSV。')
    selection=read(r/'validation_selection.json');config=read(r/'configs_frozen.json')
    fig,ax=plt.subplots(figsize=(10,4.2))
    for mode,marker in [('M3','o'),('M4','s')]:
        candidates=[x for x in selection['candidates'] if x['model']==mode]
        ax.scatter([x['seconds'] for x in candidates],[x['epe_dynamic'] for x in candidates],
            color=COLORS[mode],marker=marker,alpha=.6,label=mode+' candidates')
        for x in candidates:
            if x['penalty']==config[mode]['penalty'] and x['minimum']==config[mode]['minimum']:
                ax.scatter(x['seconds'],x['epe_dynamic'],s=180,facecolors='none',edgecolors='black')
                ax.annotate(f"{mode}: p={x['penalty']}, min={x['minimum']}",(x['seconds'],x['epe_dynamic']),xytext=(8,5),textcoords='offset points')
    ax.axhline(selection['reference_error']+.01,color='#78838d',linestyle='--',label='M2 + 0.01m validation guard')
    ax.scatter(selection['reference_seconds'],selection['reference_error'],marker='X',s=90,
        color=COLORS['M2'],label='M2 validation reference')
    ax.set(xlabel='Validation runtime (s)',ylabel='Validation dynamic EPE (m)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'05_validation','图5：预算参数如何确定',
        '这张图只用验证场景。横轴是实际验证耗时，纵轴是验证动态误差；紫色圆点为M3、粉色方点为M4，蓝绿色X为M2参照。每个候选点代表预先定义的参数组合，黑圈标出用于后续测试的组合。虚线是相对M2允许增加0.01米误差的验证约束；优先在满足约束的组合中选择综合目标最低者。M3全部候选不满足约束，其黑圈仅标记未达标策略的诊断对照。验证结果不保证测试结果相同。')
    micro=csvread(r/'inference_microbenchmark.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    axs[0].bar([x['mode'] for x in micro],[float(x['mean_us']) for x in micro],color=[COLORS[x['mode']] for x in micro])
    axs[0].set(ylabel='Mean CPU inference (microseconds)',title='Scaler + MLP only')
    axs[1].bar(['M0 / M3','M4'],[1219,483],color=[COLORS['M3'],COLORS['M4']]);axs[1].set(ylabel='Trainable parameters',title='Network size')
    save(fig,'06_model_cost','图6：缩小网络能省多少判断开销',
        f'左图横轴是模型，纵轴是特征已准备好时，一次标准化加MLP预测的平均微秒数，颜色与前图一致；不含特征、探测和FastNSF迭代。M0与M3权重相同，其微秒数差异不能解释为结构加速。右图为参数量：32/16隐藏层1219个，16/8为483个。本轮M0平均计算{S["M0"]["steps"]:.1f}次，M4平均{S["M4"]["steps"]:.1f}次；整帧耗时还取决于要求FastNSF继续多少次。M3/M4验证参数也独立选择，整帧差异不能全部归因于参数量。')
    diagdirs=sorted((r/'diagnostics'/'runs').glob('*_M0'))
    for n,folder in enumerate(diagdirs,1):
        met=read(folder/'metrics.json');key=met['key'];seed=met['seed']
        vehicle_id=81 if key.endswith('315966113460081000') else 52 if key.endswith('315966107460266000') else None
        epe_col=f'epe_vehicle_{vehicle_id}' if vehicle_id else 'epe_dynamic'
        epe_label=f'Vehicle {vehicle_id} EPE' if vehicle_id else 'Dynamic EPE'
        fig,axs=plt.subplots(1,3,figsize=(11,3.8))
        for mode in ['M0','M2','M3','M4']:
            f=r/'diagnostics'/'runs'/f'{key}_{seed}_{mode}'
            tr=csvread(f/'trace.csv');ds=read(f/'decisions.json')
            steps=[int(x['step']) for x in tr]
            for ax,col in zip(axs,['loss','motion',epe_col]):
                ax.plot(steps,[float(x[col]) for x in tr],color=COLORS[mode],label=mode,linewidth=1.7,alpha=.85)
                for d in ds:
                    if d['action']=='continue':ax.axvline(d['step'],color=COLORS[mode],linestyle=':',alpha=.2)
                ax.plot(steps[-1],float(tr[-1][col]),'x',color=COLORS[mode],markersize=7)
                ax.set_xlabel('Actual iteration');ax.grid(alpha=.2)
        for ax,title,y in zip(axs,['Optimization loss','Mean predicted displacement',epe_label],['Distance-field loss (m)','Displacement (m)','EPE (m)']):ax.set(title=title,ylabel=y)
        axs[0].legend(fontsize=8)
        aa=index[(key,str(seed),'A')];bb=index[(key,str(seed),'B')]
        ae,be=float(aa['epe_dynamic']),float(bb['epe_dynamic'])
        category='原本成功' if ae<=.2 else '固定500次可救回' if be<=.2 and ae-be>=.1 else '不满足可恢复失败定义'
        category_scope='帧对'
        reference=f'此帧对A全帧动态EPE为{ae:.3f}米、B为{be:.3f}米。'
        if vehicle_id:
            vo={ob['mode']:ob for ob in objects if ob['key']==key and ob['seed']==str(seed)
                and ob['instance']==str(vehicle_id) and ob['dynamic_epe']}
            av,bv=float(vo['A']['dynamic_epe']),float(vo['B']['dynamic_epe'])
            category='车辆原本成功' if av<=.2 else '车辆可恢复失败' if bv<=.2 and av-bv>=.1 else '车辆未被固定500次救回'
            category_scope='车辆'
            reference+=f'车辆{vehicle_id}的A/B动态EPE分别为{av:.3f}/{bv:.3f}米。'
        subject=f'车辆{vehicle_id}的动态EPE' if vehicle_id else '全帧动态点的EPE'
        short_category={'车辆可恢复失败':'可恢复失败','车辆未被固定500次救回':'固定500次未救回'}.get(category,category)
        case_subject=f'车辆{vehicle_id}' if vehicle_id else '测试帧对'
        save(fig,f'case_{n:02d}',f'案例{n}：{case_subject}，种子{seed}（{short_category}）',
            f'帧对索引：{key}。三幅图横轴均为实际迭代次数；左图是当前距离场损失，中图为全体输入点平均预测位移，右图为{subject}。中图与右图使用当时会导出的历史最佳距离场损失预测。橙色M0、蓝绿色M2、紫色M3、粉色M4；同色虚线表示追加决定，叉号为停止（模型要求或达到500次上限）。M0与M2重合符合预期。{reference}本图类别按{category_scope}定义，主表救回率仍按帧对定义。损失降低不保证EPE同步降低，全帧平均位移不等于某辆车位移。诊断有额外GT评分开销，不用于速度比较。')
    audit=read(r/'audit.json');complete=read(r/'formal_complete.json');models=read(r/'models.json')
    batching=next(x for x in paired if x['mode']=='M2' and x['reference']=='M1')
    # Both engineering implementations preserve outputs. Prefer the simpler M1
    # unless the additional batching gain is distinguishable in this timing data.
    best_engineering='M2' if batching['upper']<0 else 'M1'
    facts=[]
    facts.append(f"原版MLP（M0）本轮动态EPE为{S['M0']['epe_dynamic']:.3f}米，平均耗时{S['M0']['seconds']:.3f}秒；所有速度比较均使用同一轮重新测量的M0，旧报告耗时不混入对照。")
    for mode,desc in [('M1','省去承诺窗口内的完整检查'),('M2','进一步合并平移查询'),('M3','加入预算选择'),('M4','进一步缩小网络')]:
        s=S[mode];speed=1-s['seconds']/S['M0']['seconds'];direction='缩短' if speed>=0 else '增加'
        facts.append(f"{mode}：{desc}后，平均耗时{s['seconds']:.3f}秒，相对M0{direction}{abs(speed)*100:.1f}%；动态EPE为{s['epe_dynamic']:.3f}米，实际平均{s['steps']:.1f}次。")
    facts.append(f"工程优化的一致性审计：{audit['engineering_comparisons']}项方法对照通过；其中首轮全部点预测均核对，第二轮核对停止位置、动作和评分。{audit['archived_baseline_comparisons']}个M0结果还与原归档预测逐点核对通过。")
    reason='合并查询在本轮配对计时中显示出额外省时' if best_engineering=='M2' else '省去重复检查获得主要收益，而额外合并查询的增益未在本轮计时中清晰区分，优先采用更简单的M1'
    facts.append(f"优先候选为{best_engineering}：保持原版MLP预测；{reason}。M3/M4是否适合使用，应同时看动态误差、救回率及损害案例，不能仅看耗时。")
    if not config['M3']['validation_guard_passed']:
        facts.append('M3所有预设预算参数都未通过验证精度约束，因此它是未达标策略的对照结果，不作为满足精度要求的推荐方案；没有根据测试结果重新调参。')
    facts.append('数据只有一个独立测试场景，两个优化种子、两个计时重复不等于多个独立测试场景。结论属于当前数据上的机制与性能验证，不能宣称跨场景最优。')
    changes=[
        ['版本','相对前一步具体改变','是否改变计算决策'],
        ['M0','冻结原32/16 MLP、阈值和160次追加规则','原版baseline'],
        ['M1','已承诺继续期间跳过完整特征/探测，保留每20次位移历史','不改变；全测试集审计'],
        ['M2','8个候选点群的平移查询合成一次距离场查询；点、方向、尺度不变','不改变；全测试集审计'],
        ['M3','用原MLP的20/80/160步收益输出，减计算成本后选择追加预算','改变；验证集选参数'],
        ['M4','隐藏层32/16缩为16/8，重新训练；独立选择验证参数','改变；单独消融']]
    overview='小模型在FastNSF准备停止时判断是否值得追加计算、追加多少；位移仍由FastNSF优化器预测。训练复用2个训练场景、24帧对的长轨迹，共582个候选状态；验证1个场景、8帧对、197个候选状态；测试1个场景、31帧对、2个优化种子。正式运行7组、2次计时重复，共868次；精度样本为62个帧对与种子组合，同场景内并非统计独立。特征不含GT、真实实例、动态掩码或未来值；GT仅用于训练标签和评分。'
    methods='M0是原版学习式控制器，不是没有控制器的原始FastNSF。A/B仅作参考。网络、Adam状态、最低距离场损失对应的历史最佳预测、自车补偿和评分掩码均沿用。每次正式执行重新构建距离场并计入时间，再使用同一冻结距离场保证公平。各方法在同一帧对、种子与重复内打乱顺序；预热、文件加载、GT评分、预测写盘不计入正式总耗时。'
    limitations='预算标签使用各预算实际可导出的预测，保留负收益。原模型短预算输出此前主要作辅助监督，其误差可能影响M3。只有一个验证场景及一个测试场景，阈值可能过拟合；测试场景还包含此前已用于问题分析的81/52案例，不能视为从未接触过的盲测基准。训练评分取有效流、非地面与35米范围交集；验证和测试还与发布评估掩码相交，覆盖不同。更多计算不保证EPE单调改善。主表为帧对/种子等权均值，另存点数加权EPE。计时区间仅描述当前序列，未建模帧间相关性。仍需要新增测试场景验证迁移效果。'
    pages=[]
    pages.append(dict(title='FastNSF：MLP逐步优化实测报告',paragraphs=[overview,methods]+facts))
    pages.append(dict(title='每一步改了什么与实验边界',paragraphs=[
        '工程优化M1/M2与策略优化M3/M4分开评价。工程版本要求行为和预测保持一致；策略版本允许改变预算，必须报告精度代价。',
        'M1没有把所有中间观察都删除：每20次仍更新位移历史，保证下次真正决策时输入定义不变。M2不减少探测点、方向或尺度，只合并查询。',
        f"验证选择规则预先固定：动态EPE相对M2最多增加0.01米的候选优先，再最小化‘动态EPE+0.03米×耗时/M2耗时’。M3验证约束{'通过' if config['M3']['validation_guard_passed'] else '未通过'}；M4验证约束{'通过' if config['M4']['validation_guard_passed'] else '未通过'}。参数冻结后才运行测试集。",
        f"M3复用原版已经训练好的三个收益输出，不重新训练32/16权重。M4实际重新训练，耗时{next(x['training_seconds'] for x in models if x['model']=='M4'):.3f}秒；这是小网络拟合时间，不包含此前长轨迹生成、验证搜索和正式对照的成本。完整验证搜索运行208次，不能把这些实验开销算成零。",
        '阶段完整性：小网络已实际训练，M3/M4已接入真实优化循环。正式耗时来自实际执行，未用长轨迹回放耗时代替。'],table=changes))
    pages.append(dict(title='主要测量结果',paragraphs=[
        '动态EPE衡量运动点的预测误差；0.264米表示预测终点平均偏离真实终点约26.4厘米。耗时包含判断过程与FastNSF优化。P95表示95%的计时记录不超过该值。',
        '每个版本都有独立真实运行；M0/M1/M2虽然预测相同，仍重新执行优化循环测量时间。动态点指真实自车补偿位移至少0.05米的点，其余有效点计作静态；该真实分类只用于评分。'],table=[['方法','动态EPE/m','全部EPE/m','静态EPE/m','均时/s','P95/s','平均次数','救回/可恢复']]+[
            [m,f"{S[m]['epe_dynamic']:.3f}",f"{S[m]['epe_all']:.3f}",f"{S[m]['epe_static']:.3f}",f"{S[m]['seconds']:.3f}",f"{S[m]['p95']:.3f}",f"{S[m]['steps']:.1f}",f"{S[m]['rescued']}/{S[m]['recoverable']}"] for m in MODES]))
    pages.append(dict(title='逐步收益：哪一步真正省了时间',paragraphs=[
        '下表逐步比较相邻版本。耗时变化为负表示更快，动态EPE变化为正表示误差增加。“相对M0省时”是累计效果。微小的耗时差异可能包含计时波动，不能仅凭均值差认定稳定提升；逐帧配对的描述性区间见timing_uncertainty.csv。',
        f"平均完整特征检查次数从M0的{S['M0']['full_checks_mean']:.1f}次，变为M1的{S['M1']['full_checks_mean']:.1f}次、M2的{S['M2']['full_checks_mean']:.1f}次。中间位移历史仍保留，所以减少检查不等于减少FastNSF迭代。",
        f"M1/M2以更低开销执行同一套决定，并未提高判断准确性：原本成功案例被追加的比例仍为{pct(S['M0']['false_trigger_rate'])}。这一步改善计算效率，但尚未达到‘正常案例基本不追加’的理想目标。",
        '两轮分别的平均耗时：'+ '；'.join(f"第{int(rep)+1}轮M0 {next(x['seconds'] for x in perrepeat if x['repeat']==rep and x['mode']=='M0'):.3f}秒、M1 {next(x['seconds'] for x in perrepeat if x['repeat']==rep and x['mode']=='M1'):.3f}秒" for rep in ['0','1'])+'。服务器负载与计时波动可能影响绝对秒数，逐方法原始记录保留在per_repeat.csv。',
        'M4除了网络更小，还按同一规则独立选择了验证参数；若参数不同，M3→M4的整帧差异是网络与其选定策略的综合效果，不能全部归因于参数量减少。'],
        table=[['步骤','相邻版本','耗时变化/s','动态EPE变化/m','相对M0省时']]+[
            [x['mode'],x['previous']+' → '+x['mode'],f"{x['delta_seconds']:+.3f}",f"{x['delta_dynamic_epe']:+.3f}",pct(x['speedup_vs_M0'])] for x in incremental]))
    for f in figs:pages.append(dict(title=f['title'],paragraphs=[f['text']],figure=f['name']))
    conclusion=f"建议采用{best_engineering}。M1将平均耗时从{S['M0']['seconds']:.3f}秒降到{S['M1']['seconds']:.3f}秒，减少{pct(1-S['M1']['seconds']/S['M0']['seconds'])}，动态EPE保持{S['M0']['epe_dynamic']:.3f}米；P95从{S['M0']['p95']:.3f}降到{S['M1']['p95']:.3f}秒。M2未显示清晰额外收益，保留为可选实现。"
    small_result=f"M4虽将动态EPE降到{S['M4']['epe_dynamic']:.3f}米，但平均耗时增至{S['M4']['seconds']:.3f}秒，不能作为本轮的加速方案。固定500次B在本轮误差{S['B']['epe_dynamic']:.3f}米、耗时{S['B']['seconds']:.3f}秒，提供更合适的长计算参照。"
    pages.append(dict(title='结论、失败情况与复现',paragraphs=[conclusion,small_result]+facts[-2:]+[
        f"M3相对M0出现动态EPE增加超过0.02米的组合有{S['M3']['damaged_vs_M0']}个，M4有{S['M4']['damaged_vs_M0']}个；完整清单见outcomes.csv。M3救回{S['M3']['rescued']}/{S['M3']['recoverable']}，M4救回{S['M4']['rescued']}/{S['M4']['recoverable']}。",
        limitations,
        '复现顺序：运行run.sh生成训练、一致性、验证、测试和诊断结果；运行audit_results.py检查全部产物；运行make_report.py生成本报告。所有命令和依赖见README。预测为自车补偿后的residual_flow，source_indices对应原H5点序；不是完整原始点云上的绝对位移。',
        '本轮不自动推送或合并main。报告、逐帧/逐物体CSV、预测、日志、模型、参数及源代码均有本地交付和服务器副本。']))
    # Self-contained HTML, with identical prose and tables as PDF.
    sections=[]
    for page in pages:
        content='<h1>'+html.escape(page['title'])+'</h1>'+''.join('<p>'+html.escape(p)+'</p>' for p in page['paragraphs'])
        if 'table' in page:
            content+='<table>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in page['table'])+'</table>'
        if 'figure' in page:
            data=base64.b64encode((o/(page['figure']+'.png')).read_bytes()).decode()
            content+=f'<img src="data:image/png;base64,{data}"/>'
        sections.append('<section>'+content+'</section>')
    (o/'MLP优化实验报告.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MLP优化实测</title><style>body{font-family:"Microsoft YaHei",sans-serif;background:#eef2f5;color:#233645;margin:0}section{background:white;max-width:1100px;margin:22px auto;padding:32px;break-after:page}h1{font-size:26px}p{line-height:1.8}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td{border:1px solid #c7d0d9;padding:9px}tr:first-child{background:#e4edf3;font-weight:bold}@media print{body{background:white}section{margin:0;padding:15px}}</style>'+''.join(sections)+'</html>',encoding='utf-8')
    pdfmetrics.registerFont(TTFont('Chinese',a.font,subfontIndex=0))
    W,H=landscape(A4);title=ParagraphStyle('title',fontName='Chinese',fontSize=21,leading=28,textColor=colors.HexColor('#233645'),spaceAfter=13)
    body=ParagraphStyle('body',fontName='Chinese',fontSize=10.2,leading=17,spaceAfter=9,wordWrap='CJK')
    cell=ParagraphStyle('cell',fontName='Chinese',fontSize=9,leading=14,wordWrap='CJK')
    story=[]
    for page in pages:
        story.append(Paragraph(html.escape(page['title']),title))
        if 'figure' in page:
            # Fit image above its explanation for a readable single-page figure.
            from PIL import Image as PILImage
            fp=o/(page['figure']+'.png');im=PILImage.open(fp);w,h=im.size
            ww=min(W-70,710);hh=ww*h/w
            if hh>300:ww*=300/hh;hh=300
            story.append(Image(str(fp),width=ww,height=hh));story.append(Spacer(1,12))
        for p in page['paragraphs']:story.append(Paragraph(html.escape(p),body))
        if 'table' in page:
            table=page['table'];n=len(table[0]);widths=([45,480,220] if n==3 else [75,145,155,180,190] if n==5 else [40,95,95,95,85,85,90,140])
            scale=(W-70)/sum(widths);widths=[v*scale for v in widths]
            tab=Table([[Paragraph(html.escape(str(c)),cell) for c in row] for row in table],colWidths=widths,repeatRows=1)
            tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4edf3')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#bac9d3')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
            story.append(tab)
        story.append(PageBreak())
    def footer(canvas,doc):
        canvas.setFont('Chinese',8);canvas.setFillColor(colors.HexColor('#607584'))
        canvas.drawString(35,18,'FastNSF MLP优化 | 2026-12-10 | 实际运行结果')
        canvas.drawRightString(W-35,18,str(doc.page))
    doc=SimpleDocTemplate(str(o/'MLP优化实验报告.pdf'),pagesize=(W,H),leftMargin=35,rightMargin=35,topMargin=28,bottomMargin=32)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    (o/'report_metadata.json').write_text(json.dumps(dict(pages=len(pages),figures=len(figs),summary=summary,conclusions=facts),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(summary=summary,figures=len(figs),pages=len(pages)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
