"""Charts and Chinese report from COMPLETED real measurements only."""
import argparse
import base64
import html
import json
import re
from pathlib import Path
import numpy as np
from core import failure_flags, finite_mean
from experiment import read, dump, csvout

COLORS=dict(A='#6b7280',M1='#2563eb',FULL='#d97706',CF='#059669')
NAMES=dict(A='原始 FastNSF',M1='M1',FULL='全点算满预算',CF='先少点、后全点')


def records(root,stage):
    return [read(p) for p in sorted((root/stage).glob('*/metrics.json'))]


def plot_validation(plt,frozen,save):
    candidates=frozen['validation_candidates']
    fig,ax=plt.subplots(figsize=(9,4))
    values=[r['epe_dynamic'] for r in candidates]
    colors=['#059669' if r['config']==frozen['config'] else '#94a3b8' for r in candidates]
    ax.bar(np.arange(len(candidates)),values,color=colors)
    for i,value in enumerate(values):ax.text(i,value+.008,f'{value:.4f}',ha='center',fontsize=10)
    ax.set_xticks(np.arange(len(candidates)),[f"{r['config']['points']}点\n前{r['config']['fraction']:.0%}预算用少点" for r in candidates])
    ax.set(ylabel='验证集动态 EPE（米）',ylim=(0,max(values)*1.18),title='仅用验证集选择采样规模与阶段比例')
    ax.grid(axis='y',alpha=.2)
    save(fig,'07_validation','横轴是四种少点参数，纵轴是8个验证帧对、2个初始化种子、3档时间预算合并后的平均动态误差，越低越好。绿色是选中的8192点、前25%剩余预算用少点。几个均值差距较小，不能据此宣称跨场景稳定最优。测试集没有参与选参数，正式测试阶段保持参数冻结。')


def build(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname=str(args.font))
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'svg.fonttype':'path'})
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(args.font))
    root=args.out
    actual=records(root,'evaluate')
    refs=records(root,'references')
    inv=read(root/'data_inventory.json')
    protocol=read(Path(__file__).with_name('protocol.json'))
    expected=inv['expected_scale']
    if len(actual)!=expected['formal_timed_runs'] or len(refs)!=expected['reference_runs']:
        raise RuntimeError(f'Incomplete real experiments: {len(actual)}/{expected["formal_timed_runs"]} formal, '
                           f'{len(refs)}/{expected["reference_runs"]} reference; no synthetic chart created')
    audit=read(root/'equivalence_audit.json')
    if not audit or not all(r['passed'] for r in audit):
        raise RuntimeError('Missing or failed baseline equivalence audit')
    report=root/'report'
    report.mkdir(exist_ok=True)
    lookup={(r['key'],r['seed'],r['method']):r for r in refs}
    reference_summary=[]
    for method in ['A','M1','B']:
        g=[r for r in refs if r['method']==method]
        eligible=[r for r in g if r['epe_dynamic'] is not None]
        flags=[failure_flags(lookup[r['key'],r['seed'],'A']['epe_dynamic'],
                            lookup[r['key'],r['seed'],'B']['epe_dynamic'],r['epe_dynamic']) for r in eligible]
        denominator=sum(r['recoverable'] for r in flags)
        reference_summary.append(dict(method=method,runs=len(g),
            mean_seconds=finite_mean(r['total_seconds'] for r in g),
            p95_seconds=float(np.quantile([r['total_seconds'] for r in g],.95)),
            steps_mean=finite_mean(r['steps'] for r in g),
            epe_dynamic=finite_mean(r['epe_dynamic'] for r in g),
            epe_all=finite_mean(r['epe_all'] for r in g),
            epe_static=finite_mean(r['epe_static'] for r in g),
            rescue_rate=sum(r['rescued'] for r in flags)/denominator if denominator else None,
            rescued=sum(r['rescued'] for r in flags),recoverable=denominator))
    csvout(report/'reference_summary.csv',reference_summary)
    for r in actual:
        decisions=read(root/'evaluate'/r['run_id']/'decisions.json')
        r['continuation_triggered']=bool(r['method']=='M1' and any(d['action']=='continue' for d in decisions))
        a=lookup[r['key'],r['seed'],'A']['epe_dynamic']
        b=lookup[r['key'],r['seed'],'B']['epe_dynamic']
        if None not in [a,b,r['epe_dynamic']]:
            r.update(failure_flags(a,b,r['epe_dynamic']))
            original=lookup[r['key'],r['seed'],'A']
            r['extra_iterations_on_success']=bool(r['original_success'] and r['steps']>original['steps'])
            r['more_time']=bool(r['total_seconds']>original['total_seconds']+max(.02,.05*original['total_seconds']))
            r['extra_on_success']=bool(r['original_success'] and r['more_time'])
        else:
            for k in ['recoverable','rescued','original_success','damaged','extra_on_success','more_time','extra_iterations_on_success']:
                r[k]=False
    groups={(m,b):[r for r in actual if r['method']==m and r['budget']==b]
            for m in protocol['methods'] for b in protocol['budgets_seconds']}
    summary=[]
    for (m,b),group in groups.items():
        times=[r['total_seconds'] for r in group]
        recoverable=sum(r['recoverable'] for r in group)
        normal=sum(r['original_success'] for r in group)
        rec=dict(method=m,budget=b,runs=len(group),
            mean_seconds=float(np.mean(times)),p50_seconds=float(np.median(times)),
            p95_seconds=float(np.quantile(times,.95)),
            max_overshoot_seconds=max(r['overshoot_seconds'] for r in group),
            overshoot_fraction=finite_mean(r['overshoot_seconds']>.001 for r in group),
            steps_mean=finite_mean(r['steps'] for r in group),
            coarse_steps_mean=finite_mean(r['coarse_evals'] for r in group),
            recoverable_evaluations=recoverable,rescued_evaluations=sum(r['rescued'] for r in group),
            rescue_rate=sum(r['rescued'] for r in group)/recoverable if recoverable else None,
            normal_evaluations=normal,normal_extra_fraction=
                sum(r['extra_on_success'] for r in group)/normal if normal else None,
            normal_extra_iterations_fraction=sum(r['extra_iterations_on_success'] for r in group)/normal if normal else None,
            continuation_trigger_rate=finite_mean(r['continuation_triggered'] for r in group) if m=='M1' else None,
            normal_continuation_trigger_rate=sum(r['original_success'] and r['continuation_triggered'] for r in group)/normal if normal and m=='M1' else None,
            damage_fraction=finite_mean(r['damaged'] for r in group),
            extra_time_damage_fraction=finite_mean(r['damaged'] for r in group if r['more_time']),
            recoverable_unique_pair_seeds=len({(r['key'],r['seed']) for r in group if r['recoverable']}))
        for target in ['all','dynamic','static']:
            rec['epe_'+target]=finite_mean(r['epe_'+target] for r in group)
            def count(r):
                return r['points'] if target=='all' else r['dynamic_points'] if target=='dynamic' else r['points']-r['dynamic_points']
            eligible=[r for r in group if r['epe_'+target] is not None and count(r)>0]
            rec['point_weighted_epe_'+target]=sum(r['epe_'+target]*count(r) for r in eligible)/sum(map(count,eligible)) if eligible else None
        for name in ['setup_seconds','sample_seconds','coarse_seconds_exclusive','dense_seconds_exclusive',
                     'extra_full_check_seconds','controller_seconds']:
            rec[name]=finite_mean(r[name] for r in group)
        # Different repeats/seeds are descriptive ranges, not cross-scene CIs.
        for label in ['seed','repeat']:
            means=[finite_mean(r['epe_dynamic'] for r in group if r[label]==v) for v in sorted({r[label] for r in group})]
            rec[label+'_dynamic_range']=max(means)-min(means)
        summary.append(rec)
    csvout(report/'summary.csv',summary)
    csvout(report/'per_frame.csv',[dict(r,config=json.dumps(r['config']),sampling=json.dumps(r['sampling'])) for r in actual])
    objects=[]
    import csv
    for r in actual:
        f=root/'evaluate'/r['run_id']/'objects.csv'
        if f.exists():
            with f.open(encoding='utf-8-sig') as stream:
                objects.extend(dict(o,key=r['key'],seed=r['seed'],method=r['method'],budget=r['budget'],repeat=r['repeat'])
                               for o in csv.DictReader(stream))
    csvout(report/'per_object.csv',objects)
    sensitivity=[]
    for success in [.15,.2,.25]:
        for gain in [.05,.1,.15]:
            for (m,b),group in groups.items():
                flags=[failure_flags(lookup[r['key'],r['seed'],'A']['epe_dynamic'],
                       lookup[r['key'],r['seed'],'B']['epe_dynamic'],r['epe_dynamic'],success,gain)
                       for r in group if None not in [lookup[r['key'],r['seed'],'A']['epe_dynamic'],
                       lookup[r['key'],r['seed'],'B']['epe_dynamic'],r['epe_dynamic']]]
                denom=sum(f['recoverable'] for f in flags)
                sensitivity.append(dict(method=m,budget=b,success_threshold=success,gain_threshold=gain,
                    denominator=denom,rescued=sum(f['rescued'] for f in flags),
                    rescue_rate=sum(f['rescued'] for f in flags)/denom if denom else None))
    csvout(report/'threshold_sensitivity.csv',sensitivity)
    figures=[]
    one={r['method']:r for r in summary if r['budget']==1.}
    def percent(value):return '无样本' if value is None else f'{100*value:.1f}%'
    cf_runs=groups['CF',1.]
    full_runs=groups['FULL',1.]
    costs=dict(sample=finite_mean(r['sample_seconds'] for r in cf_runs),
        source_points=finite_mean(r['source_points'] for r in cf_runs),
        coarse_per_step=finite_mean(r['coarse_seconds_exclusive']/r['coarse_evals'] for r in cf_runs if r['coarse_evals']),
        full_per_step=finite_mean(r['dense_seconds_exclusive']/r['dense_evals'] for r in full_runs))
    dump(report/'cost_analysis.json',costs)
    obs={
        '01_accuracy_time':f"本轮1秒上限下，CF为{one['CF']['epe_dynamic']:.3f}米/{one['CF']['mean_seconds']:.3f}秒，M1为{one['M1']['epe_dynamic']:.3f}米/{one['M1']['mean_seconds']:.3f}秒，全点持续优化为{one['FULL']['epe_dynamic']:.3f}米/{one['FULL']['mean_seconds']:.3f}秒。CF没有在该档同时取得更低误差和更短耗时。",
        '02_rescue_extra':f"1秒上限下，CF救回率为{percent(one['CF']['rescue_rate'])}，M1为{percent(one['M1']['rescue_rate'])}，全点持续优化为{percent(one['FULL']['rescue_rate'])}。这些分母包含重复运行，不能当作同等数量的独立物体。0.8秒档CF有局部救回收益，需与该档整体误差同时判断。",
        '03_iterations':f"1秒档CF平均优化{one['CF']['steps_mean']:.1f}轮，全点持续优化{one['FULL']['steps_mean']:.1f}轮。本轮少点方案并没有换来更多总轮数。额外的全点检查单独计时，不计为一次优化轮次。",
        '04_all_dynamic_static':f"1秒档CF的全点/动态/静态EPE分别为{one['CF']['epe_all']:.3f}/{one['CF']['epe_dynamic']:.3f}/{one['CF']['epe_static']:.3f}米。全点平均不能代替动态物体指标。",
        '05_time_breakdown':f"1秒档CF平均选点耗时{1000*costs['sample']:.1f}毫秒；少点轮次约{1000*costs['coarse_per_step']:.2f}毫秒，全点对照轮次约{1000*costs['full_per_step']:.2f}毫秒。每轮节省较小，加上选点开销后，没有形成整体加速；这些计时不能单独证明瓶颈在CPU。",
        '06_damage':f"1秒档相比未限时原始输出，CF退步超过2厘米的运行比例为{percent(one['CF']['damage_fraction'])}，M1为{percent(one['M1']['damage_fraction'])}。",
    }

    def save(fig,stem,caption):
        fig.tight_layout()
        fig.savefig(report/(stem+'.png'),dpi=160,bbox_inches='tight')
        fig.savefig(report/(stem+'.svg'),bbox_inches='tight')
        plt.close(fig)
        figures.append(dict(stem=stem,caption=caption+' '+obs.get(stem,'')))

    fig,ax=plt.subplots(figsize=(9,5))
    budget_markers={.5:'o',.8:'^',1.:'s'}
    for m in protocol['methods']:
        rows=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
        ax.plot([r['mean_seconds'] for r in rows],[r['epe_dynamic'] for r in rows],'-',label=NAMES[m],color=COLORS[m])
        for r in rows:
            ax.scatter(r['mean_seconds'],r['epe_dynamic'],marker=budget_markers[r['budget']],color=COLORS[m],s=40)
    ax.set(xlabel='实际平均总耗时（秒，越小越快）',ylabel='动态点 EPE（米，越小越准）',title='相同预算上限下的实测速度与误差')
    from matplotlib.lines import Line2D
    handles,labels=ax.get_legend_handles_labels()
    for b,marker in budget_markers.items():
        handles.append(Line2D([],[],color='black',marker=marker,linestyle='None'));labels.append(f'{b:g}秒目标上限')
    ax.legend(handles,labels,fontsize=9);ax.grid(alpha=.2)
    save(fig,'01_accuracy_time','横轴是实际花费的时间，纵轴是预测位移与真实位移的平均距离。灰色是原始方法，蓝色是M1，橙色全程用全部点，绿色先少点再全点。圆点、三角、方块分别对应0.5、0.8、1秒目标上限。越靠左下越好。提前停止的策略可以用不完预算。只有实际耗时接近的点才能直接讨论等时优劣，不能把相同上限称为完全相同耗时。')
    fig,axs=plt.subplots(2,1,figsize=(9,7))
    for m in protocol['methods']:
        rows=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
        for ax,field in zip(axs,['rescue_rate','normal_extra_fraction']):
            ax.plot([r['budget'] for r in rows],[np.nan if r[field] is None else 100*r[field] for r in rows],'-o',label=NAMES[m],color=COLORS[m])
    for ax in axs:
        ax.set(xlabel='时间上限（秒）',ylabel='比例（%）',ylim=(-2,102));ax.grid(alpha=.2)
    axs[0].set_title('可恢复失败的救回率');axs[1].set_title('原本成功、却花了更多时间的比例');axs[0].legend(fontsize=8)
    save(fig,'02_rescue_extra','上图只统计“原始方法失败、固定500次确实能修好”的帧对，再看当前策略修好了多少。固定500次也修不好的案例不算漏救，不能据此说它永远无法修好。下图看原本成功的帧对有多少多花了时间：超过原始耗时的5%，且至少多20毫秒，才计入。它包含判断开销和计时波动，并非分类误触发率；真正的M1追加触发率另存CSV。比例按帧对、初始化种子和计时重复统计，不等于车辆检测准确率。')
    fig,axs=plt.subplots(3,1,figsize=(9,9))
    for ax,b in zip(axs,protocol['budgets_seconds']):
        ax.boxplot([[r['steps'] for r in groups[m,b]] for m in protocol['methods']],tick_labels=protocol['methods'])
        ax.set(title=f'{b}秒上限',ylabel='实际优化前向次数');ax.grid(axis='y',alpha=.2)
    save(fig,'03_iterations','横轴是四种方法，纵轴是实际算了多少次。箱中橙线是中位数，箱体覆盖中间一半样本，圆点是偏离主体较远的样本。绿色方法前期每次只处理少量点，因此它的次数多不等于更慢；必须结合图1。前向次数和Adam更新次数分开保存在CSV中。')
    fig,axs=plt.subplots(3,1,figsize=(9,9))
    for ax,target,title in zip(axs,['all','dynamic','static'],['全部有效点','动态点','静态点']):
        for m in protocol['methods']:
            rows=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
            ax.plot([r['budget'] for r in rows],[r['epe_'+target] for r in rows],'-o',label=NAMES[m],color=COLORS[m])
        ax.set(title=title,xlabel='时间上限（秒）',ylabel='EPE（米）');ax.grid(alpha=.2)
    axs[0].legend(fontsize=7)
    save(fig,'04_all_dynamic_static','从上到下分别看所有有效点、动态点和静态点。每个帧对先单独算平均误差，再对帧对、初始化种子和计时重复取平均。各图纵轴刻度不同；静态点多，可能掩盖车辆运动错误，因此不能只看第一幅。逐点加权结果也在CSV中，不能与逐帧平均混为一谈。')
    fig,ax=plt.subplots(figsize=(9,5))
    categories=['setup_seconds','sample_seconds','coarse_seconds_exclusive','dense_seconds_exclusive','extra_full_check_seconds','controller_seconds']
    category_names=['初始化与距离场','选少量点','少点优化','全点优化','额外全点检查','M1判断']
    bottoms=np.zeros(len(summary))
    for key,label in zip(categories,category_names):
        y=np.array([r[key] for r in summary]);ax.bar(np.arange(len(summary)),y,bottom=bottoms,label=label);bottoms+=y
    residual=np.array([r['mean_seconds'] for r in summary])-bottoms
    ax.bar(np.arange(len(summary)),np.maximum(0,residual),bottom=bottoms,label='导出及其他')
    ax.set_xticks(np.arange(len(summary)),[f"{r['method']}\n{r['budget']}秒" for r in summary])
    ax.set(ylabel='平均耗时（秒）',title='时间花在哪里');ax.legend(fontsize=9,ncol=3)
    save(fig,'05_time_breakdown','每根柱子是一个方法和一个时间上限，颜色表示不同耗时组成，与其他图的方法颜色含义不同，以本图图例为准。选点与检查都算成本，不能只报告优化循环速度。CF若仍慢，要看节省的优化时间是否被选点或额外检查抵消。细分类别存在少量计时误差，以总耗时为准。')
    fig,ax=plt.subplots(figsize=(9,4))
    for m in protocol['methods']:
        rows=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
        ax.plot([r['budget'] for r in rows],[100*r['damage_fraction'] for r in rows],'-o',label=NAMES[m],color=COLORS[m])
    ax.set(xlabel='时间上限（秒）',ylabel='误差比原始方法增加超过2厘米的比例（%）',title='相对原始完整输出的退步比例');ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'06_damage','横轴是时间上限，纵轴是相比未限时原始方法，动态误差反而多了超过2厘米的帧对比例。限时截断、采样改变和后期优化都可能造成差异，不能把所有退步都归咎于多迭代。优化依据的是几何距离场损失，所以损失下降也不保证EPE下降。额外耗时样本中的退步比例另存CSV。')
    plot_validation(plt,read(root/'frozen.json'),save)
    fig,ax=plt.subplots(figsize=(9,5))
    ref_names={'A':'未限时原始早停','M1':'未限时完整M1','B':'固定500次参照'}
    for r in reference_summary:
        color=COLORS.get(r['method'],'#9333ea')
        ax.scatter(r['mean_seconds'],r['epe_dynamic'],s=90,color=color,marker='D')
        ax.annotate(ref_names[r['method']],(r['mean_seconds'],r['epe_dynamic']),xytext=(8,8),textcoords='offset points',fontsize=9)
    for m in ['CF','M1']:
        rows=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
        ax.plot([r['mean_seconds'] for r in rows],[r['epe_dynamic'] for r in rows],'-o',label=NAMES[m]+'限时运行',color=COLORS[m])
    full_m1=next(r for r in reference_summary if r['method']=='M1')
    ax.axhline(full_m1['epe_dynamic'],color=COLORS['M1'],linestyle='--',alpha=.5,label='完整M1的误差水平')
    ax.set(xlabel='本轮实际平均总耗时（秒）',ylabel='动态 EPE（米）',title='少花时间之后，是否仍保持完整M1的精度？')
    ax.set_xlim(0,max(r['mean_seconds'] for r in reference_summary)*1.3)
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,'08_unlimited_reference','菱形是本轮同一计时框架下重跑的未限时参照，圆点曲线是限时运行。蓝色水平虚线标出完整M1的误差水平。某个方案只有同时更靠左、误差又不高于这条线，才支持“保持该平均精度而更快”；只看时间下降会忽略精度损失。这里的参考耗时也包含统一框架的同步监控，不能直接与旧服务器秒数混用。')
    figures[-1]['caption']+=f" 完整M1为{full_m1['epe_dynamic']:.3f}米、{full_m1['mean_seconds']:.3f}秒；1秒档CF为{one['CF']['epe_dynamic']:.3f}米、{one['CF']['mean_seconds']:.3f}秒，因此不能称为保留完整M1精度的加速。"
    fig,axs=plt.subplots(2,1,figsize=(9,7))
    for m in protocol['methods']:
        group=sorted([r for r in summary if r['method']==m],key=lambda r:r['budget'])
        axs[0].plot([r['budget'] for r in group],[1000*r['max_overshoot_seconds'] for r in group],'-o',color=COLORS[m],label=NAMES[m])
        axs[1].plot([r['budget'] for r in group],[100*r['overshoot_fraction'] for r in group],'-o',color=COLORS[m],label=NAMES[m])
    axs[0].set(ylabel='最大超时（毫秒）',xlabel='目标时间上限（秒）',title='预算是否真正守住？')
    axs[1].set(ylabel='超时超过1毫秒的比例（%）',xlabel='目标时间上限（秒）',title='发生了多少超时？')
    for ax in axs:ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    save(fig,'09_budget_compliance','横轴是目标上限。上图看最严重的一次超时，下图看超时超过1毫秒的运行比例。M1的一次完整特征与平移检查无法被当前代码中途打断，部分运行越过上限；本轮M1最大超时约0.10秒。因此这是相同目标上限的实际执行比较，不能宣称所有帧都严格等时。CF与FULL没有观测到超时，且实际均时接近，是判断少点操作本身效果的主要对照。')
    replay=read(root/'replay_audit.json') if (root/'replay_audit.json').exists() else None
    expected_replays=len(read(root/'case_manifest.json')['cases'])*len(protocol['methods'])
    use_replay=bool(replay and replay['all_passed'] and len(replay['comparisons'])==expected_replays)
    trace_stage='case_replays' if use_replay else 'diagnose'
    diag=records(root,trace_stage)
    for key in sorted({r['key'] for r in diag}):
        group=[r for r in diag if r['key']==key and r['seed']==protocol['seeds'][0]]
        fig,axs=plt.subplots(3,1,figsize=(9,9),sharex=True)
        for r in group:
            folder=root/trace_stage/r['run_id']
            f=folder/'trace.csv'
            if not f.exists():
                continue
            with f.open(encoding='utf-8-sig') as stream:
                tr=list(csv.DictReader(stream))
            for ax,col in zip(axs,['full_best_loss','predicted_motion','epe_dynamic']):
                points=[(int(t['step']),float(t[col])) for t in tr if t[col] not in ['',None]]
                if points:
                    x,y=zip(*points);ax.plot(x,y,label=NAMES[r['method']],color=COLORS[r['method']])
                ax.axvline(r['steps'],color=COLORS[r['method']],linestyle=':',alpha=.6)
                if r['phase_boundary']:
                    ax.axvline(r['phase_boundary'],color=COLORS[r['method']],linestyle='--',alpha=.4)
                for d in read(folder/'decisions.json'):
                    if d['action']=='continue':
                        ax.axvline(d['step'],color=COLORS[r['method']],alpha=.15)
        refa=lookup[key,protocol['seeds'][0],'A']['epe_dynamic']
        refb=lookup[key,protocol['seeds'][0],'B']['epe_dynamic']
        category='原始方法成功' if refa<=.2 else 'B500可修复的失败' if failure_flags(refa,refb,refb)['recoverable'] else 'B500仍未修复的失败'
        axs[0].set(ylabel='已观察全点最小损失',title=f'{category}：{key}')
        axs[1].set_ylabel('预测位移均值（米）');axs[2].set(ylabel='动态 EPE（米）',xlabel='实际优化前向次数')
        axs[0].legend(fontsize=8)
        for ax in axs:ax.grid(alpha=.2)
        outcomes='；'.join(f"{NAMES[r['method']]} {r['epe_dynamic']:.3f}米" for r in group)
        trace_note=(f'按正式运行记录的轮数与阶段切换重建曲线，{expected_replays}组终点均与正式预测逐点完全一致。GT仅事后评分，重放耗时不作为正式耗时。' if use_replay else '独立诊断有快照开销，不替代正式计时，GT仅事后评分。')
        trace_label='正式步骤重建' if use_replay else '独立诊断'
        save(fig,'case_'+key,'上下三图分别看全点几何损失、整帧预测位移大小和动态点真实位移误差。横轴是优化前向次数；颜色含义与图1相同。竖虚线标少点转全点，竖点线标最终停止，浅色竖线标M1决定追加。'+trace_note+'整帧位移均值可能被大量静态点稀释，单车情况需结合车辆图。'+f' 此{trace_label}的最终动态EPE：{outcomes}。')
    if args.data:
        import h5py
        endpoints={r['key']:r for r in read(root/'split_resolved.json')}
        known=[('315966113460081000',81),('315966107460266000',52)]
        for stamp,instance in known:
            key=next((k for k,r in endpoints.items() if r['a']==stamp),None)
            if key is None:continue
            row=endpoints[key]
            selected=[r for r in actual if r['key']==key and r['budget']==1. and
                      r['seed']==protocol['seeds'][0] and r['repeat']==0]
            if len(selected)!=4:continue
            with h5py.File(args.data/(row['scene']+'.h5')) as h:
                s,t=h[row['a']],h[row['b']]
                x=s['lidar'][:,:3].astype('float32');eg=s['ego_motion'][:].astype('float32')
                gt=s['flow'][:,:3].astype('float32');ids=s['flow_instance_id'][:].ravel()
                valid=s['flow_is_valid'][:].ravel().astype(bool)
                if 'eval_mask' in s:valid &= s['eval_mask'][:].ravel().astype(bool)
                q=t['lidar'][:,:3].astype('float32');ground=t['ground_mask'][:].ravel().astype(bool)
            flows={}
            for r in selected:
                with np.load(root/'evaluate'/r['run_id']/'prediction.npz') as archive:
                    flows[r['method']]=archive['residual_flow']
                    indices=archive['source_indices']
            p=x[indices]@eg[:3,:3].T+eg[:3,3]
            residual=gt[indices]-(p-x[indices])
            mask=(ids[indices]==instance)&valid[indices]&np.isfinite(residual).all(1)
            mask &= np.linalg.norm(x[indices,:2],axis=1)<=35
            if not mask.any():continue
            start=p[mask];truth=residual[mask]
            all_xy=np.concatenate([start[:,:2],(start+truth)[:,:2]]+
                                  [(start+f[mask])[:,:2] for f in flows.values()])
            low=all_xy.min(0)-.7;high=all_xy.max(0)+.7
            target_mask=(~ground)&np.isfinite(q).all(1)&((q[:,:2]>=low)&(q[:,:2]<=high)).all(1)&(q[:,2]>=-3)&(q[:,2]<=3)
            target=q[target_mask]
            if len(target)>2500:target=target[np.linspace(0,len(target)-1,2500).astype(int)]
            arrow=np.linspace(0,len(start)-1,min(40,len(start))).astype(int)
            fig,axs=plt.subplots(2,2,figsize=(9,6.2))
            for ax,m in zip(axs.ravel(),protocol['methods']):
                flow=flows[m][mask]
                record=next(r for r in selected if r['method']==m)
                vehicle=next((o for o in objects if o['key']==key and o['method']==m and
                    int(o['seed'])==protocol['seeds'][0] and float(o['budget'])==1. and int(o['repeat'])==0 and
                    int(o['instance'])==instance),None)
                epe='不适用' if not vehicle or vehicle['dynamic_epe']=='' else f"{float(vehicle['dynamic_epe']):.3f}米"
                ax.scatter(target[:,0],target[:,1],s=3,c='#bcc3cc',alpha=.5,label='下一帧点云')
                ax.scatter(start[:,0],start[:,1],s=5,c='#2563eb',alpha=.6,label='当前车身点')
                ax.quiver(start[arrow,0],start[arrow,1],truth[arrow,0],truth[arrow,1],
                          angles='xy',scale_units='xy',scale=1,color='#16a34a',alpha=.6,width=.003,label='真实移动')
                ax.quiver(start[arrow,0],start[arrow,1],flow[arrow,0],flow[arrow,1],
                          angles='xy',scale_units='xy',scale=1,color='#dc2626',alpha=.8,width=.002,label='预测移动')
                ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),xlabel='水平x（米）',ylabel='水平y（米）',
                       title=f'{NAMES[m]} | 车辆EPE {epe} | 耗时{record["total_seconds"]:.3f}秒')
                ax.set_aspect('equal');ax.grid(alpha=.2)
                ax.text(.02,.02,f'预测位移均值{np.linalg.norm(flow,axis=1).mean():.2f}米\n真实位移均值{np.linalg.norm(truth,axis=1).mean():.2f}米',
                        transform=ax.transAxes,fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
            axs[0,0].legend(fontsize=8,loc='upper right')
            fig.suptitle(f'车辆{instance}：1秒预算的正式预测（初始化种子{protocol["seeds"][0]}，第一次计时）',fontsize=14)
            save(fig,f'vehicle_{instance}_prediction','四幅图使用相同坐标范围。蓝点是当前车身，灰点是下一帧点云，绿箭头是真实移动，红箭头是预测移动。红绿箭头越接近，运动越准确；红箭头很短表示预测接近不动。图中只画水平移动，标题EPE使用完整三维误差。这里用真实实例标签仅为事后画图，算法选点和判断均不使用车辆标签。单车表现不能代替整帧或整个测试集的结论。')
    titles={'01_accuracy_time':'相同目标预算的误差与耗时','02_rescue_extra':'失败救回与成功案例额外耗时',
        '03_iterations':'实际优化轮数分布','04_all_dynamic_static':'全点、动态点与静态点误差',
        '05_time_breakdown':'时间花在哪里','06_damage':'相对原始完整输出的退步',
        '07_validation':'只用验证集选参数','08_unlimited_reference':'是否保留完整M1的精度',
        '09_budget_compliance':'实际超时检查','vehicle_81_prediction':'车辆81：真实与预测移动',
        'vehicle_52_prediction':'车辆52：真实与预测移动'}
    for i,f in enumerate(figures,1):
        label=titles.get(f['stem'])
        if f['stem'].startswith('case_'):
            key=f['stem'][5:];a=lookup[key,protocol['seeds'][0],'A']['epe_dynamic'];b=lookup[key,protocol['seeds'][0],'B']['epe_dynamic']
            label='原始成功案例的优化轨迹' if a<=.2 else '可恢复失败的优化轨迹' if failure_flags(a,b,b)['recoverable'] else '500次仍未修复案例的轨迹'
            f['caption']+=' 曲线表示当时可导出的最佳全点结果；少点阶段可能较少更新全点检查，所以台阶不表示网络没有更新。部分方法曲线重合。案例统一展示42069种子，不能代表另一个种子必然相同。'
        if f['stem']=='vehicle_52_prediction':
            f['caption']+=' 本轮这个种子下，原始方法已正确估计车辆52；这张图不能当作本轮对车辆52失败的救回证据。单车成功与整帧动态平均成功是两种统计范围。'
        f['title']=f'图{i}：'+(label or f['stem'])
    dump(report/'figure_captions.json',figures)
    make_documents(args,summary,figures,lookup,reference_summary,costs)
    print(f'Created {len(figures)} figures and measured Chinese report: {report}',flush=True)


def make_documents(args,summary,figures,lookup,reference_summary,costs):
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    report=args.out/'report'
    frozen=read(args.out/'frozen.json')
    env=read(args.out/'environment.json')
    counts=read(args.out/'data_inventory.json')['expected_scale']
    budgets=sorted({r['budget'] for r in summary})
    get=lambda method,budget:next(r for r in summary if r['method']==method and r['budget']==budget)
    worse_all=all(get('CF',b)['epe_dynamic']>get('FULL',b)['epe_dynamic'] for b in budgets)
    headline=('本轮结论：未获得可替代M1的整体加速。三个目标预算下，CF的平均动态误差都高于实际用时接近的全点持续优化。'
              if worse_all else '本轮结果需要按预算和指标分别判断，不能仅凭更短运行时间宣称同精度加速。')
    intro=[
        headline+'局部预算下CF救回了部分额外失败，但不宜只凭救回率单项推荐。',
        '本轮只改变FastNSF每次优化处理的源点数量：前期选取部分点，后期恢复全部点；目标帧的距离场保留完整目标点集，网络结构与Adam状态贯穿两个阶段。最终输出覆盖全部统一预处理后的源点，并保留它们在原始点云中的索引。',
        'A保留原始早停，M1保留已训练判断模型并省去承诺窗口中的重复完整检查，FULL全程用全部点算到预算边界，CF先少点再全点。CF本身不包含M1的可疑判断；FULL用于判断CF收益是否来自少点优化，而不只是多算了时间。',
        '步骤一：按空间小格抽取部分点，并按原始点数加权，尽量保持原来的平均损失目标。步骤二：先算一次全点结果和更新，保证有完整输出，再用少量点更新同一个运动网络。步骤三：保留网络参数和Adam状态，切回全部点细化。步骤四：只从实际算过的全点检查点中选最终输出。M1的小判断网络和已有权重没有改动。',
        f'验证集选择的少点上限为{frozen["config"]["points"]}，少点阶段占剩余预算比例为{frozen["config"]["fraction"]}。参数在8个验证帧对上冻结。测试为一个已研究场景的31个帧对、2个初始化种子、2轮计时；不能据此宣称跨场景最优。',
        f'实际计时比较共{counts["formal_timed_runs"]}次，验证{counts["validation_runs"]}次，未限时参照{counts["reference_runs"]}次。GPU：{env["gpu"]}。本轮结果只与同一硬件、同一距离场上的重跑结果比较；旧报告的秒数不能直接作为本轮参照。',
        '时间包括初始化、重新构建距离场、选点、检查、优化、最终全点输出及传回CPU；不包括磁盘读取、写预测文件和GT评分。CUDA同步计时。A与M1可能提前停止，因此同一个预算上限不代表实际用时完全相同。',
        '少点损失和全点损失不是同一个目标，不能混着挑最优输出。本轮只在实际计算过的全点检查点中按全点距离场损失选输出，从不按GT EPE挑最好看的预测。',
        'EPE表示预测位移向量与真实位移向量之间的距离，单位米，越小越好。主要结果按帧对平均；另附按有效点数加权的结果。动态点由真实补偿位移至少5厘米定义，只用于离线评价。',
        '预处理与评分：各方法都去掉地面点，按原配置裁剪到水平坐标正负51.2米、高度正负3米。评分仅使用35米范围内、GT有效且满足公开评价掩码的点。CF不使用真实车辆标签选点，图中的实例标签只用于事后解释。',
        '失败救回：未限时A的动态EPE大于0.2米，固定500次能降至不超过0.2米且改善至少0.1米，才称为可恢复失败。当前策略达到同样条件才算救回；阈值敏感性另见CSV。多轮计时的比例分母按运行计数，唯一帧对与种子数量可从逐帧CSV核对。',
        '限制：同一测试场景含已知失败案例，种子和计时重复不能替代多个独立测试场景。核函数不能中途打断，超时量逐条保存；若超时明显，应在相同实际耗时范围重新测量，不能声称严格等时胜出。'
    ]
    audit_path=args.out.parent/'delivery_audit.json'
    if audit_path.exists() and read(audit_path)['status']=='passed':
        verified=read(audit_path)
        intro.append(f'交付复核：{verified["predictions"]}份预测全部通过完整点索引与有限值检查，独立重算EPE与日志记录一致。案例轨迹按正式步骤重建并核对终点；正式耗时始终来自原始运行，未用重放时间替代。')
    conclusions=[]
    for budget in sorted({r['budget'] for r in summary}):
        group={r['method']:r for r in summary if r['budget']==budget}
        cf,full,m1,a=(group[m] for m in ['CF','FULL','M1','A'])
        def rate(r):return '无可恢复样本' if r['rescue_rate'] is None else f"{100*r['rescue_rate']:.1f}%"
        conclusions.append(f'{budget}秒上限：CF动态EPE为{cf["epe_dynamic"]:.4f}米、实际平均{cf["mean_seconds"]:.3f}秒、救回率{rate(cf)}；'
             f'全点算满为{full["epe_dynamic"]:.4f}米/{full["mean_seconds"]:.3f}秒，'
             f'M1为{m1["epe_dynamic"]:.4f}米/{m1["mean_seconds"]:.3f}秒、救回率{rate(m1)}，原始A为{a["epe_dynamic"]:.4f}米/{a["mean_seconds"]:.3f}秒。'
             f'全点持续优化救回率为{rate(full)}。'
             f'CF相对全点算满的误差变化为{cf["epe_dynamic"]-full["epe_dynamic"]:+.4f}米；负值表示改善，正值表示退步。'
             f'CF最大超时{cf["max_overshoot_seconds"]:.3f}秒；所有方法的超时分布见预算检查图。')
    m1ref=next(r for r in reference_summary if r['method']=='M1')
    cf1=next(r for r in summary if r['method']=='CF' and r['budget']==1.)
    m1_over=max(r['max_overshoot_seconds'] for r in summary if r['method']=='M1')
    conclusions.extend([
        f'完整未限时M1在本轮统一框架中的动态EPE为{m1ref["epe_dynamic"]:.4f}米、平均{m1ref["mean_seconds"]:.3f}秒。CF的1秒档虽然用时更短，但误差为{cf1["epe_dynamic"]:.4f}米，不能说保持了完整M1的精度。旧服务器的1.749秒不作为本轮基线。',
        f'开销解释：源点平均约{costs["source_points"]:.0f}个，粗阶段减少到8192个，但每轮只从全点对照约{1000*costs["full_per_step"]:.2f}毫秒降到少点约{1000*costs["coarse_per_step"]:.2f}毫秒，选点还需约{1000*costs["sample"]:.1f}毫秒。减少点数没有同比减少每轮固定开销，选点成本抵消了收益；这里没有做足以确认CPU瓶颈的性能剖析。',
        f'预算限制：M1最大超时{1000*m1_over:.1f}毫秒，而CF和FULL未观测到超时。所有图表报告实际耗时，本轮不声称严格逐帧硬实时等时。CF与FULL实际均时几乎相同，CF仍更差，是不推荐当前采样方案的直接证据。',
        '救回率不要求随预算单调上升。CF在更大预算时，少点阶段也随比例变长，优化轨迹会改变；0.8秒与1秒不是把同一条轨迹简单接着跑。并且距离场损失更低也不保证真实EPE更低。',
        ('建议：保留原有M1作为既有策略，不默认接入本轮CF。' if worse_all else '建议：在更多独立场景确认后，再决定是否替换既有策略。')+
        '若继续加速研究，应先剖析每轮固定开销和检查成本，再验证新的实现；本轮结果不能推出所有点云下采样方法都无效。'
    ])
    body=['<!doctype html><meta charset="utf-8"><title>FastNSF少点到全点实验</title>',
          '<style>body{max-width:1100px;margin:40px auto;font:18px/1.7 sans-serif;color:#172b3a}img{width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #aaa;padding:8px}</style>',
          '<h1>FastNSF：先少点、后全点的加速实测</h1>']
    body.extend('<p>'+html.escape(s)+'</p>' for s in intro+conclusions)
    body.append('<table><tr><th>方法</th><th>上限/秒</th><th>实际均时/秒</th><th>动态EPE/米</th><th>P95/秒</th><th>救回率</th></tr>')
    for r in summary:
        rate='不适用' if r['rescue_rate'] is None else f"{r['rescue_rate']:.1%}"
        body.append(f'<tr><td>{NAMES[r["method"]]}</td><td>{r["budget"]}</td><td>{r["mean_seconds"]:.3f}</td><td>{r["epe_dynamic"]:.4f}</td><td>{r["p95_seconds"]:.3f}</td><td>{rate}</td></tr>')
    body.append('</table>')
    for f in figures:
        data=base64.b64encode((report/(f['stem']+'.png')).read_bytes()).decode()
        body.extend([f'<h2>{html.escape(f["title"])}</h2>',f'<img src="data:image/png;base64,{data}" alt="{html.escape(f["title"])}">',
                     '<p>'+html.escape(f['caption'])+'</p>'])
    (report/'少点到全点实验报告.html').write_text('\n'.join(body),encoding='utf-8')
    pdfmetrics.registerFont(TTFont('Chinese',str(args.font),subfontIndex=0))
    pdf=canvas.Canvas(str(report/'少点到全点实验报告.pdf'),pagesize=(595,842))
    pdf.setTitle('FastNSF少点到全点：相同目标时间预算对照实验')
    pdf.setAuthor('FastNSF实验记录')
    pdf.setSubject('真实GPU实验、逐帧CSV、失败救回、预算超时与案例分析')
    page=1
    def wrap(text,width=525,size=10.5):
        tokens=re.findall(r'\d+(?:\.\d+)?(?:%|毫秒|米|秒|个|点|次|轮|GB)?|[A-Za-z][A-Za-z0-9_./+\-]*|.',text)
        lines=[];current=[]
        for token in tokens:
            if current and pdfmetrics.stringWidth(''.join(current)+token,'Chinese',size)>width:
                if token in '，。；：！？、）》」』】' and len(current)>1:
                    previous=current.pop();lines.append(''.join(current));current=[previous,token]
                elif current[-1] in '（《「『【(' and len(current)>1:
                    previous=current.pop();lines.append(''.join(current));current=[previous,token]
                else:
                    lines.append(''.join(current));current=[token]
            else:current.append(token)
        if current:lines.append(''.join(current))
        return lines
    def footer():
        pdf.setFont('Chinese',9);pdf.drawString(35,24,f'FastNSF 实测报告 | 第{page}页')
    def paragraphs(title,paragraphs):
        nonlocal page
        pdf.setFont('Chinese',18);pdf.drawString(35,800,title)
        y=765
        for s in paragraphs:
            # CJK wrap by measured glyph width, no clipped long Chinese lines.
            for line in wrap(s):
                if y<55:footer();pdf.showPage();page+=1;y=790
                pdf.setFont('Chinese',10.5);pdf.drawString(35,y,line);y-=18
            y-=10
        footer();pdf.showPage();page+=1
    paragraphs('实验设置与评价口径',intro)
    paragraphs('测量结果：是否有效',conclusions)
    pdf.setFont('Chinese',18);pdf.drawString(35,800,'相同时间上限下的比较')
    pdf.setFont('Chinese',10.5);pdf.drawString(35,772,'上限相同，实际用时仍可能不同；原始方法可以提前停止。')
    columns=[35,145,205,285,370,445,560]
    labels=['方法','上限/秒','实际均时/秒','动态EPE/米','P95/秒','失败救回率']
    y=735
    pdf.setFillColorRGB(.90,.94,.97);pdf.rect(35,y-8,525,24,fill=1,stroke=0)
    pdf.setFillColorRGB(0,0,0);pdf.setFont('Chinese',10)
    for x,label in zip(columns,labels):pdf.drawString(x+3,y,label)
    y-=27
    for r in summary:
        rate='不适用' if r['rescue_rate'] is None else f"{100*r['rescue_rate']:.1f}% ({r['rescued_evaluations']}/{r['recoverable_evaluations']})"
        values=[NAMES[r['method']],str(r['budget']),f"{r['mean_seconds']:.3f}",f"{r['epe_dynamic']:.4f}",f"{r['p95_seconds']:.3f}",rate]
        for x,value in zip(columns,values):pdf.drawString(x+3,y,value)
        pdf.setStrokeColorRGB(.8,.8,.8);pdf.line(35,y-6,560,y-6)
        y-=24
    pdf.setFont('Chinese',10)
    for line in ['EPE单位是米，越小越准确。实际均时越小越快，P95反映较慢样本。',
                 '救回率的分子/分母按重复运行计数，不是独立车辆数。',
                 '低预算可能截断原始方法，所以不能保证所有方法都保留其未限时精度。',
                 '完整逐帧、逐物体和按点加权结果见CSV。']:
        y-=22;pdf.drawString(35,y,line)
    footer();pdf.showPage();page+=1
    for f in figures:
        pdf.setFont('Chinese',15);pdf.drawString(35,800,f['title'])
        image=ImageReader(str(report/(f['stem']+'.png')))
        w,h=image.getSize();height=min(570,525*h/w);width=height*w/h
        pdf.drawImage(image,35,785-height,width=width,height=height,preserveAspectRatio=True)
        y=765-height
        for line in wrap(f['caption']):
            pdf.setFont('Chinese',10.5);pdf.drawString(35,y,line);y-=18
        footer();pdf.showPage();page+=1
    pdf.save()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--font',type=Path,default=Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'))
    p.add_argument('--data',type=Path,help='Optional local four-scene H5 directory for vehicle 81/52 illustrations')
    args=p.parse_args()
    if not args.font.exists():p.error('Provide a readable Chinese TrueType font with --font')
    build(args)
