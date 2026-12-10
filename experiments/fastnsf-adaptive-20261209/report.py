"""Build tables, scientific figures, self-contained Chinese HTML and PDF."""
import argparse,base64,csv,json,math,html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import landscape,A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor

MODES=['A','B','C','D','E_tree','E_mlp','E_noprobe']
COLORS=['#718096','#bd5537','#2671ae','#9b69a5','#087f78','#d79922','#8b633a']
LABELS=dict(zip(MODES,['A original','B fixed 500','C rules','D rules + probe','E tree','E MLP','E tree no probe']))

def readcsv(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def mean(rows,k):
 v=[r[k] for r in rows if r.get(k) is not None];return float(np.mean(v)) if v else float('nan')
def pct(n,d):return n/d if d else None
def fmt(v,n=3):return '无可评估样本' if v is None or not np.isfinite(v) else f'{v:.{n}f}'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--font',default='C:/Windows/Fonts/msyh.ttc');a=ap.parse_args();r=a.results;o=a.out;o.mkdir(parents=True,exist_ok=True)
 metrics=[json.loads(p.read_text()) for p in sorted((r/'runs').glob('*/metrics.json'))]
 schema=json.loads((r/'feature_schema.json').read_text())
 samples=json.loads((r/'training_samples.json').read_text());wide=[]
 for s in samples:
  row={k:s[k] for k in ['key','scene','split','seed','step']}
  row.update(dict(zip(schema['names'],s['features'])))
  row.update({f'gain_{h}_m':v for h,v in zip(schema['horizons'],s['gains'])});wide.append(row)
 writecsv(o/'training_samples.csv',wide)
 formal=[x for x in metrics if not x['profile']];test=[x for x in formal if x['split']=='test']
 cohorts={(x['key'],x['seed']) for x in test}
 complete={k for k in cohorts if set(MODES).issubset({x['mode'] for x in test if (x['key'],x['seed'])==k})}
 test=[x for x in test if (x['key'],x['seed']) in complete]
 assert test,'No formal test executions'
 writecsv(o/'per_pair.csv',formal);objectrows=[];decrows=[]
 for folder in (r/'runs').iterdir():
  if not (folder/'metrics.json').exists():continue
  m=json.loads((folder/'metrics.json').read_text())
  if m['profile']:continue
  if (folder/'objects.csv').exists():
   for x in readcsv(folder/'objects.csv'):objectrows.append(dict(key=m['key'],scene=m['scene'],split=m['split'],seed=m['seed'],mode=m['mode'],**x))
  for d in json.loads((folder/'decisions.json').read_text()):
   x={k:v for k,v in d.items() if k!='features'}
   x['predicted_gain']=json.dumps(x.get('predicted_gain'))
   decrows.append(dict(key=m['key'],seed=m['seed'],mode=m['mode'],**x))
 writecsv(o/'per_object.csv',objectrows);writecsv(o/'decisions.csv',decrows)
 objindex={(x['key'],int(x['seed']),x['mode'],x['instance']):x for x in objectrows if x['split']=='test' and x.get('dynamic_epe')}
 object_outcomes=[]
 for mode in MODES:
  total=rescued=normal=extra_normal=0
  for (key,seed,method,instance),obj in objindex.items():
   if method!='A':continue
   bb=objindex.get((key,seed,'B',instance));mm=objindex.get((key,seed,mode,instance))
   if not bb or not mm:continue
   aa=float(obj['dynamic_epe']);b=float(bb['dynamic_epe']);e=float(mm['dynamic_epe'])
   recover=aa>.2 and b<=.2 and aa-b>=.1
   total+=recover;rescued+=recover and e<=.2;normal+=aa<=.2
  object_outcomes.append(dict(mode=mode,recoverable_objects=total,rescued_objects=rescued,rescue_rate=pct(rescued,total),normal_objects=normal))
 writecsv(o/'object_recovery.csv',object_outcomes)
 paired={(m['key'],m['seed'],m['mode']):m for m in test};summary=[];outcomes=[]
 for mode in sorted(set(x['mode'] for x in test),key=lambda x:MODES.index(x) if x in MODES else 20):
  group=[m for m in test if m['mode']==mode];ns=[];fs=[];recoverable=rescued=missed=trigger=normal=mis=damaged=0
  for m in group:
   aa=paired[(m['key'],m['seed'],'A')];bb=paired[(m['key'],m['seed'],'B')]
   istrigger=m['steps']>aa['steps'];trigger+=istrigger
   if aa['epe_dynamic'] is None or bb['epe_dynamic'] is None:continue
   norm=aa['epe_dynamic']<=.2;normal+=norm;mis+=norm and istrigger
   recover=aa['epe_dynamic']>.2 and bb['epe_dynamic']<=.2 and aa['epe_dynamic']-bb['epe_dynamic']>=.1
   recoverable+=recover;rescued+=recover and m['epe_dynamic']<=.2;missed+=recover and not istrigger
   damaged+=m['epe_dynamic']>aa['epe_dynamic']+.05
  summary.append(dict(mode=mode,n=len(group),epe_all=mean(group,'epe_all'),epe_dynamic=mean(group,'epe_dynamic'),epe_static=mean(group,'epe_static'),
   seconds=mean(group,'total_seconds'),p50=float(np.median([x['total_seconds'] for x in group])),p95=float(np.quantile([x['total_seconds'] for x in group],.95)),steps=mean(group,'steps'),
   check_seconds=mean(group,'check_seconds'),trigger_rate=trigger/len(group),normal_count=normal,false_trigger_rate=pct(mis,normal),recoverable_count=recoverable,rescued=rescued,rescue_rate=pct(rescued,recoverable),missed_recoverable=missed,damaged=damaged))
 writecsv(o/'summary.csv',summary)
 seed_summary=[]
 for mode in sorted(set(x['mode'] for x in test)):
  for seed in sorted(set(x['seed'] for x in test)):
   group=[x for x in test if x['mode']==mode and x['seed']==seed]
   if group:seed_summary.append(dict(mode=mode,seed=seed,n=len(group),epe_dynamic=mean(group,'epe_dynamic'),seconds=mean(group,'total_seconds')))
 writecsv(o/'per_seed_summary.csv',seed_summary)
 for threshold in [.1,.2,.3]:
  for mode in MODES:
   group=[m for m in test if m['mode']==mode];success=sum(m['epe_dynamic'] is not None and m['epe_dynamic']<=threshold for m in group)
   outcomes.append(dict(mode=mode,success_threshold=threshold,successes=success,n=len(group)))
 writecsv(o/'threshold_sensitivity.csv',outcomes)
 primary=[s for s in summary if s['mode'] in MODES];smap={s['mode']:s for s in primary}
 figs=[]
 def save(fig,name,title,text):
  fig.tight_layout();fig.savefig(o/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(o/f'{name}.svg',bbox_inches='tight');plt.close(fig)
  figs.append(dict(name=name,title=title,text=text))
 fig,ax=plt.subplots(figsize=(10,4))
 for m,c in zip(MODES,COLORS):
  if m not in smap:continue
  s=smap[m];ax.scatter(s['seconds'],s['epe_dynamic'],s=95,color=c);ax.annotate(LABELS[m],(s['seconds'],s['epe_dynamic']),xytext=(5,6),textcoords='offset points',fontsize=9)
 ax.set(xlabel='Mean total time per pair (s)',ylabel='Mean dynamic EPE (m)');ax.grid(alpha=.2)
 save(fig,'01_accuracy_time','图1：精度与耗时','横轴是处理一对点云的平均耗时，越往左越快；纵轴是动态点平均位移误差，越往下越准。每个点代表一种策略，最希望看到模型位于左下方。计时包含距离场构建和判断开销，排除数据读取、GT评分和写盘；没有将完整轨迹回放时间当成实际运行时间。')
 fig,ax=plt.subplots(figsize=(10,4));values=[[x['steps'] for x in test if x['mode']==m] for m in MODES]
 ax.boxplot(values,tick_labels=[LABELS[m] for m in MODES],showfliers=True);ax.tick_params(axis='x',labelrotation=15);ax.set(ylabel='Forward iterations');ax.grid(axis='y',alpha=.2)
 save(fig,'02_iterations','图2：实际迭代次数分布','横轴是策略，纵轴是实际前向计算次数。箱体反映多数样本的迭代范围，散点是离主体较远的样本。B固定计算500次；自适应策略如果有效，应让容易的样本保持较短迭代，只给少数样本追加。较少的迭代不自动等于较少耗时，还要看图1。')
 fig,ax=plt.subplots(figsize=(10,4));names=['C','D','E_tree','E_mlp','E_noprobe'];x=np.arange(len(names));width=.25
 for j,(field,label) in enumerate([('trigger_rate','Extra-compute rate'),('false_trigger_rate','Extra on A-success'),('rescue_rate','Recoverable cases rescued')]):
  ax.bar(x+(j-1)*width,[smap[m][field] if smap[m][field] is not None else np.nan for m in names],width,label=label)
 ax.set_xticks(x,[LABELS[m] for m in names]);ax.set(ylabel='Fraction',ylim=(0,1.08));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
 save(fig,'03_decisions','图3：追加计算与失败救回','三类柱分别表示：全部案例中有多少被追加计算、原本已成功的案例中有多少仍被追加、可恢复失败中有多少最终成功。三类比例的分母不同，不能直接相加。成功暂定义为动态EPE不超过0.2米；可恢复失败还要求统一延长B能够成功，且相对A至少改善0.1米。没有可恢复样本时对应比例为空，不等于0%。')
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 axes[0].bar([LABELS[m] for m in names],[smap[m]['check_seconds']*1000 for m in names],color=COLORS[2:]);axes[0].set(ylabel='Mean checking overhead (ms)');axes[0].tick_params(axis='x',labelrotation=25)
 axes[1].bar([LABELS[m] for m in ['E_tree','E_mlp','E_noprobe']],[smap[m]['epe_dynamic'] for m in ['E_tree','E_mlp','E_noprobe']],color=COLORS[4:]);axes[1].set(ylabel='Dynamic EPE (m)');axes[1].tick_params(axis='x',labelrotation=20)
 save(fig,'04_ablation','图4：判断成本与模型消融','左图显示用于局部划分、特征、平移探测和模型判断的平均开销，越低越省。右图比较树模型、小型MLP和去掉平移特征的树模型，越低越准。必须结合图1判断多花的检查时间是否值得；去掉特征后的精度变差或变好都属于实际实验结果，不能预设探测一定有效。')
 fig,axes=plt.subplots(2,2,figsize=(12,6));case_rows=[]
 for row_idx,(stamp,vehicle) in enumerate([('315966113460081000',81),('315966107460266000',52)]):
  for col,seed in enumerate([42069,42070]):
   vals=[]
   for mode in MODES:
    obj=objindex.get((f'25e5c600_{stamp}',seed,mode,str(vehicle)))
    value=float(obj['dynamic_epe']) if obj else np.nan;vals.append(value)
    case_rows.append(dict(vehicle=vehicle,seed=seed,mode=mode,dynamic_epe=value))
   ax=axes[row_idx,col];ax.bar(['A','B','C','D','tree','MLP','no probe'],vals,color=COLORS);ax.axhline(.2,color='gray',linestyle='--');ax.set(title=f'Vehicle {vehicle} / seed {seed}',ylabel='Vehicle dynamic EPE (m)');ax.grid(axis='y',alpha=.2)
 writecsv(o/'vehicles_81_52.csv',case_rows)
 save(fig,'04_vehicle_errors','图：车辆81、52在两种初始化下的最终误差','每个面板固定一辆车和一个随机种子，柱子越低表示这辆车的位移越准确。灰色虚线是0.2米参考线。车辆81在种子42069下，树模型没有救回而MLP救回；种子42070下，B固定500次仍不能修好。可见验证集收益预测误差更低不保证每个案例更好，多迭代也不是成功保证。C有时比B更准，是因为两者停止时导出的历史最低DT损失预测不同，DT损失不等于真实EPE。')
 fig,axes=plt.subplots(1,3,figsize=(12,3.8));models=json.loads((r/'models.json').read_text())
 for ax,model in zip(axes,models):
  z=np.load(r/f'{model["model"]}_validation.npz');actual=z['target'][:,-1];pred=z['prediction'][:,-1]
  ax.scatter(actual,pred,s=10,alpha=.5);lo=min(actual.min(),pred.min());hi=max(actual.max(),pred.max());ax.plot([lo,hi],[lo,hi],color='gray',linestyle='--');ax.set(title=LABELS[model['model']],xlabel='Actual 160-step EPE gain (m)',ylabel='Predicted gain (m)');ax.grid(alpha=.2)
 save(fig,'05_validation','图5：模型是否学会预测收益','这是验证集，不是测试集。横轴是实际追加160次后EPE改善多少，纵轴是模型预测的改善量；负值表示继续后反而更差。点越接近虚线，预测越准。每个点是一段优化状态，同一帧对可贡献多个点，因此这些点不是独立场景，不能把点的数量当成数据覆盖面。')
 for stamp,vehicle in [('315966113460081000',81),('315966107460266000',52)]:
  folder=r/'runs'/f'25e5c600_{stamp}_42069_trajectory'
  if not (folder/'trace.csv').exists():continue
  tr=readcsv(folder/'trace.csv');steps=[int(x['step']) for x in tr];fig,axes=plt.subplots(1,3,figsize=(12,3.7))
  for ax,field,label in zip(axes,['loss','motion','epe_dynamic'],['DT optimization loss (m)','Mean residual motion (m)','Dynamic EPE (m)']):
   ax.plot(steps,[float(x[field]) for x in tr],color='#087f78');ax.set(xlabel='Iteration',ylabel=label);ax.grid(alpha=.2)
   for mode,color in [('A','#718096'),('E_tree','#087f78'),('B','#bd5537')]:
    met=paired.get((f'25e5c600_{stamp}',42069,mode))
    if met:ax.axvline(met['steps'],color=color,linestyle='--',alpha=.8,label=LABELS[mode])
  axes[0].legend(fontsize=7)
  save(fig,f'06_case_{vehicle}',f'图：包含车辆{vehicle}的帧对优化轨迹','横轴都是迭代次数。左图是算法实际优化的距离场损失，中图是全帧平均残余位移，右图是该帧全部动态计分点的EPE。虚线标出各策略停止位置。曲线来自独立完整诊断轨迹，不用于正式耗时。它不是单独这辆车的EPE；单车最终结果另见逐物体CSV。损失下降不保证EPE单调下降。')
 categories={}
 for (key,seed,mode),aa in sorted(paired.items()):
  if mode!='A' or seed!=42069:continue
  bb=paired.get((key,seed,'B'))
  if aa['epe_dynamic'] is None or not bb:continue
  category='A-success' if aa['epe_dynamic']<=.2 else 'Recoverable' if bb['epe_dynamic']<=.2 and aa['epe_dynamic']-bb['epe_dynamic']>=.1 else 'B-not-recovered'
  categories.setdefault(category,key)
 fig,axes=plt.subplots(1,3,figsize=(12,3.8))
 for ax,category in zip(axes,['A-success','Recoverable','B-not-recovered']):
  key=categories.get(category)
  if key:
   tr=readcsv(r/'runs'/f'{key}_42069_trajectory'/'trace.csv')
   ax.plot([int(x['step']) for x in tr],[float(x['epe_dynamic']) for x in tr],color='#087f78')
   for method,color in [('A','#718096'),('E_tree','#087f78'),('B','#bd5537')]:
    met=paired.get((key,42069,method))
    if met:ax.axvline(met['steps'],color=color,linestyle='--',label=LABELS[method])
   ax.set(title=category+'\n'+key[-18:],xlabel='Iteration',ylabel='Dynamic EPE (m)');ax.legend(fontsize=7);ax.grid(alpha=.2)
  else:ax.text(.5,.5,'No such case in seed 42069',ha='center',va='center',transform=ax.transAxes);ax.set_title(category)
 save(fig,'06_case_categories','图：正常、可恢复、未被长预算修复的案例','三个面板依次展示原始A已成功、A失败但B能够成功、B仍未成功的案例，按时间戳选择各类首个案例，避免只挑效果最好的一例。曲线是动态点EPE，虚线是停止位置。B未修复不等于这个场景永远无法修复，只代表本次500次预算和初始化没有修复。缺失类别会直接标为没有样本。')
 sweeps=[s for s in summary if s['mode'].startswith('E_tree_t')]
 if sweeps:
  fig,ax=plt.subplots(figsize=(9,4))
  # Compare identical seed cohort, even if sweep executes fewer seeds.
  sweepseeds=set(x['seed'] for x in test if x['mode'].startswith('E_tree_t'))
  for mode in ['A','B','C','D','E_tree']+[x['mode'] for x in sweeps]:
   group=[x for x in test if x['mode']==mode and x['seed'] in sweepseeds]
   if group:
    ax.scatter(mean(group,'total_seconds'),mean(group,'epe_dynamic'))
    offset=(4,-16) if mode=='E_tree' else (4,7)
    ax.annotate(mode,(mean(group,'total_seconds'),mean(group,'epe_dynamic')),xytext=offset,textcoords='offset points',fontsize=8)
  ax.set(xlabel='Mean total time per pair (s)',ylabel='Dynamic EPE (m)');ax.margins(x=.12,y=.15);ax.grid(alpha=.2)
  save(fig,'07_threshold_sweep','图：改变判断阈值后的精度与耗时','每个阈值都实际执行自适应循环，图中只比较相同随机种子的样本。阈值较低通常更容易追加计算，但精度和时间不保证单调变化。该图用于展示预算权衡，不能根据测试图重新选择主结果阈值。')
 # Integrity checks: hashes must match across methods and trajectory.
 issues=[]
 for key,seed in sorted(set((x['key'],x['seed']) for x in test)):
  group=[x for x in metrics if x['key']==key and x['seed']==seed]
  for field in ['init_sha256','dt_sha256']:
   if len(set(x[field] for x in group))>1:issues.append(f'{key}/{seed}: {field} differs')
 for x in test:
  if x['mode']=='A' and x['steps']>500:issues.append(f'{x["key"]}: A exceeds fixed B budget')
 (o/'integrity.json').write_text(json.dumps(dict(issues=issues,test_executions=len(test),all_formal_executions=len(formal)),indent=2))
 inv=json.loads((r/'inventory.json').read_text());env=json.loads((r/'environment.json').read_text())
 text=[
  f'本实验使用4个独立场景：2个训练场景各12对，1个验证场景8对，1个测试场景31对。优化轨迹与正式比较采用两个初始化种子，小模型训练种子固定42069。当前已完成正式测试执行{len(test)}次，是相同31对在不同初始化和策略/阈值下的重复执行，不是{len(test)}对独立数据；完整清单见per_pair.csv。',
  'A保留原始早停与5000次上限；B关闭早停固定500次；C/D/E在原始早停请求时才判断，触发后承诺继续160次、每20次记录一次。C/D/E上限500次。追加期间保留网络、Adam与历史最低DT损失预测。',
  'C使用局部距离和位移变化；D增加水平平移探测；E_tree和E_mlp预测继续160次能带来的动态EPE收益；E_noprobe去掉平移特征。2米空间格不等于车辆实例。模型输入没有GT、真实实例或未来量。',
  '各方法使用相同初始权重和固定的每帧对距离场。固定距离场是为隔离CUDA距离变换的非确定性；每次运行仍构建一张距离场并计入成本，再采用公共固定数值。原始未固定距离场的小规模记录不进入正式比较。',
  '评分先去地面、检查有效GT和源点35米范围；验证和测试还使用发布评估掩码，训练数据没有该掩码。动态定义为扣除自车流后真实位移至少0.05米。表中EPE先在帧内取均值，再对帧对和种子取均值，未用大量静态点覆盖动态误差。',
  '测试只有一个场景，虽然与训练场景独立，仍不足以宣称普遍泛化。不同随机种子反映初始化敏感性，不等于多个独立测试场景。500次也不保证得到真实最优运动。']
 text[3]+='每帧对重新设定随机种子，与旧归档按整轮顺序消耗随机数不同；本次A不要求复现旧归档的具体数值。'
 text[2]+='E需要离线使用真实流标签训练判断模型，因此完整方法不再是整体无需训练；FastNSF本体仍使用原来的在线距离场优化，实际推理不读取真实流。'
 text[0]+='EPE是预测位移与真实位移相差的距离，再对计分点取平均；例如0.2米就是20厘米，越小越好。表中耗时是每对点云的推理时间，不是小模型训练时间。'
 text[2]+='控制器阈值表示预计能降低多少米误差，不是成功率；它与事后评价是否成功的0.2米阈值不同。验证选择中每次追加160步采用0.03米的固定收益惩罚，这只是取舍参数，未假装把它换算成了实测时间。'
 for mode in ['E_tree','E_mlp','E_noprobe']:
  s=smap[mode];aa=smap['A'];bb=smap['B']
  text.append(f'{LABELS[mode]}：动态EPE为{fmt(s["epe_dynamic"])}米，平均耗时{fmt(s["seconds"])}秒。相对A，EPE变化{fmt(s["epe_dynamic"]-aa["epe_dynamic"])}米；相对B，平均耗时减少{fmt((1-s["seconds"]/bb["seconds"])*100,1)}%。是否值得使用应同时考察精度、误触发和救回数量，不能只看分类准确率。')
 for mode in ['E_tree','E_mlp']:
  ss=[x for x in seed_summary if x['mode']==mode]
  text.append(f'{LABELS[mode]}不同随机种子的测试均值：'+ '；'.join(f'种子{x["seed"]}，动态EPE {fmt(x["epe_dynamic"])}米，耗时{fmt(x["seconds"])}秒' for x in ss)+'。这是初始化敏感性，不是跨场景置信区间。')
 text.append('判断效果仍有明显限制：原始成功案例可能被追加计算；树模型也可能触发了追加，却在达到成功阈值前停止。规则检查和平移探测的成本可能抵消减少迭代的收益。不能仅因为验证集收益预测MAE较低，就宣称其最终救回能力更好。MLP追加计算更多，不能把较高救回率全归因于判断更准。阈值扫描展示预算取舍，但本实验没有证明学习式选择在严格等耗时下优于所有基线。进一步改进应在新的训练/验证场景上进行，不根据本测试集重新调阈值。')
 aa=smap['A'];bb=smap['B']
 text.append(f'在0.2米的帧对动态EPE标准下，A只有{aa["normal_count"]}/{aa["n"]}次执行达标。这是一个包含困难运动的单场景，不代表实际业务里正常/失败案例的比例。')
 for mode in ['E_tree','E_mlp']:
  s=smap[mode]
  text.append(f'{LABELS[mode]}：对A原本达标案例的追加比例为{fmt(s["false_trigger_rate"]*100,1)}%；在{s["recoverable_count"]}次B可修复的失败中救回{s["rescued"]}次，其中{s["missed_recoverable"]}次没有触发追加。其余未救回者虽曾追加，也没达到成功标准。相对B，动态误差增加{fmt((s["epe_dynamic"]/bb["epe_dynamic"]-1)*100,1)}%，不能说已经保持了B的精度。')
 text.append('完整性核查：'+('；'.join(issues) if issues else '相同帧对和种子的初始权重与固定距离场哈希一致；未发现A超过B预算。'))
 headers=['方法','动态EPE/m','全部EPE/m','静态EPE/m','平均秒','P95秒','迭代次数','触发率']
 table=[headers]+[[LABELS[s['mode']],fmt(s['epe_dynamic']),fmt(s['epe_all']),fmt(s['epe_static']),fmt(s['seconds']),fmt(s['p95']),fmt(s['steps'],1),fmt(s['trigger_rate']*100,1)+'%'] for s in primary]
 pdfmetrics.registerFont(TTFont('CN',a.font,subfontIndex=0));style=ParagraphStyle('body',fontName='CN',fontSize=10,leading=16,wordWrap='CJK',textColor=HexColor('#18374b'))
 heading=ParagraphStyle('heading',parent=style,fontSize=18,leading=25,spaceAfter=12)
 small=ParagraphStyle('small',parent=style,fontSize=8,leading=12)
 analysisstyle=ParagraphStyle('analysis',parent=style,fontSize=9.5,leading=14)
 story=[Paragraph('FastNSF 学习式自适应迭代实验',heading)]
 for t in text[:2]:story.extend([Paragraph(t,style),Spacer(1,8)])
 tab=Table([[Paragraph(str(c),small) for c in row] for row in table],colWidths=[125,76,76,76,72,65,75,85])
 tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#e4f1f1')),('GRID',(0,0),(-1,-1),.4,HexColor('#cbd5df')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.append(tab)
 for t in text[6:9]:story.extend([Spacer(1,7),Paragraph(t,small)])
 story.append(PageBreak());story.append(Paragraph('实验设置与结论边界',heading))
 for t in text[2:6]+text[9:]:story.extend([Paragraph(t,analysisstyle),Spacer(1,8)])
 for m in models:story.extend([Paragraph(f'{LABELS[m["model"]]}：训练{m["train_samples"]}个状态样本，验证{m["validation_samples"]}个状态样本，训练耗时{fmt(m["training_seconds"])}秒；验证MAE {fmt(m["validation_mae"])}米，主决策阈值{m["threshold"]}米。',analysisstyle),Spacer(1,6)])
 for fig in figs:
  story.extend([PageBreak(),Paragraph(fig['title'],heading),Image(str(o/f'{fig["name"]}.png'),width=735,height=340 if fig['name']=='04_vehicle_errors' else 290,kind='proportional'),Spacer(1,12),Paragraph(fig['text'],style)])
 def footer(canvas,doc):
  canvas.setFont('CN',8);canvas.drawString(35,18,'FastNSF 自适应迭代 | 独立场景测试 | 实测结果');canvas.drawRightString(806,18,str(doc.page))
 SimpleDocTemplate(str(o/'实验报告.pdf'),pagesize=landscape(A4),leftMargin=35,rightMargin=35,topMargin=30,bottomMargin=35).build(story,onFirstPage=footer,onLaterPages=footer)
 parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>FastNSF 自适应迭代实验</title><style>body{font:17px/1.8 system-ui,"Microsoft YaHei";max-width:1100px;margin:40px auto;color:#18374b;padding:20px}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd7df;padding:8px}h1,h2{color:#087f78}</style><h1>FastNSF 学习式自适应迭代实验</h1>']
 parts += ['<p>'+html.escape(t)+'</p>' for t in text]
 parts+=['<table>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in table)+'</table>']
 for fig in figs:
  b=base64.b64encode((o/f'{fig["name"]}.png').read_bytes()).decode();parts+=[f'<h2>{fig["title"]}</h2><img src="data:image/png;base64,{b}"><p>{fig["text"]}</p>']
 parts+=['</html>'];(o/'实验报告.html').write_text('\n'.join(parts),encoding='utf-8')
 print(json.dumps(summary,indent=2));print('REPORT_COMPLETE',len(figs),'figures',flush=True)

if __name__=='__main__':main()
