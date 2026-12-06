"""Build a self-contained Chinese HTML report and plain-text analysis."""
from pathlib import Path
import csv,json,html,base64,zipfile,hashlib
script_dir=Path(__file__).resolve().parent
root=script_dir if (script_dir/'results').is_dir() else script_dir.parent/'outputs'/'FastNSF_overlap'
r=root/'results'
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def table(headers,data):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in line)+'</tr>' for line in data)+'</tbody></table>'
def image(rel,caption):
    data=base64.b64encode((r/rel).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)}</figcaption></figure>'
def p(s):return '<p>'+s+'</p>'
A=rows(r/'A_distance_summary.csv');C=rows(r/'C_run_summary.csv');D=rows(r/'D_controlled_geometry.csv')
geo=json.loads((r/'A_geometry_summary.json').read_text());env=json.loads((root/'environment.json').read_text())
main=[];txt=[]
def section(title,text):
    main.append('<h2>'+title+'</h2>');main.append(''.join(p(x) for x in text));txt.append(title+'\n'+'\n\n'.join(text))
main.append('<h1>FastNSF：车身重叠与最近邻歧义实验</h1><p class="sub">2026-12-06 · AV2 Sensor demo val · 车辆 81 / 52 · 真实 GPU 运行</p>')
section('主要结论',[
    '第二个猜想得到部分支持：原地车身点确实能找到同车的其他近邻；但这两例的真实位移在平均几何距离上明显更好，零位移沿真实运动方向也不是低谷。因此，现有结果不能把原失败直接归因于“重叠形成零运动局部最优”。',
    '本次六条实际优化轨迹都先接近零运动，再恢复主要运动；按 patience=10 对这些轨迹离线回放，5/6 条会导出 EPE 大于 1 m 的结果。更充分的优化能缓解失败，但全场景损失最低的时刻也不一定是该车辆 EPE 最低的时刻。',
    '更适合写进项目报告的表述是：车身重叠削弱了最近邻几何距离对物理运动错误的惩罚；其是否造成优化停滞仍缺因果证据。初始化、全场景目标与早停共同影响最终结果。'])
main.append(image('overview.png','总览：左列比较最近点距离，中列是损失切片，右列是前三百步的真实优化 EPE。'))
section('数据、坐标与控制变量',[
    '场景为 25e5c600-36fe-3245-9cc0-40ef91620c22。车辆 81：315966113460081000 → 315966113560278000，753 个计分点；车辆 52：315966107460266000 → 315966107559799000，630 个计分点。所有时间戳保留精确字符串。',
    'H5 来自团队指定的 OpenSceneFlow demo-data-v2.zip 固定修订 e16957f1b6093c912c7f90844b8a023e419145ff，ZIP CRC 已校验。H5 SHA-256 为 5491a6c2d7f6890ec50962c60d3cae4bded1a0c8b7505329ab61b8a92e39c947，与团队记录一致。',
    '源点先去地面、按原模型范围裁剪，再用 ego_motion 变换到目标 LiDAR 系。真实残余流 = H5 总流 − 自车刚体流。计分点采用发布 eval_mask、非地面、有效流、有限值、源点 XY 半径≤35 m，再取指定实例且真实残余位移≥0.05 m。点数与旧案例一致。所有统计都是三维距离，图上的散点和连线是 XY 投影。',
    '代码复用 OpenSceneFlow 固定提交 72d2672a5dc74023a63849204c76c4d223734ff4 中未修改的 DT、Neural_Prior、EarlyStopping 类，通过 AST 仅加载这些类，以避开无关模型依赖。独立诊断循环采用同样的 DT 均值损失、Adam、历史最低全场景损失选取策略。',
    '实际环境：RTX 4080 SUPER（torch 报告名称见 provenance.json），PyTorch '+env['torch']+'，FastGeodis '+env['FastGeodis']+'，Python 3.12。与队友 V100 / PyTorch 2.0 / FastGeodis 1.0.4 不同。未取得旧权重、Adam、RNG 和旧距离图快照，所以这是新运行，不能声称逐步复现旧轨迹。',
    '网络为 8 层、隐藏宽度 128、ReLU；Adam 学习率 0.008；DT 网格因子 10，即网格间隔 0.1 m。每个帧对只构建一次 DT，三个种子共享同一张冻结的距离图。种子为 42069、42070、42071；关闭早停，固定执行 1000 次前向与更新。GT 与实例掩码不进入优化损失，仅用于事后分析。'])
main.append(table(['车辆','源输入点数','目标输入点数','车辆计分点占源输入比例','真实残余位移均值'],[[g['vehicle'],g['source_input_points'],g['target_input_points'],f"{g['source_fraction']*100:.2f}%",f"{g['true_motion_mean_m']:.3f} m"] for g in geo]))
section('实验 A：不动时，最近邻在哪里？',[
    '操作：对每个车辆计分点 p，分别计算 p 与 p+GT 到第二帧的最近点距离。每种候选位置都对“完整模型目标输入”和“同一车辆实例 ID 的目标点集”计算一次；同时记录最近邻的实例 ID。',
    '目的：区分车身自身重叠与背景/其他物体干扰，并量化“不动”相对真实运动的几何代价。下表中的距离是最近点距离，不是 EPE；0.2 m 只是展示用的距离阈值，不是物理对应正确性的标准。'])
adata=[]
for v in [81,52]:
    z=next(x for x in A if int(x['vehicle'])==v and x['candidate']=='zero' and x['target']=='full');g=next(x for x in A if int(x['vehicle'])==v and x['candidate']=='gt' and x['target']=='full')
    adata.append([v,f"{float(z['mean_m']):.3f} m",f"{float(g['mean_m']):.3f} m",f"{float(z['within_0_2'])*100:.1f}%",f"{float(g['within_0_2'])*100:.1f}%",'100% / 100%'])
main.append(table(['车辆','不动：平均距离','GT：平均距离','不动：距离<0.2 m','GT：距离<0.2 m','最近邻同车比例：不动/GT'],adata))
txt.append('实验 A 数字\n'+ '\n'.join(' | '.join(map(str,x)) for x in adata))
main.append(p('结果分析：车辆 81 不动时约 36.3% 的点已在目标点 0.2 m 内；车辆 52 为 21.1%。两种候选位置的最近邻均 100% 落在相同实例 ID 上，完整目标与同车目标的距离完全一致，支持这两例存在车身内部的近邻歧义，未发现这些查询点被背景抢走最近邻。'))
main.append(p('但真实运动把平均距离从 0.403 降至 0.092 m、从 0.870 降至 0.117 m，区分仍然明显。逐点看，“不动与 GT 距离相差≤0.05 m”的比例分别为 18.2%、12.2%；“不动距离不大于 GT”的比例为 17.5%、13.5%。这些是局部歧义证据，不能推出整辆车不动与真实运动等价。'))
main.append(p('真实扫描没有每个激光回波的物理点对应标签。因此，“最近邻来自同车”不能证明来自同一块车身；本实验也不能直接测出真实扫描的物理误匹配率。同车 ID 的核查使用场景内 flow_instance_id，GT 终点附近最近邻同车比例 100%，但没有额外读取原始 AV2 track UUID 做独立映射审计。'))
for v in [81,52]:
    main.append(image(f'vehicle_{v}/A_overlay.png',f'车辆 {v}：左侧不动，右侧按 GT 移动；橙色为真实目标扫描，同一坐标范围。'))
    main.append('<details><summary>展开距离分布和最近邻连线</summary>'+image(f'vehicle_{v}/A_distance_cdf.png','横轴为三维最近点距离，纵轴为累计点比例。')+image(f'vehicle_{v}/A_nearest_neighbors.png','按源点索引等间隔选取 24 个点，连到三维最近邻；线段显示 XY 投影。')+'</details>')
section('实验 B：零位移是不是损失低谷？',[
    '操作：构造 f(α)=α·GT，α 从 −0.25 到 1.50，步长 0.025，共 71 个候选。α=0 表示不动，α=1 表示真实运动。计算车辆点的精确最近邻距离、同车最近邻距离，以及原 DT 类查询得到的均值损失。GT 仅用于构造离线探针，不用于网络优化。',
    '目的：检查在真实运动方向上，从零位移走向正确运动是否需要先爬坡，并比较 DT 近似与精确几何距离是否一致。此处是车辆损失贡献的切片；其余源点固定时，这个切片乘以车辆占比就是对全场景均值损失的相应贡献。'])
bdata=[]
for v in [81,52]:
    rs=rows(r/f'vehicle_{v}/loss_slice.csv');zero=min(rs,key=lambda x:abs(float(x['alpha'])));gt=min(rs,key=lambda x:abs(float(x['alpha'])-1));near=min(rs,key=lambda x:abs(float(x['alpha'])-.025))
    bdata.append([v,f"{float(zero['dt_full_mean_m']):.3f}",f"{float(near['dt_full_mean_m']):.3f}",f"{float(gt['dt_full_mean_m']):.3f}"])
main.append(table(['车辆','DT 损失 α=0','DT 损失 α=0.025','DT 损失 α=1'],bdata))
txt.append('实验 B 数字\n'+'\n'.join(' | '.join(map(str,x)) for x in bdata))
main.append(p('结果分析：两例从 α=0 向 α=0.025 移动时，精确距离与 DT 损失都下降；零位移并不是这条方向上的局部低谷。两条曲线在约 α=0.5–0.7 有浅小起伏，但真值附近的损失明显更低。车辆 52 的精确/DT 最小采样点略偏到 α=0.975，说明几何损失的最优位置可受采样和可见表面影响。所有切片查询的网格边界裁剪比例为 0。'))
main.append(p('这不支持“零运动在几何目标上与正确运动一样好”的强解释，也未显示 DT 在这条切片上制造了独有的零运动陷阱。它仍不能排除其他运动方向、非刚性点级变形或网络参数空间中的障碍；指定 GT 路径不等于网络实际采取的优化路径。'))
for v in [81,52]:main.append(image(f'vehicle_{v}/B_loss_slice.png',f'车辆 {v} 的损失切片。精确全场景最近邻与同车最近邻两条曲线重合。'))
section('实验 C：实际优化会不会在零运动附近停留？',[
    '操作：每车运行三个种子，每次 1000 步，不触发早停。逐步记录全场景 DT loss、车辆 DT loss、车辆 EPE、预测位移大小和沿 GT 的投影进度。所有种子共用该帧对同一张 DT。投影进度 0 表示沿真实运动方向几乎未前进，1 表示投影接近 GT；它不能替代 EPE。',
    '同时在保存的损失前缀上按原 EarlyStopping 逻辑离线回放 patience=5/10/20/30/50/70，min_delta=5e-5，并按历史最低全场景 loss 选择导出步。这些是六条已执行轨迹的停止规则回放，不是新增的独立 GPU 优化，也不是队友旧快照重跑。'])
cdata=[]
for x in C:
    v=int(x['vehicle']);seed=int(x['seed']);es=rows(r/f'vehicle_{v}/earlystop_seed_{seed}.csv');p10=next(y for y in es if y['patience']=='10');p50=next(y for y in es if y['patience']=='50')
    cdata.append([v,seed,f"{float(p10['vehicle_epe_m']):.3f}",f"{float(p50['vehicle_epe_m']):.3f}",f"{float(x['export_epe_m']):.3f}",f"{float(x['minimum_observed_epe_m']):.3f}"])
main.append(table(['车辆','种子','patience=10 回放 EPE','patience=50 回放 EPE','1000步最低全局loss导出EPE','过程中最低EPE（仅诊断）'],cdata))
txt.append('实验 C 数字，EPE 单位米\n'+'\n'.join(' | '.join(map(str,x)) for x in cdata))
main.append(p('结果分析：六条轨迹都存在先接近零运动再开始恢复主要运动的阶段，首次达到车辆 EPE<0.2 m 的步数依次为：车辆 81 的 101/115/148，车辆 52 的 133/119/138。patience=10 的离线回放会在 5/6 条轨迹上导出 EPE>1 m 的预测。'))
main.append(p('同一车辆换初始化后，patience=10 能否恢复主要运动明显变化。关闭早停后，按全局损失选择的六份预测 EPE 为 0.101–0.163 m。过程中最低车辆 EPE 为 0.026–0.081 m，却不一定被全局目标选中。这里的“最低 EPE”利用了 GT，只能作诊断参考，不能作为无监督算法可用的 checkpoint 选择方式。'))
main.append(p('车辆计分点仅占源输入的 1.76% / 1.43%。按精确最近邻距离估算，只把这辆车从零流替换为 GT，整帧均值改善约 0.00547 / 0.01074 m。这个计算说明全局平均对少数车辆点的改善会被缩小；它本身不证明车辆梯度被其他点压制。需要目标权重或运动模型的受控干预，才能进一步建立因果关系。'))
main.append(p('运行时间约 11–12 s/条，包含逐步诊断、同步、CPU 取值与记录，不能与队友原模型耗时比较。1000 步是固定诊断预算，不代表已证明最优或完全收敛。'))
for v in [81,52]:
    main.append(image(f'vehicle_{v}/C_earlystop_zoom.png',f'车辆 {v}：叉号是 patience=10 回放的停止位置；右图用对数轴展示全场景 loss。'))
    main.append('<details><summary>展开完整 1000 步与投影进度</summary>'+image(f'vehicle_{v}/C_optimization.png','三个种子的完整轨迹。')+'</details>')
section('实验 D：排除遮挡和重新采样后，歧义还存在吗？',[
    '操作：取真实第一帧的车辆计分点集 P，复制成 Q=P+t。平移长度为 0.25、0.5、1、2、3、5 m，方向分别为平均 GT 的水平投影方向与水平垂直方向。共 2 辆车×2 个方向×6 档距离=24 个构造帧对。没有背景、遮挡变化或重新采样。',
    '目的：利用已知的一一物理对应点索引，直接验证最近邻是否会选择其他车身位置。本实验只计算几何距离，不运行 FastNSF；这些结果必须与原始真实两帧区分。'])
ddata=[]
for v in [81,52]:
    for name in ['GT horizontal direction','Perpendicular horizontal']:
        x=next(x for x in D if int(x['vehicle'])==v and x['direction']==name and float(x['translation_m'])==2)
        ddata.append([v,'GT 水平方向' if name.startswith('GT') else '水平垂直方向','2.000',f"{float(x['zero_nn_mean_m']):.3f}",f"{float(x['zero_wrong_physical_correspondence_fraction'])*100:.1f}%"])
main.append(table(['车辆','平移方向','零流 EPE（m）','零流最近邻距离（m）','零流最近邻非原对应点比例'],ddata))
txt.append('实验 D 数字\n'+'\n'.join(' | '.join(map(str,x)) for x in ddata))
main.append(p('车辆 81 沿 GT 水平方向平移 2 m 时，零流 EPE 明确为 2 m，但最近邻平均距离仅 0.404 m，99.6% 最近邻不是原对应物理点；沿垂直方向平移同样 2 m 时，平均距离升至 0.995 m。车辆 52 对应数值为 0.845 / 1.098 m。按正确平移移动后，24 组最近邻距离全部为 0。'))
main.append(p('这证明即使没有遮挡和重新采样，最近邻距离也可能远小于运动错误，且受车身形状与运动方向影响。但“错误索引比例高”本身不表示匹配损失很低，必须与距离和损失曲线一起解释；构造数据的物理对应索引也不能移用于真实两帧。'))
main.append(image('D_controlled_geometry.png','实验 D：构造点云对。虚线是零流的真实 EPE；右列才有已知索引对应的误匹配率。'))
section('对第二个猜想的最终判断与下一步',[
    '已证实：这些真实帧对有车身内部的几何接近；目标最近邻并未来自背景；可控平移能产生错误车身位置的近邻，并弱化对真实运动错误的惩罚。',
    '未证实：车身重叠是否直接导致原始两次失败，或者在网络参数空间制造稳定的零运动局部最优。沿 GT 的损失切片反而显示零位移有明确下降方向。新运行在足够预算下都恢复主要运动，也不能代替旧快照的因果复现。',
    '建议下一步优先做两项干预：第一，从队友服务器取回旧初始权重/Adam/RNG/DT 快照，在同一初态比较原目标与实例平衡加权目标；实例标签只作离线诊断，明确属于 oracle 干预。第二，保持物体与点数不变，系统改变已知平移方向和长度，比较优化停滞时间，而不仅比较最近邻距离。',
    '之后加入原配置下成功、位移/点数/距离相近的车辆，再扩展到未用于调参的场景。本次只有同一场景的两个失败案例、三个初始化和每帧对一张 DT，不能推断失败发生率、跨场景泛化或独立的 DT 构建方差。'])
section('文件与重跑',[
    '服务器工作目录：/root/autodl-tmp/fastnsf_overlap_study。原始 H5 在 data/source/；两个距离图在 results/vehicle_81/distance_map.pt 与 results/vehicle_52/distance_map.pt。大数据和距离图未放入下载包；对应哈希已记录，服务器保留原件。',
    '下载包含全部图、逐点距离 CSV、71 点损失切片、六条逐步轨迹、早停回放、六份车辆预测、构造实验数据、环境与来源、实际运行日志，以及实验/制图脚本。CSV 数值保留完整精度。',
    '在具备对应依赖的服务器，主实验命令：python run_overlap_study.py --root /root/autodl-tmp/fastnsf_overlap_study --iters 1000。可控实验：python controlled_overlap.py --root /root/autodl-tmp/fastnsf_overlap_study。补充制图脚本 refine_figures.py 当前使用本次服务器路径。运行前应使用新的输出目录或先保留旧 results，避免覆盖证据。',
    '主脚本会重新构建 DT，重新运行的数值可能变化。若要精确比较初始化，须显式加载本次保存的 DT；当前主脚本默认重新构建，未实现快照恢复选项。下载包中的源码与来源：'+
    '<a href="https://github.com/KTH-RPL/OpenSceneFlow/tree/72d2672a5dc74023a63849204c76c4d223734ff4">固定版本 OpenSceneFlow</a>；'+
    '<a href="https://github.com/Lilac-Lee/FastNSF">FastNSF 官方仓库</a>；'+
    '<a href="https://github.com/lrj-666930/ai206-scene-flow">团队私有复现仓库（需权限）</a>。'])
validation=[]
for v in [81,52]:
    pts=rows(r/f'vehicle_{v}/nearest_point_distances.csv');assert len(pts)==({81:753,52:630}[v])
    sl=rows(r/f'vehicle_{v}/loss_slice.csv');assert len(sl)==71 and all(float(x['clipped_fraction'])==0 for x in sl)
    for s in [42069,42070,42071]:
        hist=rows(r/f'vehicle_{v}/trajectory_seed_{s}.csv');assert len(hist)==1000
        summ=next(x for x in C if int(x['vehicle'])==v and int(x['seed'])==s)
        best=min(float(x['full_loss_m']) for x in hist);idx=max(i for i,x in enumerate(hist) if float(x['full_loss_m'])==best)
        assert int(summ['export_step'])==idx+1 and float(summ['export_epe_m'])==float(hist[idx]['vehicle_epe_m'])
        for stop in rows(r/f'vehicle_{v}/earlystop_seed_{s}.csv'):
            ref=None;bad=0;expected=None
            for x in hist:
                val=float(x['full_loss_m'])
                if ref is None:ref=val;continue
                if val<ref-5e-5:ref=val;bad=0
                else:bad+=1
                if bad>=int(stop['patience']):expected=int(x['step']);break
            assert expected==int(stop['stop_step'])
validation=['Scored point counts match 753/630','Both loss slices have 71 samples and no DT boundary clipping','Six trajectories each contain 1000 forward steps','All exports match minimum full-scene-loss step (latest tie)','All early-stopping replay steps independently recomputed','24 constructed GT alignments have zero nearest-point distance']
assert len(D)==24 and all(float(x['gt_nn_mean_m'])==0 for x in D)
(root/'validation.json').write_text(json.dumps({'passed':validation},indent=2),encoding='utf-8')
css='body{font:17px/1.8 "Microsoft YaHei",sans-serif;color:#243445;background:#f5f7fa;margin:0}main{max-width:1200px;margin:30px auto;padding:38px 48px;background:white;border-radius:14px}h1{font-size:32px;color:#12364d}h2{margin-top:42px;padding-bottom:8px;border-bottom:2px solid #168977;color:#12364d}p{margin:14px 0}.sub,figcaption{color:#607486;font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{border:1px solid #d7e0e8;padding:10px;text-align:left}th{background:#eaf3f6}figure{margin:24px 0}img{max-width:100%;height:auto}details{padding:14px;background:#f7fafc;margin:18px 0}a{color:#147d91}@media print{main{margin:0;padding:10px}figure,table{break-inside:avoid}}'
(root/'实验报告.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FastNSF 重叠假说实验报告</title><style>'+css+'</style><main>'+''.join(main)+'</main></html>',encoding='utf-8')
# Full plain-text version includes prose generated after each section.
from html.parser import HTMLParser
class Plain(HTMLParser):
    def __init__(self):super().__init__();self.items=[];self.image=False
    def handle_starttag(self,tag,attrs):
        if tag in ['h1','h2','p','tr','figure','summary']:self.items.append('\n')
        elif tag in ['td','th']:self.items.append(' | ')
    def handle_endtag(self,tag):
        if tag in ['h1','h2','p','tr','figcaption','summary']:self.items.append('\n')
    def handle_data(self,data):self.items.append(data)
plain=Plain();plain.feed(''.join(main));(root/'实验分析.txt').write_text(''.join(plain.items),encoding='utf-8')
(root/'README.txt').write_text('先打开 实验报告.html（已内嵌所有图），或阅读 实验分析.txt。results/ 含 PNG、CSV、JSON 与六份预测。\n原始 H5 和 DT 张量保留服务器，不含在包内。脚本与环境记录位于本目录。\n',encoding='utf-8')
checksums={str(x.relative_to(root)):hashlib.sha256(x.read_bytes()).hexdigest() for x in root.rglob('*') if x.is_file() and x.name!='checksums.json'}
(root/'checksums.json').write_text(json.dumps(checksums,ensure_ascii=False,indent=2),encoding='utf-8')
bundle=root.parent/'FastNSF_overlap_complete.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for x in root.rglob('*'):
        if x.is_file():z.write(x,str(Path('FastNSF_overlap')/x.relative_to(root)))
print('REPORT_READY',root/'实验报告.html');print('BUNDLE_READY',bundle,bundle.stat().st_size);print('VALIDATION',len(validation),'checks passed')
