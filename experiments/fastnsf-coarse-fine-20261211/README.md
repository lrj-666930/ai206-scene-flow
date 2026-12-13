# FastNSF：先少点、后全点的限时加速实验

[统一复现入口](../../reproduction/README.md) · 下文保留原实验记录。换机器请使用统一入口准备数据和重建距离场。

**已实际跑完：336次验证、186次未限时参照、1488次正式限时对照、36条诊断，导出2068份预测。CPU单元检查10项、GPU等价性审计18项全部通过。2068份预测已独立重算EPE；20条案例步骤重建的终点与正式预测逐点完全一致。**

本轮未得到可替代M1的整体加速。CF在三个预算下的平均动态EPE均高于实际用时几乎相同的FULL对照；0.8秒档有局部失败救回收益，但没有同时改善总体误差与耗时。

[中文PDF报告](artifacts/report/少点到全点实验报告.pdf) · [HTML报告](artifacts/report/少点到全点实验报告.html) · [汇总CSV](artifacts/report/summary.csv) · [未限时参照CSV](artifacts/report/reference_summary.csv) · [逐帧CSV](artifacts/report/per_frame.csv)

|目标上限|方法|实际均时/秒|动态EPE/米|可恢复失败救回|
|---:|---|---:|---:|---:|
|0.5|原始早停A|0.456|0.5814|0/38|
|0.5|M1|0.492|0.5835|0/38|
|0.5|FULL全点持续优化|0.475|0.5783|0/38|
|0.5|CF先少点后全点|0.475|0.6328|1/38|
|0.8|原始早停A|0.634|0.4689|0/38|
|0.8|M1|0.767|0.4341|2/38|
|0.8|FULL全点持续优化|0.775|0.4000|6/38|
|0.8|CF先少点后全点|0.775|0.4410|8/38|
|1.0|原始早停A|0.710|0.4434|0/38|
|1.0|M1|0.939|0.3661|6/38|
|1.0|FULL全点持续优化|0.974|0.3299|10/38|
|1.0|CF先少点后全点|0.975|0.3780|4/38|

每行124次运行（31帧对×2个初始化×2轮计时）；救回分母38是19个可恢复帧对与初始化组合的2轮重复，不是38个独立物体。参数只在验证集选择：8192点、前25%剩余预算用少点。

**预算限制须一并看：**M1有约0.10秒的最大超时，因为一次完整检查不能中途打断。本轮是相同目标上限的实际执行比较，不宣称逐帧严格等时。CF/FULL没有观测到超时，实耗时几乎相同，是验证少点本身是否有效的主对照。完整未限时M1在本轮统一框架下为2.425秒、动态EPE0.2335米；CF更短的耗时未保留这一精度。

1秒档平均源点约44056个，选点耗时约50.8毫秒。少点轮次约6.82毫秒，全点对照轮次约7.44毫秒，点数减少没有同比减少每轮固定成本；CF反而平均只完成119.7轮，FULL为126.4轮。本轮没有做足以确认CPU瓶颈的性能剖析。

## 改了什么

- A：原始早停，patience=10、min_delta=5e-5、上限5000次；限时对照另外加相同墙钟上限。
- M1：复用此前已训练的32/16 MLP，阈值0.05，决定追加时承诺160次；承诺期间每20次只保留位移历史，省去不能改变动作的完整检查。
- FULL：全部源点优化到时间预算，是区分“多算了”和“少点优化有效”的必要对照。
- CF：先按空间小格选部分源点优化，再恢复全部源点细化。保留网络参数和Adam状态；完整目标距离场始终保留。最终输出覆盖全部源点。

少点阶段每个非空XY格至少取一个代表点，其余名额按点密度分配。损失按每格原始点数/采样点数加权，以近似原始逐点平均目标；固定采样依然可能丢失小物体细节，必须看物体级结果。每20次少点优化增加一次全点检查，检查费用计入。最优输出只按**实际计算过的全点损失**选择，禁止混比少点和全点损失，禁止按GT EPE挑输出。

## 数据与规模

复用已固定的精确帧对清单`split_original.json`。输入H5经过抽帧，不能用文件内相邻key重新猜帧对。

4个场景：训练场景各12对、验证8对、测试31对；合计63对。本轮不训练新MLP，两个训练场景用于数据完整性核对。只在验证集选择少点上限4096/8192与阶段比例0.25/0.5，测试集不可调参。

时间上限0.5/0.8/1.0秒，2个初始化种子，正式计时重复2轮：336次验证、1488次正式对照、186次未限时参照，另有4次流程验证、18次等价审计及独立诊断。测试只有一个此前研究过的场景，不能宣称跨场景泛化。

## 公平性与计时

相同帧对、初始化种子、预处理、固定距离场。CUDA距离场构建有非确定性，优先复用此前保存的63份冻结参考场；缺失时才生成。每次运行仍实际重建并收取构建费用，然后使用相同参考值。新GPU上重新运行所有方法，不能直接引用旧报告的耗时。缓存通过硬链接复用，避免重复占用16GB磁盘。

计时包括网络/Adam初始化、距离场重建、采样、检查、优化和全点预测传回CPU，不含磁盘IO及GT评分。CUDA同步。核函数不能中途打断，记录每次超时量；预算不足时至少执行一次真实全点预测并报告超时，绝不虚构“零成本”结果。A/M1可能提前停止，因此“同样时间上限”和“实际消耗时间相同”应分开解释。

`audit`逐点验证未限时A、M1、B与归档实现一致。审计失败则停止，不进入正式对照。GT只用于事后评分、恢复性定义和图表诊断，不参与选点、控制和输出选择。

失败救回定义、正常案例额外计算、变差阈值、计时范围等在`protocol.json`预先固定，阈值敏感性另外导出。不把固定500次也修不好的案例计入可恢复失败漏检。

## 复现命令

先检查服务器GPU、磁盘与CUDA/PyTorch环境，安装与驱动相容的PyTorch，再安装依赖。原环境使用torch2.8.0、FastGeodis1.0.5；FastGeodis需匹配CUDA构建工具，不能直接套用错误CUDA轮子。依赖中sklearn版本应与已有pickle匹配，不能静默忽略版本警告。

```bash
python -m pip install -r requirements.txt
# 若FastGeodis需要从源码编译：
MAX_JOBS=4 python -m pip install FastGeodis==1.0.5 --no-build-isolation --no-deps
bash run.sh /absolute/path/to/subset /absolute/path/to/new_results
```

克隆服务器上可直接使用已有独立环境，并在新结果目录重跑：

```bash
export PATH=/root/autodl-tmp/fastnsf_coarse_fine_20261211/env/bin:$PATH
export DT_CACHE_SOURCE=/root/autodl-tmp/fastnsf_adaptive/results/dt_cache
export REPORT_FONT=/absolute/path/to/chinese-truetype-font.ttc
bash run.sh /root/autodl-tmp/fastnsf_adaptive/data /root/autodl-tmp/cf_reproduction/results
```

若服务器没有中文字体，省略`REPORT_FONT`；测量和案例覆盖照常完成，将结果复制到有中文字体的分析机器生成报告。现有测量目录的源码指纹已冻结，复现应使用新的结果目录。

需要分步运行时：

```bash
python experiment.py --stage inspect --data /data/subset --split split_original.json --out /results/cf
python experiment.py --stage smoke --out /results/cf
python experiment.py --stage audit --out /results/cf
python experiment.py --stage validate --out /results/cf
python experiment.py --stage references --out /results/cf
python experiment.py --stage evaluate --out /results/cf
python experiment.py --stage diagnose --out /results/cf
python posthoc_cases.py --out /results/cf
python replay_cases.py --out /results/cf
python make_report.py --out /results/cf --font /path/to/chinese-truetype-font.ttc --data /data/subset
```

本轮测量代码固定为`8dca5ec00882a735ba7db5cf13c97567a29de7ae`。报告分析脚本在测量后补充了中文讲解、实际耗时统计及图表，未改变远端测量引擎。完整交付保留测量源码快照与单独分析源码，避免将两者的版本混为一谈。

输出包括逐帧metrics/决策/预测/物体CSV、验证冻结参数、环境/源码指纹、PNG/SVG、内嵌图片HTML和中文PDF。正式产物不完整时报告生成器拒绝编造图表。相同结果目录允许断点续跑，但源码或协议发生变化必须更换输出目录。

PDF生成后必须逐页渲染、检查中文和图像版式，再交付。

## 本机检查（不需要CUDA）

```bash
python -m unittest discover -s . -p 'test_core.py' -v
python -m unittest discover -s . -p 'test_engine_cpu.py' -v
```

前者检查空间覆盖、采样权重、确定性、M1承诺状态与失败统计；后者使用真实PyTorch网络与Adam、合成距离函数检查阶段切换、全点输出、预算不足时的真实超时和原始预算行为。合成距离函数不调用FastGeodis，不用于准确率和速度结论。

## 当前服务器

已切换至克隆数据盘与系统盘的新服务器，GPU为RTX4090D（约48GB显存）。独立环境为`/root/autodl-tmp/fastnsf_coarse_fine_20261211/env`，由原环境离线克隆，不修改原base环境。已有四个场景H5、63份冻结距离场和MLP权重。登录凭据不进入脚本、日志或报告。

CF是预算型少点到全点方案，本身不包含M1的可疑案例判断。FULL对照用于单独判断改变点数是否有效；不能将CF的效果解释成MLP判断能力提升。
