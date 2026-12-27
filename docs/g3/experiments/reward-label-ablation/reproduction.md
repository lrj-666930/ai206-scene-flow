# 复现与核查

在 RTX 4090 D 上使用 [D1 环境及数据](../data-generalization/d1/REPRODUCE.md)，保留原训练 H5、原 63 张距离图、原始 E_mlp.pkl、D1 权重与三个回归场景的 H5 和距离图。代码依赖 D1 的 repo、held.py、masks.zip、预处理依赖和固定的 OpenSceneFlow 评分源码。原训练目录与 D1 工作目录并列。服务器本次独立目录为 `/root/autodl-tmp/g3-reward-v1`。以下从仓库根目录运行，在新目录复验。不要在历史目录直接覆盖文件。

```bash
set -eu
work=$(mktemp -d /root/autodl-tmp/reward-repro.XXXXXX)
cp docs/g3/experiments/reward-label-ablation/scripts/* "$work/"
cd "$work"
d=../g3-d1-v1
gpu=../fastnsf_adaptive/code
export PYTHONPATH=$d:$d/scoring:$d/lazy:$d/jit:$d/deps:$d/tab:$d/vision:$d/extra:$d/fix:$gpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$d/py -Bu test_rewards.py
PYTHONPATH=$gpu $d/py -Bu collect.py 3
$d/py -Bu fit.py pilot
$d/py -Bu freeze.py
screen -dmS reward_collect -L -Logfile collect.log env PYTHONPATH=$gpu $d/py -Bu collect.py 128
screen -dmS reward_val -L -Logfile val.log env PYTHONPATH=$gpu $d/py -Bu online.py
screen -dmS reward_pipeline -L -Logfile pipeline.log bash proceed.sh
# 等 pipeline.log 出现 TEST_OK 后
$d/py -Bu analyze.py
$d/py -Bu plot.py
```

中断时先检查 screen -ls 和日志。只在旧进程退出后从相同目录重启相应命令。按帧对核验文件、逐种子权重校验值、在线结果及预测摘要续跑。新目录生成的距离图在本对两种初始化校验后释放。跨运行新建的 FastGeodis 距离图可能不同，不能保证逐比特复制本次分数。要精确复核本轮，应对本轮留存预测运行 analyze.py。不要加载来源不明的 pickle。

## 评分和控制实现

- [原始生成器](../../../../experiments/fastnsf-adaptive-20261209/adaptive.py) 的 Observer.extract 依次提取步号、当前损失、最近十步损失下降量和标准差、采样距离均值与 90 分位、流长均值与 90 分位、相邻观察的流变化、组距离最大值与 90 分位、组流长最小值与中位数、点数与组数的 log1p、探针收益、相对收益、尺度和方向。2 m 网格中选高残差组做 0.1/0.5 m 四方向平移探测。GT 仅用于离线监督与评价。
- [采集](scripts/collect.py)在原 trajectory 决策点给截至当前最低 DT Loss 的流评分，相等时取较晚步。首次早停后每 20 步观察一次。只训练能完整覆盖 160 步的状态，三个窗口分别计算当前误差减 20、80、160 步后误差。缺类时整条状态从六组共同训练集排除，冻结模型保留。
- [训练](scripts/fit.py)仅在训练集拟合 StandardScaler，MLPRegressor 为 32/16 ReLU、平方误差、Adam、学习率 0.001、alpha 0.1、最多 600 轮、early_stopping=False。训练种子 42069/42070/42071，FastNSF 初始化种子 42069/42070。
- [在线执行](scripts/online.py)复用 [CUDA Graph](../../../../experiments/fastnsf-graph-controls-20261213/code/accelerated.py)。FastNSF Adam 学习率 0.008，patience 10，min_delta 0.00005。只在第 3 个输出严格大于阈值时追加 160 步，截到 500。A_CG 按原早停且安全上限 5000，B500_CG 固定 500。每个验证帧对的两个种子分别检查冻结 G3、立即停止、持续追加三条路径的停止步、导出步、逐点预测哈希和分数。回放不用于计时。
- [阈值搜索](scripts/calibrate.py)对每个模型取训练预测的 101 个等距分位点、略低于最小预测的值及 −0.05、0、0.05。A 固定 0.05 m。B 以同训练规模和种子 R0 的 A 平均步数为上限，在满足预算的候选中最小化验证 Three-way。C 以同规模同种子 R0 的 B 平均步数为目标，在 ±5% 内最小化验证 Three-way，达不到则选偏差最小者。同分优先步数少、再优先接近 0.05。测试不参与校准。
- [评估](scripts/analyze.py)沿用 [D1 官方评分入口](../../../../experiments/g3-heldout-av2-20261216/score.py)。源点去地面并限制在 ±51.2 m、垂直 ±3 m，叠加有效流、可用时的评估掩码及半径 35 m。Dynamic 按去自车运动后的 GT 长度 ≥0.05 m 划分，FD 还要求前景，FS 和 BS 分别为静态前景和背景。训练精简 H5 用正实例号标识前景，上游与类别同步赋值。官方 FD 采用 CPU 刚体变换，原 Dynamic 用原始 GPU 变换。Three-way 为三项等权均值，Dynamic BNEPE 按类别速度桶合并。每个模型的 EPE 先在帧内算，再等权汇总帧对和初始化。
- [在线测试](scripts/benchmark.py)按帧与初始化打乱方法次序，模型权重和阈值都相同的 A/B/C 共用一次在线结果。计时包括建模、距离图构建开销、图捕获、优化、决策和预测回传，排除 H5 读取、固定距离图加载、事后评分和写盘。
- 追加比例为至少追加一次的运行数除以总运行数，平均追加次数包含零次，封顶率按实际步数等于 500 统计。共同状态取首次决策及每次完整追加后仍可再追加 160 步的位置。Three-way 收益严格大于零为正例。错误早停为 FN/停止数，无效追加为 FP/追加数，精确率 TP/追加数，召回率 TP/正例数，F1 为 2TP/(2TP+FP+FN)。MAE 和相关性针对各自目标。沿用项目 failure_flags 的阈值，A_CG Dynamic >0.2 m、B500_CG ≤0.2 m 且改善 ≥0.1 m 算可恢复，候选也满足后两项算救回。空分母不报零。
