# 环境与复核

实验目录 `/root/autodl-tmp/oracle-v1/`。GPU 为 RTX 4090 D，驱动报告显存 49,140 MiB。沿用 [D1 的环境](../data-generalization/d1/REPRODUCE.md)、[R0–R5 数据](../reward-label-ablation/reproduction.md) 与服务器代码提交 `50235ca2b6e21d852908b1ad369d920bf387b49e`。本地分支从 `be872799ee90f558c1d1e7509a5483457a6e22af` 创建。

## 从实验表重新分析，无需 GPU

在仓库根目录使用安装 NumPy、pandas、Matplotlib 的 Python。

```bash
cd docs/g3/experiments/local-stopping-oracle
python -B scripts/check.py
python -B scripts/verify.py
python -B scripts/report.py
```

[单元测试](scripts/check.py)包含同一实例动静点分离、无编号动态点、并列最早轮、空类别和随机嵌套性检查。统计和图直接读 tables。无需训练控制器。

## 从原始环境复跑

以下命令针对原 AutoDL 克隆环境。从含本实验的仓库根目录执行，运行前必须有下列同级目录。仓库不提供 AV2 原始数据或私有服务器访问。需向团队取得归档，不能仅凭 Git clone 重建相同距离图。

- `fastnsf_adaptive/` 提供原始四场景 H5、split.json、原距离图与 results/E_mlp.pkl。
- `g3-d1-v1/` 提供 py、repo、dataprocess、held.py、masks.zip、三个回归 H5、dt_cache 和依赖。[提取脚本](../data-generalization/d1/held.py)读取官方 Validation 分卷。AV2 按许可证取得后挂载在 `/root/autodl-pub/argoverse2.0-sensor/`。
- `g3-reward-v1/` 提供 exclude.txt、manifest.json 及回归预测。另需 `loss1220/` 原有清单与 CSV 用于排除历史场景，`fastnsf_graph_controls_20261213/results/runs/` 提供历史主场景参照。不可加载不可信来源的 pickle。

```bash
set -eu
src=$PWD/docs/g3/experiments/local-stopping-oracle
work=$(mktemp -d /root/autodl-tmp/oracle.XXXXXX)
cp "$src"/scripts/*.py "$work/"
cd "$work"
d=../g3-d1-v1
export PYTHONPATH=$d:$d/scoring:$d/lazy:$d/jit:$d/deps:$d/tab:$d/vision:$d/extra:$d/fix:../fastnsf_adaptive/code
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$d/py -Bu prepare.py
for f in "$src"/manifests/*.csv; do cmp "$f" "manifests/$(basename "$f")"; done
$d/py -Bu check.py
screen -dmS oracle_run -L -Logfile run2.log $d/py -Bu run.py
# 等待 run2.log 出现 RUN_OK
$d/py -Bu aggregate.py
$d/py -Bu report.py
```

检查 screen -ls 后才可在同一目录续跑已退出的 run.py。每个帧对、初始化通过 pred.npz 校验并写完 result.json 后才算完成。新生成的本对距离图只在两个种子全部核验后释放。历史距离图仅读取。距离场算子可能不确定，重新生成开发集距离图不保证逐位重现。要核对已归档数值，在原工作目录用上述环境执行 aggregate.py，依赖 runs、原输入和历史参照，会重建统计表。

## 候选与评分

[数据准备](scripts/prepare.py)按完整 ID 排除历史场景，排序后用 Python Random(20261220) 打乱。首先封存 20 个未来场景，随后 20 个开发场景。未来场景只存 ID、来源和计划规模，不提取城市、时间戳、帧对或真值。开发场景从有官方掩码的相邻对按时间等距抽取 10 对，再验证有效点，不按动态幅度筛选。历史场景用旧帧键，主场景补提类别后逐帧比较输入和标注，并检查实例编号的一一映射。

[轨迹脚本](scripts/run.py)复用 [CUDA Graph 实现](../../../../experiments/fastnsf-graph-controls-20261213/code/accelerated.py)。同一帧对两个种子共用距离图。用已缓存网格的原点和间距调用原插值函数。原始 DT 均值损失、128 宽 8 层 ReLU、Adam 0.008、耐心值 10、min_delta 0.00005。G3 使用原 19 维输入、32/16 层和 160 步预测严格大于 0.05 m 时追加的规则。到原 G3 停止时保存输出，随后只继续原优化至 500 步。历史最低 DT 损失并列时沿用原代码取较晚输出，Oracle EPE 并列取较早预算。每个预算记录可取得的历史最优输出，另加入 G3 实际停止预算及其导出流。即时对照使用当前流，加入 G3 导出步的对应流。每场景首对同时按 10、20、50 间隔分析。

[离线选择](scripts/oracle.py)只在完整优化后读取 GT。源点去地面、限范围，使用有效流、官方掩码和 35 m 半径；去自车运动后长度 ≥0.05 m 为动态。D 的静态点共用时间，动态点按正实例号分开，非正编号归入剩余组。逐点最优按单帧对候选矩阵在内存内计算，只持久化获选步及组合预测。不同物体的近优集合按离散预算比较，不把中间缺失轮次补成连续区间。

[复核脚本](scripts/aggregate.py)从有效源索引与残差预测重新计算 EPE。FD、FS、BS 按已有 OpenSceneFlow 的类别和运动规则；Three-way 逐帧三类齐全才取等权均值，另列 three_class_mean。Dynamic BNEPE 先按官方类别和速度桶累积再归一化，不平均逐帧 BNEPE。空集合记 NA，详见 nFD、nFS、nBS 及各有效数。主结果先平均同一对的两个种子，再平均帧对，再等权平均场景。相对收益既报告组均值之比，也报告逐场景比值分布。统计单位是场景，Bootstrap 固定 20261220，有放回抽取 20 个场景 10,000 次，取均值的 2.5% 和 97.5% 分位。
