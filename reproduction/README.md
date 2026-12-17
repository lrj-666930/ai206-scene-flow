# G3 一键复现 · M1 自适应迭代 + CUDA Graph

**[下载 G3 一体包](https://github.com/lrj-666930/ai206-scene-flow/releases/download/fastnsf-reproduce-20261213/FastNSF_G3.zip) · [直接看五组结果](G3_summary.csv) · [G3 实现](../experiments/fastnsf-graph-controls-20261213/code/accelerated.py)**

G3 用训练好的 32/16 MLP 预测再算 160 轮的收益。预测超过 0.05 米时，M1 继续优化并跳过这段时间内的重复完整检查。CUDA Graph 重放重复的 GPU 计算，减少每轮调度开销。包内含冻结模型、代码、预测和运行记录，无需重新训练或登录旧服务器。

| 同批对照 | 动态 EPE ↓ | 平均耗时 ↓ | 救回数 ↑ |
|---|---:|---:|---:|
| **G3（最终方法）** | **0.2335 m** | **0.933 s** | **13/19** |
| A_CG 原始早停 + CUDA Graph | 0.4211 m | 0.340 s | 0/19 |
| B500_CG 固定 500 轮 + CUDA Graph | 0.2037 m | 1.295 s | 19/19 |

在同一测试场景的 31 个帧对上，G3 相比 A_CG 动态误差降低 44.5%，每对多用约 0.59 秒。相比 B500_CG 平均用时减少约 28%，少救回 6 例。两个种子、两轮计时，按帧对和种子去重。19 是固定 500 轮能救回的失败组合数，定义见下文。

### 普通电脑先核对精度

1. 登录有权限的 GitHub 账号，只下载 **FastNSF_G3.zip** 并完整解压。里面的 FastNSF_reproduce.zip 保持压缩。安装 64 位 Python 3.12。
2. 进入 G3 文件夹，Windows 双击 **verify.cmd**，或在终端执行 `python one_click.py`。首次需联网安装依赖并下载约 1.36 GB 示例数据，建议留出 5 GB 空间。已下载原始数据可用 `python one_click.py --zip "/path/to/demo-data-v2.zip"`。
3. 看到 PASS 后打开 **runtime/G3_summary.csv**。第一行是 G3，随后是四个基线。CPU 根据归档逐点预测和真值重新计算精度与救回数，时间列沿用 RTX 4090 D 的历史测量。

### NVIDIA GPU 重新测量精度和速度

在 Linux 按下文 GPU 环境说明装好依赖后，在 G3 目录执行 `python one_click.py --gpu`。程序使用当前 Python 环境，准备数据和距离场，通过等价性检查后执行 G3 与四个对照共 620 次。输出 runtime/G3_summary.csv 和 runtime/FastNSF/rerun/graph_controls/results/comparison.csv。再次运行可用 `--runtime run2` 保留旧输出。耗时取决于硬件，重建距离场也可能影响结果。新入口已在 CPU 实测，尚未在新 GPU 上完整重跑。

---

## 完整项目复现与环境配置

### 分开下载复现包与历史工具（已下载 G3 包可跳过基础复核）

1. 登录有仓库读取权限的 GitHub 账号，从[复现版本](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/fastnsf-reproduce-20261213)下载 `FastNSF_reproduce.zip`。保留原文件名，无需解压。拿到仓库源码，或下载并解压同页的 `FastNSF_tools.zip`。两种方式任选一种。
2. 安装 64 位 Python 3.12，进入源码中的 `reproduction` 目录，把复现包放在这里。首次运行需联网安装依赖和下载约 1.36 GB 的 [OpenSceneFlow demo 固定版本](https://huggingface.co/kin-zhang/OpenSceneFlow/blob/e16957f1b6093c912c7f90844b8a023e419145ff/demo-data-v2.zip)。请遵守数据源使用条件。建议先留出 5 GB 磁盘。原始 H5 和服务器凭据不随包发布。
3. Windows 双击 `verify.cmd`，或在此目录执行下面一行。脚本会校验包的 SHA-256，在本目录创建独立环境、抽取四个场景的指定帧并核对数组，随后复算预测。若下载失败，可先从上方数据源下载原始 ZIP，再用第二行代替第一行。

```bash
python one_click.py
# 已下载原始数据时
python one_click.py --zip "/path/to/demo-data-v2.zip"
```

看到 PASS 后打开 `runtime/FastNSF/checked_metrics.csv`，对照[实测复核表](checked_metrics.csv)。只检查预测文件完整性可用 `python one_click.py --check-only`，这一步不会计算误差。已安装 requirements-cpu.txt 的环境可加 `--current-env`，复现包在其他位置可加 `--package 文件路径`。不要用 python -O。复现包 SHA-256 为 `528228fb44388e5579cb29c4a99f895f3c6943a4af8be7e956456915e088c409`。

## 看懂复核结果

动态 EPE 指运动点预测终点与真实终点之间的平均距离，越小越好。以下为同一测试场景的 31 帧对、两个种子，误差按运行等权平均。时间来自原 RTX 4090 D，CPU 复核不能重测 GPU 速度。

|策略|动态 EPE（米）|救回数|历史平均秒数|
|---|---:|---:|---:|
|原始早停 A|0.4211|0/19|0.788|
|原始早停加 CUDA Graph|0.4211|0/19|0.340|
|固定 500 轮|0.2037|19/19|3.885|
|固定 500 轮加 CUDA Graph|0.2037|19/19|1.295|
|G3 自适应加 CUDA Graph|0.2335|13/19|0.933|

A 的动态 EPE 大于 0.2 米，固定 500 轮后降到 0.2 米以内或恰好 0.2 米，且下降至少 0.1 米，才算可恢复。候选达到同一改善标准才算救回。按帧对和种子去重，重复计时不增加分母。固定 500 轮的 19/19 来自定义。G3 比固定 500 轮加图更快，少救回 6 例。不能据此断言在其他场景同样有效。

六批记录覆盖 64/32、24/12、追加轮数、门槛、GPU 加速和五组对照。220 份唯一预测对应 3,844 条运行记录。本次复算最大逐次误差差值为 2.80×10⁻⁷ 米以内。可用 `python runtime/FastNSF/check_cpu.py --restore graph_controls --check-only` 还原该批 620 份预测，其他批次名见该脚本的 --help。

## 更多 CPU 检查与从头训练

下文命令均在 reproduction 目录执行。先激活环境，Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux 使用 `source .venv/bin/activate`。以下命令按需选用。

```bash
python check_early.py
python -m pip install -r requirements-train.txt
python train_mlp.py
python run_history.py check
# 单独下载 Release 的 coarse_01.zip 至 coarse_06.zip，放入同一个目录，不解压
python check_coarse.py /path/to/parts
```

- 早停检查重算 155 行逐帧表中的平均优化时间、动态误差和点数加权总误差，核对车辆 81、52 的 14 条记录与快照标识。原 V100 的完整初态和旧环境不在此包内，不能据此声称逐点重跑了最早的实验。
- 训练从 64 条训练及验证轨迹重建监督。用当前导出预测和再算 20、80、160 轮时实际导出预测的动态 EPE 差作为收益，保留负收益。19 项[特征](feature_schema.json)不含真值。训练集两场景 582 行，验证集一场景 197 行，测试场景不参与拟合。固定种子 42069，标准化后训练 32/16 MLP，验证集选择门槛。新权重写入 runtime/refit，不会替换后续对照使用的冻结模型。再次训练请指定新的 --out。
- [本机训练核对](refit_check.json)显示 779 条样本逐项一致，验证集收益预测平均绝对误差 0.23529 米，门槛 0.05 米，197 次判断与归档全部相同。这个误差衡量收益预测，和表格里的场景流误差含义不同。训练使用归档轨迹，从点云重新生成轨迹需运行下节 adaptive。
- 粗算到全点精修单独保存 1,052 份唯一预测。脚本会在 runtime 重组约 1.2 GB 审计包，逐点核对 2,068 份输出，包含 1,488 次正式限时对照。最大差值低于 3.36×10⁻⁷ 米。复核通过后见 runtime/coarse_audit.json。
- check 检查代码、划分和输入。该步骤不启动 GPU。历史运行脚本会拒绝复用同名输出目录，可用 --out 指向新目录。

## Linux 与 NVIDIA GPU 重跑

建议独立 Python 3.12 环境、Git、Bash、支持 CUDA 12.8 的驱动与编译工具链、C++ 编译器。先完成一键数据准备并激活环境。仅加载可信且校验通过的模型。63 份距离场解压后约 16.53 GB，另留空间给输出。

```bash
python -m pip install -r requirements-train.txt matplotlib==3.10.5 ninja setuptools==69.5.1 wheel
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install FastGeodis==1.0.5 --no-build-isolation --no-deps
python runtime/FastNSF/rerun_gpu.py --check-inputs
# 可选，持有完整的 63 份原缓存时先恢复
# python restore_dt.py /path/to/original_dt
python run_history.py rebuild
python runtime/FastNSF/rerun_gpu.py --smoke
python runtime/FastNSF/rerun_gpu.py
python runtime/FastNSF/rerun_gpu.py --experiment MLP_gpu
```

rebuild 使用原逻辑按需创建缺失距离场，复用已有文件。查看 runtime/FastNSF/source/dt_audit.json 的 same_file 和 same_tensor，分别表示文件字节与张量值是否匹配。若数值不一致，请标注为重建版。原缓存独立于公共数据源，基础包不包含它。不同 GPU、编译版本和计时条件会影响测量。五组对照完成后检查 runtime/FastNSF/rerun/graph_controls/results 下 progress.json 的 state 为 complete，再读取 comparison.csv、paired.csv、equivalence.csv 和 prediction_audit.json。

下列各行独立启动一批实验，输出放在 runtime/history 对应子目录。按需运行，勿同时测速。coarse 的缓存硬链接需要同一文件系统。overlap 需提供原始 demo ZIP。

```bash
python run_history.py overlap --zip /path/to/demo-data-v2.zip
python run_history.py adaptive
python run_history.py mlp
python run_history.py coarse
python run_history.py width64
python run_history.py width24
python run_history.py budget
python run_history.py threshold
```

依次对应车身重叠诊断、重新生成长轨迹并训练和评估 A～E、M0～M4、少点粗算再全点精修、64/32、24/12、首次 160 后续 80 等窗口对照、提高追加门槛。使用冻结划分的 24 个训练、8 个验证、31 个测试帧对。原历史脚本中的服务器路径由入口替换，旧账号无需使用。新入口已完成本地 CPU 核验和输入检查，尚未在全新 GPU 环境完整重测。

### 全新环境验证发现的构建依赖

FastGeodis 1.0.5 的构建脚本导入 `pkg_resources`。未固定 setuptools 时，全新环境可能安装到已移除该模块的版本，导致构建失败。上面的命令固定为本次独立干净环境实际验证过的 `setuptools==69.5.1`。原始失败日志、修复后的第二次干净环境验证和 GPU 结果见 [全新环境验证](fresh_gpu_verification_20261217/README.md)。这项修复不改变优化器、模型、停止规则或评价器。

