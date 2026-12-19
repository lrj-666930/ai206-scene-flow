# G3 数据规模实验 · 初步审计

## 收尾结论（以用户新实例终端输出为证据）

环境兼容性检查通过。原 126 条历史轨迹均满足 trace 最后 step=metrics.steps=500，trajectory_issues 为空，必需的 decisions.json、prediction.npz、objects.csv 均存在。检查范围是末步与文件存在性，尚未对所有预测数组及特征标签逐条重算。

独立审计目录为 /root/autodl-tmp/g3-audit.ys8r4j_u，完整机器可读记录在 audit.json。新实例从验证场景 3b3570b4-7b0b-3268-a571-b0889dbf40b6 的源帧 315971917159854000，种子 42069，执行原 trajectory 模式 500 步，smoke_pass=true，历史最低 loss 导出步为 499，原早停首次请求出现在 139 步。实际整体 EPE=0.05857393890619278 m，动态 EPE=0.12805470824241638 m，静态 EPE=0.05040333792567253 m；计分 35392 点，其中动态 3724 点。该指标沿用 adaptive.py 的 dynamic 定义，不能直接改称标准 FD。

本次 total_seconds=6.942993298172951，setup_seconds=1.1016461327672005，loop_seconds=5.84134716540575，check_seconds=1.212945781648159。profile=true，循环时间包含诊断，不是 G3 正式推理基准，不能据此直接估算全部 D1-D4 训练/评估耗时。

## 克隆环境与数据盘

依据用户在北京 B 区新实例执行的终端输出，RTX 4090 D 49140 MiB，检查时无进程。驱动 580.76.05 显示支持 CUDA 13.0。实际 nvcc 12.8.93，PyTorch 2.8.0+cu128，Python 3.12.3，FastGeodis 1.0.5，NumPy 2.3.2，h5py 3.16.0，scikit-learn 1.9.1。CUDA 前反向和 FastGeodis 三维 GPU 测试通过。

数据盘 /root/autodl-tmp 总计 50G，已用 30G，可用 21G（df 取整）。其下 fastnsf_coarse_fine_20261211/env 为原 Conda 环境（7.5G），fastnsf_adaptive/data 为四份 H5（235M），fastnsf_adaptive/results 为混合结果（16G，不能当作纯轨迹大小）。fastnsf_graph_controls_20261213/code 内有 split_original.json、run_gpu.py、controls.py 和 upstream/fastnsf.py。fastnsf_mlp_gpu_20261213/results/models/G3.pkl 路径可见，48714 字节，SHA-256 92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c。恢复前 /root 下未发现 .git，恢复位置见准备报告。

## 数据隔离

原训练 0a8a4cfa、8de6abb6 各 12 对，验证 3b3570b4 共 8 对，旧测试 25e5c600 共 31 对。两种子 42069、42070 分别产生训练 48、验证 16、测试 62 条合计轨迹。原训练仅有 24 个不同帧对。

[准备状态和正式独立测试集](preflight-report.md) · [检查脚本](finish_audit.py)

