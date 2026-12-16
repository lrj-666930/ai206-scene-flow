# 两个 FastNSF 失败案例的 SeFlow 互补对照

在同一 AV2 demo val 场景，按原车辆实例编号重新提取两个动态实例。双方使用同一组源点、FastNSF H5 真值和计分掩码。结果全部来自 **CPU 归档复算**。FastNSF 列采用原 31 对基线中的失败预测，SeFlow 列采用原 31 对推理归档。

| 车辆 | 计分点 | FastNSF EPE（m） | SeFlow EPE（m） | SeFlow 平均预测位移 / 真值（m） |
|---|---:|---:|---:|---:|
| 81 | 753 | 2.035479 | 0.244132 | 2.230791 / 1.999117 |
| 52 | 630 | 2.030559 | 0.124600 | 2.064244 / 2.060110 |

![双车归档预测 EPE 对照](vehicle-comparison.png)

[PDF](vehicle-comparison.pdf) · [实例 CSV、帧对与逐份预测 SHA-256](instances.csv) · [提取及评分配置与脚本](../../scripts/score_vehicle_cases.py) · [制图脚本](../../scripts/plot_vehicle_cases.py) · [FastNSF 原案例](../../../fastnsf/results/failure-analysis/README.md)

## 报告可用段落

在两个预先由 FastNSF 失败分析识别的 AV2 车辆案例上，我们使用一致的源点、有效掩码和 FastNSF 真值，对两套存档预测进行实例级复评。SeFlow 对车辆 81 和 52 的平均三维端点误差分别为 0.244 m 和 0.125 m，低于原 FastNSF 基线的 2.035 m 和 2.031 m。车辆 81 的预测位移幅度偏大，车辆 52 的预测幅度接近真值，两辆车均恢复了明显运动。这两例支持 SeFlow 可作为互补基线。样本是按 FastNSF 失败筛选的，结果只适用于这两个案例。实际目标点云输入尚未逐点核对，本次也没有新增推理。

## 来源与复算

1. 从[私有 Release](https://github.com/lrj-666930/ai206-scene-flow/releases/tag/seflow-evidence-20261117)下载 `seflow-evidence-20261117.zip`。SHA-256 为 `69fc084725ac9235871e95f469e14ae96d793272b2d07f55fd9d983b57c6ce0d`。
2. 按[FastNSF 数据获取说明](../../../fastnsf/README.md)获取原 H5，SHA-256 为 `5491a6c2d7f6890ec50962c60d3cae4bded1a0c8b7505329ab61b8a92e39c947`。向负责人领取原 FastNSF 归档的两份预测，保留 `full/predictions/<scene>/<timestamp0>_<timestamp1>.npz` 结构。各预测哈希见 CSV。
3. 脚本核对两边的源点顺序、位姿流、计分掩码和帧键。取发布掩码内、去地面、真值有效且 XY 半径不超过 35 m 的点，再按实例编号及去自车运动后真值位移至少 0.05 m 筛选。EPE 为预测和真值三维向量差的模长均值，预测位移则在扣除自车运动后计算。

从仓库根目录运行，需要 Python 3.11+、NumPy、h5py、Matplotlib，无需 CUDA 或权重。路径可换成各自的绝对路径。

```text
python -m pip install numpy h5py matplotlib
python docs/seflow/scripts/score_vehicle_cases.py seflow-evidence-20261117.zip 25e5c600-36fe-3245-9cc0-40ef91620c22.h5 fastnsf-archive docs/seflow/results/vehicle-comparison/instances.csv
python docs/seflow/scripts/plot_vehicle_cases.py docs/seflow/results/vehicle-comparison/instances.csv
```
