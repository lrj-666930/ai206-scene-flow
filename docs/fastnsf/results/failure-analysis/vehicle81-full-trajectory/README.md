# FastNSF 车辆 81 · 固定 1000 步轨迹

AV2 demo val 场景 `25e5c600-36fe-3245-9cc0-40ef91620c22` 第 19 对，`315966113460081000 → 315966113560278000`。从原按序 A/B 的优化前快照恢复输入、距离图、权重、Adam 和随机状态。在原 V100 32GB 与 OpenSceneFlow `72d2672a5dc74023a63849204c76c4d223734ff4` 上关闭早停，执行 1000 次前向和更新。沿用原配置（学习率 0.008，原早停 min_delta 0.00005）。步号从 1 起，预测和损失均取该步更新前的同一次前向。

原快照位于 `/root/autodl-tmp/ai206-scene-flow/runs/vehicle81-diagnostics/sequence.KpYNxP/fork-state.pt`，服务器 SHA-256 核验通过（`cb213cff169953c88bf55f62057fb9669fad90de41512eee56faa0e2cf5faf3d`）。Windows 同名快照散文件的哈希不同，本次使用服务器原快照。计分复用原 753 点掩码并核对索引哈希。迭代时只缓存这些点的预测，所有真值评分在迭代结束后完成。原导出规则取全场景损失最低的前向，损失并列取最后一步。

| 预测选择 | 步号 | 全场景 loss | 车辆三维 EPE（m） |
|---|---:|---:|---:|
| 原导出（本次复现） | 130 | 0.089237399 | 0.663164914 |
| 1000 步内车辆 EPE 最低 | 334 | 0.079388984 | 0.042744581 |
| 1000 步内按原规则导出 | 992 | 0.076373443 | 0.125176176 |

原 patience=70 在第 200 次前向触发早停，执行 199 次更新。重跑前 200 步的损失逐项完全一致，第 130 步车辆 EPE 完全复现。第 131 步已经出现原预算内更准的车辆预测（EPE 0.499336869 m，也是前 200 步最低），但此步全场景 loss 为 0.090377160，高于第 130 步。延长到 1000 步后，原规则选出的第 992 步也比旧导出更准。按车辆 EPE 事后找到的第 334 步仅用于诊断。

![损失和车辆 EPE 轨迹](trajectory.png)

[逐步 CSV](trajectory.csv) · [PDF](trajectory.pdf) · [核验摘要](summary.json) · [原 70 档损失](p70-loss.csv) · [原参考配置](config.yaml) · [实际命令](command.sh) · [运行入口](run.sh) · [循环改动](patch_loop.py) · [评分](trajectory.py) · [画图脚本](plot.py)

AutoDL 完整目录为 `/root/autodl-tmp/ai206-scene-flow/runs/vehicle81-1000.KrTpUw/`，含日志和每步车辆预测。Linux 上在独立复跑目录放置运行入口、replay.py、循环改动、评分脚本和原 70 档损失，执行 `bash run.sh`。用 `python plot.py` 从逐步 CSV 重画。结论限于该帧对、该快照和 1000 步预算。


[完整逐步预测与日志的 SHA-256](archive.sha256)以已下载的 Windows 副本计算，文件名对应 AutoDL 完整目录。
