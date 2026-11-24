# SeFlow MUSA：阶段性验证结果（2026-11-24）

这是官方权重在摩尔线程 MTT S4000 上的适配评估记录。完整验证尚未确认完成，不是从头训练复现成功报告。

## 文件

- `SeFlow-MUSA-progress-report.txt`：阶段报告、环境、改动、问题及未完成事项。
- `SeFlow-MUSA-current-evidence.tar.gz`：当前保存的配置、适配补丁、运行脚本、日志及先导逐帧结果。
- `SeFlow-MUSA-pilot-result.json`：单个先导场景、40 帧的指标。
- `partial-comparison.json`：此前已确认的四场景、134 帧部分聚合结果及论文参考值。
- `comparison.md`：上述指标的对比解释。

注意：三个原始交付文件是较早的阶段快照；四场景比较是稍后的独立快照，不能把先导 JSON 当作四场景结果。证据包不是全量 150 场景最终日志。

## 可追溯性

官方源码：https://github.com/KTH-RPL/SeFlow/tree/source

固定提交：`5a830606b39c00da6a1827a8490084c8e84fec0e`。

官方权重：https://huggingface.co/kin-zhang/OpenSceneFlow/resolve/main/seflow_best.ckpt

权重 SHA-256：`9040ff180e925a8b0215a08ec470b97c6197aa8ceddf0f65f56932506b5ea9aa`。

数据为 Argoverse 2 Sensor 官方 val；完整目标 150 场景、4,680 官方评估帧。本目录未包含原始数据集、权重或服务器登录凭据。
