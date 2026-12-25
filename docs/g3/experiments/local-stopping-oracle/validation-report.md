# 覆盖与验证

[主场景](manifests/historical_main_manifest.csv) 31 对、[回归](manifests/historical_heldout_manifest.csv) 15 对、[开发](manifests/oracle_development_manifest.csv) 200 对。按[历史排除表](manifests/excluded_scenes.csv)从剩余 125 个 AV2 Sensor Validation 场景先封存[未来测试 ID](manifests/future_test_manifest.csv)，只登记场景，不提取数据。各集合无交集。[冻结校验](manifests/split_audit.json) · [代码与权重哈希](configs/inputs.sha256) · [软件版本](configs/env.txt)

## 正确性

- 首次试跑在参考函数源码的空格匹配断言处退出。修正匹配后重启，仅正式 run2.log 计入。三个子集各首对双种子共 6 次，与独立原 G3 入口核对决策、步数和输出。历史 92 条有效点预测与归档逐元素相等，开发集无历史参照。
- [运行审计](tables/audit.csv)含 492 次双种子配对记录，246 对均共用各自 DT，492/492 完成。所有 pred.npz 哈希、有效源索引与 A–E 复算通过。整体误差 A≥B≥C≥D≥E，主分析 492、瞬时 492、间隔 10 和 50 各 48 条，容差 1e-10 m，零违反。补充分析复用轨迹。
- [独立核对](scripts/verify.py)从整帧曲线取最小值、用静态误差与实例点数加权重建 C/D，并核对 52 与 81 的 630、753 点。24 条实例表记录为非正 ID 动态剩余组，计入 D，不参与有编号物体分布。无聚类替代。
- [逐项评分](tables/metrics.csv)保留点数。开发集每组 400 次，FD 400、FS 382、BS 398、三类齐全 380。空类别及缺类的 Three-way 留空，不填零。历史两组均三类齐全。不同组的同一次评分共用掩码。

## 资源及留存

RTX 4090 D 上 run2.log 创建至结束为 2026-12-20 12:32:30–12:57:00（北京时间），约 24 分 30 秒，含读写和检查。轨迹计时合计 967.79 秒，独立对照 6.88 秒，离线评分及保存阶段 299.06 秒。各阶段是主机计时，不能当作纯 GPU 内核时间或五种在线算法耗时。预试最大 PyTorch 分配约 2646 MiB，全程最大 8746.43 MiB。

服务器 /root/autodl-tmp/oracle-v1/ 下 data 约 1.11 GiB，runs 约 1.32 GiB，连同压缩包、提取文件和表共约 4.23 GiB，归档后数据盘余 2.4 GiB。仅回收本轮新增的逐对临时 DT。保留 runs/帧键/种子/result.json 和 pred.npz，含预算映射、选择分数、有效索引、选中流和逐点步号。未保存每个候选的完整点流，无法离线任意新增候选。复跑前需另核实可用空间。

团队成员可从该目录按下表取包，Windows 副本在项目工作区场景流project/oracle-backup。使用 sha256sum 或 Get-FileHash 校验。H5、历史模型与旧 DT 依赖见[复现说明](reproduction.md)。

| 文件 | 内容 | SHA-256 |
|---|---|---|
| inputs.tar.gz | 清单与配置 | e4e705d1150e80b82cf9d869f52c91d788eaf1f7f960b97252d2842d93eb5c26 |
| tables.tar.gz | 服务器汇总及 prep.log、run.log、run2.log | 3162886bb4bfc0d59f4e29f5dc34a0d7b198dc2a3d07bb4caa27e78fb6186f73 |
| evidence.tar.gz | 预测、逐次结果、服务器脚本、配置和清单 | 62e6244776e66d345836fac22f6a653c4886b6c8d97cf7ea141621c8e0e896c5 |

Windows 已核对三个归档的 SHA-256，并逐条读取 evidence.tar.gz 内的 492 份 pred.npz，与 audit.csv 的 pred_hash 全部一致。
