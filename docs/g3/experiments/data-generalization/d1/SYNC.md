# D1 同步与模型交接

主体实验已在提交 50235ca 同步，包含配置、120 对与场景清单、训练封装、192 条轨迹记录、训练元数据、240 次测试记录、CSV、PNG/PDF、精简原始日志和复算命令。无需重复提交已有结果。实验已完成。

配置入口为 [测试配置](results/config.json)、[三个拟合记录](results/fit-42069.json)、[训练脚本](fit.py)、[清单](results/manifest.csv)。拟合记录含模型超参数、实际轮数、损失曲线、验证结果及权重 SHA-256。

三份权重各约 49 KB，实际字节和哈希以拟合记录为准。它们仍保存在 AutoDL /root/autodl-tmp/g3-d1-v1/D1-{42069,42070,42071}.pkl。本轮尝试取回时 SSH 返回 Connection refused，未下载成功，未声称模型已上传 GitHub。仓库既有权重采用 Release/外部证据包管理，本次未改该规范。

完整输入 H5、预测、combined.json 和轨迹也仍在服务器目录，以 [evidence.sha256](results/evidence.sha256)校验。Windows 已有轻量包和轻量仓库结果，不能代替完整归档。助教要执行已有预测复算或新推理，仍需团队交接这些文件或授予服务器访问权。当前没有新 D1 模型包的有效远程下载入口，属于交付缺口。恢复服务器后可取回三权重并匹配 fit-*.json 的哈希，再按现有私有 Release 规范交接。

[复算与重跑命令](REPRODUCE.md) · [实验结论](README.md) · [G3 总览与后续方向](../../../README.md)

## 完整 Windows 备份已完成

服务器恢复后已取回完整包，实际大小 2409359292 字节，两端 SHA-256 为 7f73047b52c9e586a73a486d57988196f0958a3003dc78f2a9a6404021814719。Windows 位置为 C:/Users/lrj/Documents/ChatGPT/场景流project/g3-d1-backup/d1-complete.tar.gz。包含 raw、new、data、results、combined.json、三权重、脚本、日志及上游预处理与评价代码。三份权重已提取到同目录，哈希分别与 fit-*.json 完全相符。

本段取代上文下载未成功的状态。GitHub API 发布时多次 TLS handshake timeout，尚未发布完整包的 Release 附件，仍须通过团队备份或服务器交接。
