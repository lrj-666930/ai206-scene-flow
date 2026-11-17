# AI206 场景流估计

FastNSF 已完成 AV2 demo val 单场景的 31 对帧基线。数据清单、结果、失败案例和复算命令见 [FastNSF 实验](docs/fastnsf/README.md)。SeFlow 归档与统一真值复评见 [SeFlow 整合审计](docs/seflow/README.md)。原预处理差异及权重训练清单仍待补证。

## 本地协作

接受 GitHub 的协作者邀请并登录后，在各自电脑上克隆仓库一次。

```bash
git clone https://github.com/lrj-666930/ai206-scene-flow.git
cd ai206-scene-flow
git switch main
git pull --ff-only
git switch -c repro/seflow
```

FastNSF 可使用 `repro/fastnsf`。创建分支前先更新 `main`。改动完成后，检查 `git status`，按文件暂存代码、配置和记录，提交并推送当前分支，再在 GitHub 上向 `main` 发起 Pull Request，请队友检查。合并后，两人都在干净的工作区运行 `git switch main` 和 `git pull --ff-only`。

```bash
git push -u origin HEAD
```

## AutoDL

从本地终端通过所分配实例的 SSH 入口登录。首次使用前，需要在 AutoDL 配置本机的 SSH 公钥，并给服务器配置团队仓库的读取权限。项目根目录优先使用数据盘上的 `/root/autodl-tmp/ai206-scene-flow`。如果和队友共用实例，使用分配给自己的项目根目录，并在下列命令中替换路径。

```bash
ssh -p 49113 root@connect.westd.seetacloud.com
cd /root/autodl-tmp/ai206-scene-flow/repo
git pull --ff-only
git rev-parse HEAD
```

项目根目录的布局如下。

- `repo/` 保存团队 Git 工作副本。
- `data/` 保存数据集。
- `weights/` 保存模型权重。
- `runs/` 保存完整日志、预测、耗时记录及其他运行产物。

在 GitHub 保存代码、环境与实验配置、帧对清单和小型结果摘要。数据、权重、完整日志、预测和凭据放在 Git 工作副本之外，凭据通过系统或工具的凭据管理保存。

## 接入复现成果

1. 从最新的 `main` 创建对应方法的分支，把复现用到的代码改动、依赖配置和运行脚本放进团队仓库。若基于上游仓库，记录上游 URL 和提交号。
2. 复制 [实验记录模板](docs/experiment-template.md)，为每次运行记录代码版本、环境、权重来源及校验值、帧对清单、完整可重跑命令、耗时、指标和结果路径。
3. 提交帧对清单和小型结果摘要。完整输出留在 AutoDL 的 `runs/` 下，记录可定位到该次运行的路径。验证完成后再填写指标和更新状态，把分支推上 GitHub 并发起 Pull Request。
