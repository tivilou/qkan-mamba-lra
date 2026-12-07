# 正式实验中途暂停、回传与续跑

在实验机原 Suite 上操作。脚本识别确实持有本 Suite 锁的统一入口，用现有安全暂停路径在更新边界保存，再等待所有进程释放锁。脚本不会删除锁、强制结束进程、更改排期或重训。系统没有 pidfd 或无法确认后台入口时，在原 tmux 训练窗口按一次 Ctrl-C，等入口退出后原命令重试。

```bash
R=/root/projects/qkan-mamba-lra-adaptive-89353fc83f89
S=runs/mamba-fused-formal-20261124T061405Z-b57105a1
cd "$R" &&
bash scripts/prepare_adaptive_checkout.sh &&
REV=$(git rev-parse FETCH_HEAD) &&
cd "$(dirname "$R")/qkan-mamba-lra-adaptive-${REV:0:12}" &&
.venv-baselines/bin/python -B scripts/experiment.py --root "$R" snapshot --suite "$S"
```

建议在 tmux 中执行回传，以免 SSH 断开中断传输。等输出「回传已核验」，把紧接在 `Snapshot:` 后面的 ID 发给研究方。快照含已完成任务的已核验结果、验证选出的最佳权重，以及已启动任务的最新完整断点与保留的前一代。原始数据、轨迹张量和日志不上传。较大文件沿用现有 512 MiB 分块策略；每个对象核对路径、大小、SHA-256。原训练目录是同机续跑的来源，快照不是跨机器即插即用的环境镜像。

回传中断且已打印 ID 时，用相同命令追加 `--retry <Snapshot ID>`，重传已暂存的同一批文件，不再次停止训练。没有打印 ID 表示暂存未完成，排查终端错误后再做新快照。

研究方核验并同步 GitHub（在开发机上，不要求合作者持有 GitHub 写凭据）：

```bash
python -B scripts/import_baseline_milestone.py <Snapshot-ID>
git add -- docs/evidence/baseline-milestone.json research-web/apps/experiment-results/data.json
git commit -m "Import verified formal baseline milestone"
git push origin research/collaboration-foundation
```

导入从认证交换服务读取最终回执及小型结果文件，核验原清单、配置、正式任务摘要与 trace 校验，生成白名单小型指标并更新现有门户 `/apps/experiment-results/` 的 Baseline 总表。不把权重、完整 checkpoint、日志和本机路径写入 GitHub。分析只比较同数据划分、协议、训练轮数与种子的已回传任务；记录缺失项、区分历史初测和单 seed 正式结果，不外推统计显著性。

**需要续跑时**，在刚才同步的控制器目录、tmux 内执行：

```bash
.venv-baselines/bin/python -B scripts/experiment.py --root "$R" resume --suite "$S"
```

沿用已记录的 fastest-first 排序、原科学执行器和最新完整断点；不会自动续跑。
