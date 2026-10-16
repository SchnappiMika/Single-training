# Single-training

这是最初的 **Flappy Bird 单游戏 PPO 训练**完整归档。项目使用 WemiEnv 将微信开发者工具中的小游戏作为真实交互环境，Python 端用 PyTorch 实现 PPO，记录训练曲线、局级日志和最终模型。

## 研究问题

本项目只回答一个问题：在 WemiEnv 的真实微信小游戏环境中，PPO 能否通过观测、动作和奖励的闭环学会 Flappy Bird？它是后续多游戏泛化工作的单游戏起点，不包含 Timberman、双游戏共享模型或后续主线实验。

## 结果摘要

| 项目 | 记录 |
|---|---:|
| 训练日期 | 2026-09-25 |
| 算法 | PPO-Clip + GAE |
| 总交互步数 | 33,000 |
| 训练轮数 | 33 |
| 已结束回合 | 401 |
| 训练用时 | 3697.42 秒（约 61.62 分钟） |
| 平均速度 | 8.925 步/秒 |
| 最初 20 局平均回报 | -314.13425 |
| 最后 20 局平均回报 | 54140.8218 |
| 最高单局回报 | 164956.207 |
| 最长已结束回合 | 2327 步 |

最后 353 步属于训练结束时尚未结束的回合，因此局级日志中的已结束步数合计为 32647，而训练预算为 33000。轮级曲线总体上升，但第 6、15、24 轮出现过短暂回落，不能把结果表述为严格单调上升。

## 目录

```text
Single-training/
├─ flappybird_rl/                 PPO、环境封装、训练脚本、日志、曲线和模型
├─ WemiEnv/                       WemiEnv Python 接口与 Flappy Bird 小程序客户端
├─ 文献/Wemi_camera_ready.pdf      WemiEnv 论文
├─ notes/                          原始复现实验报告
├─ docs/                           文件清单、训练范围、依赖和学习笔记
├─ tools/                          归档完整性检查工具
└─ README.md
```

逐项文件说明见 [`docs/FILE_INDEX.md`](docs/FILE_INDEX.md)，目录职责见 [`docs/DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md)。

## 运行环境

- Windows + 微信开发者工具（导入 `WemiEnv/vchat_minigame/vchat_Flappybird`）
- Python 3.12
- PyTorch 2.14.0+cpu
- NumPy 2.5.3
- Gymnasium 1.3.0
- websocket-server 0.6.4
- Matplotlib 3.11.2

依赖清单在 [`docs/requirements.txt`](docs/requirements.txt)。这里保留 Gymnasium 只是环境接口层；训练算法和神经网络均使用 PyTorch，不使用 TensorFlow。

## 复现流程

1. 安装微信开发者工具，导入 `WemiEnv/vchat_minigame/vchat_Flappybird`，并在详情中允许本地 WebSocket。
2. 安装依赖：`python -m pip install -r docs/requirements.txt`。
3. 先启动 Python 脚本，再在微信开发者工具点击“编译”，客户端会连接 `localhost:7891`。
4. 测速：`python flappybird_rl/speedtest.py 3`。
5. 冒烟训练：`python flappybird_rl/train.py --minutes 3 --steps-per-epoch 200 --tag smoke`。
6. 正式训练：`python flappybird_rl/train.py --minutes 60 --steps-per-epoch 1000 --tag ppo`。
7. 画图：`python flappybird_rl/plot.py`，或 `python flappybird_rl/plot.py --kind episodes --window 20`。
8. 演示模型：`python flappybird_rl/play.py 5 --model flappybird_rl/logs/ppo_20260925_174115_model.pt`。

每次重新启动 Python 端，都需要重新编译一次小游戏。默认端口是 7891，一次只连接一个小游戏客户端。

## PPO 配置

策略网络和价值网络均为 `3 → 64 → 64 → 输出` 的 ReLU MLP。策略输出两个离散动作的 logits：0 表示不拍翅，1 表示拍翅；价值网络输出状态价值。训练使用 γ=0.99、GAE λ=0.97、clip=0.2，actor 学习率 0.0003，critic 学习率 0.001，每轮采集 1000 步，策略和值函数最多各更新 80 次，KL 超过阈值时提前停止策略更新。

最终模型文件只保存 `actor` 和 `critic` 两组参数，不保存优化器状态、随机数状态或完整续训进度；因此它适合推理和结果归档，不能保证从断点逐位复现训练过程。

## 完整归档与校验

Release 中同时提供源码树、完整 ZIP、最终模型和 `SHA256SUMS.txt`。本地可运行：

```powershell
python tools/verify_archive.py --root . --full
```

脚本会检查清单中的文件字节数与 SHA256。归档策略和排除项见 [`docs/PACKAGING_POLICY.md`](docs/PACKAGING_POLICY.md)。排除内容包括微信项目私密配置、嵌套 `.git`、缓存、依赖目录、浏览器 profile，以及后续 Timberman/双游戏实验文件。

## 论文与实现边界

论文是 WemiEnv 平台论文；本地训练沿用其 WebSocket 交互思路、观测归一化和 PPO 相关超参数，但训练代码改为 PyTorch，并将环境包装为 Gymnasium 风格接口。论文中的多算法、多游戏和多随机种子结果不等同于这一次单次 Flappy Bird 复现；本归档只报告实际运行过的 33000 步 PPO 记录。

## 许可与引用

WemiEnv 原项目和论文的来源信息见 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)。小游戏素材保留在原始客户端目录中，仅用于复现实验。
