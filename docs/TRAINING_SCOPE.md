# 训练范围

本仓库只收录最初的 Flappy Bird 单游戏 PPO 训练。

- 收录：Flappy Bird 环境封装、PPO 实现、训练/评估工具、训练 CSV、曲线、冒烟模型、正式模型、WemiEnv 接口、微信小游戏客户端、论文和复现实验报告。
- 不收录：Timberman、双游戏泛化主线、Cal-LAICA 主线实验、后续共享模型、浏览器 profile、缓存、嵌套 Git 和私密配置。
- 训练结果：33,000 个真实 WemiEnv 交互步，模型文件为 `flappybird_rl/logs/ppo_20260925_174115_model.pt`。

这样划分是为了让仓库对应一个清晰、可独立复核的单游戏实验。
