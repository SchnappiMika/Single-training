# 归档策略

归档按“能理解、能复查、能复现客户端连接”组织。源码、论文、日志、图像和模型进入 GitHub 目录；重型模型和完整 ZIP 同时作为 Release 资产。

排除：`project.private.config.json`、所有嵌套 `.git`、`__pycache__`、依赖目录、浏览器 profile、凭据文件，以及与本次 Flappy Bird 单游戏训练无关的 Timberman、双游戏和 Cal-LAICA 实验。原始训练源码、CSV、PNG 和模型不修改，只复制到发布快照。
