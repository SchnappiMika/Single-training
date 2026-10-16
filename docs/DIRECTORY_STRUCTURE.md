# 目录结构

```text
Single-training/
├── docs/
│   ├── learning/
│   │   ├── WemiEnv_论文学习与FlappyBird单游戏训练.html
│   │   └── WemiEnv_论文学习与FlappyBird单游戏训练.md
│   ├── PACKAGING_POLICY.md
│   ├── requirements.txt
│   ├── THIRD_PARTY.md
│   └── TRAINING_SCOPE.md
├── flappybird_rl/
│   ├── algos/
│   │   ├── __init__.py
│   │   └── ppo.py
│   ├── envs/
│   │   ├── __init__.py
│   │   └── flappybird_env.py
│   ├── figures/
│   │   ├── flappybird_episodes.png
│   │   └── flappybird_epochs.png
│   ├── logs/
│   │   ├── ppo_20260925_174115_model.pt
│   │   ├── ppo_episodes_20260925_174115.csv
│   │   ├── ppo_epochs_20260925_174115.csv
│   │   ├── smoke_20260925_173327_model.pt
│   │   ├── smoke_episodes_20260925_173327.csv
│   │   └── smoke_epochs_20260925_173327.csv
│   ├── play.py
│   ├── plot.py
│   ├── README.md
│   ├── speedtest.py
│   └── train.py
├── notes/
│   └── WemiEnv复现实验报告.md
├── tools/
│   ├── build_release.py
│   └── verify_archive.py
├── WemiEnv/
│   ├── vchat_minigame/
│   │   └── vchat_Flappybird/
│   │       ├── images/
│   │       │   ├── 0.gif
│   │       │   ├── 1.gif
│   │       │   ├── 2.gif
│   │       │   ├── bg.png
│   │       │   ├── ground.png
│   │       │   └── pipe.png
│   │       ├── lib/
│   │       │   └── wxbird.js
│   │       ├── pages/
│   │       │   ├── bird/
│   │       │   │   ├── bird.js
│   │       │   │   ├── bird.json
│   │       │   │   ├── bird.wxml
│   │       │   │   └── bird.wxss
│   │       │   ├── index/
│   │       │   │   ├── index.js
│   │       │   │   ├── index.wxml
│   │       │   │   └── index.wxss
│   │       │   └── logs/
│   │       │       ├── logs.js
│   │       │       ├── logs.json
│   │       │       ├── logs.wxml
│   │       │       └── logs.wxss
│   │       ├── refile/
│   │       │   └── WAService.js
│   │       ├── utils/
│   │       │   ├── emitter.js
│   │       │   ├── interact.js
│   │       │   └── util.js
│   │       ├── app.js
│   │       ├── app.json
│   │       ├── app.wxss
│   │       ├── project.config.json
│   │       └── README.md
│   ├── WemiEnv/
│   │   ├── Flappybird.py
│   │   ├── interact.py
│   │   └── WemiEnv.py
│   └── README.md
├── 文献/
│   └── Wemi_camera_ready.pdf
└── README.md
```

重型模型和完整 ZIP 同时附在 GitHub Release 中。
