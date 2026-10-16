import argparse
import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

EXCLUDED_DIRS = {".git", "__pycache__", "node_modules", ".idea", "browser_profile", "chrome_profile"}
EXCLUDED_NAMES = {"project.private.config.json", ".env", ".npmrc", ".pypirc"}
HEAVY_SUFFIXES = {".pt", ".pth", ".zip"}


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def skip_file(path):
    return path.name in EXCLUDED_NAMES or path.suffix.lower() in {".pyc", ".pyo", ".key", ".pem"}


def copy_tree(source, destination, excluded):
    source = Path(source)
    for directory, directories, filenames in os.walk(source):
        current = Path(directory)
        directories[:] = [name for name in directories if name not in EXCLUDED_DIRS]
        for name in filenames:
            source_file = current / name
            if skip_file(source_file):
                excluded.append({"path": source_file.relative_to(source).as_posix(), "reason": "private configuration or credential-like file"})
                continue
            target = destination / source_file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, target)


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def make_readme(root):
    write_text(root / "README.md", r'''# Single-training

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
''')


def make_docs(root):
    docs = root / "docs"
    write_text(docs / "TRAINING_SCOPE.md", """# 训练范围\n\n本仓库只收录最初的 Flappy Bird 单游戏 PPO 训练。\n\n- 收录：Flappy Bird 环境封装、PPO 实现、训练/评估工具、训练 CSV、曲线、冒烟模型、正式模型、WemiEnv 接口、微信小游戏客户端、论文和复现实验报告。\n- 不收录：Timberman、双游戏泛化主线、Cal-LAICA 主线实验、后续共享模型、浏览器 profile、缓存、嵌套 Git 和私密配置。\n- 训练结果：33,000 个真实 WemiEnv 交互步，模型文件为 `flappybird_rl/logs/ppo_20260925_174115_model.pt`。\n\n这样划分是为了让仓库对应一个清晰、可独立复核的单游戏实验。\n""")
    write_text(docs / "requirements.txt", """torch==2.14.0\nnumpy==2.5.3\ngymnasium==1.3.0\nwebsocket-server==0.6.4\nmatplotlib==3.11.2\npandas==3.0.6\n""")
    write_text(docs / "PACKAGING_POLICY.md", """# 归档策略\n\n归档按“能理解、能复查、能复现客户端连接”组织。源码、论文、日志、图像和模型进入 GitHub 目录；重型模型和完整 ZIP 同时作为 Release 资产。\n\n排除：`project.private.config.json`、所有嵌套 `.git`、`__pycache__`、依赖目录、浏览器 profile、凭据文件，以及与本次 Flappy Bird 单游戏训练无关的 Timberman、双游戏和 Cal-LAICA 实验。原始训练源码、CSV、PNG 和模型不修改，只复制到发布快照。\n""")
    write_text(docs / "THIRD_PARTY.md", """# 第三方来源\n\n- WemiEnv：原项目与论文来源为 https://github.com/Ada9io/WemiEnv 和 *WemiEnv: A WeChat Mini-Game Platform for Reinforcement Learning*（IEEE Transactions on Games）。\n- Flappy Bird 小程序：保留原始客户端目录中的代码和素材，用于本地微信开发者工具复现。\n- PyTorch、NumPy、Gymnasium、websocket-server、Matplotlib、pandas：按各自许可证使用。\n\n本归档没有把 GitHub 凭据、微信项目私密配置或用户目录中的本地密钥上传。\n""")
    lines = ["# 目录结构", "", "```text", root.name + "/"]
    def visit(path, prefix=""):
        children = [child for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())) if child.name != ".git"]
        for index, child in enumerate(children):
            last = index == len(children) - 1
            lines.append(prefix + ("└── " if last else "├── ") + child.name + ("/" if child.is_dir() else ""))
            if child.is_dir():
                visit(child, prefix + ("    " if last else "│   "))
    visit(root)
    lines.extend(["```", "", "重型模型和完整 ZIP 同时附在 GitHub Release 中。"])
    write_text(docs / "DIRECTORY_STRUCTURE.md", "\n".join(lines) + "\n")


def make_verifier(root):
    verifier = r'''import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "docs/ARCHIVE_MANIFEST.json").read_text(encoding="utf-8"))
    checked = 0
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or escaping path: {entry['path']}")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Integrity mismatch: {entry['path']}")
        checked += 1
    print(json.dumps({"passed": True, "checked": checked}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    verify(args.root)
'''
    write_text(root / "tools/verify_archive.py", verifier)


def make_index(root):
    rows = ["# 文件索引", "", "GitHub 仓库中的文件逐项记录。`.pt`、`.zip` 等重型文件也会在 Release 中提供。", "", "| 路径 | 字节数 | SHA256 |", "|---|---:|---|"]
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".git" not in path.parts:
            relative = path.relative_to(root).as_posix()
            rows.append(f"| `{relative}` | {path.stat().st_size} | `{sha256(path)}` |")
    write_text(root / "docs/FILE_INDEX.md", "\n".join(rows) + "\n")


def build(workspace, output, date):
    workspace = Path(workspace).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    root = output / "Single-training"
    root.mkdir(parents=True)
    excluded = []
    copy_tree(workspace / "flappybird_rl", root / "flappybird_rl", excluded)
    for relative in ["WemiEnv/WemiEnv/Flappybird.py", "WemiEnv/WemiEnv/interact.py", "WemiEnv/WemiEnv/WemiEnv.py", "WemiEnv/README.md"]:
        source = workspace / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    copy_tree(workspace / "WemiEnv/vchat_minigame/vchat_Flappybird", root / "WemiEnv/vchat_minigame/vchat_Flappybird", excluded)
    for relative in ["文献/Wemi_camera_ready.pdf", "notes/WemiEnv复现实验报告.md", "FanHua/reports/WemiEnv_论文学习与FlappyBird单游戏训练.md", "FanHua/reports/WemiEnv_论文学习与FlappyBird单游戏训练.html"]:
        source = workspace / relative
        target = root / ("docs/learning/" + source.name if relative.startswith("FanHua/") else relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    make_readme(root)
    make_verifier(root)
    shutil.copy2(Path(__file__).resolve(), root / "tools/build_release.py")
    make_docs(root)
    make_index(root)
    manifest = {"format_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(), "repository": "SchnappiMika/Single-training", "private": True, "training_started": False, "files": [], "excluded": excluded}
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".git" not in path.parts:
            manifest["files"].append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path), "storage": "release" if path.suffix.lower() in HEAVY_SUFFIXES or path.stat().st_size >= 90 * 1024 * 1024 else "git"})
    write_text(root / "docs/ARCHIVE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    archive = output / f"Single-training-full-{date}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as package:
        for path in sorted(root.rglob("*")):
            if path.is_file() and ".git" not in path.parts:
                package.write(path, "Single-training/" + path.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as package:
        bad = package.testzip()
        if bad:
            raise ValueError(bad)
    model = root / "flappybird_rl/logs/ppo_20260925_174115_model.pt"
    release_model = output / "flappybird_ppo_final.pt"
    shutil.copy2(model, release_model)
    sums = output / "SHA256SUMS.txt"
    sums.write_text(f"{sha256(archive)}  {archive.name}\n{sha256(release_model)}  {release_model.name}\n", encoding="utf-8")
    report = {"repository_directory": str(root), "archive": str(archive), "archive_bytes": archive.stat().st_size, "model": str(release_model), "git_files": sum(item["storage"] == "git" for item in manifest["files"]), "release_files": sum(item["storage"] == "release" for item in manifest["files"]), "manifest_files": len(manifest["files"]), "training_started": False}
    write_text(output / "BUILD_REPORT.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--date", default="20261016")
    args = parser.parse_args()
    build(args.workspace, args.output, args.date)
