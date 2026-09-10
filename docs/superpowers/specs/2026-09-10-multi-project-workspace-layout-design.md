# 多项目共享容器工作区设计

## 目标

将 `/workspace/TrafficFuse` 从单个 Git 仓库调整为多项目共享工作区。现有自研项目迁移到
`/workspace/TrafficFuse/trafficfuse`，后续复现项目以独立目录、独立 Git 克隆的形式并列存在，
所有项目继续使用同一个容器镜像和工作区挂载。

## 最终目录

```text
/workspace/TrafficFuse/          # 共享工作区，不是 Git 仓库
├── trafficfuse/                 # 当前仓库，main 分支
│   ├── .git/
│   ├── src/
│   ├── tests/
│   └── ...
├── segformer/                   # 以后独立克隆 segformer 分支
│   └── .git/
└── other-project/               # 以后独立克隆对应分支
    └── .git/
```

Codex 注入的 `.agents/` 和 `.codex/` 保留在共享工作区根目录，不迁入项目仓库。

## Git 模型

每个子目录都是同一个远程仓库的一次完整、独立克隆，并固定使用对应项目分支：

- `trafficfuse/` 保留当前仓库的 `main` 分支、完整历史、远程配置和本地修改；
- `segformer/` 等目录以后直接克隆远程仓库中的同名分支；
- 外部代码只作为快照提交，不导入其原仓库的 `.git` 或提交历史；
- 不使用 Git Worktree，项目目录可以独立复制、删除或重新克隆。

远程已有项目分支时，创建目录的标准方式为：

```bash
cd /workspace/TrafficFuse
git clone --branch segformer --single-branch <TrafficFuse-remote-url> segformer
```

## 本次迁移

1. 在共享工作区下创建 `trafficfuse/`。
2. 将当前 `.git/`、所有版本控制文件、本地输出和缓存整体移入 `trafficfuse/`。
3. 保留共享工作区根目录的 `.agents/` 和 `.codex/`。
4. 将 README 中的工作目录改为 `/workspace/TrafficFuse/trafficfuse`。
5. 不创建脚本，不创建空的 `segformer` 目录或分支，不修改容器镜像。

移动 `.git/` 与项目文件时保持它们的相对关系不变，因此 Git 提交历史和索引无需重写。
当前未提交的 `.gitignore` 修改也必须原样保留。

## 验证

迁移前后对比并确认：

- 当前提交哈希和 `main` 分支不变；
- 远程 URL 和上游分支不变；
- `git status` 中原有的未提交修改没有丢失；
- 父目录不再被识别为 Git 仓库，`trafficfuse/` 仍是有效仓库；
- 从新目录运行完整测试通过；
- README 中不再把项目根目录写成 `/workspace/TrafficFuse`。

## 安全与回退

迁移只移动文件，不删除内容，也不自动推送远程。如果验证失败，可将 `trafficfuse/` 中的内容
整体移回共享工作区根目录，恢复原布局。
