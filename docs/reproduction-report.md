# FastTracker 本机学习复现报告

## 复现范围

本复现面向论文算法学习和当前机器可验证性，不以逼近论文榜单数字为目标。它使用公开 FastTrack-Benchmark 的训练部分完成以下闭环：

1. 按视频时间顺序切分检测器训练集和留出评测集；
2. 在单张 NVIDIA GPU 上微调九类 YOLOX-S 检测器；
3. 使用同一个检测器检查点和同一份留出集，对比 ByteTrack、FastTracker、类感知 FastTracker，以及 FastTracker + GSI；
4. 使用项目内置 TrackEval 计算逐序列和总体 HOTA、MOTA、IDF1、FP、FN、IDSW。

论文依赖私有检测结果、逐视频调参和未公开的全局轨迹连接细节，因此这里的数字不应与论文表格直接比较。

## 来源与环境

- 官方代码：`Hamidreza-Hashempoor/FastTracker`，固定到提交 `d35eeda120981c7138b70d13f87bcb4f9fbcbe52`。
- 导入官方代码的本地提交：`7602c23`，其文件树与上述官方提交一致。
- 容器镜像：`trafficfuse:torch2.11.0-cu130-py310-v1`。
- 项目环境：仓库内 `.venv`，由 `uv` 锁定；不复用容器基础 Python 环境中的第三方包。
- 计算设备：NVIDIA GeForce RTX 5090（32 GB），PyTorch 2.11.0 + CUDA 13.0。
- 数据位置：宿主机 `/data/datasets/FastTracker-Benchmark`，以只读方式挂载到容器 `/datasets/FastTracker-Benchmark`。
- 初始化权重：[YOLOX 官方发布的 `yolox_s.pth`（`0.1.1rc0`）](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth)，SHA-256 为 `f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30`。

所有权重、检查点、TensorBoard 文件、轨迹结果和指标证据均位于 Git 忽略目录，模型文件不会提交到仓库。

## 数据协议

本机数据包含 12 个序列、19,480 帧和 780,739 行原始标注。转换器采用每个序列前 80% 帧训练、后 20% 帧验证的确定性时间切分：

| 分区 | 帧数 | 九类目标框数 |
|---|---:|---:|
| 训练 | 15,581 | 610,221 |
| 验证 | 3,899 | 150,241 |
| 合计 | 19,480 | 760,462 |

九个论文目标类为 `person`、`bike`、`pm`、`motorbike`、`car`、`truck_small`、`truck_big`、`bus_small`、`bus_big`。转换时排除每帧一个的 `ignore_region`（19,480 行）以及新版数据额外出现、但论文和公开跟踪器类别表未定义的 `heavy_equipment`（797 行）。

检测器按九类训练和评测。由于公开跟踪结果格式不保存类别，MOT 指标采用类无关轨迹评测：验证 GT 保留全部九类目标，但将 TrackEval 的类别列统一写为 `person`。这不会把 GT 框当作检测输入。

## 可重复命令

在 `/data/projects/TrafficFuse/FastTracker` 执行：

```bash
# 创建隔离环境、按锁文件安装依赖，并原位构建 YOLOX 扩展
scripts/fasttracker_container.sh uv venv --python /opt/venvs/torch/bin/python .venv
scripts/fasttracker_container.sh uv sync --frozen
scripts/fasttracker_container.sh .venv/bin/python setup.py build_ext --inplace

# 生成 COCO 训练/验证标注和类无关 MOT 验证 GT；图像使用符号链接，不复制数据
scripts/fasttracker_container.sh .venv/bin/python tools/prepare_fasttrack.py \
  --source /datasets/FastTracker-Benchmark/train \
  --output data/fasttrack

# 使用官方 YOLOX-S COCO 权重微调（权重路径可通过环境变量覆盖）
FASTTRACKER_CKPT=data/pretrained/yolox_s.pth scripts/train_fasttrack.sh

# 使用同一最佳检查点运行全部公开代码消融和 TrackEval
scripts/run_fasttrack_ablations.sh YOLOX_outputs/yolox_s/best_ckpt.pth.tar
```

训练配置固定为 YOLOX-S、输入 608×1088、批量 32、10 轮、最后 2 轮关闭 Mosaic、随机种子 42、8 个数据加载进程。分类头为九类；COCO 预训练权重中尺寸不匹配的 80 类分类头不会载入，其余骨干和检测头权重用于微调初始化。这个短日程用于验证完整学习闭环，不以逼近论文检测精度为目标。

## 本机实测结果

第 10 轮结束时，留出集检测指标如下：

| 指标 | 结果 |
|---|---:|
| COCO AP50:95 | 55.0 |
| COCO AP50 | 72.8 |
| COCO AP75 | 58.4 |

用于全部跟踪评测的最佳检查点为 `YOLOX_outputs/yolox_s/best_ckpt.pth.tar`，SHA-256 为 `bc0c60b6067d661d81d111c54082f7ad82820f85fb66fadad22d55837184dbd3`。以下指标由同一检查点、同一验证划分和同一组公共阈值产生：

| 模式 | HOTA | MOTA | IDF1 | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|
| ByteTrack (`byte`) | 68.704 | 65.406 | 76.849 | 9,542 | 42,200 | 232 |
| FastTracker (`fast`) | 67.354 | 60.992 | 74.963 | 20,105 | 38,200 | 301 |
| 类感知 FastTracker (`fast-cls`) | 67.415 | 61.004 | 75.189 | 20,046 | 38,251 | 291 |
| FastTracker + GSI (`fast-gsi`) | 67.338 | 60.762 | 74.914 | 21,001 | 37,656 | 295 |

四份运行清单记录的验证划分清单 SHA-256 均为 `74ad706406ec2e2ba78d08b98a73012378207a89493b76413da1924d1e238c48`，实际 12 份验证 GT 文件的组合 SHA-256 均为 `0903555170d6e0464c655c70e4835e5f080a0e763b1c10ed0634f810e1f19573`。ByteTrack 基线在本协议下优于三个 FastTracker 变体；这说明公开算法的默认统一阈值并未直接迁移到本机的时间留出协议，并不推翻论文在不同检测输入、测试协议和逐视频配置下的结论。这里如实报告结果，不针对留出集继续调参。

## 运行时间

- 最后一次成功的第 6–10 轮训练恢复段用时约 26 分 48 秒（16:34:35–17:01:23）；此前第 1–5 轮包含在同一检查点链中，但中途因 COCO 元数据问题重启，因此不把多次诊断运行相加作为纯训练时长。
- 3,899 帧完整 `fast-cls` 重跑墙钟时间为 1 分 15.711 秒，约 51.5 FPS（含数据加载、结果写出、COCO 检测评测和内置 MOT 评测）。
- 评测器记录的单帧平均时间为：`byte` 9.74 ms（检测前向 7.12 ms、跟踪 2.62 ms）、`fast` 10.03 ms（7.08 ms、2.94 ms）、修复后的 `fast-cls` 10.10 ms（7.01 ms、3.10 ms）。这些数值不包含离线 GSI 和 TrackEval。

## 公平消融约束

- 所有模式必须具有完全相同的检查点 SHA-256 和数据切分清单 SHA-256；评测工具会记录并可校验这两个值。
- `byte` 是公开 ByteTrack 基线。
- `fast` 是公开 `fasttracker.py` 的遮挡处理版本。
- `fast-cls` 使用公开 `fasttracker_cls.py` 与 `kalman_filter_cls.py` 的类感知时间步长。
- `fast-gsi` 仅对同一份 `fast` 轨迹应用公开 GSI 后处理；GSI 是离线方法，不计入实时速度。
- 仓库提供的 ROI 配置只有匿名相机 004/005 的像素多边形，无法可靠映射到这 12 个具名公开序列，因此没有臆造 ROI 或方向先验实验。

## 产物位置

- 数据转换清单：`data/fasttrack/manifest.json`
- 训练日志与检查点：`YOLOX_outputs/yolox_s/`
- 各跟踪模式原始结果：`YOLOX_outputs/fasttrack_*/run*/track_results/`
- 统一评测证据：`YOLOX_outputs/fasttrack_ablations/<模式>/`
- 每个模式的 `run_manifest.json` 记录检查点、切分和配置；`metrics.json` 保存逐序列及总体指标。

## 已知限制

- 公开数据只有一个带标注的 `train` 目录，本复现使用同序列时间留出，而不是论文的私有测试协议。
- 未复现论文未公开的全局轨迹连接和逐视频最佳参数；所有视频共用同一组阈值。
- 类无关跟踪指标无法衡量类别保持能力；九类检测能力由 COCO AP 单独衡量。
- 本复现训练 YOLOX-S，而论文指标所用检测器、训练数据组合和检测结果并未完整公开。
- 检测器和跟踪阈值没有使用独立开发集调优，因此这些数字只用于验证实现与比较当前固定协议，不是无偏测试集估计。
