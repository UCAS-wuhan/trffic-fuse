# TrafficFuse

## 新版：持久槽位雷达—视觉跟踪

PyTorch 研究核心位于 `src/trafficfuse/tracking`，提供图像/目标列表编码、几何偏置交叉注意力、
关系注意力、门控递归状态、稳定训练绑定、流式身份/退出管理、TBPTT、检查点、评估与 PNG 预览。
真实公司目标列表尚未接入；合成实验结果与失败必须查看 [验证报告](docs/validation-report.md)。
模型实现可运行不代表已达到真实场景精度。既有 V2X 工具保留在下方说明。

### 公司内网迁移与长时间消失

完整文档：[内网迁移与使用](docs/internal-network-guide.md)、
[网络结构与输入输出](docs/network-and-io.md)、[新增长时验证报告](docs/long-gap-validation.md)。
纯网络目前**未通过**两分钟身份恢复验收。新增可选 `--mode long-gap`：确认停车后保护旧状态，
重现优先关联历史身份；这是显式混合策略，不是宣称网络已学会长期遮挡。
合成两分钟验证恢复2/2、无ID切换或重复；真实公司场景、视觉单独恢复和完全无观测离场仍未解决。
源码迁移包在提交后用 `bash scripts/package_internal.sh` 生成；权重与数据另行迁移，不进入Git。

```bash
export PYTHONPATH=src
python -m trafficfuse.tracking infer --checkpoint outputs/recurrent-tracker-smoke/stage2.pt \
  --mode long-gap --retention-seconds 180 --wait 120 --device cuda:0 \
  --output outputs/long-gap-inference
```

迁移后没有该权重时，先按内网手册的受限训练命令生成自己的checkpoint。

环境已存在于 `trafficfuse` 容器：`/opt/venvs/torch/bin/python`，PyTorch 2.11.0+cu130。
**不要重新安装或替换 PyTorch。** 宿主机源码映射到 `/workspace/TrafficFuse/trafficfuse`。
以下在容器中运行（宿主机可先执行 `docker exec -it trafficfuse bash`）：

```bash
cd /workspace/TrafficFuse/trafficfuse
export PYTHONPATH=src
export OMP_NUM_THREADS=2
python -m pytest -q
# D=256 正常配置；最多 180 秒，GPU 0 的分配上限 20%
python -m trafficfuse.tracking train --config configs/recurrent-tracker.yaml
# 小样本快速实验使用显式 D=64
python -m trafficfuse.tracking train --dim 64 --epochs 60 --wait 12 --device cuda:0 --max-seconds 180
python -m trafficfuse.tracking infer --checkpoint outputs/recurrent-tracker-smoke/full.pt --wait 120 --device cuda:0 --output outputs/recurrent-tracker-infer
python -m trafficfuse.tracking evaluate --checkpoint outputs/recurrent-tracker-smoke/full.pt --wait 120 --device cuda:0
# 从最近完整序列边界恢复，不加载跨序列旧状态
python -m trafficfuse.tracking train --resume outputs/recurrent-tracker-smoke/full.pt --checkpoint outputs/recurrent-tracker-smoke/resumed.pt --device cuda:0
```

`--manifest /path/sequence.json` 使用标准真实序列接口；字段和缺失掩码见
[设计说明](docs/design.md)，数据核查与待补信息见 [上下文](docs/context.md)。
新适配器不猜测厂商速度、坐标或矩形语义。支持无雷达与缺标定；缺标定时视觉为全局读取。
输出 `tracks.jsonl` 包含时间戳、序列、track_id、位置、速度、存在概率和直接雷达支持，
`metrics.json` 包含分阶段/缺失时长误差、身份切换、恢复、重复和漏检；`preview.png` 为简洁图像/道路图。
一次完整三组受限实验：`bash scripts/run_tracking_smoke.sh`。

使用实际 V2X 单帧构造代理目标列表与人工缺失序列（输出目录须尚不存在）：

```bash
python -m trafficfuse.tracking.v2x_simulation --output outputs/v2x-recurrent-sim-short --wait 8
python -m trafficfuse.tracking.v2x_simulation --output outputs/v2x-recurrent-sim-long --wait 120
python -m trafficfuse.tracking train --manifest outputs/v2x-recurrent-sim-short/sequence.json --checkpoint outputs/v2x-recurrent-sim-short/full.pt --dim 64 --slots 16 --births 8 --epochs 60 --device cuda:0 --max-seconds 180
python -m trafficfuse.tracking infer --manifest outputs/v2x-recurrent-sim-long/sequence.json --checkpoint outputs/v2x-recurrent-sim-short/full.pt --device cuda:0 --output outputs/v2x-recurrent-infer
python -m trafficfuse.tracking evaluate --manifest outputs/v2x-recurrent-sim-long/sequence.json --checkpoint outputs/v2x-recurrent-sim-short/full.pt --device cuda:0 --output outputs/v2x-recurrent-eval
```

此模拟重复真实静态图像，时间轴、连续身份、停车缺失和离场为人为设定；使用相机 X/Z
参考平面，不假装有道路平面标定。它检验真实外观/代理目标下的数据链路与静止保持，
不是真实连续交通序列的身份验证。训练与长序列来自同一帧，属于过拟合压力测试。

## 既有 V2X-Radar-I 工具

TrafficFuse 是面向本地 V2X-Radar-I 的路侧雷达—视觉研究工具。它读取 `image_2` 主相机、
4D 雷达点迹、KITTI 扩展标签和逐帧标定，输出视觉检测、雷达聚类、目标级融合、离线指标
以及公司目标级数据。

## 数据与坐标

- 容器内数据：`/datasets/V2X-Radar-I`，只读；
- 主相机：`training/image_2`；
- 雷达点：N×5 float32，字段为 `x,y,z,range,radial_velocity`；
- 设备坐标：以主相机设备为原点，X 向右、Y 向前、Z 向上；
- 原始 V2X 文件和原生坐标不会被覆盖。

`image_1/image_3` 可被读取，但本阶段不参与融合。融合入口只消费已经配对和标定的数据，
不负责在线同步或标定。

## 容器内使用

```bash
cd /workspace/TrafficFuse/trafficfuse
pip install -e .
trafficfuse inspect v2x-radar-i /datasets/V2X-Radar-I
```

零微调 COCO YOLOv8l 的 32 帧冒烟检测：

```bash
trafficfuse detect v2x-radar-i \
  /datasets/V2X-Radar-I \
  outputs/v2x-radar-i-yolov8l-smoke \
  --config configs/v2x-radar-i-baseline.yaml \
  --model models/yolov8l.pt \
  --split val --max-frames 32 --device 0 --batch-size 16 --visualizations 8
```

雷达聚类和目标级融合：

```bash
trafficfuse fusion-baseline v2x-radar-i \
  /datasets/V2X-Radar-I \
  outputs/v2x-radar-i-fusion-smoke \
  --config configs/v2x-radar-i-baseline.yaml \
  --split val --max-frames 32 \
  --detections outputs/v2x-radar-i-yolov8l-smoke \
  --visualizations 8
```

交互检查完整 4D 雷达点云、可选 LiDAR 和三维真值框：

```bash
trafficfuse view-3d v2x-radar-i /datasets/V2X-Radar-I --frame-id 000080
```

鼠标、切帧快捷键、速度颜色和图形环境配置见
[V2X-Radar-I Open3D 三维点云查看器](docs/v2x-radar-i-open3d-viewer.md)。

去掉两个 `--max-frames 32` 即运行完整 1,500 帧验证集。检测缓存和融合分离，调整聚类或
关联参数时无需重复执行 GPU 推理。

完整实验参数以 `configs/v2x-radar-i-baseline.yaml` 为准；命令行参数可用于冒烟帧数、
可视化数量或临时阈值覆盖。完整结果可导出为逐帧公司 JSONL，包含无目标的空帧：

```bash
trafficfuse export-targets \
  outputs/v2x-radar-i-fusion-val/tables/fused_targets.parquet \
  outputs/v2x-radar-i-fusion-val/company_targets.jsonl
```

## 输出

- `vision_detections.parquet`：真实检测器二维预测；
- `radar_clusters.parquet`：聚类质心、速度和原始成员点索引；
- `associations.parquet`：投影候选的一对一关联、实际锚点及离线评测身份；
- `fused_targets.parquet`：不含真值身份的部署目标级结果；
- `frame_metrics.parquet`、`metrics.json`：检测、聚类与关联指标；
- `samples/*.png`：动态原始回波、聚类成员、质心、最近点、实际关联锚点和视觉框。

详细字段见 [数据格式](docs/data-format.md)，数据说明见
[V2X-Radar-I](docs/datasets/v2x-radar-i.md)，当前基线见
[V2X-Radar-I 检测融合基线](docs/v2x-radar-i-baseline.md)。
