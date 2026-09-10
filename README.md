# TrafficFuse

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
