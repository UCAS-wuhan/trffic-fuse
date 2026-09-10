# TrafficFuse V2X-Radar-I 数据格式

所有结果位于 `outputs/v2x-radar-i-*`，并包含 `dataset.yaml`、
`validation_report.json/.md` 和 `tables/*.parquet`。写入采用临时目录完成后原子发布，
已有目标目录不会被覆盖。

## 检测缓存

- `vision_detections.parquet`：帧号、二维框、COCO 原始类别、统一交通类别、置信度和模型摘要；
- `detection_frames.parquet`：逐帧检测数量、TP/FP/FN、占位框和未知类别过滤数量；
- `detection_matches.parquet`：预测框到二维真值的离线评测匹配。

## 聚类与融合

- `radar_clusters.parquet`：聚类 ID、成员点索引、质心、最近点、三维范围和平均径向速度；
- `radar_noise.parquet`：通过动态点过滤但未形成聚类的点索引；
- `association_candidates.parquet`：聚类投影与视觉框的候选及代价；
- `associations.parquet`：Hungarian 一对一关联和只用于评测的真值身份；
- `fused_targets.parquet`：部署目标行，不包含任何真值 ID；
- `frame_metrics.parquet`：逐帧检测、聚类、关联及过滤数量。

## 部署目标

`fused_targets.parquet` 和公司 JSONL 的目标字段包括：

- `frame_id/object_id`；
- `class_id/class_name`；
- `bbox_xyxy/detector_confidence`；
- `x/y/z`：相机设备坐标，X 向右、Y 向前、Z 向上；
- `radial_velocity`；
- `cluster_id/point_indices`；
- `association_anchor_kind/association_anchor_uv`：实际使用的质心或最近点投影锚点；
- `model_name/model_sha256`；
- `fusion_status`：`fused` 或 `vision_only`。

零微调基线不伪造跨帧身份，因此 `track_id` 为空。三维框派生的雷达点集只存在于评测
过程和评测表，不能进入部署目标。
