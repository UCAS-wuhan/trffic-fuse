# V2X-Radar-I 本地数据说明

本地版本位于容器只读目录 `/datasets/V2X-Radar-I`，共 9,472 个同编号样本：

- `training/image_1/image_2/image_3`：三路 1536×864 JPEG，共 28,416 张；
- `training/radar`：9,472 个 N×5 little-endian float32 BIN；
- `training/velodyne`：9,472 个 N×4 float32 BIN；
- `training/calib`：9,472 个逐帧标定文件；
- `training/label_2`：9,472 个 KITTI 扩展标签文件；
- `ImageSets`：train 7,600、val 1,500、trainval 9,100、test 372 帧。

## 雷达字段

雷达 BIN 每点依次为 `x,y,z,range,radial_velocity`。TrafficFuse 读取时检查文件长度、
有限值以及 `range≈sqrt(x²+y²+z²)`，然后增加稳定的帧内 `point_index`。数据不是原始
ADC 或距离—多普勒图，因此可直接进行点迹聚类。

## 标签注意事项

标签是 KITTI 14 个标准数值字段加末尾目标 ID。数据中同时出现 `Pedestrian` 和拼写错误
`Pedestrain`，读取时统一为 pedestrian。大量 `(0,0,200,200)` 是当前主相机不可见目标的
二维占位框，不进入二维检测评测；三维框仍保留。`Others` 保留为 unknown，但不进入本轮
COCO 支持类别指标。

## 标定与坐标

主相机固定为 `image_2`，雷达到主相机的组合为：

`R0_rect × Tr_velo_to_cam × Tr_radar_to_velo`

二维投影使用完整 `P2`。融合目标转换到相机设备坐标：
`X_device=X_camera`、`Y_device=Z_camera`、`Z_device=-Y_camera`。
