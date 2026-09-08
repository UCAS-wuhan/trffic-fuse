# V2X-Radar-I 视觉检测、雷达聚类与目标级融合实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 TrafficFuse 收敛为仅支持 V2X-Radar-I，并在真实验证集上跑通零微调视觉检测、雷达点迹聚类、投影关联、目标级融合和离线评测。

**Architecture:** 先建立严格的 V2X 帧、BIN、标签和标定读取接口，再把现有检测、聚类和关联算法改为数据集无关组件，由 V2X 专用检测及融合编排层组合。真实输出采用检测缓存与融合解耦设计，最后删除 INFRA-3DRC、VIDETEC-2 和 Sensor-Data-Fusion 专用实现。

**Tech Stack:** Python 3.10、NumPy、SciPy、Pandas/Parquet、Pillow、Ultralytics YOLOv8l、PyTorch/CUDA、Pytest、Ruff。

**Spec:** `docs/superpowers/specs/2026-09-08-v2x-radar-i-detection-fusion-design.md`

## Global Constraints

- 只修改 `/data/projects/TrafficFuse` 和 `trafficfuse` 容器，不修改 `/data/datasets` 原始数据。
- 唯一支持的数据集是 V2X-Radar-I，主相机固定为 `image_2`。
- 本阶段使用官方 COCO 预训练 YOLOv8l，不训练或微调模型。
- 公司设备坐标固定为 X 向右、Y 向前、Z 向上。
- 聚类和部署输出不能消费真值；真值只进入独立评测路径。
- `image_1/image_3` 只保留读取扩展接口，不参与本轮融合和指标。
- LiDAR 不作为融合输入，只允许用于几何诊断。
- 先通过 32 帧冒烟验证，再运行完整 1,500 帧 `val.txt`。
- 当前受管工作区的 `.git` 目录为空；若执行时仍无 Git 元数据，保留每项测试证据并跳过提交步骤，不伪造提交成功。

---

## 文件结构

### 新建

- `src/trafficfuse/v2x/frames.py`：V2X 帧、标签、标定模型和 ImageSets 迭代器。
- `src/trafficfuse/v2x/radar.py`：N×5 雷达 BIN 读取、校验和结构化数组转换。
- `src/trafficfuse/v2x/geometry.py`：标定组合、坐标转换、三维框点内测试和真值点集派生。
- `src/trafficfuse/v2x/detection.py`：V2X 主相机检测、评测、缓存及可视化编排。
- `src/trafficfuse/v2x/fusion.py`：V2X 聚类、投影、关联、融合和指标编排。
- `src/trafficfuse/v2x/__init__.py`：公开 V2X 接口。
- `tests/test_v2x_frames.py`：真实布局语义的最小合成测试。
- `tests/test_v2x_radar.py`：BIN 字段和错误输入测试。
- `tests/test_v2x_geometry.py`：矩阵组合、设备坐标和三维框测试。
- `tests/test_v2x_detection.py`：检测缓存、类别过滤和指标测试。
- `tests/test_v2x_fusion.py`：端到端合成帧融合测试。
- `configs/v2x-radar-i-baseline.yaml`：唯一现役实验配置。
- `docs/v2x-radar-i-baseline.md`：中文使用说明和最终结果入口。
- `scripts/validate_v2x_outputs.py`：检查检测、融合输出的帧覆盖、指标一致性和部署字段隔离。

### 修改

- `src/trafficfuse/adapters/v2x_radar_i.py`：支持真实 BIN、扩展标签、ImageSets 和三路图像。
- `src/trafficfuse/adapters/__init__.py`：只注册 V2X-Radar-I。
- `src/trafficfuse/detection/base.py`：检测类别映射由构造参数提供。
- `src/trafficfuse/detection/ultralytics_backend.py`：支持任意已校验模型和 COCO 类别过滤。
- `src/trafficfuse/detection/cache.py`：缓存校验消费通用帧协议。
- `src/trafficfuse/detection/evaluation.py`：增加逐类别汇总所需字段。
- `src/trafficfuse/fusion/clustering.py`：保持算法，补充 V2X 字段和空/非有限输入测试。
- `src/trafficfuse/fusion/association.py`：支持 3×4 组合外参和 V2X 投影测试。
- `src/trafficfuse/fusion/evaluation.py`：支持派生真值点集和逐类别指标。
- `src/trafficfuse/fusion/visualization.py`：移除 INFRA 帧类型依赖并绘制 V2X 投影结果。
- `src/trafficfuse/cli.py`：只暴露 V2X 命令、split 和常用运行参数。
- `README.md`、`docs/data-format.md`：改为 V2X 单数据集中文说明。
- `pyproject.toml`：保持必要依赖和测试配置，清理废弃包描述。

### 删除

- `src/trafficfuse/adapters/infra_3drc.py`
- `src/trafficfuse/adapters/videtec2.py`
- `src/trafficfuse/fusion/infra3drc.py`
- `src/trafficfuse/fusion/pipeline.py`
- `src/trafficfuse/detection/pipeline.py`
- `configs/infra3drc-*`、`configs/videtec2-local.yaml`
- `scripts/download_infra3drc.sh`
- INFRA/VIDETEC 专用测试、文档、历史计划、历史规格书和项目内生成结果
- `third_party/Sensor-Data-Fusion`

---

### Task 1: 真实 V2X 雷达 BIN 读取器

**Files:**
- Create: `src/trafficfuse/v2x/radar.py`
- Create: `src/trafficfuse/v2x/__init__.py`
- Create: `tests/test_v2x_radar.py`

**Interfaces:**
- Consumes: `pathlib.Path` 和 N×5 little-endian float32 BIN。
- Produces: `read_v2x_radar(path: Path | str) -> np.ndarray`，字段为 `index,x,y,z,range,range_rate`；`validate_v2x_radar_layout(points) -> None`。

- [ ] **Step 1: 编写失败测试**

```python
def test_read_v2x_radar_bin(tmp_path):
    raw = np.array([[3.0, 4.0, 0.0, 5.0, -2.0]], dtype="<f4")
    path = tmp_path / "000001.bin"
    raw.tofile(path)
    points = read_v2x_radar(path)
    assert points.dtype.names == ("index", "x", "y", "z", "range", "range_rate")
    assert points[0]["index"] == 0
    assert points[0]["range_rate"] == pytest.approx(-2.0)

def test_rejects_wrong_radar_width(tmp_path):
    path = tmp_path / "bad.bin"
    np.arange(6, dtype="<f4").tofile(path)
    with pytest.raises(ValueError, match="multiple of 5"):
        read_v2x_radar(path)

def test_rejects_inconsistent_range(tmp_path):
    path = tmp_path / "bad-range.bin"
    np.array([[3.0, 4.0, 0.0, 50.0, 1.0]], dtype="<f4").tofile(path)
    with pytest.raises(ValueError, match="range column"):
        read_v2x_radar(path)
```

- [ ] **Step 2: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_radar.py -q'`

Expected: FAIL，提示 `trafficfuse.v2x.radar` 不存在。

- [ ] **Step 3: 实现最小读取器**

```python
RADAR_DTYPE = np.dtype([
    ("index", "<i8"), ("x", "<f4"), ("y", "<f4"),
    ("z", "<f4"), ("range", "<f4"), ("range_rate", "<f4"),
])

def read_v2x_radar(path: Path | str) -> np.ndarray:
    values = np.fromfile(Path(path), dtype="<f4")
    if values.size == 0 or values.size % 5:
        raise ValueError(f"radar BIN float count must be a non-zero multiple of 5: {path}")
    matrix = values.reshape(-1, 5)
    points = np.empty(len(matrix), dtype=RADAR_DTYPE)
    points["index"] = np.arange(len(matrix))
    for name, column in zip(("x", "y", "z", "range", "range_rate"), matrix.T, strict=True):
        points[name] = column
    validate_v2x_radar_layout(points)
    return points
```

`validate_v2x_radar_layout` 检查所有值有限，并以 `atol=0.25, rtol=0.02` 比较 `range` 与
`sqrt(x²+y²+z²)`；错误信息包含路径或字段名。

- [ ] **Step 4: 运行单元测试和真实样本读取**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_radar.py -q && python -c "from trafficfuse.v2x.radar import read_v2x_radar; p=read_v2x_radar(\"/datasets/V2X-Radar-I/training/radar/000000.bin\"); print(len(p), p.dtype.names)"'`

Expected: 测试通过，真实样本输出 `5885` 和六个结构化字段名。

- [ ] **Step 5: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/v2x tests/test_v2x_radar.py
git commit -m "feat: read V2X radar point bins"
```

---

### Task 2: V2X 标签、标定和帧迭代器

**Files:**
- Create: `src/trafficfuse/v2x/frames.py`
- Create: `tests/test_v2x_frames.py`
- Modify: `src/trafficfuse/adapters/v2x_radar_i.py`

**Interfaces:**
- Consumes: `ImageSets/<split>.txt`、三路图像、雷达 BIN、`calib/*.txt`、`label_2/*.txt`。
- Produces: `V2XLabel`、`V2XCalibration`、`V2XFrame`；`parse_v2x_labels(path) -> tuple[V2XLabel, ...]`；`load_v2x_calibration(path) -> V2XCalibration`；`iter_v2x_frames(root, split="val", max_frames=None) -> list[V2XFrame]`。

测试文件提供 `v2x_fixture`：在临时目录创建两个同编号样本、三路最小 JPEG、N×5 雷达
BIN、N×4 LiDAR BIN、完整标定和标签，并把 `val.txt` 写为 `000002,000001`，从而验证
顺序与配对而不依赖真实数据。

- [ ] **Step 1: 编写扩展标签失败测试**

```python
def test_parses_target_id_and_filters_placeholder(tmp_path):
    path = tmp_path / "000001.txt"
    path.write_text(
        "Pedestrain 0 0 0 10 20 30 40 1.7 .6 .5 1 2 20 .1 42\n"
        "Car 0 1 0 0 0 200 200 1.5 1.8 4.2 2 2 30 .2 43\n"
    )
    labels = parse_v2x_labels(path, image_size=(1536, 864))
    assert labels[0].target_id == 42
    assert labels[0].class_name == "pedestrian"
    assert labels[0].is_visible_2d is True
    assert labels[1].is_visible_2d is False
    assert labels[0].score is None
```

- [ ] **Step 2: 编写标定组合和配对失败测试**

```python
def test_iter_frames_obeys_imageset_order(v2x_fixture):
    frames = iter_v2x_frames(v2x_fixture, split="val")
    assert [frame.frame_id for frame in frames] == ["000002", "000001"]
    assert frames[0].camera_path.name == "000002.jpg"
    assert frames[0].radar_path.name == "000002.bin"
    assert frames[0].calibration.projection.shape == (3, 4)

def test_iter_frames_reports_missing_member(v2x_fixture):
    (v2x_fixture / "training/radar/000001.bin").unlink()
    with pytest.raises(FileNotFoundError, match="000001.*radar"):
        iter_v2x_frames(v2x_fixture, split="val")
```

- [ ] **Step 3: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_frames.py -q'`

Expected: FAIL，缺少 V2X 帧接口或扩展字段解析错误。

- [ ] **Step 4: 实现数据模型和严格迭代器**

```python
@dataclass(frozen=True, slots=True)
class V2XLabel:
    target_id: int
    source_class: str
    class_id: int | None
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    dimensions_hwl: tuple[float, float, float]
    location_camera_xyz: tuple[float, float, float]
    rotation_y: float
    is_visible_2d: bool

@dataclass(frozen=True, slots=True)
class V2XCalibration:
    projection: np.ndarray
    rectification: np.ndarray
    lidar_to_camera: np.ndarray
    radar_to_lidar: np.ndarray
    radar_to_camera: np.ndarray

@dataclass(frozen=True, slots=True)
class V2XFrame:
    scene_id: str
    frame_id: str
    camera_path: Path
    auxiliary_camera_paths: tuple[Path, Path]
    radar_path: Path
    lidar_path: Path
    label_path: Path
    calibration_path: Path
    labels: tuple[V2XLabel, ...]
    calibration: V2XCalibration
```

类别映射固定为 car=0、truck=1、bus=2、van=3、pedestrian=4、cyclist=5、
motorcyclist=6、unknown=8；`Pedestrain` 映射 pedestrian，`Others` 映射 unknown。

- [ ] **Step 5: 修正适配器并运行真实检查**

适配器的 `inspect` 同时统计 `.bin`；`convert` 使用 `iter_v2x_frames` 和
`read_v2x_radar`，写出相机帧、雷达点、标签、划分和逐帧标定，不再遍历不存在的 PCD。

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_frames.py tests/test_dataset_annotations.py -q && trafficfuse inspect v2x-radar-i /datasets/V2X-Radar-I'`

Expected: 测试通过；检查结果报告 9,472 个雷达 BIN、28,416 张图像和 9,472 个标签文件。

- [ ] **Step 6: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/v2x/frames.py src/trafficfuse/adapters/v2x_radar_i.py tests/test_v2x_frames.py tests/test_dataset_annotations.py
git commit -m "feat: model V2X frames labels and calibration"
```

---

### Task 3: 通用 COCO 检测器与类别策略

**Files:**
- Modify: `src/trafficfuse/detection/base.py`
- Modify: `src/trafficfuse/detection/ultralytics_backend.py`
- Modify: `tests/test_detection_base.py`
- Modify: `tests/test_ultralytics_backend.py`

**Interfaces:**
- Consumes: Ultralytics 结果和 `ClassMap = Mapping[tuple[int, str], tuple[int, str] | None]`。
- Produces: `UltralyticsDetector(model_path, config, class_map)`；`normalize_ultralytics_result(result, class_map) -> list[Detection]`；不支持类别返回过滤计数而非 Detection。

测试文件内的 `fake_result` 使用带 `.boxes.xyxy/.cls/.conf` NumPy 兼容数组和 `.names`
字典的简单对象，固定包含 person、car、traffic light 三个预测，不加载真实模型。

- [ ] **Step 1: 编写 COCO 映射失败测试**

```python
COCO_TRAFFIC_MAP = {
    (0, "person"): (4, "pedestrian"),
    (1, "bicycle"): (5, "cyclist"),
    (2, "car"): (0, "car"),
    (3, "motorcycle"): (6, "motorcyclist"),
    (5, "bus"): (2, "bus"),
    (7, "truck"): (1, "truck"),
}

def test_coco_mapping_filters_non_traffic_class(fake_result):
    fake_result.names = {0: "person", 2: "car", 9: "traffic light"}
    detections = normalize_ultralytics_result(fake_result, COCO_TRAFFIC_MAP)
    assert [item.class_name for item in detections] == ["pedestrian", "car"]
    assert [item.detection_index for item in detections] == [0, 1]
```

- [ ] **Step 2: 编写任意真实权重身份验证测试**

```python
def test_checkpoint_identity_computes_size_and_sha(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"model")
    identity = checkpoint_identity(checkpoint)
    assert identity.size == 5
    assert len(identity.sha256) == 64
```

保留可选 `expected_size/expected_sha256` 严格校验，但不再把 INFRA 权重常量写死在后端。

- [ ] **Step 3: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_detection_base.py tests/test_ultralytics_backend.py -q'`

Expected: FAIL，现有映射只接受 INFRA 五类并固定检查点摘要。

- [ ] **Step 4: 实现配置驱动映射和稳定索引**

`Detection` 只验证规范类别与传入映射结果一致；过滤非交通类别后重新分配连续
`detection_index`。`DetectorRuntime` 增加 `model_size`，同时记录计算得到的 SHA-256。

- [ ] **Step 5: 运行测试**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_detection_base.py tests/test_ultralytics_backend.py -q'`

Expected: PASS。

- [ ] **Step 6: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/detection/base.py src/trafficfuse/detection/ultralytics_backend.py tests/test_detection_base.py tests/test_ultralytics_backend.py
git commit -m "refactor: support COCO traffic detector taxonomy"
```

---

### Task 4: V2X 主相机检测缓存与评测

**Files:**
- Create: `src/trafficfuse/v2x/detection.py`
- Create: `tests/test_v2x_detection.py`
- Modify: `src/trafficfuse/detection/cache.py`
- Modify: `src/trafficfuse/detection/evaluation.py`

**Interfaces:**
- Consumes: `Sequence[V2XFrame]`、`VisionDetector`、`V2XDetectionConfig`。
- Produces: `run_v2x_detection(source, destination, detector, config) -> Path`；缓存键为 `(scene_id, frame_id)`；`v2x_camera_truth(frame) -> list[CameraTruth]`。

复用 Task 2 的 `v2x_fixture`；`fake_detector` 实现 `VisionDetector` 协议，对每帧返回一个
固定 car 检测并提供固定 `DetectorRuntime`，使测试不依赖 GPU。

- [ ] **Step 1: 编写占位框和类别评测失败测试**

```python
def test_v2x_truth_uses_only_visible_supported_boxes(v2x_frame):
    truth = v2x_camera_truth(v2x_frame)
    assert [(item.det_id, item.class_name) for item in truth] == [(42, "pedestrian")]

def test_detection_pipeline_writes_cache_and_per_class_metrics(tmp_path, v2x_fixture, fake_detector):
    output = run_v2x_detection(
        v2x_fixture, tmp_path / "detections", fake_detector,
        V2XDetectionConfig(split="val", max_frames=2, visualization_count=1),
    )
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["dataset"] == "v2x-radar-i"
    assert metrics["split"] == "val"
    assert "per_class" in metrics
    assert (output / "tables/vision_detections.parquet").is_file()
```

- [ ] **Step 2: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_detection.py -q'`

Expected: FAIL，V2X 检测编排不存在。

- [ ] **Step 3: 实现检测、缓存和可视化**

```python
@dataclass(frozen=True, slots=True)
class V2XDetectionConfig:
    split: str = "val"
    max_frames: int | None = None
    batch_size: int = 16
    evaluation_iou_threshold: float = 0.5
    visualization_count: int = 0
```

逐帧表额外记录 `ignored_placeholder_truth`、`ignored_unknown_truth`、
`filtered_detector_classes`。空检测或空匹配仍写出带固定列结构的 Parquet。

- [ ] **Step 4: 运行检测层测试和缓存回读测试**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_detection.py tests/test_detection_evaluation.py -q'`

Expected: PASS。

- [ ] **Step 5: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/v2x/detection.py src/trafficfuse/detection/cache.py src/trafficfuse/detection/evaluation.py tests/test_v2x_detection.py
git commit -m "feat: detect and evaluate V2X camera frames"
```

---

### Task 5: V2X 几何、设备坐标和雷达派生真值

**Files:**
- Create: `src/trafficfuse/v2x/geometry.py`
- Create: `tests/test_v2x_geometry.py`
- Modify: `src/trafficfuse/fusion/association.py`

**Interfaces:**
- Consumes: `V2XCalibration`、雷达点 XYZ、`V2XLabel`。
- Produces: `compose_radar_to_camera(calib) -> np.ndarray`；`radar_to_device(points, transform) -> np.ndarray`；`points_in_kitti_box(camera_points, label) -> np.ndarray`；`derive_radar_truth(points, frame) -> tuple[GroundTruthRadarObject, ...]`。

测试中的 `translate4(x,y,z)` 返回 4×4 平移矩阵，`translate34` 返回其前三行；
`make_calibration` 和 `make_label` 分别直接构造 Task 2 定义的数据类，全部在测试文件顶部定义。

- [ ] **Step 1: 编写矩阵顺序失败测试**

```python
def test_radar_to_camera_composition_order():
    calibration = make_calibration(
        rectification=translate4(0, 0, 3),
        lidar_to_camera=translate34(0, 2, 0),
        radar_to_lidar=translate34(1, 0, 0),
    )
    point = transform_points(np.array([[0.0, 0.0, 0.0]]), calibration.radar_to_camera)
    assert point[0] == pytest.approx([1.0, 2.0, 3.0])
```

- [ ] **Step 2: 编写 KITTI 底面中心和旋转框失败测试**

```python
def test_points_in_kitti_box_uses_bottom_center():
    label = make_label(dimensions_hwl=(2.0, 2.0, 4.0), location=(0.0, 2.0, 10.0), ry=0.0)
    points = np.array([[0.0, 1.0, 10.0], [0.0, 3.1, 10.0], [3.0, 1.0, 10.0]])
    assert points_in_kitti_box(points, label).tolist() == [True, False, False]

def test_device_axes_from_camera_axes():
    device = camera_to_device(np.array([[2.0, 3.0, 10.0]]))
    assert device[0] == pytest.approx([2.0, 10.0, -3.0])
```

- [ ] **Step 3: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_geometry.py -q'`

Expected: FAIL，V2X 几何接口不存在。

- [ ] **Step 4: 实现齐次矩阵组合和真值派生**

将所有 3×4 外参扩展为 4×4，`radar_to_camera = R0_rect4 @ Tr_velo_to_cam4 @
Tr_radar_to_velo4`。三维框采用 KITTI 相机坐标：位置是框底面中心，尺寸顺序 h/w/l，
绕相机 Y 轴旋转。`derive_radar_truth` 只保留至少一个成员点的目标并返回无回波目标计数。

- [ ] **Step 5: 运行测试并生成真实帧几何诊断**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_geometry.py tests/test_fusion_association.py -q'`

Expected: PASS；投影函数对相机后方点返回 NaN，对前方点返回有限像素。

- [ ] **Step 6: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/v2x/geometry.py src/trafficfuse/fusion/association.py tests/test_v2x_geometry.py tests/test_fusion_association.py
git commit -m "feat: add calibrated V2X radar geometry"
```

---

### Task 6: V2X 雷达聚类与目标级融合管线

**Files:**
- Create: `src/trafficfuse/v2x/fusion.py`
- Create: `tests/test_v2x_fusion.py`
- Modify: `src/trafficfuse/fusion/clustering.py`
- Modify: `src/trafficfuse/fusion/evaluation.py`
- Modify: `src/trafficfuse/fusion/visualization.py`

**Interfaces:**
- Consumes: V2X 帧、检测缓存、`ClusteringConfig`、`V2XFusionConfig`。
- Produces: `run_v2x_fusion_baseline(source, destination, config) -> Path` 和规格书第 6 节的全部表、指标及样例。

测试复用 Task 2 的 `v2x_fixture`；`detection_cache` 用通用缓存写入两个完整帧键，
`incomplete_cache` 只写一个帧键，以明确验证覆盖检查。

- [ ] **Step 1: 编写端到端失败测试**

```python
def test_v2x_fusion_uses_raw_points_and_detection_cache(tmp_path, v2x_fixture, detection_cache):
    output = run_v2x_fusion_baseline(
        v2x_fixture,
        tmp_path / "fusion",
        V2XFusionConfig(
            split="val", max_frames=1, detections=detection_cache,
            clustering=ClusteringConfig(min_abs_range_rate_mps=0.1),
            visualization_count=1,
        ),
    )
    targets = pd.read_parquet(output / "tables/fused_targets.parquet")
    clusters = pd.read_parquet(output / "tables/radar_clusters.parquet")
    assert set(targets["coordinate_frame"]) == {"camera_device"}
    assert clusters.iloc[0]["point_indices"]
    assert "ground_truth_det_id" not in targets.columns
```

- [ ] **Step 2: 编写空结果和缓存覆盖失败测试**

```python
def test_v2x_fusion_rejects_incomplete_detection_cache(v2x_fixture, incomplete_cache, tmp_path):
    with pytest.raises(ValueError, match="missing detection frames"):
        run_v2x_fusion_baseline(
            v2x_fixture, tmp_path / "out",
            V2XFusionConfig(split="val", max_frames=2, detections=incomplete_cache),
        )
```

- [ ] **Step 3: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_fusion.py -q'`

Expected: FAIL，V2X 融合编排不存在。

- [ ] **Step 4: 实现管线和固定输出模式**

```python
@dataclass(frozen=True, slots=True)
class V2XFusionConfig:
    split: str = "val"
    clustering: ClusteringConfig = ClusteringConfig()
    box_expansion: float = 1.2
    cluster_iou_threshold: float = 0.5
    max_frames: int | None = None
    detections: Path | None = None
    visualization_count: int = 0
```

每帧严格按以下数据流执行：读取原始点 → DBSCAN → 独立派生雷达真值 → 读取预测缓存 →
投影候选 → Hungarian → 独立评测 → 写部署目标行。真值 ID 只允许出现在匹配表和指标表，
不得出现在 `fused_targets.parquet`。

- [ ] **Step 5: 运行融合、评测和可视化测试**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_v2x_fusion.py tests/test_range_adaptive_dbscan.py tests/test_fusion_evaluation.py -q'`

Expected: PASS；无聚类和无检测帧仍生成合法空表与逐帧指标。

- [ ] **Step 6: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/v2x/fusion.py src/trafficfuse/fusion tests/test_v2x_fusion.py
git commit -m "feat: fuse V2X radar clusters and detections"
```

---

### Task 7: V2X 单数据集 CLI、配置和公司导出

**Files:**
- Modify: `src/trafficfuse/cli.py`
- Modify: `src/trafficfuse/adapters/__init__.py`
- Modify: `tests/test_adapters.py`
- Modify: `tests/test_cli_export.py`
- Create: `configs/v2x-radar-i-baseline.yaml`

**Interfaces:**
- Consumes: Task 1–6 的公开函数。
- Produces: 只接受 `v2x-radar-i` 的 `inspect/convert/detect/fusion-baseline/export-targets` 命令。

- [ ] **Step 1: 编写 CLI 失败测试**

```python
def test_cli_only_exposes_v2x_dataset():
    parser = build_parser()
    args = parser.parse_args(["detect", "v2x-radar-i", "source", "out", "--model", "yolov8l.pt"])
    assert args.dataset == "v2x-radar-i"
    with pytest.raises(SystemExit):
        parser.parse_args(["detect", "infra-3drc", "source", "out", "--model", "x.pt"])

def test_fusion_cli_accepts_split_and_detection_cache():
    args = build_parser().parse_args([
        "fusion-baseline", "v2x-radar-i", "source", "out",
        "--split", "val", "--detections", "cache",
    ])
    assert args.split == "val"
```

- [ ] **Step 2: 验证测试先失败**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_adapters.py tests/test_cli_export.py -q'`

Expected: FAIL，CLI 仍只允许 INFRA 检测和融合。

- [ ] **Step 3: 接入 V2X 命令并添加配置**

```yaml
dataset: v2x-radar-i
source: /datasets/V2X-Radar-I
camera: image_2
split: val
model:
  backend: ultralytics
  architecture: YOLOv8l
  checkpoint: models/yolov8l.pt
inference:
  image_size: 640
  confidence_threshold: 0.25
  nms_iou_threshold: 0.7
  device: "0"
  batch_size: 16
clustering:
  algorithm: range_adaptive_dbscan
  eps_x_base: 0.1
  eps_y_base: 0.25
  min_neighbors: 2
  max_range_m: 100.0
  min_abs_range_rate_mps: 0.1
association:
  box_expansion: 1.2
evaluation:
  box_iou_threshold: 0.5
  cluster_point_set_iou_threshold: 0.5
```

- [ ] **Step 4: 验证 CLI 测试通过**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest tests/test_adapters.py tests/test_cli_export.py -q'`

Expected: PASS。

- [ ] **Step 5: 创建检查点提交（Git 可用时）**

```bash
git add src/trafficfuse/cli.py src/trafficfuse/adapters/__init__.py configs/v2x-radar-i-baseline.yaml tests/test_adapters.py tests/test_cli_export.py
git commit -m "feat: expose V2X detection and fusion CLI"
```

---

### Task 8: 删除废弃数据集和专用第三方实现

**Files:**
- Delete: 规格书第 2 节与本计划“删除”清单中的 INFRA/VIDETEC 文件和目录。
- Modify: `README.md`
- Modify: `docs/data-format.md`
- Modify: `pyproject.toml`
- Modify: `src/trafficfuse.egg-info/SOURCES.txt`

**Interfaces:**
- Consumes: Task 1–7 已迁移完成的通用能力。
- Produces: 不含旧数据集现役入口和描述的 V2X 单数据集代码库。

- [ ] **Step 1: 建立删除前引用清单**

Run: `cd /data/projects/TrafficFuse && rg -l 'INFRA|infra3drc|infra-3drc|VIDETEC|videtec|Sensor-Data-Fusion' README.md configs docs scripts src tests third_party outputs`

Expected: 输出全部待删除或待改写文件；逐项与设计清单核对，V2X 所需通用组件不得出现在删除目标中。

- [ ] **Step 2: 删除明确授权的项目内旧实现和生成结果**

使用 `apply_patch` 删除文本源码、测试、配置和文档。对 Parquet、PNG、模型等二进制文件，
仅删除以下解析后的显式项目内目录：`third_party/Sensor-Data-Fusion`、所有
`outputs/infra3drc-*`、`outputs/videtec2-*`；同时删除项目内 INFRA 下载状态文件。不得使用
指向项目根、`/data/datasets`、环境变量或通配展开结果的递归删除命令。

- [ ] **Step 3: 改写现役说明并验证无旧入口**

README 只给出 V2X 数据结构、容器路径、32 帧冒烟命令、完整验证命令和输出解释。

Run: `cd /data/projects/TrafficFuse && rg -n 'INFRA|infra3drc|infra-3drc|VIDETEC|videtec|Sensor-Data-Fusion' README.md configs docs scripts src tests pyproject.toml`

Expected: 无输出；历史文件已经按授权删除，不保留容易混淆的旧说明。

- [ ] **Step 4: 运行全量测试和静态检查**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q && ruff check src tests'`

Expected: 全部 PASS，无导入旧模块或包清单残留。

- [ ] **Step 5: 创建检查点提交（Git 可用时）**

```bash
git add -A
git commit -m "chore: remove retired datasets and fusion baseline"
```

---

### Task 9: 真实 V2X 32 帧冒烟运行

**Files:**
- Create at runtime: `models/yolov8l.pt`
- Create at runtime: `outputs/v2x-radar-i-yolov8l-smoke/`
- Create at runtime: `outputs/v2x-radar-i-fusion-smoke/`

**Interfaces:**
- Consumes: 本地只读 V2X、官方 YOLOv8l 权重、Task 1–8 的 CLI。
- Produces: 32 帧检测缓存、融合表、指标和至少 8 张可视化。

- [ ] **Step 1: 获取并记录官方权重**

在 `trafficfuse` 容器内让 Ultralytics 官方加载器下载 `yolov8l.pt`，随后移动到项目
`models/yolov8l.pt`，计算字节数和 SHA-256。若文件已存在，验证能被 Ultralytics 加载后复用。

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && mkdir -p models && python -c "from ultralytics import YOLO; YOLO(\"models/yolov8l.pt\")" && sha256sum models/yolov8l.pt'`

Expected: 模型成功加载并输出 64 位摘要。

- [ ] **Step 2: 运行 32 帧视觉检测**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && trafficfuse detect v2x-radar-i /datasets/V2X-Radar-I outputs/v2x-radar-i-yolov8l-smoke --model models/yolov8l.pt --split val --max-frames 32 --device 0 --batch-size 16 --visualizations 8'`

Expected: 检测缓存包含 32 个帧键，8 张样例可读取，模型摘要写入 `dataset.yaml`。

- [ ] **Step 3: 运行 32 帧融合**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && trafficfuse fusion-baseline v2x-radar-i /datasets/V2X-Radar-I outputs/v2x-radar-i-fusion-smoke --split val --max-frames 32 --detections outputs/v2x-radar-i-yolov8l-smoke --visualizations 8'`

Expected: 六张融合 Parquet 表、`metrics.json`、验证报告和 8 张融合样例完整生成。

- [ ] **Step 4: 核验投影和数据泄漏**

逐张检查 8 张样例：雷达投影位于道路/目标合理位置，左右方向没有镜像，近远关系合理。

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && python -c "import pandas as pd; p=pd.read_parquet(\"outputs/v2x-radar-i-fusion-smoke/tables/fused_targets.parquet\"); forbidden={\"ground_truth_det_id\",\"radar_ground_truth_det_id\",\"vision_ground_truth_det_id\"}; assert not forbidden.intersection(p.columns); assert set(p.coordinate_frame)=={\"camera_device\"}; print(len(p))"'`

Expected: 目标表无真值身份字段且坐标系唯一为 `camera_device`。

- [ ] **Step 5: 固化冒烟结果摘要**

把实际模型摘要、运行时长、检测/聚类/关联指标、过滤点比例和观察到的零微调局限写入
`docs/v2x-radar-i-baseline.md`。

---

### Task 10: 完整验证集运行与最终文档

**Files:**
- Create at runtime: `outputs/v2x-radar-i-yolov8l-val/`
- Create at runtime: `outputs/v2x-radar-i-fusion-val/`
- Create: `scripts/validate_v2x_outputs.py`
- Modify: `docs/v2x-radar-i-baseline.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: 已通过冒烟检查的同一权重和参数。
- Produces: 1,500 帧可复现基线及中文结果报告。

- [ ] **Step 1: 运行完整视觉检测**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && trafficfuse detect v2x-radar-i /datasets/V2X-Radar-I outputs/v2x-radar-i-yolov8l-val --model models/yolov8l.pt --split val --device 0 --batch-size 16 --visualizations 25'`

Expected: `detection_frames.parquet` 恰有 1,500 行，完成元数据不含异常终止标志。

- [ ] **Step 2: 运行完整融合**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && trafficfuse fusion-baseline v2x-radar-i /datasets/V2X-Radar-I outputs/v2x-radar-i-fusion-val --split val --detections outputs/v2x-radar-i-yolov8l-val --visualizations 25'`

Expected: `frame_metrics.parquet` 恰有 1,500 行，检测缓存覆盖校验通过。

- [ ] **Step 3: 验证输出契约和指标一致性**

创建 `scripts/validate_v2x_outputs.py`，接收检测目录和融合目录两个位置参数，读取检测帧、
融合帧、目标表和 `metrics.json`，执行以下断言并在成功时打印固定完成标志：

```python
frames = pd.read_parquet("outputs/v2x-radar-i-fusion-val/tables/frame_metrics.parquet")
targets = pd.read_parquet("outputs/v2x-radar-i-fusion-val/tables/fused_targets.parquet")
metrics = json.loads(Path("outputs/v2x-radar-i-fusion-val/metrics.json").read_text())
assert len(frames) == 1500
assert metrics["aggregate"]["frames"] == 1500
assert metrics["aggregate"]["fused_targets"] == int((targets.fusion_status == "fused").sum())
assert targets.loc[targets.fusion_status == "fused", ["x", "y", "z"]].notna().all().all()
```

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && python scripts/validate_v2x_outputs.py outputs/v2x-radar-i-yolov8l-val outputs/v2x-radar-i-fusion-val'`

Expected: 输出 `V2X-Radar-I validation: OK`。

- [ ] **Step 4: 写入最终中文结果和复现命令**

结果文档明确区分：零微调视觉指标、派生雷达真值指标、关联指标；记录占位框过滤数量、
无雷达回波目标数量、GPU/软件版本、模型摘要、参数和运行耗时。不得把测试集或训练集指标
写成验证集指标。

- [ ] **Step 5: 最终全量验证**

Run: `docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q && ruff check src tests && trafficfuse validate outputs/v2x-radar-i-fusion-val'`

Expected: 测试和静态检查全部通过，验证报告无 error。

- [ ] **Step 6: 创建最终提交（Git 可用时）**

```bash
git add README.md docs/v2x-radar-i-baseline.md scripts/validate_v2x_outputs.py
git commit -m "docs: publish V2X detection and fusion baseline"
```
