# V2X-Radar-I Open3D 交互式查看器实施计划

> **执行要求：** 必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`，按任务逐项实施本计划。所有步骤使用复选框（`- [ ]`）跟踪。

**目标：** 构建可直接启动的 Open3D 图形界面，在 `camera_device` 坐标中浏览连续 V2X-Radar-I 帧，显示完整原始/动态雷达点、可选 LiDAR 和带信息的三维标注框。

**架构：** 帧发现/加载和几何转换不依赖 Open3D，再将其不可变输出适配到一个持续存在的 `SceneWidget`。图形界面原位更新命名场景图层和三维文字，相邻帧切换时保留当前观察视角。Open3D 延迟导入，因此未安装查看器扩展时，现有检测和融合命令仍可使用。

**技术栈：** Python 3.10+、NumPy、现有 V2X 读取器、Open3D 0.19 GUI/渲染 API、argparse、pytest、Ruff。

**规格书：** `docs/superpowers/specs/2026-09-09-v2x-radar-i-open3d-viewer-design.md`

## 全局约束

- 仅修改 `/data/projects/TrafficFuse` 和既有 `trafficfuse` 容器。
- `/datasets/V2X-Radar-I` 只读。
- 显示坐标为 `camera_device`：X 向右、Y 向前、Z 向上，原点位于 `image_2`。
- 从 `training/image_2` 按数值连续 ID 浏览，不使用 `ImageSets/val.txt` 顺序。
- 默认显示全部原始雷达点；动态模式仅做非破坏性视图过滤，默认条件为 `abs(v_r) > 0.1 m/s`。
- 负径向速度显示蓝色、零速显示中性色、正径向速度显示红色，不推断接近/远离语义。
- LiDAR 是可选参照层，默认关闭。
- 本版不加入自动播放、MP4 导出、聚类、检测或融合图层。
- 对非查看器命令而言，Open3D 必须保持为可选依赖。
- 当前工作区含有既有未提交融合改动，因此直接在当前工作区实施，以明确测试/复核检查点
  代替独立任务提交，避免丢失查看器依赖的前序修改。

## 文件结构

- 新建 `src/trafficfuse/v2x/viewer_data.py`：发现连续帧 ID，并在不导入 Open3D 的情况下加载不可变查看器帧。
- 新建 `src/trafficfuse/v2x/viewer_geometry.py`：坐标转换、KITTI 框角点/边/文字和径向速度颜色映射，不导入 Open3D。
- 新建 `src/trafficfuse/v2x/viewer_open3d.py`：Open3D 材质、命名场景图层、GUI 控件、键盘处理和窗口生命周期。
- 修改 `src/trafficfuse/cli.py`：增加 `view-3d` 解析器并延迟派发查看器。
- 修改 `pyproject.toml`：增加 `viewer` 可选依赖。
- 新建 `tests/test_v2x_viewer_data.py`：帧发现和可选数据降级测试。
- 新建 `tests/test_v2x_viewer_geometry.py`：精确变换、框几何、标签和颜色测试。
- 新建 `tests/test_v2x_viewer_open3d.py`：依赖边界和无窗口参数校验测试。
- 修改 `tests/test_cli_v2x.py`：解析器和查看器派发测试。
- 新建 `docs/v2x-radar-i-open3d-viewer.md`：中文操作、控件、颜色语义和故障排查指南。
- 修改 `README.md`：链接查看器指南并提供最短启动命令。

---

### 任务 1：连续帧发现和无 Open3D 数据加载

**文件：**
- 新建：`src/trafficfuse/v2x/viewer_data.py`
- 新建：`tests/test_v2x_viewer_data.py`

**接口：**
- 输入：现有 V2X 模块的 `load_v2x_calibration`、`parse_v2x_labels` 和 `read_v2x_radar`。
- 输出：`ViewerFramePaths`、`ViewerFrameData`、`discover_viewer_frames(root)`、`find_viewer_frame(frames, frame_id)`、`read_v2x_lidar(path)` 和 `load_viewer_frame(paths)`。

- [x] **步骤 1：编写帧发现和排序的失败测试**

创建图像 ID 为 `000010`、`000002` 和 `000001` 的夹具；为 `000001` 和 `000010` 提供雷达/标定文件，但省略 `000002` 的雷达文件。断言：

```python
frames = discover_viewer_frames(root)
assert [frame.frame_id for frame in frames] == ["000001", "000010"]
assert frames[0].lidar_path is None
assert frames[0].label_path is None
assert find_viewer_frame(frames, "000010").frame_id == "000010"
with pytest.raises(ValueError, match="frame 000002 is not available"):
    find_viewer_frame(frames, "000002")
```

- [x] **步骤 2：运行帧发现测试并确认失败**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_data.py'
```

预期：由于 `trafficfuse.v2x.viewer_data` 不存在，测试收集失败。

- [x] **步骤 3：实现帧路径记录和发现逻辑**

实现以下精确公共记录：

```python
@dataclass(frozen=True, slots=True)
class ViewerFramePaths:
    frame_id: str
    image_path: Path
    radar_path: Path
    calibration_path: Path
    lidar_path: Path | None
    label_path: Path | None

@dataclass(frozen=True, slots=True)
class ViewerFrameData:
    frame_id: str
    radar_points: np.ndarray
    lidar_xyz: np.ndarray | None
    labels: tuple[V2XLabel, ...]
    calibration: V2XCalibration
    warnings: tuple[str, ...] = ()
```

`discover_viewer_frames()` 必须解析根目录、要求存在 `training/image_2`、只枚举六位十进制文件名，仅保留同时具有雷达和标定文件的 ID，并使用 `key=lambda frame: int(frame.frame_id)` 排序。交集为空时必须抛出 `ValueError("no complete V2X-Radar-I viewer frames found")`。

- [x] **步骤 4：编写 LiDAR/帧加载失败测试**

写入 `N×4` 小端 float32 LiDAR 夹具并断言：

```python
xyz = read_v2x_lidar(path)
np.testing.assert_allclose(xyz, [[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]])

data = load_viewer_frame(paths)
assert data.frame_id == "000001"
assert data.lidar_xyz is None  # missing LiDAR is allowed
assert data.labels == ()       # missing label is allowed
```

同时断言空文件和浮点数数量不能被四整除时，抛出包含文件路径的 `ValueError`。

- [x] **步骤 5：实现严格 LiDAR 和帧加载**

`read_v2x_lidar()` 必须加载 `<f4`，要求非空且数量为四的倍数并重塑为 `(-1, 4)`。
真实数据使用 `[NaN, NaN, NaN, 0]` 表示固定长度文件中的空槽，只允许剔除这一种明确
占位行；其余行校验四个字段均为有限值，并返回复制的 `float64` `[:, :3]` 数组。
`load_viewer_frame()` 必须继续抛出雷达/标定错误。缺失或格式错误的 LiDAR 转为 `None`，
并在 `ViewerFrameData.warnings` 中加入中文警告；标签路径缺失时返回 `()`，不阻断当前帧。

- [x] **步骤 6：运行任务 1 测试并设置检查点**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_data.py tests/test_v2x_radar.py tests/test_v2x_frames.py && ruff check src/trafficfuse/v2x/viewer_data.py tests/test_v2x_viewer_data.py'
```

预期：所有测试和 Ruff 均通过；复核 `viewer_data.py` 不含 Open3D 导入。

---

### 任务 2：设备坐标几何和速度颜色

**文件：**
- 新建：`src/trafficfuse/v2x/viewer_geometry.py`
- 新建：`tests/test_v2x_viewer_geometry.py`

**接口：**
- 输入：`ViewerFrameData`、`V2XCalibration`、`V2XLabel`、`transform_points` 和 `camera_to_device`。
- 输出：`LabelBoxGeometry`、`radar_xyz_to_device(points, calibration)`、`lidar_xyz_to_device(points, calibration)`、`radial_velocity_colors(rates, limit_mps)` 和 `label_box_geometry(label)`。

- [x] **步骤 1：编写雷达和 LiDAR 变换失败测试**

使用不可交换的旋转/平移，而非单位变换。断言雷达使用已保存的完整雷达到相机变换链，LiDAR 使用 `R0_rect @ Tr_velo_to_cam`，随后执行相机 `(x, y, z) → 设备 (x, z, -y)`。预期坐标必须手工计算并写成字面值，使矩阵重排时测试失败。

- [x] **步骤 2：运行变换测试并确认失败**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_geometry.py -k transform'
```

预期：由于几何模块尚不存在而导入失败。

- [x] **步骤 3：实现设备坐标变换**

实现：

```python
def radar_xyz_to_device(points_xyz: np.ndarray, calibration: V2XCalibration) -> np.ndarray:
    camera = transform_points(points_xyz, calibration.radar_to_camera)
    return camera_to_device(camera)

def lidar_xyz_to_device(points_xyz: np.ndarray, calibration: V2XCalibration) -> np.ndarray:
    lidar_to_rectified_camera = _homogeneous(calibration.rectification) @ _homogeneous(
        calibration.lidar_to_camera
    )
    camera = transform_points(points_xyz, lidar_to_rectified_camera)
    return camera_to_device(camera)
```

返回前校验 `N×3` 形状和有限值。

- [x] **步骤 4：编写径向速度颜色失败测试**

当 `rates=[-20, -10, 0, 10, 20]` 且 `limit_mps=10` 时，断言负向饱和值为蓝色 `[0.1, 0.35, 1.0]`，零速为中性色 `[0.75, 0.75, 0.75]`，正向饱和值为红色 `[1.0, 0.15, 0.1]`，所有颜色均位于 `[0, 1]`。断言零值/非有限上限和非有限速度抛出 `ValueError`。

- [x] **步骤 5：实现确定性的发散颜色映射**

将归一化速度截断到 `[-1, 1]`；负值在蓝色→中性色之间线性插值，正值在中性色→红色之间线性插值。返回 `N×3` 浮点数组，不删除任何点。

- [x] **步骤 6：编写 KITTI 框几何失败测试**

使用以下精确字段定义 `LabelBoxGeometry`：

```python
@dataclass(frozen=True, slots=True)
class LabelBoxGeometry:
    target_id: int
    class_name: str
    corners_device: np.ndarray
    lines: tuple[tuple[int, int], ...]
    color_rgb: tuple[float, float, float]
    center_device: tuple[float, float, float]
    text: str
```

对 `dimensions_hwl=(2, 2, 4)`、相机底面中心 `(0, 2, 10)`、`rotation_y=0` 的标签，断言设备中心为 `(0, 10, -1)`，角点范围为 X `[-2, 2]`、Y `[9, 11]`、Z `[-2, 0]`，并且恰好生成十二条框边。增加 `rotation_y=π/2` 用例，证明长宽范围会旋转。断言文字包含目标 ID、`L4.00 W2.00 H2.00`、设备中心和 `ry_src`。

- [x] **步骤 7：实现显式角点、连线、类别颜色和文字**

围绕底面中心生成 KITTI 角点：长度沿相机 X、高度沿相机 Y 负方向、宽度沿相机 Z；用 KITTI Y 轴旋转矩阵旋转和平移后调用 `camera_to_device`。使用固定的十二边元组和固定类别颜色映射，未知类别使用中性色。

- [x] **步骤 8：运行任务 2 测试并设置检查点**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_geometry.py tests/test_v2x_geometry.py && ruff check src/trafficfuse/v2x/viewer_geometry.py tests/test_v2x_viewer_geometry.py'
```

预期：所有测试和 Ruff 均通过；确认几何模块不导入 Open3D。

---

### 任务 3：查看器状态、参数和 Open3D 延迟导入边界

**文件：**
- 新建：`src/trafficfuse/v2x/viewer_open3d.py`
- 新建：`tests/test_v2x_viewer_open3d.py`
- 修改：`pyproject.toml`

**接口：**
- 输入：任务 1 的帧记录/加载器和任务 2 的几何函数。
- 输出：`ViewerOptions`、`ViewerState`、`_load_open3d()` 和 `launch_v2x_open3d_viewer(root, options)`。

- [x] **步骤 1：编写参数和导航状态失败测试**

在测试中定义预期接口：

```python
options = ViewerOptions(frame_id="000080", point_size=4.0, dynamic_threshold_mps=0.1,
                        velocity_limit_mps=10.0)
state = ViewerState((frame_a, frame_b, frame_c), options)
assert state.current.frame_id == "000080"
assert state.move(1).frame_id == "000081"
assert state.move(1).frame_id == "000081"  # upper boundary is stable
assert state.move(-1).frame_id == "000080"
```

断言点大小、动态阈值和速度上限拒绝非正值/负值，错误信息包含精确字段名。

- [x] **步骤 2：运行状态测试并确认失败**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_open3d.py -k "options or state"'
```

预期：由于 `viewer_open3d.py` 不存在而导入失败。

- [x] **步骤 3：实现不依赖 Open3D 的参数和导航状态**

模块级代码不得出现 `import open3d`。`ViewerState` 保存有序帧元组、当前索引、显示模式、图层可见性和可调数值。`jump(frame_id)` 仅在 ID 存在时改变状态；否则抛出 `ValueError` 并保留原索引。

- [x] **步骤 4：编写延迟依赖测试**

替换 `builtins.__import__`，使导入 `open3d` 时抛出 `ImportError`，再断言 `_load_open3d()` 抛出：

```text
缺少 Open3D 查看器依赖；请安装 TrafficFuse 的 viewer 扩展依赖
```

阻断 Open3D 时，导入 `trafficfuse.v2x.viewer_open3d` 本身仍必须成功。

- [x] **步骤 5：实现 `_load_open3d()` 和依赖元数据**

仅在 `_load_open3d()` 内导入 Open3D，用指定消息包装导入失败并返回模块。增加：

```toml
[project.optional-dependencies]
detector = ["ultralytics>=8.3,<9"]
viewer = ["open3d>=0.19,<0.20"]
```

保留现有 detector 扩展依赖。

- [x] **步骤 6：运行任务 3 测试并设置检查点**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_open3d.py && ruff check src/trafficfuse/v2x/viewer_open3d.py tests/test_v2x_viewer_open3d.py'
```

预期：所有测试和 Ruff 均通过。

---

### 任务 4：持续存在的 Open3D 场景和交互控件

**文件：**
- 修改：`src/trafficfuse/v2x/viewer_open3d.py`
- 修改：`tests/test_v2x_viewer_open3d.py`

**接口：**
- 输入：`ViewerState`、`load_viewer_frame`、设备坐标几何，以及 Open3D 0.19 `gui`/`rendering` API。
- 输出：内部 `_Open3DViewerWindow` 和可用的 `launch_v2x_open3d_viewer(root, options) -> None`。

- [x] **步骤 1：增加无需打开窗口的渲染模型准备失败测试**

增加 `_prepare_render_frame(data, state)`，返回包含雷达 XYZ/颜色、动态掩码、可选 LiDAR XYZ、标签几何和状态计数的不可变记录。断言所有模式切换只影响返回的雷达选择，不修改 `data.radar_points`；状态计数同时保留原始点和动态点总数。

- [x] **步骤 2：运行准备测试并确认失败**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_open3d.py -k prepare'
```

预期：由于 `_prepare_render_frame` 尚不存在而失败。

- [x] **步骤 3：实现渲染准备和命名图层**

使用稳定几何名称 `radar`、`lidar`、`boxes` 和 `axes`。从任务 2 数组创建点云，创建一个合并框 `LineSet`，并为 `SceneWidget.add_3d_label` 单独保留标签位置/文字。使用 `shader="defaultUnlit"` 的 `MaterialRecord`；雷达点大小来自状态，LiDAR 点大小为 `1.0`，框线宽度为 `2.0`。

- [x] **步骤 4：实现 Open3D 0.19 窗口骨架**

在启动器中：

```python
o3d = _load_open3d()
gui = o3d.visualization.gui
rendering = o3d.visualization.rendering
gui.Application.instance.initialize()
window = _Open3DViewerWindow(o3d, root, options)
gui.Application.instance.run()
```

`_Open3DViewerWindow` 创建一个原生窗口，将 `Open3DScene` 赋给 `SceneWidget`，安装 `on_layout` 回调，并增加右侧 `Vert` 面板和底部状态标签。

- [x] **步骤 5：实现控件和保留视角的帧更新**

将上一帧/下一帧/跳转、原始/动态模式、点大小、阈值、速度上限、LiDAR、框和文字控件连接到状态更新，然后调用 `_refresh_scene()`。只在第一帧成功加载时调用 `setup_camera()`；后续移除/替换命名几何时不得调用它，使 Open3D 自然保留当前用户视角。增加当前帧文字前显式移除旧三维文字。

- [x] **步骤 6：实现固定视角和键盘行为**

根据雷达、可选 LiDAR 和框角点计算可见范围。按照 `camera_device` 轴使用 `camera.look_at(center, eye, up)` 配置前、俯、左、右视角。注册左右方向键、`L`、`B` 和 `T`；已识别按键返回 Open3D `Widget.EventCallbackResult.HANDLED`，否则返回 `IGNORED`。

- [x] **步骤 7：实现帧级错误处理**

清理当前场景前先加载下一帧。雷达/标定失败必须更新状态栏并保留当前几何和索引。将 `ViewerFrameData.warnings` 显示在状态栏中，使 LiDAR 缺失或格式错误可见，同时当前帧可在无 LiDAR 情况下渲染。标签缺失时渲染空框/文字层。边界导航提示“已经是第一帧”或“已经是最后一帧”。

- [x] **步骤 8：运行查看器自动测试和导入冒烟测试**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_v2x_viewer_open3d.py && python -c "from trafficfuse.v2x.viewer_open3d import ViewerOptions, launch_v2x_open3d_viewer; print(ViewerOptions(frame_id=\"000080\"))" && ruff check src/trafficfuse/v2x/viewer_open3d.py tests/test_v2x_viewer_open3d.py'
```

预期：不启动图形界面时，测试、导入冒烟和 Ruff 均通过。

---

### 任务 5：CLI 接入和中文用户指南

**文件：**
- 修改：`src/trafficfuse/cli.py`
- 修改：`tests/test_cli_v2x.py`
- 新建：`docs/v2x-radar-i-open3d-viewer.md`
- 修改：`README.md`

**接口：**
- 输入：`ViewerOptions` 和 `launch_v2x_open3d_viewer`。
- 输出：公共 `trafficfuse view-3d` 命令和操作文档。

- [x] **步骤 1：编写解析器和派发失败测试**

用可选测试接口扩展 `main()`。仅在 `TYPE_CHECKING` 下导入 `ViewerOptions`，并依赖延迟注解，保持 Open3D 延迟导入边界：

```python
viewer_launcher: Callable[[Path, ViewerOptions], None] | None = None
```

解析以下命令并断言每个值都传入启动器：

```text
view-3d v2x-radar-i source --frame-id 000080 --point-size 5
--dynamic-threshold 0.2 --velocity-limit 8
```

同时断言 `--frame-id` 为必填项，并且 argparse 拒绝已退役的数据集名称。

- [x] **步骤 2：运行 CLI 测试并确认失败**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_cli_v2x.py -k view_3d'
```

预期：解析器拒绝新命令。

- [x] **步骤 3：增加 CLI 解析器和延迟派发**

增加具有精确默认值的参数：必填 `--frame-id`、`--point-size 4.0`、`--dynamic-threshold 0.1` 和 `--velocity-limit 10.0`。派发分支仅在未注入启动器时延迟导入 `ViewerOptions` 和 `launch_v2x_open3d_viewer`；调用启动器，并在窗口退出后返回零。

- [x] **步骤 4：编写中文指南**

文档必须包含：

- 容器内直接命令；
- 宿主机 `docker exec -it trafficfuse ...` 示例；
- 鼠标、按钮和键盘操作；
- 蓝色=`v_r<0`、中性色=`v_r≈0`、红色=`v_r>0`，明确不推断接近/远离；
- 原始模式与动态模式；
- LiDAR 默认关闭行为；
- 将 `rotation_y` 显示为 `ry_src`；
- `DISPLAY`/X11 缺失和 Open3D 依赖故障排查；
- 使用连续目录 ID 而非 `val.txt` 的原因。

在 README 中增加简短链接和启动示例，不重复整份指南。

- [x] **步骤 5：运行 CLI/文档检查并设置检查点**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q tests/test_cli_v2x.py && trafficfuse view-3d --help' && rg -n "view-3d|v_r|ry_src|DISPLAY" README.md docs/v2x-radar-i-open3d-viewer.md && docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && ruff check src tests'
```

预期：CLI 测试和 Ruff 通过；帮助信息列出四个查看器参数；文档包含所有必需语义。

---

### 任务 6：完整验证和容器交互验收

**文件：**
- 仅验证；只有验证暴露缺陷时才修改实现/测试。

**接口：**
- 输入：已完成的任务 1–5。
- 输出：现有流程未受影响、原生 GUI 可在三个本地连续帧上工作的证据。

- [x] **步骤 1：运行完整自动测试和静态检查**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q && ruff check src tests'
```

预期：零测试失败、零 Ruff 问题。

- [x] **步骤 2：在无 GUI 情况下验证真实本地帧加载**

运行以下检查，发现 `/datasets/V2X-Radar-I`，加载 `000079`、`000080` 和 `000081`，转换两类点云并校验所有生成数组：

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && python - <<'"'"'PY'"'"'
import numpy as np
from trafficfuse.v2x.viewer_data import discover_viewer_frames, find_viewer_frame, load_viewer_frame
from trafficfuse.v2x.viewer_geometry import (
    label_box_geometry,
    lidar_xyz_to_device,
    radar_xyz_to_device,
    radial_velocity_colors,
)

frames = discover_viewer_frames("/datasets/V2X-Radar-I")
for frame_id in ("000079", "000080", "000081"):
    data = load_viewer_frame(find_viewer_frame(frames, frame_id))
    radar_xyz = np.column_stack([data.radar_points[name] for name in ("x", "y", "z")])
    radar = radar_xyz_to_device(radar_xyz, data.calibration)
    colors = radial_velocity_colors(data.radar_points["range_rate"], 10.0)
    lidar = None if data.lidar_xyz is None else lidar_xyz_to_device(data.lidar_xyz, data.calibration)
    boxes = [label_box_geometry(label) for label in data.labels if label.class_id is not None]
    assert np.isfinite(radar).all() and np.isfinite(colors).all()
    assert lidar is None or np.isfinite(lidar).all()
    assert all(np.isfinite(box.corners_device).all() for box in boxes)
    dynamic = int((np.abs(data.radar_points["range_rate"]) > 0.1).sum())
    print(frame_id, len(radar), dynamic, 0 if lidar is None else len(lidar), len(boxes))
PY'
```

- [x] **步骤 3：启动真实 GUI**

从已配置的图形会话运行：

```bash
docker exec -it trafficfuse bash -lc 'cd /workspace/TrafficFuse && trafficfuse view-3d v2x-radar-i /datasets/V2X-Radar-I --frame-id 000080'
```

确认原生窗口打开。如果 Open3D 报告 X11 连接错误，则停止并报告环境问题；不得根据无头导入结果声称 GUI 已验收。

- [x] **步骤 4：执行三帧交互检查清单**

验证 `000079 ← 000080 → 000081`、视角保留、鼠标导航、原始/动态切换、LiDAR 切换、框/文字切换、点大小、速度范围、固定视角、边界提示和窗口正常退出。修改代码前先记录任何偏差。

- [x] **步骤 5：在任何验收修复后重新运行最终验证**

Run:

```bash
docker exec trafficfuse bash -lc 'cd /workspace/TrafficFuse && pytest -q && ruff check src tests && trafficfuse view-3d --help'
```

预期：所有测试和检查通过，CLI 帮助仍可用。请求独立代码复核，处理有效意见，然后在完成前重复运行此命令。
