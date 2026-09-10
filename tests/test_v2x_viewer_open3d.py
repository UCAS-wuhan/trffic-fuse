import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import trafficfuse.v2x.viewer_open3d as viewer_module
from trafficfuse.v2x.frames import V2XCalibration, V2XLabel
from trafficfuse.v2x.radar import RADAR_DTYPE
from trafficfuse.v2x.viewer_data import ViewerFrameData, ViewerFramePaths
from trafficfuse.v2x.viewer_open3d import (
    ViewerOptions,
    ViewerState,
    _check_graphical_environment,
    _configure_scene_interaction,
    _find_cjk_font,
    _load_open3d,
    _Open3DViewerWindow,
    _prepare_render_frame,
    _register_cjk_font,
    launch_v2x_open3d_viewer,
)


def _frame(frame_id: str) -> ViewerFramePaths:
    root = Path("training")
    return ViewerFramePaths(
        frame_id=frame_id,
        image_path=root / "image_2" / f"{frame_id}.jpg",
        radar_path=root / "radar" / f"{frame_id}.bin",
        calibration_path=root / "calib" / f"{frame_id}.txt",
        lidar_path=None,
        label_path=None,
    )


def test_viewer_options_and_state_navigate_without_wrapping():
    options = ViewerOptions(
        frame_id="000080",
        point_size=0.7,
        dynamic_threshold_mps=0.1,
        velocity_arrow_scale=1.0,
    )
    state = ViewerState(tuple(_frame(value) for value in ("000079", "000080", "000081")), options)

    assert state.current.frame_id == "000080"
    assert state.move(1).frame_id == "000081"
    assert state.move(1).frame_id == "000081"
    assert state.move(-1).frame_id == "000080"
    state.jump("000079")
    assert state.current.frame_id == "000079"
    assert state.show_dynamic is True
    assert state.show_velocity_arrows is True
    assert state.show_lidar is False
    assert state.show_boxes is True
    assert state.show_text is True


def test_state_rejects_unknown_jump_without_changing_index():
    state = ViewerState((_frame("000001"), _frame("000002")), ViewerOptions("000001"))

    with pytest.raises(ValueError, match="frame 999999 is not available"):
        state.jump("999999")

    assert state.current.frame_id == "000001"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("point_size", 0),
        ("point_size", float("nan")),
        ("dynamic_threshold_mps", -0.1),
        ("dynamic_threshold_mps", float("inf")),
        ("velocity_arrow_scale", 0),
        ("velocity_arrow_scale", float("nan")),
    ],
)
def test_viewer_options_reject_invalid_numeric_values(field, value):
    values = {
        "frame_id": "000001",
        "point_size": 0.7,
        "dynamic_threshold_mps": 0.1,
        "velocity_arrow_scale": 1.0,
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        ViewerOptions(**values)


def test_open3d_is_imported_lazily_with_actionable_error(monkeypatch):
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "open3d":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(
        RuntimeError,
        match="缺少 Open3D 查看器依赖；请安装 TrafficFuse 的 viewer 扩展依赖",
    ):
        _load_open3d()


def _frame_data() -> ViewerFrameData:
    radar = np.zeros(3, dtype=RADAR_DTYPE)
    radar["index"] = np.arange(3)
    radar["x"] = [1, 2, 3]
    radar["range"] = [1, 2, 3]
    radar["range_rate"] = [-2, 0.05, 3]
    calibration = V2XCalibration(
        projection=np.zeros((3, 4)),
        rectification=np.eye(3),
        lidar_to_camera=np.column_stack((np.eye(3), np.zeros(3))),
        radar_to_lidar=np.column_stack((np.eye(3), np.zeros(3))),
        radar_to_camera=np.column_stack((np.eye(3), np.zeros(3))),
    )
    label = V2XLabel(
        target_id=7,
        source_class="Car",
        class_id=0,
        class_name="car",
        bbox_xyxy=(0, 0, 20, 20),
        dimensions_hwl=(1.5, 2, 4),
        location_camera_xyz=(0, 1.5, 10),
        rotation_y=0,
        is_visible_2d=True,
        truncated=0,
        occluded=0,
        alpha=0,
    )
    return ViewerFrameData(
        frame_id="000001",
        radar_points=radar,
        lidar_xyz=np.array([[4.0, 5.0, 6.0]]),
        labels=(label,),
        calibration=calibration,
    )


def test_prepare_render_frame_filters_only_the_view_and_keeps_counts():
    data = _frame_data()
    original = data.radar_points.copy()
    state = ViewerState((_frame("000001"),), ViewerOptions("000001"))
    state.show_lidar = True
    state.show_dynamic = False

    raw = _prepare_render_frame(data, state)
    state.show_dynamic = True
    dynamic = _prepare_render_frame(data, state)

    assert raw.raw_radar_count == 3
    assert raw.dynamic_radar_count == 2
    assert len(raw.radar_xyz) == 3
    assert len(dynamic.radar_xyz) == 2
    np.testing.assert_allclose(raw.radar_colors, [[1.0, 0.0, 0.0]] * 3)
    np.testing.assert_allclose(dynamic.radar_colors, [[1.0, 0.0, 0.0]] * 2)
    np.testing.assert_array_equal(data.radar_points, original)
    np.testing.assert_allclose(raw.lidar_xyz, [[4, 6, -5]])
    np.testing.assert_allclose(raw.lidar_colors, [[0.92, 0.92, 0.92]])
    assert len(raw.boxes) == 1
    assert raw.velocity_arrow_count == 2
    np.testing.assert_allclose(raw.velocity_arrow_points[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(raw.velocity_arrow_points[1], [-1.0, 0.0, 0.0])
    np.testing.assert_allclose(raw.velocity_arrow_points[6], [3.0, 0.0, 0.0])
    np.testing.assert_allclose(raw.velocity_arrow_points[7], [6.0, 0.0, 0.0])


def test_prepare_render_frame_honors_hidden_optional_layers():
    state = ViewerState((_frame("000001"),), ViewerOptions("000001"))
    state.show_lidar = False
    state.show_boxes = False
    state.show_text = False
    state.show_velocity_arrows = False

    render = _prepare_render_frame(_frame_data(), state)

    assert render.lidar_xyz is None
    assert render.lidar_colors is None
    assert render.boxes == ()
    assert render.labels == ()
    assert render.velocity_arrow_count == 0
    assert render.velocity_arrow_points.shape == (0, 3)
    assert render.velocity_arrow_lines.shape == (0, 2)


def test_prepare_render_frame_ignores_unmapped_label_classes():
    data = _frame_data()
    known = data.labels[0]
    unknown = V2XLabel(
        target_id=99,
        source_class="Others",
        class_id=None,
        class_name="unknown",
        bbox_xyxy=known.bbox_xyxy,
        dimensions_hwl=known.dimensions_hwl,
        location_camera_xyz=known.location_camera_xyz,
        rotation_y=known.rotation_y,
        is_visible_2d=False,
        truncated=0,
        occluded=0,
        alpha=0,
    )
    data = ViewerFrameData(
        data.frame_id,
        data.radar_points,
        data.lidar_xyz,
        (known, unknown),
        data.calibration,
    )
    state = ViewerState((_frame("000001"),), ViewerOptions("000001"))

    render = _prepare_render_frame(data, state)

    assert [box.target_id for box in render.boxes] == [known.target_id]


def test_current_frame_data_is_cached_until_navigation(monkeypatch):
    state = ViewerState(
        (_frame("000001"), _frame("000002")), ViewerOptions("000001")
    )
    viewer = object.__new__(_Open3DViewerWindow)
    viewer.state = state
    viewer._current_data = None
    calls = []

    def fake_load(paths):
        calls.append(paths.frame_id)
        data = _frame_data()
        return ViewerFrameData(
            paths.frame_id,
            data.radar_points,
            data.lidar_xyz,
            data.labels,
            data.calibration,
        )

    monkeypatch.setattr("trafficfuse.v2x.viewer_open3d.load_viewer_frame", fake_load)

    assert viewer._load_current_data().frame_id == "000001"
    assert viewer._load_current_data().frame_id == "000001"
    state.move(1)
    assert viewer._load_current_data().frame_id == "000002"
    assert calls == ["000001", "000002"]


def test_graphical_environment_requires_linux_display():
    with pytest.raises(RuntimeError, match="DISPLAY/X11"):
        _check_graphical_environment({}, platform="linux")

    _check_graphical_environment({"DISPLAY": ":0"}, platform="linux")
    _check_graphical_environment({}, platform="darwin")


@pytest.mark.parametrize("failure_stage", ["initialize", "run"])
def test_launcher_wraps_open3d_runtime_errors_with_display_guidance(
    monkeypatch, failure_stage
):
    class FakeApplication:
        def initialize(self):
            if failure_stage == "initialize":
                raise RuntimeError("backend failed")

        def run(self):
            if failure_stage == "run":
                raise RuntimeError("event loop failed")

    application = FakeApplication()
    fake_o3d = SimpleNamespace(
        visualization=SimpleNamespace(
            gui=SimpleNamespace(Application=SimpleNamespace(instance=application))
        )
    )
    monkeypatch.setattr(
        "trafficfuse.v2x.viewer_open3d.discover_viewer_frames",
        lambda _root: (_frame("000001"),),
    )
    monkeypatch.setattr(
        "trafficfuse.v2x.viewer_open3d._check_graphical_environment", lambda _env: None
    )
    monkeypatch.setattr("trafficfuse.v2x.viewer_open3d._load_open3d", lambda: fake_o3d)
    monkeypatch.setattr(
        "trafficfuse.v2x.viewer_open3d._Open3DViewerWindow",
        lambda *_args: SimpleNamespace(),
    )

    with pytest.raises(RuntimeError, match="DISPLAY/X11"):
        launch_v2x_open3d_viewer("source", ViewerOptions("000001"))


def test_find_cjk_font_prefers_environment_then_known_candidates(tmp_path):
    environment_font = tmp_path / "custom.ttf"
    fallback_font = tmp_path / "fallback.ttc"
    environment_font.write_bytes(b"font")
    fallback_font.write_bytes(b"font")

    assert _find_cjk_font(
        {"TRAFFICFUSE_CJK_FONT": str(environment_font)}, (fallback_font,)
    ) == environment_font
    assert _find_cjk_font({}, (fallback_font,)) == fallback_font

    with pytest.raises(RuntimeError, match="中文字体"):
        _find_cjk_font({}, (tmp_path / "missing.ttf",))


def test_register_cjk_font_replaces_open3d_default_font(tmp_path):
    font_path = tmp_path / "font.ttf"
    font_path.write_bytes(b"font")
    application = SimpleNamespace(calls=[])
    application.set_font = lambda font_id, description: application.calls.append(
        (font_id, description)
    )

    class FontDescription:
        SANS_SERIF = "sans-serif"

        def __init__(self, typeface):
            self.typeface = typeface
            self.languages = []

        def add_typeface_for_language(self, path, language):
            self.languages.append((path, language))

    gui = SimpleNamespace(
        Application=SimpleNamespace(instance=application, DEFAULT_FONT_ID=0),
        FontDescription=FontDescription,
    )
    fake_o3d = SimpleNamespace(visualization=SimpleNamespace(gui=gui))

    _register_cjk_font(fake_o3d, font_path)

    assert len(application.calls) == 1
    font_id, description = application.calls[0]
    assert font_id == 0
    assert description.typeface == "sans-serif"
    assert description.languages == [(str(font_path), "zh_all")]


def test_scene_interaction_explicitly_uses_rotate_camera_controls():
    scene_widget = SimpleNamespace(calls=[])
    scene_widget.set_view_controls = lambda controls: scene_widget.calls.append(controls)
    gui = SimpleNamespace(
        SceneWidget=SimpleNamespace(Controls=SimpleNamespace(ROTATE_CAMERA="rotate-camera"))
    )

    _configure_scene_interaction(scene_widget, gui)

    assert scene_widget.calls == ["rotate-camera"]


def test_scene_appearance_uses_readable_gray_background():
    scene = SimpleNamespace(backgrounds=[])
    scene.set_background = lambda color: scene.backgrounds.append(tuple(color))

    viewer_module._configure_scene_appearance(scene)

    assert scene.backgrounds == [(0.32, 0.34, 0.37, 1.0)]


def test_preview_image_loader_accepts_pixels_and_reports_bad_images(tmp_path):
    path = tmp_path / "000001.jpg"
    valid = np.ones((2, 3, 3), dtype=np.uint8)
    o3d = SimpleNamespace(io=SimpleNamespace(read_image=lambda _path: valid))

    image, warning = viewer_module._load_preview_image(o3d, path)

    assert image is valid
    assert warning is None

    empty_o3d = SimpleNamespace(
        io=SimpleNamespace(read_image=lambda _path: np.empty((0, 0, 3), dtype=np.uint8))
    )
    image, warning = viewer_module._load_preview_image(empty_o3d, path)

    assert image is None
    assert warning == "图像预览加载失败：000001.jpg"


def test_preview_image_loader_contains_read_error_without_breaking_frame(tmp_path):
    path = tmp_path / "000002.jpg"

    def fail(_path):
        raise RuntimeError("decoder failed")

    o3d = SimpleNamespace(io=SimpleNamespace(read_image=fail))

    image, warning = viewer_module._load_preview_image(o3d, path)

    assert image is None
    assert warning == "图像预览加载失败：000002.jpg（decoder failed）"
