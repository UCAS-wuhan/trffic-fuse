"""Interactive Open3D viewer for V2X-Radar-I frames.

Open3D is deliberately imported only when the graphical viewer is launched.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trafficfuse.v2x.viewer_data import (
    ViewerFrameData,
    ViewerFramePaths,
    discover_viewer_frames,
    find_viewer_frame,
    load_viewer_frame,
)
from trafficfuse.v2x.viewer_geometry import (
    LabelBoxGeometry,
    label_box_geometry,
    lidar_xyz_to_device,
    radar_xyz_to_device,
)

_CJK_FONT_CANDIDATES = (
    Path(__file__).resolve().parents[3] / "assets/fonts/NotoSansCJK-Regular.ttc",
    Path("/usr/share/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
)

_BACKGROUND_RGBA = (0.32, 0.34, 0.37, 1.0)
_RADAR_RGB = (1.0, 0.0, 0.0)
_LIDAR_RGB = (0.92, 0.92, 0.92)
_VELOCITY_ARROW_RGB = (0.0, 1.0, 1.0)


class _GraphicalEnvironmentError(RuntimeError):
    """A user-actionable Open3D display configuration error."""


@dataclass(frozen=True, slots=True)
class ViewerOptions:
    frame_id: str
    point_size: float = 0.7
    dynamic_threshold_mps: float = 0.1
    velocity_arrow_scale: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.point_size) or self.point_size <= 0:
            raise ValueError("point_size must be finite and positive")
        if not np.isfinite(self.dynamic_threshold_mps) or self.dynamic_threshold_mps < 0:
            raise ValueError("dynamic_threshold_mps must be finite and non-negative")
        if not np.isfinite(self.velocity_arrow_scale) or self.velocity_arrow_scale <= 0:
            raise ValueError("velocity_arrow_scale must be finite and positive")


@dataclass(frozen=True, slots=True)
class RenderLabel:
    position: tuple[float, float, float]
    text: str


@dataclass(frozen=True, slots=True)
class RenderFrame:
    frame_id: str
    radar_xyz: np.ndarray
    radar_colors: np.ndarray
    lidar_xyz: np.ndarray | None
    lidar_colors: np.ndarray | None
    velocity_arrow_points: np.ndarray
    velocity_arrow_lines: np.ndarray
    velocity_arrow_count: int
    boxes: tuple[LabelBoxGeometry, ...]
    labels: tuple[RenderLabel, ...]
    raw_radar_count: int
    dynamic_radar_count: int
    warnings: tuple[str, ...]


class ViewerState:
    """Mutable UI state independent from Open3D objects."""

    def __init__(self, frames: tuple[ViewerFramePaths, ...], options: ViewerOptions) -> None:
        if not frames:
            raise ValueError("frames must not be empty")
        initial = find_viewer_frame(frames, options.frame_id)
        self.frames = frames
        self.index = frames.index(initial)
        self.show_dynamic = True
        self.show_lidar = False
        self.show_boxes = True
        self.show_text = True
        self.show_velocity_arrows = True
        self.point_size = options.point_size
        self.dynamic_threshold_mps = options.dynamic_threshold_mps
        self.velocity_arrow_scale = options.velocity_arrow_scale

    @property
    def current(self) -> ViewerFramePaths:
        return self.frames[self.index]

    def move(self, offset: int) -> ViewerFramePaths:
        self.index = min(max(self.index + offset, 0), len(self.frames) - 1)
        return self.current

    def jump(self, frame_id: str) -> ViewerFramePaths:
        target = find_viewer_frame(self.frames, frame_id)
        self.index = self.frames.index(target)
        return self.current


def _load_open3d() -> Any:
    try:
        import open3d
    except ImportError as exc:
        raise RuntimeError(
            "缺少 Open3D 查看器依赖；请安装 TrafficFuse 的 viewer 扩展依赖"
        ) from exc
    return open3d


def _find_cjk_font(
    environment: Mapping[str, str],
    candidates: tuple[Path, ...] = _CJK_FONT_CANDIDATES,
) -> Path:
    configured = environment.get("TRAFFICFUSE_CJK_FONT")
    search = ((Path(configured),) if configured else ()) + candidates
    for font_path in search:
        if font_path.is_file():
            return font_path
    raise RuntimeError(
        "找不到可用中文字体；请安装 fonts-noto-cjk，或通过 "
        "TRAFFICFUSE_CJK_FONT 指定 TTF/TTC/OTF 文件"
    )


def _register_cjk_font(o3d: Any, font_path: Path) -> None:
    gui = o3d.visualization.gui
    description = gui.FontDescription(gui.FontDescription.SANS_SERIF)
    description.add_typeface_for_language(str(font_path), "zh_all")
    gui.Application.instance.set_font(gui.Application.DEFAULT_FONT_ID, description)


def _configure_scene_interaction(scene_widget: Any, gui: Any) -> None:
    scene_widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)


def _configure_scene_appearance(scene: Any) -> None:
    scene.set_background(_BACKGROUND_RGBA)


def _load_preview_image(o3d: Any, path: Path) -> tuple[Any | None, str | None]:
    try:
        image = o3d.io.read_image(str(path))
    except Exception as exc:
        return None, f"图像预览加载失败：{path.name}（{exc}）"
    if np.asarray(image).size == 0:
        return None, f"图像预览加载失败：{path.name}"
    return image, None


def _velocity_arrow_geometry(
    starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(starts) == 0:
        return np.empty((0, 3), dtype=float), np.empty((0, 2), dtype=np.int32)
    points = []
    lines = []
    for start, end in zip(starts, ends, strict=True):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            continue
        direction = delta / length
        reference = (
            np.array([0.0, 0.0, 1.0])
            if abs(direction[2]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        side = np.cross(direction, reference)
        side /= np.linalg.norm(side)
        vertical = np.cross(direction, side)
        head_length = min(max(length * 0.25, 0.04), 0.35)
        head_width = head_length * 0.5
        head_base = end - direction * head_length
        offset = len(points)
        points.extend(
            (
                start,
                end,
                head_base + side * head_width,
                head_base - side * head_width,
                head_base + vertical * head_width,
                head_base - vertical * head_width,
            )
        )
        lines.extend(
            (
                (offset, offset + 1),
                (offset + 1, offset + 2),
                (offset + 1, offset + 3),
                (offset + 1, offset + 4),
                (offset + 1, offset + 5),
            )
        )
    return np.asarray(points, dtype=float), np.asarray(lines, dtype=np.int32)


def _prepare_render_frame(data: ViewerFrameData, state: ViewerState) -> RenderFrame:
    rates = np.asarray(data.radar_points["range_rate"], dtype=float)
    dynamic_mask = np.abs(rates) > state.dynamic_threshold_mps
    visible_mask = dynamic_mask if state.show_dynamic else np.ones(len(rates), dtype=bool)
    radar_source_xyz = np.column_stack(
        tuple(data.radar_points[name] for name in ("x", "y", "z"))
    )
    radar_xyz = radar_xyz_to_device(radar_source_xyz[visible_mask], data.calibration)
    radar_colors = np.full((int(visible_mask.sum()), 3), _RADAR_RGB, dtype=float)
    velocity_arrow_points = np.empty((0, 3), dtype=float)
    velocity_arrow_lines = np.empty((0, 2), dtype=np.int32)
    velocity_arrow_count = 0
    if state.show_velocity_arrows:
        visible_source = radar_source_xyz[visible_mask]
        visible_rates = rates[visible_mask]
        source_norms = np.linalg.norm(visible_source, axis=1)
        arrow_mask = (
            (np.abs(visible_rates) > state.dynamic_threshold_mps)
            & (source_norms > 1e-9)
        )
        arrow_starts_source = visible_source[arrow_mask]
        arrow_rates = visible_rates[arrow_mask]
        arrow_directions = arrow_starts_source / source_norms[arrow_mask, None]
        arrow_ends_source = arrow_starts_source + arrow_directions * (
            arrow_rates * state.velocity_arrow_scale
        )[:, None]
        arrow_starts = radar_xyz_to_device(arrow_starts_source, data.calibration)
        arrow_ends = radar_xyz_to_device(arrow_ends_source, data.calibration)
        velocity_arrow_points, velocity_arrow_lines = _velocity_arrow_geometry(
            arrow_starts, arrow_ends
        )
        velocity_arrow_count = len(arrow_starts)
    lidar_xyz = None
    lidar_colors = None
    if state.show_lidar and data.lidar_xyz is not None:
        lidar_xyz = lidar_xyz_to_device(data.lidar_xyz, data.calibration)
        lidar_colors = np.full((len(lidar_xyz), 3), _LIDAR_RGB, dtype=float)

    geometries = tuple(
        label_box_geometry(label) for label in data.labels if label.class_id is not None
    )
    boxes = geometries if state.show_boxes else ()
    labels = (
        tuple(RenderLabel(box.center_device, box.text) for box in geometries)
        if state.show_text
        else ()
    )
    return RenderFrame(
        frame_id=data.frame_id,
        radar_xyz=radar_xyz,
        radar_colors=radar_colors,
        lidar_xyz=lidar_xyz,
        lidar_colors=lidar_colors,
        velocity_arrow_points=velocity_arrow_points,
        velocity_arrow_lines=velocity_arrow_lines,
        velocity_arrow_count=velocity_arrow_count,
        boxes=boxes,
        labels=labels,
        raw_radar_count=len(rates),
        dynamic_radar_count=int(dynamic_mask.sum()),
        warnings=data.warnings,
    )


class _Open3DViewerWindow:
    """A persistent Open3D window whose named scene layers are replaced in place."""

    _RADAR = "radar"
    _LIDAR = "lidar"
    _VELOCITY_ARROWS = "velocity_arrows"
    _BOXES = "boxes"
    _AXES = "axes"

    def __init__(
        self,
        o3d: Any,
        root: Path | str,
        options: ViewerOptions,
        frames: tuple[ViewerFramePaths, ...],
    ) -> None:
        self.o3d = o3d
        self.gui = o3d.visualization.gui
        self.rendering = o3d.visualization.rendering
        self.root = Path(root)
        self.state = ViewerState(frames, options)
        self.window = self.gui.Application.instance.create_window(
            "TrafficFuse · V2X-Radar-I 3D 查看器", 1440, 900
        )
        if self.window is None:
            raise _GraphicalEnvironmentError(
                "Open3D 无法创建窗口，请检查 DISPLAY/X11 图形转发"
            )
        self.scene_widget = self.gui.SceneWidget()
        self.scene_widget.scene = self.rendering.Open3DScene(self.window.renderer)
        _configure_scene_interaction(self.scene_widget, self.gui)
        _configure_scene_appearance(self.scene_widget.scene)
        self.scene_widget.scene.show_axes(False)
        blank_pixels = np.full((9, 16, 3), 82, dtype=np.uint8)
        self._blank_preview = self.o3d.geometry.Image(blank_pixels)
        self.image_widget = self.gui.ImageWidget(self._blank_preview)
        self.image_widget.background_color = self.gui.Color(0.18, 0.19, 0.21)
        self.panel = self.gui.ScrollableVert(0.35 * self.window.theme.font_size)
        self.panel.background_color = self.gui.Color(0.11, 0.12, 0.15)
        self.navigation_bar = self._build_navigation_bar()
        self.status = self.gui.Label("")
        self._labels: list[Any] = []
        self._visible_bounds: tuple[np.ndarray, np.ndarray] | None = None
        self._current_data: ViewerFrameData | None = None

        self._build_controls()
        self.window.add_child(self.scene_widget)
        self.window.add_child(self.image_widget)
        self.window.add_child(self.panel)
        self.window.add_child(self.navigation_bar)
        self.window.add_child(self.status)
        self.window.set_focus_widget(self.scene_widget)
        self.window.set_on_layout(self._on_layout)
        self.scene_widget.set_on_key(self._on_key)
        self._add_axes()
        self._refresh_scene(initial=True)

    def _build_controls(self) -> None:
        self.panel.add_child(self.gui.Label("帧浏览"))
        jump_row = self.gui.Horiz(0.25 * self.window.theme.font_size)
        self.frame_edit = self.gui.TextEdit()
        self.frame_edit.text_value = self.state.current.frame_id
        jump = self.gui.Button("跳转")
        jump.set_on_clicked(self._jump)
        jump_row.add_child(self.frame_edit)
        jump_row.add_child(jump)
        self.panel.add_child(jump_row)

        self.panel.add_child(self.gui.Label("雷达显示"))
        self.mode = self.gui.Combobox()
        self.mode.add_item("全部原始雷达点")
        self.mode.add_item("仅动态雷达点")
        self.mode.selected_index = 1
        self.mode.set_on_selection_changed(self._set_mode)
        self.panel.add_child(self.mode)

        self.point_size_label = self.gui.Label("")
        self.point_size_slider = self.gui.Slider(self.gui.Slider.DOUBLE)
        self.point_size_slider.set_limits(
            min(0.1, self.state.point_size), max(12.0, self.state.point_size)
        )
        self.point_size_slider.double_value = self.state.point_size
        self.point_size_slider.set_on_value_changed(self._set_point_size)
        self.panel.add_child(self.point_size_label)
        self.panel.add_child(self.point_size_slider)

        self.threshold_label = self.gui.Label("")
        self.threshold_slider = self.gui.Slider(self.gui.Slider.DOUBLE)
        self.threshold_slider.set_limits(
            0.0, max(5.0, self.state.dynamic_threshold_mps)
        )
        self.threshold_slider.double_value = self.state.dynamic_threshold_mps
        self.threshold_slider.set_on_value_changed(self._set_dynamic_threshold)
        self.panel.add_child(self.threshold_label)
        self.panel.add_child(self.threshold_slider)

        self.velocity_checkbox = self.gui.Checkbox("显示逐点径向速度箭头（青色）")
        self.velocity_checkbox.checked = self.state.show_velocity_arrows
        self.velocity_checkbox.set_on_checked(self._set_velocity_arrows)
        self.panel.add_child(self.velocity_checkbox)

        self.arrow_scale_label = self.gui.Label("")
        self.arrow_scale_slider = self.gui.Slider(self.gui.Slider.DOUBLE)
        self.arrow_scale_slider.set_limits(
            min(0.1, self.state.velocity_arrow_scale),
            max(3.0, self.state.velocity_arrow_scale),
        )
        self.arrow_scale_slider.double_value = self.state.velocity_arrow_scale
        self.arrow_scale_slider.set_on_value_changed(self._set_arrow_scale)
        self.panel.add_child(self.arrow_scale_label)
        self.panel.add_child(self.arrow_scale_slider)

        self.lidar_checkbox = self.gui.Checkbox("显示 LiDAR（近白色）")
        self.lidar_checkbox.checked = self.state.show_lidar
        self.lidar_checkbox.set_on_checked(self._set_lidar)
        self.box_checkbox = self.gui.Checkbox("显示三维真值框")
        self.box_checkbox.checked = self.state.show_boxes
        self.box_checkbox.set_on_checked(self._set_boxes)
        self.text_checkbox = self.gui.Checkbox("显示目标信息文字")
        self.text_checkbox.checked = self.state.show_text
        self.text_checkbox.set_on_checked(self._set_text)
        for checkbox in (self.lidar_checkbox, self.box_checkbox, self.text_checkbox):
            self.panel.add_child(checkbox)

        self.panel.add_child(self.gui.Label("固定视角"))
        views_top = self.gui.Horiz(0.2 * self.window.theme.font_size)
        views_bottom = self.gui.Horiz(0.2 * self.window.theme.font_size)
        for title, view, row in (
            ("前视", "front", views_top),
            ("俯视", "top", views_top),
            ("左视", "left", views_bottom),
            ("右视", "right", views_bottom),
        ):
            button = self.gui.Button(title)
            button.set_on_clicked(lambda selected=view: self._set_view(selected))
            row.add_child(button)
        reset = self.gui.Button("重置视角")
        reset.set_on_clicked(self._reset_view)
        views_bottom.add_child(reset)
        self.panel.add_child(views_top)
        self.panel.add_child(views_bottom)
        self.panel.add_child(
            self.gui.Label("快捷键：左右方向键切帧，V/L/B/T 切换图层")
        )
        self._update_control_labels()

    def _build_navigation_bar(self) -> Any:
        navigation = self.gui.Horiz(0.25 * self.window.theme.font_size)
        self.frame_label = self.gui.Label(f"帧 {self.state.current.frame_id}")
        previous = self.gui.Button("上一帧")
        previous.horizontal_padding_em = 1.4
        previous.set_on_clicked(self._previous_frame)
        following = self.gui.Button("下一帧")
        following.horizontal_padding_em = 1.4
        following.set_on_clicked(self._next_frame)
        navigation.add_child(self.frame_label)
        navigation.add_child(previous)
        navigation.add_child(following)
        navigation.background_color = self.gui.Color(0.16, 0.17, 0.21)
        return navigation

    def _on_layout(self, _context: Any) -> None:
        rect = self.window.content_rect
        em = self.window.theme.font_size
        panel_width = min(25 * em, max(18 * em, rect.width * 0.28))
        status_height = 2.4 * em
        scene_width = max(1, rect.width - panel_width)
        scene_height = max(1, rect.height - status_height)
        navigation_height = max(2.8 * em, 48)
        preview_height = min(panel_width * 9 / 16, scene_height * 0.32)
        self.scene_widget.frame = self.gui.Rect(rect.x, rect.y, scene_width, scene_height)
        self.image_widget.frame = self.gui.Rect(
            rect.x + scene_width,
            rect.y + navigation_height,
            panel_width,
            preview_height,
        )
        self.panel.frame = self.gui.Rect(
            rect.x + scene_width,
            rect.y + navigation_height + preview_height,
            panel_width,
            max(1, scene_height - navigation_height - preview_height),
        )
        self.navigation_bar.frame = self.gui.Rect(
            rect.x + scene_width,
            rect.y,
            panel_width,
            navigation_height,
        )
        self.status.frame = self.gui.Rect(
            rect.x, rect.y + scene_height, rect.width, status_height
        )

    def _add_axes(self) -> None:
        axes = self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
        material = self.rendering.MaterialRecord()
        material.shader = "defaultLit"
        self.scene_widget.scene.add_geometry(self._AXES, axes, material)

    def _remove_replaceable_geometry(self) -> None:
        for name in (self._RADAR, self._LIDAR, self._VELOCITY_ARROWS, self._BOXES):
            if self.scene_widget.scene.has_geometry(name):
                self.scene_widget.scene.remove_geometry(name)
        for label in self._labels:
            self.scene_widget.remove_3d_label(label)
        self._labels.clear()

    def _point_cloud(self, xyz: np.ndarray, colors: np.ndarray) -> Any:
        cloud = self.o3d.geometry.PointCloud()
        cloud.points = self.o3d.utility.Vector3dVector(xyz)
        cloud.colors = self.o3d.utility.Vector3dVector(colors)
        return cloud

    def _add_render_frame(self, render: RenderFrame) -> None:
        radar_material = self.rendering.MaterialRecord()
        radar_material.shader = "defaultUnlit"
        radar_material.point_size = self.state.point_size
        self.scene_widget.scene.add_geometry(
            self._RADAR,
            self._point_cloud(render.radar_xyz, render.radar_colors),
            radar_material,
        )

        if render.lidar_xyz is not None:
            lidar_material = self.rendering.MaterialRecord()
            lidar_material.shader = "defaultUnlit"
            lidar_material.point_size = 1.0
            self.scene_widget.scene.add_geometry(
                self._LIDAR,
                self._point_cloud(render.lidar_xyz, render.lidar_colors),
                lidar_material,
            )

        if render.velocity_arrow_count:
            arrows = self.o3d.geometry.LineSet()
            arrows.points = self.o3d.utility.Vector3dVector(render.velocity_arrow_points)
            arrows.lines = self.o3d.utility.Vector2iVector(render.velocity_arrow_lines)
            arrows.colors = self.o3d.utility.Vector3dVector(
                np.full((len(render.velocity_arrow_lines), 3), _VELOCITY_ARROW_RGB)
            )
            arrow_material = self.rendering.MaterialRecord()
            arrow_material.shader = "unlitLine"
            arrow_material.line_width = 2.0
            self.scene_widget.scene.add_geometry(
                self._VELOCITY_ARROWS, arrows, arrow_material
            )

        if render.boxes:
            all_points = []
            all_lines = []
            all_colors = []
            offset = 0
            for box in render.boxes:
                all_points.append(box.corners_device)
                all_lines.extend((start + offset, end + offset) for start, end in box.lines)
                all_colors.extend([box.color_rgb] * len(box.lines))
                offset += len(box.corners_device)
            line_set = self.o3d.geometry.LineSet()
            line_set.points = self.o3d.utility.Vector3dVector(np.vstack(all_points))
            line_set.lines = self.o3d.utility.Vector2iVector(np.asarray(all_lines, dtype=np.int32))
            line_set.colors = self.o3d.utility.Vector3dVector(np.asarray(all_colors))
            box_material = self.rendering.MaterialRecord()
            box_material.shader = "unlitLine"
            box_material.line_width = 2.0
            self.scene_widget.scene.add_geometry(self._BOXES, line_set, box_material)

        for label in render.labels:
            self._labels.append(
                self.scene_widget.add_3d_label(np.asarray(label.position), label.text)
            )

    def _calculate_bounds(self, render: RenderFrame) -> tuple[np.ndarray, np.ndarray]:
        sources = [render.radar_xyz]
        if render.lidar_xyz is not None:
            sources.append(render.lidar_xyz)
        sources.extend(box.corners_device for box in render.boxes)
        nonempty = [values for values in sources if len(values)]
        if not nonempty:
            return np.full(3, -1.0), np.full(3, 1.0)
        combined = np.vstack(nonempty)
        minimum = combined.min(axis=0)
        maximum = combined.max(axis=0)
        maximum = np.maximum(maximum, minimum + 0.1)
        return minimum, maximum

    def _load_current_data(self) -> ViewerFrameData:
        if (
            self._current_data is None
            or self._current_data.frame_id != self.state.current.frame_id
        ):
            self._current_data = load_viewer_frame(self.state.current)
        return self._current_data

    def _refresh_scene(self, *, initial: bool = False) -> bool:
        try:
            data = self._load_current_data()
            render = _prepare_render_frame(data, self.state)
        except Exception as exc:
            self.status.text = f"帧 {self.state.current.frame_id} 加载失败：{exc}"
            return False

        self._remove_replaceable_geometry()
        self._add_render_frame(render)
        preview, preview_warning = _load_preview_image(
            self.o3d, self.state.current.image_path
        )
        self.image_widget.update_image(
            self._blank_preview if preview is None else preview
        )
        self._visible_bounds = self._calculate_bounds(render)
        self.frame_edit.text_value = render.frame_id
        self.frame_label.text = f"帧 {render.frame_id}"
        lidar_available = data.lidar_xyz is not None
        self.lidar_checkbox.enabled = lidar_available
        if not lidar_available:
            self.state.show_lidar = False
            self.lidar_checkbox.checked = False
        mode = "动态" if self.state.show_dynamic else "原始"
        visible_count = len(render.radar_xyz)
        warnings = [*render.warnings]
        if preview_warning is not None:
            warnings.append(preview_warning)
        warning = "；" + "；".join(warnings) if warnings else ""
        self.status.text = (
            f"帧 {render.frame_id} | {mode}点 {visible_count} | 原始 {render.raw_radar_count} | "
            f"动态 {render.dynamic_radar_count} | 速度箭头 {render.velocity_arrow_count}{warning}"
        )
        if initial:
            self._reset_view()
        return True

    def _previous_frame(self) -> None:
        self._navigate(-1)

    def _next_frame(self) -> None:
        self._navigate(1)

    def _navigate(self, offset: int) -> None:
        old_index = self.state.index
        if (offset < 0 and old_index == 0) or (
            offset > 0 and old_index == len(self.state.frames) - 1
        ):
            edge = "第一帧" if offset < 0 else "最后一帧"
            self.status.text = f"已经是{edge}"
            return
        direction = "上一帧" if offset < 0 else "下一帧"
        self.status.text = f"正在加载{direction}…"
        self.state.move(offset)
        if not self._refresh_scene():
            self.state.index = old_index

    def _jump(self) -> None:
        old_index = self.state.index
        try:
            self.state.jump(self.frame_edit.text_value.strip())
        except ValueError as exc:
            self.status.text = str(exc)
            return
        if not self._refresh_scene():
            self.state.index = old_index

    def _set_mode(self, _text: str, index: int) -> None:
        self.state.show_dynamic = index == 1
        self._refresh_scene()

    def _set_point_size(self, value: float) -> None:
        self.state.point_size = value
        self._update_control_labels()
        self._refresh_scene()

    def _set_dynamic_threshold(self, value: float) -> None:
        self.state.dynamic_threshold_mps = value
        self._update_control_labels()
        self._refresh_scene()

    def _set_velocity_arrows(self, checked: bool) -> None:
        self.state.show_velocity_arrows = checked
        self._refresh_scene()

    def _set_arrow_scale(self, value: float) -> None:
        self.state.velocity_arrow_scale = value
        self._update_control_labels()
        self._refresh_scene()

    def _set_lidar(self, checked: bool) -> None:
        self.state.show_lidar = checked
        self._refresh_scene()

    def _set_boxes(self, checked: bool) -> None:
        self.state.show_boxes = checked
        self._refresh_scene()

    def _set_text(self, checked: bool) -> None:
        self.state.show_text = checked
        self._refresh_scene()

    def _update_control_labels(self) -> None:
        self.point_size_label.text = f"雷达点大小：{self.state.point_size:.1f}"
        self.threshold_label.text = (
            f"动态阈值 |v_r|：{self.state.dynamic_threshold_mps:.2f} m/s"
        )
        self.arrow_scale_label.text = (
            f"箭头长度比例：{self.state.velocity_arrow_scale:.2f} m/(m/s)"
        )

    def _bounds_center_extent(self) -> tuple[np.ndarray, np.ndarray]:
        if self._visible_bounds is None:
            return np.zeros(3), np.ones(3)
        minimum, maximum = self._visible_bounds
        return (minimum + maximum) / 2, maximum - minimum

    def _reset_view(self) -> None:
        if self._visible_bounds is None:
            return
        minimum, maximum = self._visible_bounds
        bounds = self.o3d.geometry.AxisAlignedBoundingBox(minimum, maximum)
        self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())

    def _set_view(self, name: str) -> None:
        center, extent = self._bounds_center_extent()
        distance = max(float(np.linalg.norm(extent)), 10.0) * 1.2
        if name == "front":
            eye, up = center + np.array([0, -distance, 0]), np.array([0, 0, 1])
        elif name == "top":
            eye, up = center + np.array([0, 0, distance]), np.array([0, 1, 0])
        elif name == "left":
            eye, up = center + np.array([-distance, 0, 0]), np.array([0, 0, 1])
        else:
            eye, up = center + np.array([distance, 0, 0]), np.array([0, 0, 1])
        self.scene_widget.scene.camera.look_at(center, eye, up)

    def _on_key(self, event: Any) -> Any:
        if event.type != self.gui.KeyEvent.DOWN:
            return self.gui.Widget.EventCallbackResult.IGNORED
        if event.key == self.gui.KeyName.LEFT:
            self._navigate(-1)
        elif event.key == self.gui.KeyName.RIGHT:
            self._navigate(1)
        elif event.key == self.gui.KeyName.L:
            self.lidar_checkbox.checked = not self.lidar_checkbox.checked
            self._set_lidar(self.lidar_checkbox.checked)
        elif event.key == self.gui.KeyName.B:
            self.box_checkbox.checked = not self.box_checkbox.checked
            self._set_boxes(self.box_checkbox.checked)
        elif event.key == self.gui.KeyName.T:
            self.text_checkbox.checked = not self.text_checkbox.checked
            self._set_text(self.text_checkbox.checked)
        elif event.key == self.gui.KeyName.V:
            self.velocity_checkbox.checked = not self.velocity_checkbox.checked
            self._set_velocity_arrows(self.velocity_checkbox.checked)
        else:
            return self.gui.Widget.EventCallbackResult.IGNORED
        return self.gui.Widget.EventCallbackResult.HANDLED


def _check_graphical_environment(
    environment: Mapping[str, str], *, platform: str | None = None
) -> None:
    current_platform = sys.platform if platform is None else platform
    if current_platform.startswith("linux") and not (
        environment.get("DISPLAY") or environment.get("WAYLAND_DISPLAY")
    ):
        raise _GraphicalEnvironmentError(
            "Open3D 无法启动：未发现图形会话，请配置 DISPLAY/X11 或 WAYLAND_DISPLAY"
        )


def launch_v2x_open3d_viewer(root: Path | str, options: ViewerOptions) -> None:
    """Launch the native Open3D GUI and block until the window closes."""
    frames = tuple(discover_viewer_frames(root))
    _check_graphical_environment(os.environ)
    o3d = _load_open3d()
    application = o3d.visualization.gui.Application.instance
    try:
        application.initialize()
        _register_cjk_font(o3d, _find_cjk_font(os.environ))
        viewer = _Open3DViewerWindow(o3d, root, options, frames)
        application.run()
        del viewer
    except _GraphicalEnvironmentError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "Open3D 图形初始化失败，请检查 DISPLAY/X11 或 Wayland 图形转发"
        ) from exc
