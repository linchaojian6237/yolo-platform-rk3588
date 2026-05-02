# -*- coding: utf-8 -*-
"""
图像预处理对话框
提供图像增强、滤镜、二值化、裁剪、旋转、镜像、透视变换等功能
支持多种预处理效果叠加和批量处理
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# 延迟导入numpy（支持最小化打包模式）
np = None

def _ensure_numpy():
    """确保numpy已加载"""
    global np
    if np is None:
        import numpy as _np
        np = _np

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QMessageBox, QFileDialog, QGroupBox, QFormLayout,
    QSlider, QComboBox, QSplitter, QProgressBar, QListWidget, QListWidgetItem,
    QWidget, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QFrame, QScrollArea, QStackedWidget, QCheckBox, QSpinBox, QDoubleSpinBox,
    QListWidget, QAbstractItemView, QToolButton, QMenu, QToolBar
)
from PySide6.QtCore import Qt, Signal, QThread, QPoint, QPointF, QRectF
from PySide6.QtGui import QPixmap, QImage, QPainter, QColor, QFont, QWheelEvent, QMouseEvent

from core.logger import Logger
from ..resources import set_dialog_icon


class PreprocessingType(Enum):
    """预处理类型"""
    NONE = "none"
    FILTER = "filter"
    BINARIZATION = "binarization"
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    SATURATION = "saturation"
    BLUR = "blur"
    CROP = "crop"
    ROTATE = "rotate"
    FLIP = "flip"
    PERSPECTIVE = "perspective"
    SHARPEN = "sharpen"
    NOISE = "noise"
    RESIZE = "resize"           # 分辨率调整
    FORMAT = "format"           # 格式转换


@dataclass
class PreprocessingStep:
    """预处理步骤"""
    ptype: PreprocessingType
    params: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class PreprocessingParams:
    """预处理参数 - 支持多步骤"""
    steps: List[PreprocessingStep] = field(default_factory=list)
    # 单个步骤的参数（向后兼容）
    ptype: PreprocessingType = PreprocessingType.NONE
    filter_type: str = "grayscale"
    threshold: int = 128
    brightness: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    blur_radius: int = 3
    # 新增参数
    crop_left: int = 0
    crop_top: int = 0
    crop_right: int = 0
    crop_bottom: int = 0
    rotate_angle: float = 0
    flip_type: str = "horizontal"  # horizontal, vertical
    sharpen_amount: float = 1.0
    noise_amount: int = 0


class SyncGraphicsView(QGraphicsView):
    """支持缩放和平移的同步图形视图"""
    zoom_changed = Signal(float)
    scroll_changed = Signal(int, int)  # 发送滚动条值 (horizontal, vertical)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zoom = 1.0
        self._panning = False
        self._last_mouse_pos = QPoint()
        self._scene = QGraphicsScene()
        self.setScene(self._scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setMinimumSize(150, 150)
        
        # 连接滚动条信号
        self.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self._syncing = False  # 防止循环触发

    def _on_scroll_changed(self):
        """滚动条值改变时发送信号"""
        if not self._syncing:
            self.scroll_changed.emit(
                self.horizontalScrollBar().value(),
                self.verticalScrollBar().value()
            )

    def set_scroll_values(self, h_value: int, v_value: int):
        """设置滚动条值（用于同步）"""
        self._syncing = True
        self.horizontalScrollBar().setValue(h_value)
        self.verticalScrollBar().setValue(v_value)
        self._syncing = False

    def wheelEvent(self, event: QWheelEvent):
        """鼠标滚轮缩放 - 以鼠标位置为中心"""
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9

        # 获取鼠标在视图中的位置
        mouse_pos = event.position()
        
        # 获取鼠标在场景中的位置（缩放前）
        scene_pos_before = self.mapToScene(mouse_pos.toPoint())
        
        # 执行缩放
        self._zoom *= zoom_factor
        self.scale(zoom_factor, zoom_factor)
        
        # 获取鼠标在场景中的位置（缩放后）
        scene_pos_after = self.mapToScene(mouse_pos.toPoint())
        
        # 计算偏移量并调整滚动条，使鼠标指向的场景点保持不变
        offset = scene_pos_after - scene_pos_before
        
        self.horizontalScrollBar().setValue(
            int(self.horizontalScrollBar().value() + offset.x() * self._zoom)
        )
        self.verticalScrollBar().setValue(
            int(self.verticalScrollBar().value() + offset.y() * self._zoom)
        )
        
        self.zoom_changed.emit(self._zoom)

    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下开始平移"""
        if event.button() == Qt.LeftButton:
            self._panning = True
            self._last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动平移"""
        if self._panning:
            delta = event.pos() - self._last_mouse_pos
            self._last_mouse_pos = event.pos()

            # 平移视图
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放结束平移"""
        if event.button() == Qt.LeftButton:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)

    def set_zoom(self, zoom: float):
        """设置缩放级别"""
        self.resetTransform()
        self._zoom = zoom
        self.scale(zoom, zoom)

    def get_zoom(self) -> float:
        """获取当前缩放级别"""
        return self._zoom

    def reset_view(self):
        """重置视图"""
        self.resetTransform()
        self._zoom = 1.0
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)


class ImageProcessThread(QThread):
    """图像处理线程 - 用于预览"""
    progress = Signal(int)
    finished_signal = Signal(QImage)
    error = Signal(str)

    def __init__(self, image_path: str, params: PreprocessingParams, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.params = params

    def run(self):
        try:
            with Image.open(self.image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # 应用所有启用的步骤
                result = img.copy()
                for step in self.params.steps:
                    if step.enabled:
                        result = self._apply_step(result, step)

                # 如果没有步骤，应用单个参数（向后兼容）
                if not self.params.steps:
                    result = self._apply_single(result, self.params)

                qimage = self._pil_to_qimage(result)
                self.finished_signal.emit(qimage)
        except Exception as e:
            self.error.emit(str(e))

    def _apply_step(self, img: Image.Image, step: PreprocessingStep) -> Image.Image:
        """应用单个预处理步骤"""
        ptype = step.ptype
        params = step.params

        if ptype == PreprocessingType.FILTER:
            return self._apply_filter(img, params.get('filter_type', 'grayscale'))
        elif ptype == PreprocessingType.BINARIZATION:
            return self._apply_binarization(img, params.get('threshold', 128))
        elif ptype == PreprocessingType.BRIGHTNESS:
            return self._apply_brightness(img, params.get('brightness', 1.0))
        elif ptype == PreprocessingType.CONTRAST:
            return self._apply_contrast(img, params.get('contrast', 1.0))
        elif ptype == PreprocessingType.SATURATION:
            return self._apply_saturation(img, params.get('saturation', 1.0))
        elif ptype == PreprocessingType.BLUR:
            return self._apply_blur(img, params.get('blur_radius', 3))
        elif ptype == PreprocessingType.CROP:
            return self._apply_crop(img, params)
        elif ptype == PreprocessingType.ROTATE:
            return self._apply_rotate(img, params.get('rotate_angle', 0))
        elif ptype == PreprocessingType.FLIP:
            return self._apply_flip(img, params.get('flip_type', 'horizontal'))
        elif ptype == PreprocessingType.SHARPEN:
            return self._apply_sharpen(img, params.get('sharpen_amount', 1.0))
        elif ptype == PreprocessingType.NOISE:
            return self._apply_noise(img, params.get('noise_amount', 0))
        elif ptype == PreprocessingType.RESIZE:
            return self._apply_resize(img, params)
        elif ptype == PreprocessingType.FORMAT:
            # 格式转换在保存时处理，预览时保持原图
            return img
        return img

    def _apply_single(self, img: Image.Image, params: PreprocessingParams) -> Image.Image:
        """应用单个预处理（向后兼容）"""
        if params.ptype == PreprocessingType.NONE:
            return img
        elif params.ptype == PreprocessingType.FILTER:
            return self._apply_filter(img, params.filter_type)
        elif params.ptype == PreprocessingType.BINARIZATION:
            return self._apply_binarization(img, params.threshold)
        elif params.ptype == PreprocessingType.BRIGHTNESS:
            return self._apply_brightness(img, params.brightness)
        elif params.ptype == PreprocessingType.CONTRAST:
            return self._apply_contrast(img, params.contrast)
        elif params.ptype == PreprocessingType.SATURATION:
            return self._apply_saturation(img, params.saturation)
        elif params.ptype == PreprocessingType.BLUR:
            return self._apply_blur(img, params.blur_radius)
        elif params.ptype == PreprocessingType.CROP:
            return self._apply_crop(img, {
                'crop_left': params.crop_left,
                'crop_top': params.crop_top,
                'crop_right': params.crop_right,
                'crop_bottom': params.crop_bottom
            })
        elif params.ptype == PreprocessingType.ROTATE:
            return self._apply_rotate(img, params.rotate_angle)
        elif params.ptype == PreprocessingType.FLIP:
            return self._apply_flip(img, params.flip_type)
        elif params.ptype == PreprocessingType.SHARPEN:
            return self._apply_sharpen(img, params.sharpen_amount)
        elif params.ptype == PreprocessingType.NOISE:
            return self._apply_noise(img, params.noise_amount)
        return img

    def _apply_filter(self, img: Image.Image, filter_type: str) -> Image.Image:
        if filter_type == "grayscale":
            return img.convert('L').convert('RGB')
        elif filter_type == "sepia":
            sepia_filter = (
                0.393, 0.769, 0.189, 0,
                0.349, 0.686, 0.168, 0,
                0.272, 0.534, 0.131, 0
            )
            return img.convert('RGB').convert('RGB', sepia_filter)
        elif filter_type == "invert":
            return ImageOps.invert(img)
        elif filter_type == "warm":
            r, g, b = img.split()
            r = r.point(lambda i: min(255, i + 30))
            b = b.point(lambda i: max(0, i - 20))
            return Image.merge('RGB', (r, g, b))
        elif filter_type == "cool":
            r, g, b = img.split()
            r = r.point(lambda i: max(0, i - 20))
            b = b.point(lambda i: min(255, i + 30))
            return Image.merge('RGB', (r, g, b))
        return img

    def _apply_binarization(self, img: Image.Image, threshold: int) -> Image.Image:
        gray = img.convert('L')
        return gray.point(lambda x: 255 if x >= threshold else 0, '1').convert('RGB')

    def _apply_brightness(self, img: Image.Image, brightness: float) -> Image.Image:
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(brightness)

    def _apply_contrast(self, img: Image.Image, contrast: float) -> Image.Image:
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(contrast)

    def _apply_saturation(self, img: Image.Image, saturation: float) -> Image.Image:
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(saturation)

    def _apply_blur(self, img: Image.Image, radius: int) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    def _apply_crop(self, img: Image.Image, params: Dict) -> Image.Image:
        left = params.get('crop_left', 0)
        top = params.get('crop_top', 0)
        right = img.width - params.get('crop_right', 0)
        bottom = img.height - params.get('crop_bottom', 0)
        return img.crop((left, top, right, bottom))

    def _apply_rotate(self, img: Image.Image, angle: float) -> Image.Image:
        return img.rotate(angle, expand=True, resample=Image.BILINEAR)

    def _apply_flip(self, img: Image.Image, flip_type: str) -> Image.Image:
        if flip_type == "horizontal":
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        elif flip_type == "vertical":
            return img.transpose(Image.FLIP_TOP_BOTTOM)
        return img

    def _apply_sharpen(self, img: Image.Image, amount: float) -> Image.Image:
        enhancer = ImageEnhance.Sharpness(img)
        return enhancer.enhance(amount)

    def _apply_noise(self, img: Image.Image, amount: int) -> Image.Image:
        if amount <= 0:
            return img
        _ensure_numpy()
        np_img = np.array(img)
        noise = np.random.normal(0, amount, np_img.shape).astype(np.uint8)
        noisy = np.clip(np_img + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    def _apply_resize(self, img: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """应用分辨率调整"""
        target_width = params.get('width', 1920)
        target_height = params.get('height', 1080)
        keep_aspect = params.get('keep_aspect', True)
        interpolation = params.get('interpolation', 'bilinear')

        # 映射插值方法
        interp_methods = {
            'nearest': Image.NEAREST,
            'bilinear': Image.BILINEAR,
            'bicubic': Image.BICUBIC,
            'lanczos': Image.LANCZOS
        }
        interp = interp_methods.get(interpolation, Image.BILINEAR)

        if keep_aspect:
            # 保持纵横比，按比例缩放
            # 计算缩放比例
            orig_width, orig_height = img.size
            ratio_w = target_width / orig_width
            ratio_h = target_height / orig_height
            ratio = min(ratio_w, ratio_h)

            # 计算新尺寸
            new_width = int(orig_width * ratio)
            new_height = int(orig_height * ratio)

            # 确保不小于1像素
            new_width = max(1, new_width)
            new_height = max(1, new_height)

            return img.resize((new_width, new_height), interp)
        else:
            # 强制调整为目标尺寸
            return img.resize((target_width, target_height), interp)

    def _pil_to_qimage(self, img: Image.Image) -> QImage:
        data = img.tobytes('raw', 'RGB')
        return QImage(data, img.width, img.height, img.width * 3, QImage.Format_RGB888)


class BatchProcessingThread(QThread):
    """批量处理线程"""
    progress = Signal(int)
    completed = Signal(int)
    error = Signal(str)
    image_processed = Signal(str, bool)

    def __init__(self, image_paths: List[str], output_dir: str, params: PreprocessingParams, parent=None):
        super().__init__(parent)
        self.image_paths = image_paths
        self.output_dir = Path(output_dir)
        self.params = params
        self.logger = Logger()

    def run(self):
        total = len(self.image_paths)
        completed = 0

        for i, image_path in enumerate(self.image_paths):
            try:
                success = self._process_single_image(image_path)
                if success:
                    completed += 1
                self.image_processed.emit(image_path, success)
                self.progress.emit(int((i + 1) / total * 100))
            except Exception as e:
                self.error.emit(f"处理失败 {image_path}: {str(e)}")
                self.image_processed.emit(image_path, False)

        self.completed.emit(completed)

    def _process_single_image(self, image_path: str) -> bool:
        try:
            with Image.open(image_path) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                result = img.copy()
                # 应用所有步骤
                for step in self.params.steps:
                    if step.enabled:
                        result = self._apply_step(result, step)

                if not self.params.steps:
                    result = self._apply_single(result, self.params)

                output_path = self.output_dir / Path(image_path).name
                result.save(str(output_path), quality=95)
                return True
        except Exception as e:
            self.logger.error(f"处理图像失败 {image_path}: {e}")
            return False

    def _apply_step(self, img: Image.Image, step: PreprocessingStep) -> Image.Image:
        # 复用ImageProcessThread的方法
        processor = ImageProcessThread("", self.params)
        return processor._apply_step(img, step)

    def _apply_single(self, img: Image.Image, params: PreprocessingParams) -> Image.Image:
        processor = ImageProcessThread("", params)
        return processor._apply_single(img, params)


class ImagePreprocessingDialog(QDialog):
    """图像预处理对话框"""
    processing_completed = Signal(str)
    images_saved = Signal(list)
    load_processed_images = Signal(str)  # 信号：加载处理后的图像路径

    def __init__(self, image_paths: List[str] = None, dataset_path: str = None, parent=None):
        super().__init__(parent)
        self.image_paths = image_paths or []
        self.dataset_path = dataset_path
        self.current_image_path: Optional[str] = None
        self.current_image: Optional[QImage] = None
        self.processed_image: Optional[QImage] = None
        self.params = PreprocessingParams()
        self.logger = Logger()
        self.process_thread: Optional[ImageProcessThread] = None
        self.batch_thread: Optional[BatchProcessingThread] = None

        # 多步骤支持
        self.steps: List[PreprocessingStep] = []
        
        # 保存最后批量处理的输出路径
        self._last_batch_output_dir: Optional[str] = None
        self._should_load_processed = False

        self.setWindowTitle("图像预处理")
        self.setWindowState(Qt.WindowMaximized)
        self.setMinimumSize(900, 600)

        set_dialog_icon(self)
        self._setup_ui()
        self._load_image_list()

        if self.image_paths:
            self._load_preview_image(self.image_paths[0])

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 标题栏
        header_layout = QHBoxLayout()

        title = QLabel("🎨 图像预处理")
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        title.setFont(title_font)
        header_layout.addWidget(title)

        if self.dataset_path:
            path_label = QLabel(f"数据集: {Path(self.dataset_path).name}")
            path_label.setStyleSheet("color: #888888; font-size: 10px;")
            header_layout.addWidget(path_label)

        header_layout.addStretch()

        layout.addLayout(header_layout)

        # 主分割器 - 调整比例使右侧更窄
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：预览区域
        left_panel = self._create_preview_panel()
        splitter.addWidget(left_panel)

        # 右侧：参数控制 - 更窄
        right_panel = self._create_control_panel()
        splitter.addWidget(right_panel)

        # 设置比例：左侧占更多空间
        splitter.setSizes([800, 280])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, stretch=1)

        # 底部按钮 - 紧凑布局
        self._create_bottom_buttons(layout)

    def _create_preview_panel(self) -> QWidget:
        """创建预览面板"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 工具栏
        toolbar = QHBoxLayout()

        title = QLabel("📷 图像对比")
        title.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 11px;")
        toolbar.addWidget(title)

        toolbar.addStretch()

        # 同步缩放按钮
        self.sync_zoom_checkbox = QCheckBox("同步")
        self.sync_zoom_checkbox.setChecked(True)
        self.sync_zoom_checkbox.setToolTip("同步左右视图的缩放和平移")
        toolbar.addWidget(self.sync_zoom_checkbox)

        reset_btn = QPushButton("⟲ 重置视图")
        reset_btn.setFixedHeight(24)
        reset_btn.setStyleSheet("font-size: 10px;")
        reset_btn.clicked.connect(self._reset_views)
        toolbar.addWidget(reset_btn)

        layout.addLayout(toolbar)

        # 对比视图
        compare_layout = QHBoxLayout()
        compare_layout.setSpacing(6)

        # 原图
        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout(original_group)
        original_layout.setContentsMargins(4, 8, 4, 4)

        self.original_view = SyncGraphicsView()
        self.original_view.setMinimumSize(150, 150)
        self.original_view.zoom_changed.connect(self._on_original_zoom_changed)
        self.original_view.scroll_changed.connect(self._on_original_scroll_changed)
        original_layout.addWidget(self.original_view)

        compare_layout.addWidget(original_group, stretch=1)

        # 处理后
        processed_group = QGroupBox("处理后")
        processed_layout = QVBoxLayout(processed_group)
        processed_layout.setContentsMargins(4, 8, 4, 4)

        self.processed_view = SyncGraphicsView()
        self.processed_view.setMinimumSize(150, 150)
        self.processed_view.zoom_changed.connect(self._on_processed_zoom_changed)
        self.processed_view.scroll_changed.connect(self._on_processed_scroll_changed)
        processed_layout.addWidget(self.processed_view)

        compare_layout.addWidget(processed_group, stretch=1)

        layout.addLayout(compare_layout, stretch=1)

        # 图像列表
        list_layout = QHBoxLayout()

        list_label = QLabel("📋 图像列表")
        list_label.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 11px;")
        list_layout.addWidget(list_label)

        self.stats_label = QLabel("共 0 张")
        self.stats_label.setStyleSheet("color: #888888; font-size: 10px;")
        list_layout.addWidget(self.stats_label)

        list_layout.addStretch()

        layout.addLayout(list_layout)

        self.image_list = QListWidget()
        self.image_list.setMaximumHeight(100)
        self.image_list.setMinimumHeight(60)
        self.image_list.itemClicked.connect(self._on_image_selected)
        layout.addWidget(self.image_list)

        return panel

    def _create_control_panel(self) -> QWidget:
        """创建控制面板 - 优化布局设计"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        panel.setMaximumWidth(320)  # 限制最大宽度
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ========== 区域1: 处理步骤列表 ==========
        steps_group = QGroupBox("📋 处理步骤列表")
        steps_group.setStyleSheet("""
            QGroupBox {
                font-size: 11px;
                font-weight: bold;
                color: #cccccc;
                border: 1px solid #555555;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
        """)
        steps_layout = QVBoxLayout(steps_group)
        steps_layout.setSpacing(6)
        steps_layout.setContentsMargins(6, 6, 6, 6)

        self.steps_list = QListWidget()
        self.steps_list.setMaximumHeight(100)
        self.steps_list.setMinimumHeight(60)
        self.steps_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.steps_list.setStyleSheet("""
            QListWidget {
                background-color: #2d2d2d;
                border: 1px solid #444444;
                border-radius: 3px;
                font-size: 10px;
            }
            QListWidget::item {
                padding: 4px;
                border-bottom: 1px solid #3d3d3d;
            }
            QListWidget::item:selected {
                background-color: #0d47a1;
                color: white;
            }
        """)
        steps_layout.addWidget(self.steps_list)

        # 步骤操作按钮 - 使用两行布局确保文本显示完整
        steps_btn_layout = QVBoxLayout()
        steps_btn_layout.setSpacing(6)

        # 第一行：添加和删除
        row1_layout = QHBoxLayout()
        row1_layout.setSpacing(6)

        add_step_btn = QPushButton("➕ 添加")
        add_step_btn.setFixedHeight(32)
        add_step_btn.setMinimumWidth(70)
        add_step_btn.setStyleSheet("font-size: 11px; font-weight: bold;")
        add_step_btn.setToolTip("添加新的处理步骤")
        add_step_btn.clicked.connect(self._add_step)
        row1_layout.addWidget(add_step_btn)

        remove_step_btn = QPushButton("➖ 删除")
        remove_step_btn.setFixedHeight(32)
        remove_step_btn.setMinimumWidth(70)
        remove_step_btn.setStyleSheet("font-size: 11px;")
        remove_step_btn.setToolTip("删除选中的步骤")
        remove_step_btn.clicked.connect(self._remove_step)
        row1_layout.addWidget(remove_step_btn)

        steps_btn_layout.addLayout(row1_layout)

        # 第二行：上移和下移
        row2_layout = QHBoxLayout()
        row2_layout.setSpacing(6)

        move_up_btn = QPushButton("↑ 上移")
        move_up_btn.setFixedHeight(32)
        move_up_btn.setMinimumWidth(70)
        move_up_btn.setStyleSheet("font-size: 11px;")
        move_up_btn.setToolTip("将选中的步骤向上移动")
        move_up_btn.clicked.connect(self._move_step_up)
        row2_layout.addWidget(move_up_btn)

        move_down_btn = QPushButton("↓ 下移")
        move_down_btn.setFixedHeight(32)
        move_down_btn.setMinimumWidth(70)
        move_down_btn.setStyleSheet("font-size: 11px;")
        move_down_btn.setToolTip("将选中的步骤向下移动")
        move_down_btn.clicked.connect(self._move_step_down)
        row2_layout.addWidget(move_down_btn)

        steps_btn_layout.addLayout(row2_layout)

        steps_layout.addLayout(steps_btn_layout)
        layout.addWidget(steps_group)

        # ========== 区域2: 参数设置 ==========
        params_group = QGroupBox("⚙️ 参数设置")
        params_group.setStyleSheet("""
            QGroupBox {
                font-size: 11px;
                font-weight: bold;
                color: #cccccc;
                border: 1px solid #555555;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
        """)
        params_layout = QVBoxLayout(params_group)
        params_layout.setSpacing(8)
        params_layout.setContentsMargins(6, 6, 6, 6)

        # 预处理类型选择
        type_layout = QHBoxLayout()
        type_layout.setSpacing(6)

        type_label = QLabel("类型:")
        type_label.setStyleSheet("font-size: 10px;")
        type_layout.addWidget(type_label)

        self.type_combo = QComboBox()
        self.type_combo.setFixedHeight(26)
        self.type_combo.setStyleSheet("font-size: 10px;")
        self.type_combo.addItem("🎨 滤镜", "filter")
        self.type_combo.addItem("⚫ 二值化", "binarization")
        self.type_combo.addItem("☀️ 亮度", "brightness")
        self.type_combo.addItem("◐ 对比度", "contrast")
        self.type_combo.addItem("🌈 饱和度", "saturation")
        self.type_combo.addItem("💧 模糊", "blur")
        self.type_combo.addItem("✂️ 裁剪", "crop")
        self.type_combo.addItem("🔄 旋转", "rotate")
        self.type_combo.addItem("↔️ 镜像", "flip")
        self.type_combo.addItem("🔺 锐化", "sharpen")
        self.type_combo.addItem("📊 噪声", "noise")
        self.type_combo.addItem("📐 分辨率调整", "resize")
        self.type_combo.addItem("🖼️ 格式转换", "format")
        self.type_combo.currentIndexChanged.connect(self._on_type_changed)
        type_layout.addWidget(self.type_combo, stretch=1)

        params_layout.addLayout(type_layout)

        # 参数堆叠窗口
        self.params_stack = QStackedWidget()
        self.params_stack.setMinimumHeight(150)
        self.params_stack.setStyleSheet("""
            QStackedWidget {
                background-color: #2d2d2d;
                border: 1px solid #444444;
                border-radius: 3px;
            }
        """)

        # 创建所有参数页面
        self._create_all_param_pages()

        params_layout.addWidget(self.params_stack)

        # 添加到步骤按钮
        add_btn = QPushButton("➕ 添加到处理步骤")
        add_btn.setFixedHeight(32)
        add_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                font-size: 11px;
            }
            QPushButton:hover { background-color: #45a049; }
        """)
        add_btn.clicked.connect(self._add_step)
        params_layout.addWidget(add_btn)

        layout.addWidget(params_group)

        # ========== 区域3: 操作区域 ==========
        action_group = QGroupBox("▶️ 操作")
        action_group.setStyleSheet("""
            QGroupBox {
                font-size: 11px;
                font-weight: bold;
                color: #cccccc;
                border: 1px solid #555555;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
        """)
        action_layout = QVBoxLayout(action_group)
        action_layout.setSpacing(8)
        action_layout.setContentsMargins(6, 6, 6, 6)

        # 预览按钮
        self.preview_btn = QPushButton("👁️ 预览效果")
        self.preview_btn.setFixedHeight(36)
        self.preview_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff9800;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover { background-color: #f57c00; }
            QPushButton:disabled { background-color: #757575; }
        """)
        self.preview_btn.clicked.connect(self._preview_processing)
        action_layout.addWidget(self.preview_btn)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #444444;
                border-radius: 3px;
                text-align: center;
                font-size: 9px;
            }
            QProgressBar::chunk {
                background-color: #4caf50;
            }
        """)
        action_layout.addWidget(self.progress_bar)

        layout.addWidget(action_group)
        layout.addStretch()

        return panel

    def _create_all_param_pages(self):
        """创建所有参数页面"""
        # 滤镜
        filter_widget = self._create_filter_params()
        self.params_stack.addWidget(filter_widget)

        # 二值化
        binarization_widget = self._create_binarization_params()
        self.params_stack.addWidget(binarization_widget)

        # 亮度
        brightness_widget = self._create_brightness_params()
        self.params_stack.addWidget(brightness_widget)

        # 对比度
        contrast_widget = self._create_contrast_params()
        self.params_stack.addWidget(contrast_widget)

        # 饱和度
        saturation_widget = self._create_saturation_params()
        self.params_stack.addWidget(saturation_widget)

        # 模糊
        blur_widget = self._create_blur_params()
        self.params_stack.addWidget(blur_widget)

        # 裁剪
        crop_widget = self._create_crop_params()
        self.params_stack.addWidget(crop_widget)

        # 旋转
        rotate_widget = self._create_rotate_params()
        self.params_stack.addWidget(rotate_widget)

        # 镜像
        flip_widget = self._create_flip_params()
        self.params_stack.addWidget(flip_widget)

        # 锐化
        sharpen_widget = self._create_sharpen_params()
        self.params_stack.addWidget(sharpen_widget)

        # 噪声
        noise_widget = self._create_noise_params()
        self.params_stack.addWidget(noise_widget)

        # 分辨率调整
        resize_widget = self._create_resize_params()
        self.params_stack.addWidget(resize_widget)

        # 格式转换
        format_widget = self._create_format_params()
        self.params_stack.addWidget(format_widget)

    def _create_filter_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.filter_combo = QComboBox()
        self.filter_combo.setFixedHeight(22)
        self.filter_combo.addItem("灰度", "grayscale")
        self.filter_combo.addItem("复古", "sepia")
        self.filter_combo.addItem("反色", "invert")
        self.filter_combo.addItem("暖色", "warm")
        self.filter_combo.addItem("冷色", "cool")
        layout.addRow("类型:", self.filter_combo)

        return widget

    def _create_binarization_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0, 255)
        self.threshold_slider.setValue(128)
        self.threshold_label = QLabel("128")
        self.threshold_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.threshold_slider)
        slider_layout.addWidget(self.threshold_label)
        layout.addRow("阈值:", slider_layout)

        self.threshold_slider.valueChanged.connect(lambda v: self.threshold_label.setText(str(v)))

        return widget

    def _create_brightness_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(0, 200)
        self.brightness_slider.setValue(100)
        self.brightness_label = QLabel("1.0")
        self.brightness_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.brightness_slider)
        slider_layout.addWidget(self.brightness_label)
        layout.addRow("亮度:", slider_layout)

        self.brightness_slider.valueChanged.connect(
            lambda v: self.brightness_label.setText(f"{v/100:.1f}")
        )

        return widget

    def _create_contrast_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(0, 200)
        self.contrast_slider.setValue(100)
        self.contrast_label = QLabel("1.0")
        self.contrast_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.contrast_slider)
        slider_layout.addWidget(self.contrast_label)
        layout.addRow("对比度:", slider_layout)

        self.contrast_slider.valueChanged.connect(
            lambda v: self.contrast_label.setText(f"{v/100:.1f}")
        )

        return widget

    def _create_saturation_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.saturation_slider = QSlider(Qt.Horizontal)
        self.saturation_slider.setRange(0, 200)
        self.saturation_slider.setValue(100)
        self.saturation_label = QLabel("1.0")
        self.saturation_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.saturation_slider)
        slider_layout.addWidget(self.saturation_label)
        layout.addRow("饱和度:", slider_layout)

        self.saturation_slider.valueChanged.connect(
            lambda v: self.saturation_label.setText(f"{v/100:.1f}")
        )

        return widget

    def _create_blur_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(0, 20)
        self.blur_slider.setValue(0)
        self.blur_label = QLabel("0")
        self.blur_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.blur_slider)
        slider_layout.addWidget(self.blur_label)
        layout.addRow("半径:", slider_layout)

        self.blur_slider.valueChanged.connect(lambda v: self.blur_label.setText(str(v)))

        return widget

    def _create_crop_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(6)
        layout.setContentsMargins(8, 8, 8, 8)

        self.crop_left_spin = QSpinBox()
        self.crop_left_spin.setRange(0, 10000)
        self.crop_left_spin.setValue(0)
        self.crop_left_spin.setFixedHeight(28)
        self.crop_left_spin.setStyleSheet("""
            QSpinBox {
                padding: 2px;
                padding-right: 20px;
            }
            QSpinBox::up-button {
                width: 16px;
                height: 12px;
            }
            QSpinBox::down-button {
                width: 16px;
                height: 12px;
            }
        """)
        layout.addRow("左边:", self.crop_left_spin)

        self.crop_top_spin = QSpinBox()
        self.crop_top_spin.setRange(0, 10000)
        self.crop_top_spin.setValue(0)
        self.crop_top_spin.setFixedHeight(28)
        self.crop_top_spin.setStyleSheet("""
            QSpinBox {
                padding: 2px;
                padding-right: 20px;
            }
            QSpinBox::up-button {
                width: 16px;
                height: 12px;
            }
            QSpinBox::down-button {
                width: 16px;
                height: 12px;
            }
        """)
        layout.addRow("上边:", self.crop_top_spin)

        self.crop_right_spin = QSpinBox()
        self.crop_right_spin.setRange(0, 10000)
        self.crop_right_spin.setValue(0)
        self.crop_right_spin.setFixedHeight(28)
        self.crop_right_spin.setStyleSheet("""
            QSpinBox {
                padding: 2px;
                padding-right: 20px;
            }
            QSpinBox::up-button {
                width: 16px;
                height: 12px;
            }
            QSpinBox::down-button {
                width: 16px;
                height: 12px;
            }
        """)
        layout.addRow("右边:", self.crop_right_spin)

        self.crop_bottom_spin = QSpinBox()
        self.crop_bottom_spin.setRange(0, 10000)
        self.crop_bottom_spin.setValue(0)
        self.crop_bottom_spin.setFixedHeight(28)
        self.crop_bottom_spin.setStyleSheet("""
            QSpinBox {
                padding: 2px;
                padding-right: 20px;
            }
            QSpinBox::up-button {
                width: 16px;
                height: 12px;
            }
            QSpinBox::down-button {
                width: 16px;
                height: 12px;
            }
        """)
        layout.addRow("下边:", self.crop_bottom_spin)

        return widget

    def _create_rotate_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.rotate_slider = QSlider(Qt.Horizontal)
        self.rotate_slider.setRange(-180, 180)
        self.rotate_slider.setValue(0)
        self.rotate_label = QLabel("0°")
        self.rotate_label.setFixedWidth(35)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.rotate_slider)
        slider_layout.addWidget(self.rotate_label)
        layout.addRow("角度:", slider_layout)

        self.rotate_slider.valueChanged.connect(lambda v: self.rotate_label.setText(f"{v}°"))

        return widget

    def _create_flip_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.flip_combo = QComboBox()
        self.flip_combo.setFixedHeight(22)
        self.flip_combo.addItem("水平", "horizontal")
        self.flip_combo.addItem("垂直", "vertical")
        layout.addRow("方向:", self.flip_combo)

        return widget

    def _create_sharpen_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.sharpen_slider = QSlider(Qt.Horizontal)
        self.sharpen_slider.setRange(0, 300)
        self.sharpen_slider.setValue(100)
        self.sharpen_label = QLabel("1.0")
        self.sharpen_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.sharpen_slider)
        slider_layout.addWidget(self.sharpen_label)
        layout.addRow("强度:", slider_layout)

        self.sharpen_slider.valueChanged.connect(
            lambda v: self.sharpen_label.setText(f"{v/100:.1f}")
        )

        return widget

    def _create_noise_params(self) -> QWidget:
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)

        self.noise_slider = QSlider(Qt.Horizontal)
        self.noise_slider.setRange(0, 50)
        self.noise_slider.setValue(0)
        self.noise_label = QLabel("0")
        self.noise_label.setFixedWidth(30)

        slider_layout = QHBoxLayout()
        slider_layout.addWidget(self.noise_slider)
        slider_layout.addWidget(self.noise_label)
        layout.addRow("强度:", slider_layout)

        self.noise_slider.valueChanged.connect(lambda v: self.noise_label.setText(str(v)))

        return widget

    def _create_resize_params(self) -> QWidget:
        """创建分辨率调整参数页面"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(8)
        layout.setContentsMargins(10, 10, 10, 10)

        # 宽度输入
        width_layout = QHBoxLayout()
        self.resize_width_spin = QSpinBox()
        self.resize_width_spin.setRange(1, 10000)
        self.resize_width_spin.setValue(1920)
        self.resize_width_spin.setFixedHeight(28)
        self.resize_width_spin.setMinimumWidth(80)
        self.resize_width_spin.setStyleSheet("font-size: 12px; padding: 2px;")
        width_layout.addWidget(self.resize_width_spin)
        width_layout.addWidget(QLabel("px"))
        width_layout.addStretch()
        layout.addRow("宽度:", width_layout)

        # 高度输入
        height_layout = QHBoxLayout()
        self.resize_height_spin = QSpinBox()
        self.resize_height_spin.setRange(1, 10000)
        self.resize_height_spin.setValue(1080)
        self.resize_height_spin.setFixedHeight(28)
        self.resize_height_spin.setMinimumWidth(80)
        self.resize_height_spin.setStyleSheet("font-size: 12px; padding: 2px;")
        height_layout.addWidget(self.resize_height_spin)
        height_layout.addWidget(QLabel("px"))
        height_layout.addStretch()
        layout.addRow("高度:", height_layout)

        # 保持纵横比
        self.keep_aspect_check = QCheckBox("保持纵横比")
        self.keep_aspect_check.setChecked(True)
        self.keep_aspect_check.setStyleSheet("font-size: 11px;")
        layout.addRow("", self.keep_aspect_check)

        # 常用分辨率预设
        preset_layout = QHBoxLayout()
        self.resize_preset_combo = QComboBox()
        self.resize_preset_combo.setFixedHeight(26)
        self.resize_preset_combo.addItem("自定义", None)
        self.resize_preset_combo.addItem("4K (3840x2160)", (3840, 2160))
        self.resize_preset_combo.addItem("2K (2560x1440)", (2560, 1440))
        self.resize_preset_combo.addItem("1080p (1920x1080)", (1920, 1080))
        self.resize_preset_combo.addItem("720p (1280x720)", (1280, 720))
        self.resize_preset_combo.addItem("480p (854x480)", (854, 480))
        self.resize_preset_combo.addItem("360p (640x360)", (640, 360))
        self.resize_preset_combo.currentIndexChanged.connect(self._on_resize_preset_changed)
        preset_layout.addWidget(self.resize_preset_combo)
        layout.addRow("预设:", preset_layout)

        # 插值算法选择
        self.interpolation_combo = QComboBox()
        self.interpolation_combo.setFixedHeight(26)
        self.interpolation_combo.addItem("双线性插值 (推荐)", "bilinear")
        self.interpolation_combo.addItem("最近邻插值", "nearest")
        self.interpolation_combo.addItem("双三次插值", "bicubic")
        self.interpolation_combo.addItem("Lanczos插值", "lanczos")
        layout.addRow("算法:", self.interpolation_combo)

        return widget

    def _on_resize_preset_changed(self, index: int):
        """分辨率预设改变时更新宽高"""
        preset_data = self.resize_preset_combo.currentData()
        if preset_data:
            width, height = preset_data
            self.resize_width_spin.setValue(width)
            self.resize_height_spin.setValue(height)

    def _create_format_params(self) -> QWidget:
        """创建格式转换参数页面"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(6)
        layout.setContentsMargins(8, 8, 8, 8)

        # 格式选择
        self.format_combo = QComboBox()
        self.format_combo.setFixedHeight(22)
        self.format_combo.addItem("JPEG", "jpeg")
        self.format_combo.addItem("PNG", "png")
        self.format_combo.addItem("WebP", "webp")
        self.format_combo.addItem("TIFF", "tiff")
        self.format_combo.addItem("BMP", "bmp")
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        layout.addRow("目标格式:", self.format_combo)

        # 质量滑块（用于有损格式）
        quality_layout = QHBoxLayout()
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setValue(95)
        self.quality_label = QLabel("95%")
        self.quality_label.setFixedWidth(40)
        quality_layout.addWidget(self.quality_slider)
        quality_layout.addWidget(self.quality_label)
        layout.addRow("质量:", quality_layout)

        self.quality_slider.valueChanged.connect(lambda v: self.quality_label.setText(f"{v}%"))

        # PNG透明度选项
        self.png_alpha_check = QCheckBox("保留透明度")
        self.png_alpha_check.setChecked(True)
        self.png_alpha_check.setStyleSheet("font-size: 10px;")
        self.png_alpha_check.setVisible(False)  # 默认隐藏
        layout.addRow("", self.png_alpha_check)

        # 压缩级别（用于支持压缩的格式）
        compress_layout = QHBoxLayout()
        self.compress_slider = QSlider(Qt.Horizontal)
        self.compress_slider.setRange(0, 9)
        self.compress_slider.setValue(6)
        self.compress_label = QLabel("6")
        self.compress_label.setFixedWidth(20)
        compress_layout.addWidget(self.compress_slider)
        compress_layout.addWidget(self.compress_label)
        layout.addRow("压缩级别:", compress_layout)

        self.compress_slider.valueChanged.connect(lambda v: self.compress_label.setText(str(v)))

        return widget

    def _on_format_changed(self, index: int):
        """格式改变时更新UI显示"""
        format_type = self.format_combo.currentData()

        # 质量滑块仅对有损格式显示
        is_lossy = format_type in ["jpeg", "webp"]
        self.quality_slider.setEnabled(is_lossy)
        self.quality_label.setEnabled(is_lossy)

        # PNG透明度选项
        self.png_alpha_check.setVisible(format_type == "png")

        # 压缩级别仅对支持压缩的格式显示
        supports_compression = format_type in ["png", "tiff"]
        self.compress_slider.setEnabled(supports_compression)
        self.compress_label.setEnabled(supports_compression)

    def _create_bottom_buttons(self, parent_layout):
        """创建底部按钮 - 紧凑布局"""
        button_layout = QHBoxLayout()
        button_layout.setSpacing(6)

        # 左侧按钮组
        left_group = QHBoxLayout()
        left_group.setSpacing(4)

        self.select_images_btn = QPushButton("📁 选择")
        self.select_images_btn.setFixedHeight(28)
        self.select_images_btn.setStyleSheet("font-size: 10px;")
        self.select_images_btn.clicked.connect(self._select_images)
        left_group.addWidget(self.select_images_btn)

        self.clear_btn = QPushButton("🗑️ 清空")
        self.clear_btn.setFixedHeight(28)
        self.clear_btn.setStyleSheet("font-size: 10px;")
        self.clear_btn.clicked.connect(self._clear_images)
        left_group.addWidget(self.clear_btn)

        button_layout.addLayout(left_group)
        button_layout.addStretch()

        # 状态标签
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("color: #888888; font-size: 10px;")
        button_layout.addWidget(self.status_label)

        button_layout.addStretch()

        # 右侧按钮组
        right_group = QHBoxLayout()
        right_group.setSpacing(4)

        self.reset_btn = QPushButton("⟲ 重置")
        self.reset_btn.setFixedHeight(28)
        self.reset_btn.setStyleSheet("font-size: 10px;")
        self.reset_btn.clicked.connect(self._reset_params)
        right_group.addWidget(self.reset_btn)

        self.apply_btn = QPushButton("✓ 应用")
        self.apply_btn.setFixedHeight(28)
        self.apply_btn.setMinimumWidth(70)
        self.apply_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                font-size: 10px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:disabled { background-color: #757575; }
        """)
        self.apply_btn.clicked.connect(self._apply_and_save)
        right_group.addWidget(self.apply_btn)

        self.batch_process_btn = QPushButton("⚡ 批量")
        self.batch_process_btn.setFixedHeight(28)
        self.batch_process_btn.setMinimumWidth(70)
        self.batch_process_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                font-size: 10px;
            }
            QPushButton:hover { background-color: #1976d2; }
            QPushButton:disabled { background-color: #757575; }
        """)
        self.batch_process_btn.clicked.connect(self._batch_process)
        right_group.addWidget(self.batch_process_btn)

        self.close_btn = QPushButton("关闭")
        self.close_btn.setFixedHeight(28)
        self.close_btn.setStyleSheet("font-size: 10px;")
        self.close_btn.clicked.connect(self.reject)
        right_group.addWidget(self.close_btn)

        button_layout.addLayout(right_group)

        parent_layout.addLayout(button_layout)

    # ==================== 步骤管理 ====================

    def _on_type_changed(self, index: int):
        """处理类型改变时切换参数面板"""
        type_data = self.type_combo.currentData()
        type_map = {
            "filter": 0,
            "binarization": 1,
            "brightness": 2,
            "contrast": 3,
            "saturation": 4,
            "blur": 5,
            "crop": 6,
            "rotate": 7,
            "flip": 8,
            "sharpen": 9,
            "noise": 10,
            "resize": 11,
            "format": 12
        }
        page_index = type_map.get(type_data, 0)
        self.params_stack.setCurrentIndex(page_index)

    def _add_step(self):
        """添加预处理步骤"""
        type_data = self.type_combo.currentData()
        type_map = {
            "filter": PreprocessingType.FILTER,
            "binarization": PreprocessingType.BINARIZATION,
            "brightness": PreprocessingType.BRIGHTNESS,
            "contrast": PreprocessingType.CONTRAST,
            "saturation": PreprocessingType.SATURATION,
            "blur": PreprocessingType.BLUR,
            "crop": PreprocessingType.CROP,
            "rotate": PreprocessingType.ROTATE,
            "flip": PreprocessingType.FLIP,
            "sharpen": PreprocessingType.SHARPEN,
            "noise": PreprocessingType.NOISE,
            "resize": PreprocessingType.RESIZE,
            "format": PreprocessingType.FORMAT
        }

        ptype = type_map.get(type_data, PreprocessingType.FILTER)

        # 获取当前参数
        params = self._get_current_params(ptype)

        step = PreprocessingStep(ptype=ptype, params=params, enabled=True)
        self.steps.append(step)
        self._update_steps_list()

    def _get_current_params(self, ptype: PreprocessingType) -> Dict[str, Any]:
        """获取当前参数设置"""
        if ptype == PreprocessingType.FILTER:
            return {'filter_type': self.filter_combo.currentData()}
        elif ptype == PreprocessingType.BINARIZATION:
            return {'threshold': self.threshold_slider.value()}
        elif ptype == PreprocessingType.BRIGHTNESS:
            return {'brightness': self.brightness_slider.value() / 100.0}
        elif ptype == PreprocessingType.CONTRAST:
            return {'contrast': self.contrast_slider.value() / 100.0}
        elif ptype == PreprocessingType.SATURATION:
            return {'saturation': self.saturation_slider.value() / 100.0}
        elif ptype == PreprocessingType.BLUR:
            return {'blur_radius': self.blur_slider.value()}
        elif ptype == PreprocessingType.CROP:
            return {
                'crop_left': self.crop_left_spin.value(),
                'crop_top': self.crop_top_spin.value(),
                'crop_right': self.crop_right_spin.value(),
                'crop_bottom': self.crop_bottom_spin.value()
            }
        elif ptype == PreprocessingType.ROTATE:
            return {'rotate_angle': self.rotate_slider.value()}
        elif ptype == PreprocessingType.FLIP:
            return {'flip_type': self.flip_combo.currentData()}
        elif ptype == PreprocessingType.SHARPEN:
            return {'sharpen_amount': self.sharpen_slider.value() / 100.0}
        elif ptype == PreprocessingType.NOISE:
            return {'noise_amount': self.noise_slider.value()}
        elif ptype == PreprocessingType.RESIZE:
            return {
                'width': self.resize_width_spin.value(),
                'height': self.resize_height_spin.value(),
                'keep_aspect': self.keep_aspect_check.isChecked(),
                'interpolation': self.interpolation_combo.currentData()
            }
        elif ptype == PreprocessingType.FORMAT:
            return {
                'format': self.format_combo.currentData(),
                'quality': self.quality_slider.value(),
                'keep_alpha': self.png_alpha_check.isChecked(),
                'compress_level': self.compress_slider.value()
            }
        return {}

    def _remove_step(self):
        """删除选中的步骤"""
        current_row = self.steps_list.currentRow()
        if current_row >= 0 and current_row < len(self.steps):
            self.steps.pop(current_row)
            self._update_steps_list()

    def _move_step_up(self):
        """上移步骤"""
        current_row = self.steps_list.currentRow()
        if current_row > 0:
            self.steps[current_row], self.steps[current_row - 1] = \
                self.steps[current_row - 1], self.steps[current_row]
            self._update_steps_list()
            self.steps_list.setCurrentRow(current_row - 1)

    def _move_step_down(self):
        """下移步骤"""
        current_row = self.steps_list.currentRow()
        if current_row < len(self.steps) - 1:
            self.steps[current_row], self.steps[current_row + 1] = \
                self.steps[current_row + 1], self.steps[current_row]
            self._update_steps_list()
            self.steps_list.setCurrentRow(current_row + 1)

    def _update_steps_list(self):
        """更新步骤列表显示 - 包含参数信息"""
        self.steps_list.clear()
        for i, step in enumerate(self.steps):
            type_names = {
                PreprocessingType.FILTER: "滤镜",
                PreprocessingType.BINARIZATION: "二值化",
                PreprocessingType.BRIGHTNESS: "亮度",
                PreprocessingType.CONTRAST: "对比度",
                PreprocessingType.SATURATION: "饱和度",
                PreprocessingType.BLUR: "模糊",
                PreprocessingType.CROP: "裁剪",
                PreprocessingType.ROTATE: "旋转",
                PreprocessingType.FLIP: "镜像",
                PreprocessingType.SHARPEN: "锐化",
                PreprocessingType.NOISE: "噪声",
                PreprocessingType.RESIZE: "分辨率调整",
                PreprocessingType.FORMAT: "格式转换"
            }
            name = type_names.get(step.ptype, "未知")
            status = "✓" if step.enabled else "✗"
            
            # 获取参数描述
            params_desc = self._get_step_params_desc(step)
            
            item_text = f"{i+1}. [{status}] {name} {params_desc}"
            self.steps_list.addItem(item_text)

    def _get_step_params_desc(self, step: PreprocessingStep) -> str:
        """获取步骤参数描述"""
        params = step.params
        ptype = step.ptype
        
        if ptype == PreprocessingType.FILTER:
            filter_names = {
                'grayscale': '灰度',
                'sepia': '复古',
                'invert': '反色',
                'warm': '暖色',
                'cool': '冷色'
            }
            return f"({filter_names.get(params.get('filter_type', ''), params.get('filter_type', ''))})"
        
        elif ptype == PreprocessingType.BINARIZATION:
            return f"(阈值:{params.get('threshold', 128)})"
        
        elif ptype == PreprocessingType.BRIGHTNESS:
            return f"({params.get('brightness', 1.0):.1f}x)"
        
        elif ptype == PreprocessingType.CONTRAST:
            return f"({params.get('contrast', 1.0):.1f}x)"
        
        elif ptype == PreprocessingType.SATURATION:
            return f"({params.get('saturation', 1.0):.1f}x)"
        
        elif ptype == PreprocessingType.BLUR:
            return f"(半径:{params.get('blur_radius', 0)})"
        
        elif ptype == PreprocessingType.CROP:
            left = params.get('crop_left', 0)
            top = params.get('crop_top', 0)
            right = params.get('crop_right', 0)
            bottom = params.get('crop_bottom', 0)
            return f"(L:{left},T:{top},R:{right},B:{bottom})"
        
        elif ptype == PreprocessingType.ROTATE:
            return f"({params.get('rotate_angle', 0)}°)"
        
        elif ptype == PreprocessingType.FLIP:
            flip_type = params.get('flip_type', 'horizontal')
            return "(水平)" if flip_type == 'horizontal' else "(垂直)"
        
        elif ptype == PreprocessingType.SHARPEN:
            return f"({params.get('sharpen_amount', 1.0):.1f}x)"
        
        elif ptype == PreprocessingType.NOISE:
            return f"(强度:{params.get('noise_amount', 0)})"

        elif ptype == PreprocessingType.RESIZE:
            width = params.get('width', 1920)
            height = params.get('height', 1080)
            return f"({width}x{height})"

        elif ptype == PreprocessingType.FORMAT:
            format_type = params.get('format', 'jpeg').upper()
            quality = params.get('quality', 95)
            return f"({format_type}, Q:{quality}%)"

        return ""

    # ==================== 视图同步 ====================

    def _on_original_zoom_changed(self, zoom: float):
        """原始视图缩放改变"""
        if self.sync_zoom_checkbox.isChecked():
            self.processed_view.set_zoom(zoom)

    def _on_original_scroll_changed(self, h_value: int, v_value: int):
        """原始视图滚动改变"""
        if self.sync_zoom_checkbox.isChecked():
            self.processed_view.set_scroll_values(h_value, v_value)

    def _on_processed_zoom_changed(self, zoom: float):
        """处理后视图缩放改变"""
        if self.sync_zoom_checkbox.isChecked():
            self.original_view.set_zoom(zoom)

    def _on_processed_scroll_changed(self, h_value: int, v_value: int):
        """处理后视图滚动改变"""
        if self.sync_zoom_checkbox.isChecked():
            self.original_view.set_scroll_values(h_value, v_value)

    def _reset_views(self):
        """重置视图"""
        self.original_view.reset_view()
        self.processed_view.reset_view()

    # ==================== 图像加载和处理 ====================

    def _load_image_list(self):
        """加载图像列表"""
        self.image_list.clear()
        for path in self.image_paths:
            item = QListWidgetItem()
            item.setText(Path(path).name)
            item.setToolTip(path)
            item.setData(Qt.UserRole, path)
            self.image_list.addItem(item)
        self.stats_label.setText(f"共 {len(self.image_paths)} 张")

    def _load_preview_image(self, image_path: str):
        """加载预览图像"""
        self.current_image_path = image_path
        self.current_image = QImage(image_path)

        if self.current_image.isNull():
            QMessageBox.warning(self, "错误", f"无法加载图像: {image_path}")
            return

        # 更新原始视图
        self.original_view._scene.clear()
        pixmap = QPixmap.fromImage(self.current_image)
        self.original_view._scene.addPixmap(pixmap)
        self.original_view._scene.setSceneRect(pixmap.rect())
        self.original_view.fitInView(self.original_view._scene.sceneRect(), Qt.KeepAspectRatio)

        # 清除处理结果
        self.processed_view._scene.clear()
        self.processed_image = None

    def _preview_processing(self):
        """预览处理效果"""
        if self.current_image is None or self.current_image_path is None:
            QMessageBox.warning(self, "提示", "请先选择图像")
            return

        if not self.steps:
            QMessageBox.information(self, "提示", "请先添加处理步骤")
            return

        # 停止之前的线程
        if self.process_thread and self.process_thread.isRunning():
            self.process_thread.wait(100)

        # 更新参数
        self.params.steps = self.steps

        # 禁用按钮
        self.preview_btn.setEnabled(False)
        self.status_label.setText("处理中...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        # 创建处理线程
        self.process_thread = ImageProcessThread(self.current_image_path, self.params, self)
        self.process_thread.finished_signal.connect(self._on_preview_finished)
        self.process_thread.error.connect(self._on_preview_error)
        self.process_thread.start()

    def _on_preview_finished(self, processed_image: QImage):
        """预览完成"""
        self.processed_image = processed_image

        # 保存当前缩放级别
        original_zoom = self.original_view.get_zoom()

        # 更新视图
        self.processed_view._scene.clear()
        pixmap = QPixmap.fromImage(processed_image)
        self.processed_view._scene.addPixmap(pixmap)
        self.processed_view._scene.setSceneRect(pixmap.rect())

        # 应用与原始视图相同的缩放级别
        if self.sync_zoom_checkbox.isChecked():
            self.processed_view.set_zoom(original_zoom)
        else:
            self.processed_view.fitInView(self.processed_view._scene.sceneRect(), Qt.KeepAspectRatio)

        # 恢复UI
        self.preview_btn.setEnabled(True)
        self.status_label.setText("预览完成")
        self.progress_bar.setVisible(False)

    def _on_preview_error(self, error_msg: str):
        """预览错误"""
        self.preview_btn.setEnabled(True)
        self.status_label.setText("处理失败")
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "错误", f"图像处理失败: {error_msg}")

    def _apply_and_save(self):
        """应用并保存"""
        if self.current_image is None or self.current_image_path is None:
            QMessageBox.warning(self, "提示", "请先选择图像")
            return

        if not self.steps:
            QMessageBox.information(self, "提示", "请先添加处理步骤")
            return

        # 如果没有数据集路径，让用户选择保存位置
        save_path = self._get_save_path()
        if not save_path:
            return

        # 如果没有预览，先预览
        if self.processed_image is None:
            self._preview_processing()
            self.process_thread.finished_signal.connect(lambda img: self._do_save_processed(img, save_path))
        else:
            self._do_save_processed(self.processed_image, save_path)

    def _get_save_path(self) -> Optional[str]:
        """获取保存路径 - 如果有数据集路径则使用，否则让用户选择"""
        if self.dataset_path:
            return str(Path(self.dataset_path) / "images")
        
        # 让用户选择保存目录
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择保存目录", "",
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        return dir_path if dir_path else None

    def _do_save_processed(self, processed_image: QImage, save_path: str):
        """保存处理后的图像"""
        try:
            save_dir = Path(save_path)
            save_dir.mkdir(parents=True, exist_ok=True)

            # 检查是否有格式转换步骤
            format_params = None
            for step in self.steps:
                if step.ptype == PreprocessingType.FORMAT and step.enabled:
                    format_params = step.params
                    break

            if format_params:
                # 应用格式转换
                target_format = format_params.get('format', 'jpeg')
                quality = format_params.get('quality', 95)
                keep_alpha = format_params.get('keep_alpha', True)

                # 转换QImage为PIL Image
                from PIL import Image
                import io

                # 保存QImage到内存
                buffer = io.BytesIO()
                processed_image.save(buffer, 'PNG')
                buffer.seek(0)
                pil_img = Image.open(buffer)

                # 处理透明通道
                if target_format == 'jpeg' and pil_img.mode in ('RGBA', 'LA', 'P'):
                    # JPEG不支持透明，需要转换
                    background = Image.new('RGB', pil_img.size, (255, 255, 255))
                    if pil_img.mode == 'P':
                        pil_img = pil_img.convert('RGBA')
                    if pil_img.mode in ('RGBA', 'LA'):
                        background.paste(pil_img, mask=pil_img.split()[-1] if pil_img.mode == 'RGBA' else None)
                        pil_img = background
                elif target_format == 'png' and not keep_alpha and pil_img.mode in ('RGBA', 'LA', 'P'):
                    # 不保留透明度
                    pil_img = pil_img.convert('RGB')

                # 构建目标文件名
                original_name = Path(self.current_image_path).stem
                target_path = save_dir / f"{original_name}.{target_format}"

                # 保存图像
                save_kwargs = {'quality': quality} if target_format in ['jpeg', 'webp'] else {}
                if target_format == 'png':
                    save_kwargs['compress_level'] = format_params.get('compress_level', 6)

                pil_img.save(str(target_path), **save_kwargs)
            else:
                # 无格式转换，保持原格式
                target_path = save_dir / Path(self.current_image_path).name
                processed_image.save(str(target_path), quality=95)

            self.status_label.setText(f"已保存: {target_path.name}")
            QMessageBox.information(self, "成功", f"图像已保存到:\n{target_path}")
            self.images_saved.emit([str(target_path)])

        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

    def _on_image_selected(self):
        """图像被选中"""
        item = self.image_list.currentItem()
        if item:
            path = item.data(Qt.UserRole)
            self._load_preview_image(path)

    def _select_images(self):
        """选择图像"""
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图像文件", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.gif *.webp);;所有文件 (*.*)"
        )
        if files:
            self.image_paths.extend(files)
            self._load_image_list()
            if len(self.image_paths) == len(files):
                self._load_preview_image(files[0])

    def _clear_images(self):
        """清空图像"""
        self.image_paths.clear()
        self._load_image_list()
        self.current_image = None
        self.current_image_path = None
        self.processed_image = None
        self.original_view._scene.clear()
        self.processed_view._scene.clear()

    def _reset_params(self):
        """重置参数"""
        self.steps.clear()
        self._update_steps_list()
        self.processed_image = None
        self.processed_view._scene.clear()

    def _batch_process(self):
        """批量处理"""
        if not self.image_paths:
            QMessageBox.warning(self, "提示", "请先选择图像文件")
            return

        if not self.steps:
            QMessageBox.warning(self, "提示", "请先添加处理步骤")
            return

        # 如果没有数据集路径，让用户选择保存位置
        save_path = self._get_save_path()
        if not save_path:
            return

        reply = QMessageBox.question(
            self, "确认",
            f"将对 {len(self.image_paths)} 张图像应用 {len(self.steps)} 个处理步骤。\n保存到: {save_path}\n是否继续？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        # 禁用按钮
        self.batch_process_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.status_label.setText("批量处理中...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        # 更新参数
        self.params.steps = self.steps

        # 启动批量处理
        output_dir = Path(save_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.batch_thread = BatchProcessingThread(
            self.image_paths, str(output_dir), self.params, self
        )
        self.batch_thread.progress.connect(self.progress_bar.setValue)
        self.batch_thread.completed.connect(lambda count: self._on_batch_completed(count, str(output_dir)))
        self.batch_thread.error.connect(self._on_batch_error)
        self.batch_thread.finished.connect(self._on_batch_finished)
        self.batch_thread.start()

    def _on_batch_completed(self, count: int, output_dir: str):
        """批量处理完成"""
        # 保存输出路径
        self._last_batch_output_dir = output_dir
        
        # 提示是否自动加载处理后的图像
        reply = QMessageBox.question(
            self, "批量处理完成",
            f"批量处理完成！\n成功处理 {count}/{len(self.image_paths)} 张图像\n\n是否在退出后自动加载处理后的图像到导入界面？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes
        )
        
        self._should_load_processed = (reply == QMessageBox.Yes)
        self.processing_completed.emit(output_dir)

    def _on_batch_error(self, error_msg: str):
        """批量处理错误"""
        self.logger.error(error_msg)

    def _on_batch_finished(self):
        """批量处理结束"""
        self.batch_process_btn.setEnabled(True)
        self.apply_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.status_label.setText("批量处理完成")
        self.progress_bar.setVisible(False)

    def closeEvent(self, event):
        """关闭事件"""
        if self.process_thread and self.process_thread.isRunning():
            self.process_thread.wait(500)
        if self.batch_thread and self.batch_thread.isRunning():
            self.batch_thread.wait(500)
        
        # 如果用户选择自动加载处理后的图像，发送信号
        if self._should_load_processed and self._last_batch_output_dir:
            self.load_processed_images.emit(self._last_batch_output_dir)
        
        event.accept()


def open_preprocessing_dialog(image_paths: List[str] = None, dataset_path: str = None, parent=None) -> ImagePreprocessingDialog:
    """打开预处理对话框"""
    dialog = ImagePreprocessingDialog(image_paths, dataset_path, parent)
    return dialog
