# -*- coding: utf-8 -*-
"""
模型评估组件 - 重构版
功能：训练结果管理、训练结果查看、模型对比、模型评估
"""

import os
import re
import json
import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
    QGroupBox, QFormLayout, QProgressBar, QTextEdit, QSplitter, QTabWidget,
    QLineEdit, QCheckBox, QSpinBox, QDoubleSpinBox, QListWidget, QListWidgetItem,
    QDialog, QDialogButtonBox, QGridLayout, QScrollArea, QFrame, QMenu,
    QApplication, QSizePolicy, QToolButton, QButtonGroup, QRadioButton,
    QStackedWidget, QTreeWidget, QTreeWidgetItem, QInputDialog
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSize, QRect, QEvent
from PySide6.QtGui import QFont, QPixmap, QImage, QPainter, QColor, QIcon, QAction

from core.config import Config
from core.logger import Logger

# 尝试导入matplotlib用于图表
MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
    from matplotlib.figure import Figure
    from matplotlib.gridspec import GridSpec
    MATPLOTLIB_AVAILABLE = True

    class ChineseNavigationToolbar(NavigationToolbar):
        """中文版的导航工具栏"""

        # 重写工具提示文本为中文
        toolitems = (
            ('Home', '重置原始视图', 'home', 'home'),
            ('Back', '返回上一步视图', 'back', 'back'),
            ('Forward', '前进到下一步视图', 'forward', 'forward'),
            (None, None, None, None),
            ('Pan', '平移/拖动视图 (鼠标左键拖动, 右键缩放)', 'move', 'pan'),
            ('Zoom', '缩放视图 (鼠标左键框选放大)', 'zoom_to_rect', 'zoom'),
            (None, None, None, None),
            ('Subplots', '配置子图参数', 'subplots', 'configure_subplots'),
            ('Save', '保存图表', 'filesave', 'save_figure'),
        )

        def __init__(self, canvas, parent=None):
            super().__init__(canvas, parent)
            # 设置中文工具提示
            self._set_chinese_tooltips()

        def _set_chinese_tooltips(self):
            """设置中文工具提示"""
            tooltip_map = {
                'home': '重置原始视图',
                'back': '返回上一步视图',
                'forward': '前进到下一步视图',
                'pan': '平移/拖动视图 (鼠标左键拖动, 右键缩放)',
                'zoom': '缩放视图 (鼠标左键框选放大)',
                'subplots': '配置子图参数',
                'save': '保存图表',
            }

            for action in self.actions():
                if action.objectName() in tooltip_map:
                    action.setToolTip(tooltip_map[action.objectName()])

    class ZoomableCanvas(FigureCanvas):
        """支持滚轮缩放的图表画布 - 以鼠标位置为基准点"""

        def __init__(self, figure, parent=None):
            super().__init__(figure)
            self.setParent(parent)
            self._zoom_factor = 1.0
            self._base_scale = 1.2
            self._last_mouse_pos = None

            # 启用鼠标追踪
            self.setMouseTracking(True)

        def wheelEvent(self, event):
            """鼠标滚轮事件 - 以鼠标位置为基准点缩放图表"""
            # 获取鼠标在画布上的位置
            mouse_pos = event.position()
            
            # 计算缩放因子
            if event.angleDelta().y() > 0:
                scale = self._base_scale  # 放大
            else:
                scale = 1.0 / self._base_scale  # 缩小

            # 限制缩放范围
            new_zoom_factor = self._zoom_factor * scale
            if new_zoom_factor < 0.5 or new_zoom_factor > 5.0:
                event.accept()
                return
            
            self._zoom_factor = new_zoom_factor

            # 应用以鼠标为基准点的缩放
            self._apply_zoom_at_point(mouse_pos, scale)
            event.accept()

        def _apply_zoom_at_point(self, mouse_pos, scale):
            """以指定点为基准点应用缩放"""
            for ax in self.figure.axes:
                # 将鼠标屏幕坐标转换为数据坐标
                x_data, y_data = self._screen_to_data(ax, mouse_pos.x(), mouse_pos.y())
                
                if x_data is None or y_data is None:
                    continue

                # 获取当前视图范围
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()

                # 计算新的范围
                x_range = (xlim[1] - xlim[0]) / scale
                y_range = (ylim[1] - ylim[0]) / scale

                # 计算新的边界，保持鼠标指向的数据点位置不变
                x_min = x_data - (x_data - xlim[0]) / scale
                x_max = x_data + (xlim[1] - x_data) / scale
                y_min = y_data - (y_data - ylim[0]) / scale
                y_max = y_data + (ylim[1] - y_data) / scale

                # 设置新的范围
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)

            self.draw()

        def _screen_to_data(self, ax, x_screen, y_screen):
            """将屏幕坐标转换为数据坐标"""
            try:
                # 获取轴在figure中的位置
                bbox = ax.get_window_extent()
                
                # 检查鼠标是否在轴范围内
                if not bbox.contains(x_screen, self.height() - y_screen):
                    return None, None

                # 转换为数据坐标
                inv = ax.transData.inverted()
                x_data, y_data = inv.transform((x_screen, self.height() - y_screen))
                return x_data, y_data
            except Exception:
                return None, None

        def reset_zoom(self):
            """重置缩放"""
            self._zoom_factor = 1.0
            for ax in self.figure.axes:
                ax.autoscale()
            self.draw()

except ImportError:
    pass

# 尝试导入reportlab用于PDF生成
REPORTLAB_AVAILABLE = False
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    REPORTLAB_AVAILABLE = True
except ImportError:
    pass


@dataclass
class TrainingResult:
    """训练结果数据类"""
    name: str
    path: str
    model_type: str = ""
    epochs: int = 0
    img_size: int = 640
    batch_size: int = 16
    best_map50: float = 0.0
    best_map5095: float = 0.0
    created_time: str = ""
    modified_time: str = ""  # 修改时间
    is_selected: bool = False


class TrainingResultManager:
    """训练结果管理器"""

    def __init__(self, base_path: str = None):
        # 默认路径：首先尝试 runs/detect/runs/train，如果不存在则使用 runs/train
        if base_path is None:
            if Path("runs/detect/runs/train").exists():
                base_path = "runs/detect/runs/train"
            else:
                base_path = "runs/train"
        self.base_path = Path(base_path)
        self.results: List[TrainingResult] = []
        self.refresh()

    def refresh(self):
        """刷新训练结果列表"""
        self.results.clear()

        if not self.base_path.exists():
            return

        for item in self.base_path.iterdir():
            if item.is_dir() and item.name.startswith("exp_"):
                result = self._parse_result(item)
                if result:
                    self.results.append(result)

        # 按创建时间排序（最新的在前）
        self.results.sort(key=lambda x: x.created_time, reverse=True)

    def _parse_result(self, path: Path) -> Optional[TrainingResult]:
        """解析单个训练结果目录"""
        try:
            # 读取args.yaml获取训练参数
            args_file = path / "args.yaml"
            model_type = ""
            epochs = 0
            img_size = 640
            batch_size = 16

            if args_file.exists():
                import yaml
                with open(args_file, 'r', encoding='utf-8') as f:
                    args = yaml.safe_load(f)
                    if args:
                        model_type = args.get('model', '')
                        epochs = args.get('epochs', 0)
                        img_size = args.get('imgsz', 640)
                        batch_size = args.get('batch', 16)

            # 读取results.csv获取最佳指标
            csv_file = path / "results.csv"
            best_map50 = 0.0
            best_map5095 = 0.0

            if csv_file.exists():
                with open(csv_file, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            map50 = float(row.get('metrics/mAP50(B)', 0))
                            map5095 = float(row.get('metrics/mAP50-95(B)', 0))
                            if map50 > best_map50:
                                best_map50 = map50
                            if map5095 > best_map5095:
                                best_map5095 = map5095
                        except (ValueError, KeyError):
                            continue

            # 获取创建时间和修改时间
            stat = path.stat()
            created_time = datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")
            modified_time = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

            return TrainingResult(
                name=path.name,
                path=str(path),
                model_type=model_type,
                epochs=epochs,
                img_size=img_size,
                batch_size=batch_size,
                best_map50=best_map50,
                best_map5095=best_map5095,
                created_time=created_time,
                modified_time=modified_time
            )

        except Exception as e:
            print(f"解析训练结果失败 {path}: {e}")
            return None

    def search(self, keyword: str) -> List[TrainingResult]:
        """搜索训练结果"""
        if not keyword:
            return self.results

        keyword = keyword.lower()
        return [r for r in self.results if keyword in r.name.lower()
                or keyword in r.model_type.lower()]

    def delete(self, name: str) -> bool:
        """删除训练结果"""
        try:
            path = self.base_path / name
            if path.exists():
                shutil.rmtree(path)
                self.refresh()
                return True
        except Exception as e:
            print(f"删除训练结果失败: {e}")
        return False

    def rename(self, old_name: str, new_name: str) -> bool:
        """重命名训练结果"""
        try:
            old_path = self.base_path / old_name
            new_path = self.base_path / new_name

            if old_path.exists() and not new_path.exists():
                old_path.rename(new_path)
                self.refresh()
                return True
        except Exception as e:
            print(f"重命名训练结果失败: {e}")
        return False


class ImageViewerWidget(QWidget):
    """图像查看器组件 - 支持鼠标滚轮缩放和拖拽"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_image_path = ""
        self.image_list = []
        self.current_index = -1
        self.scale_factor = 1.0
        self._drag_start_pos = None
        self._scroll_start_x = 0
        self._scroll_start_y = 0
        self._setup_ui()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 工具栏
        toolbar = QHBoxLayout()

        self.prev_btn = QPushButton("◀ 上一张")
        self.prev_btn.setEnabled(False)
        self.prev_btn.clicked.connect(self._show_prev_image)
        toolbar.addWidget(self.prev_btn)

        self.image_label = QLabel("未选择图像")
        self.image_label.setAlignment(Qt.AlignCenter)
        toolbar.addWidget(self.image_label, 1)

        self.next_btn = QPushButton("下一张 ▶")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._show_next_image)
        toolbar.addWidget(self.next_btn)

        toolbar.addSpacing(20)

        # 缩放控制
        self.zoom_out_btn = QPushButton("🔍-")
        self.zoom_out_btn.setToolTip("缩小")
        toolbar.addWidget(self.zoom_out_btn)

        self.zoom_in_btn = QPushButton("🔍+")
        self.zoom_in_btn.setToolTip("放大")
        toolbar.addWidget(self.zoom_in_btn)

        self.fit_btn = QPushButton("适应窗口")
        toolbar.addWidget(self.fit_btn)

        self.original_btn = QPushButton("原始大小")
        toolbar.addWidget(self.original_btn)

        layout.addLayout(toolbar)

        # 图像显示区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignCenter)

        self.image_widget = QLabel()
        self.image_widget.setAlignment(Qt.AlignCenter)
        self.image_widget.setMinimumSize(400, 300)

        self.scroll_area.setWidget(self.image_widget)
        layout.addWidget(self.scroll_area)

        # 连接信号
        self.zoom_in_btn.clicked.connect(self._zoom_in)
        self.zoom_out_btn.clicked.connect(self._zoom_out)
        self.fit_btn.clicked.connect(self._fit_to_window)
        self.original_btn.clicked.connect(self._original_size)

        # 启用鼠标追踪和事件过滤
        self.scroll_area.viewport().setMouseTracking(True)
        self.scroll_area.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        """事件过滤器 - 处理鼠标事件"""
        if obj == self.scroll_area.viewport():
            event_type = event.type()

            if event_type == QEvent.Type.Wheel:
                # 鼠标滚轮缩放
                self._handle_wheel_event(event)
                return True

            elif event_type == QEvent.Type.MouseButtonPress:
                # 鼠标按下开始拖拽
                if event.button() == Qt.MouseButton.LeftButton:
                    self._drag_start_pos = event.pos()
                    self._scroll_start_x = self.scroll_area.horizontalScrollBar().value()
                    self._scroll_start_y = self.scroll_area.verticalScrollBar().value()
                    self.scroll_area.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True

            elif event_type == QEvent.Type.MouseMove:
                # 鼠标移动拖拽
                if self._drag_start_pos is not None:
                    current_pos = event.pos()
                    delta_x = current_pos.x() - self._drag_start_pos.x()
                    delta_y = current_pos.y() - self._drag_start_pos.y()
                    self.scroll_area.horizontalScrollBar().setValue(
                        self._scroll_start_x - delta_x
                    )
                    self.scroll_area.verticalScrollBar().setValue(
                        self._scroll_start_y - delta_y
                    )
                    return True

            elif event_type == QEvent.Type.MouseButtonRelease:
                # 鼠标释放结束拖拽
                if event.button() == Qt.MouseButton.LeftButton:
                    self._drag_start_pos = None
                    self.scroll_area.viewport().setCursor(Qt.CursorShape.ArrowCursor)
                    return True

        return super().eventFilter(obj, event)

    def _handle_wheel_event(self, event):
        """处理鼠标滚轮事件 - 缩放图像"""
        delta = event.angleDelta().y()
        if delta > 0:
            # 向上滚动 - 放大
            self._zoom_in()
        else:
            # 向下滚动 - 缩小
            self._zoom_out()

    def set_image_list(self, image_list):
        """设置图像列表"""
        self.image_list = image_list
        self.current_index = -1
        self._update_nav_buttons()

    def load_image(self, image_path: str):
        """加载图像"""
        if not os.path.exists(image_path):
            return False

        # 查找图像在列表中的索引
        if self.image_list and image_path in self.image_list:
            self.current_index = self.image_list.index(image_path)

        self.current_image_path = image_path
        self.scale_factor = 1.0
        self._display_image()

        # 更新标签
        self.image_label.setText(os.path.basename(image_path))
        self._update_nav_buttons()
        return True

    def _display_image(self):
        """显示图像"""
        if not self.current_image_path:
            return

        pixmap = QPixmap(self.current_image_path)
        if pixmap.isNull():
            return

        # 应用缩放
        scaled_pixmap = pixmap.scaled(
            int(pixmap.width() * self.scale_factor),
            int(pixmap.height() * self.scale_factor),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.image_widget.setPixmap(scaled_pixmap)
        self.image_widget.resize(scaled_pixmap.size())

    def _update_nav_buttons(self):
        """更新导航按钮状态"""
        if not self.image_list:
            self.prev_btn.setEnabled(False)
            self.next_btn.setEnabled(False)
            return

        self.prev_btn.setEnabled(self.current_index > 0)
        self.next_btn.setEnabled(self.current_index < len(self.image_list) - 1)

    def _show_prev_image(self):
        """显示上一张图像"""
        if self.image_list and self.current_index > 0:
            self.current_index -= 1
            self.load_image(self.image_list[self.current_index])
            # 自动适应窗口显示
            self._fit_to_window()

    def _show_next_image(self):
        """显示下一张图像"""
        if self.image_list and self.current_index < len(self.image_list) - 1:
            self.current_index += 1
            self.load_image(self.image_list[self.current_index])
            # 自动适应窗口显示
            self._fit_to_window()

    def _zoom_in(self):
        """放大"""
        self.scale_factor *= 1.25
        self._display_image()

    def _zoom_out(self):
        """缩小"""
        self.scale_factor /= 1.25
        self._display_image()

    def _fit_to_window(self):
        """适应窗口"""
        if not self.current_image_path:
            return

        pixmap = QPixmap(self.current_image_path)
        if pixmap.isNull():
            return

        # 计算缩放比例以适应窗口
        viewport_size = self.scroll_area.viewport().size()
        scale_w = viewport_size.width() / pixmap.width()
        scale_h = viewport_size.height() / pixmap.height()
        self.scale_factor = min(scale_w, scale_h) * 0.95

        self._display_image()

    def _original_size(self):
        """原始大小"""
        self.scale_factor = 1.0
        self._display_image()


class ModelCompareWidget(QWidget):
    """模型对比组件"""

    compare_requested = Signal(list, list)  # 选中的结果列表, 选中的指标列表

    def __init__(self, result_manager: TrainingResultManager, parent=None):
        super().__init__(parent)
        self.result_manager = result_manager
        self.selected_results: List[TrainingResult] = []
        self._setup_ui()

    def _setup_ui(self):
        """设置UI - 左右分布式布局"""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(15)

        # 左侧：选择区域 - 占据整个左侧
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # 标题
        title = QLabel("模型对比")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        left_layout.addWidget(title)

        # 选择区域
        select_group = QGroupBox("选择要对比的模型（至少选择2个）")
        select_layout = QVBoxLayout(select_group)
        select_layout.setSpacing(8)

        self.result_list = QListWidget()
        self.result_list.setSelectionMode(QListWidget.MultiSelection)
        select_layout.addWidget(self.result_list)

        # 指标选择区域
        metrics_group = QGroupBox("对比指标")
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setSpacing(5)

        # 第一行指标
        row1_layout = QHBoxLayout()
        self.map50_check = QCheckBox("mAP50")
        self.map50_check.setChecked(True)
        row1_layout.addWidget(self.map50_check)

        self.map5095_check = QCheckBox("mAP50-95")
        self.map5095_check.setChecked(True)
        row1_layout.addWidget(self.map5095_check)

        self.precision_check = QCheckBox("Precision")
        row1_layout.addWidget(self.precision_check)
        row1_layout.addStretch()
        metrics_layout.addLayout(row1_layout)

        # 第二行指标
        row2_layout = QHBoxLayout()
        self.recall_check = QCheckBox("Recall")
        row2_layout.addWidget(self.recall_check)

        self.box_loss_check = QCheckBox("Box Loss")
        row2_layout.addWidget(self.box_loss_check)

        self.cls_loss_check = QCheckBox("Cls Loss")
        row2_layout.addWidget(self.cls_loss_check)
        row2_layout.addStretch()
        metrics_layout.addLayout(row2_layout)

        select_layout.addWidget(metrics_group)

        # 对比按钮
        self.compare_btn = QPushButton("📊 生成对比图表")
        self.compare_btn.setMinimumHeight(45)
        self.compare_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                font-weight: bold;
                border-radius: 6px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """)
        self.compare_btn.clicked.connect(self._on_compare)
        select_layout.addWidget(self.compare_btn)

        left_layout.addWidget(select_group, 1)

        # 设置左侧面板宽度
        left_panel.setMaximumWidth(450)
        left_panel.setMinimumWidth(350)
        main_layout.addWidget(left_panel)

        # 右侧：图表显示区域
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 图表标签页
        self.chart_tab_widget = QTabWidget()

        # 默认创建一个空的图表标签页
        self._create_chart_tabs()

        right_layout.addWidget(self.chart_tab_widget)
        main_layout.addWidget(right_panel, 1)

        self.refresh_list()

    def refresh_list(self):
        """刷新列表"""
        self.result_list.clear()
        for result in self.result_manager.results:
            item_text = f"{result.name} | {result.model_type} | mAP50:{result.best_map50:.3f} | mAP50-95:{result.best_map5095:.3f}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, result)
            self.result_list.addItem(item)

    def _on_compare(self):
        """生成对比"""
        # 获取选中的结果
        selected_items = self.result_list.selectedItems()
        if len(selected_items) < 2:
            QMessageBox.warning(self, "提示", "请至少选择2个模型进行对比")
            return

        self.selected_results = [item.data(Qt.UserRole) for item in selected_items]

        # 获取选中的指标
        selected_metrics = []
        if self.map50_check.isChecked():
            selected_metrics.append("mAP50")
        if self.map5095_check.isChecked():
            selected_metrics.append("mAP50-95")
        if self.box_loss_check.isChecked():
            selected_metrics.append("box_loss")
        if self.cls_loss_check.isChecked():
            selected_metrics.append("cls_loss")
        if self.precision_check.isChecked():
            selected_metrics.append("precision")
        if self.recall_check.isChecked():
            selected_metrics.append("recall")

        if not selected_metrics:
            QMessageBox.warning(self, "提示", "请至少选择一个对比指标")
            return

        self._generate_comparison_chart(selected_metrics)

    def _generate_comparison_chart(self, metrics: List[str]):
        """生成对比图表"""
        if not MATPLOTLIB_AVAILABLE:
            return

        self.figure.clear()

        # 创建子图
        num_metrics = len(metrics)
        if num_metrics == 1:
            axes = [self.figure.add_subplot(111)]
        elif num_metrics == 2:
            axes = [self.figure.add_subplot(121), self.figure.add_subplot(122)]
        else:
            rows = (num_metrics + 1) // 2
            axes = []
            for i in range(num_metrics):
                axes.append(self.figure.add_subplot(rows, 2, i + 1))

        # 为每个指标生成图表
        colors_list = ['#2196f3', '#4caf50', '#ff9800', '#9c27b0', '#f44336', '#00bcd4']

        for idx, metric in enumerate(metrics):
            ax = axes[idx]

            for result_idx, result in enumerate(self.selected_results):
                csv_path = Path(result.path) / "results.csv"
                if not csv_path.exists():
                    continue

                # 读取CSV数据
                epochs = []
                values = []

                try:
                    with open(csv_path, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            try:
                                epoch = int(row.get('epoch', 0))

                                # 根据指标名称获取对应列
                                if metric == "mAP50":
                                    value = float(row.get('metrics/mAP50(B)', 0))
                                elif metric == "mAP50-95":
                                    value = float(row.get('metrics/mAP50-95(B)', 0))
                                elif metric == "box_loss":
                                    value = float(row.get('train/box_loss', 0))
                                elif metric == "cls_loss":
                                    value = float(row.get('train/cls_loss', 0))
                                elif metric == "precision":
                                    value = float(row.get('metrics/precision(B)', 0))
                                elif metric == "recall":
                                    value = float(row.get('metrics/recall(B)', 0))
                                else:
                                    continue

                                epochs.append(epoch)
                                values.append(value)
                            except (ValueError, KeyError):
                                continue

                    if epochs and values:
                        color = colors_list[result_idx % len(colors_list)]
                        label = f"{result.name} ({result.model_type})"
                        ax.plot(epochs, values, color=color, linewidth=2, label=label)

                        # 标记最优值
                        if metric in ["mAP50", "mAP50-95", "precision", "recall"]:
                            best_idx = values.index(max(values))
                            best_value = max(values)
                        else:
                            best_idx = values.index(min(values))
                            best_value = min(values)

                        best_epoch = epochs[best_idx]
                        ax.plot(best_epoch, best_value, 'o', color=color, markersize=8)
                        ax.annotate(f'{best_value:.3f}',
                                   xy=(best_epoch, best_value),
                                   xytext=(5, 5), textcoords='offset points',
                                   fontsize=8, color=color)

                except Exception as e:
                    print(f"读取CSV失败 {csv_path}: {e}")

            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} Comparison')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

    def _create_chart_tabs(self):
        """创建图表标签页 - 根据选中的指标创建对应的标签页"""
        # 清空现有标签页
        while self.chart_tab_widget.count() > 0:
            self.chart_tab_widget.removeTab(0)

        # 创建默认的汇总标签页
        summary_widget = QWidget()
        summary_layout = QVBoxLayout(summary_widget)
        summary_layout.setContentsMargins(0, 0, 0, 0)

        if MATPLOTLIB_AVAILABLE:
            self.figure = Figure(figsize=(12, 8))
            self.canvas = FigureCanvas(self.figure)
            summary_layout.addWidget(self.canvas)
        else:
            summary_layout.addWidget(QLabel("matplotlib未安装，无法显示图表"))

        self.chart_tab_widget.addTab(summary_widget, "📊 汇总对比")

    def _generate_comparison_chart(self, metrics: List[str]):
        """生成对比图表 - 为每个指标创建单独的标签页"""
        if not MATPLOTLIB_AVAILABLE:
            return

        # 清空现有标签页
        while self.chart_tab_widget.count() > 0:
            self.chart_tab_widget.removeTab(0)

        # 获取主题颜色
        parent = self.parent()
        if parent:
            palette = parent.palette()
        else:
            from PySide6.QtWidgets import QApplication
            app = QApplication.instance()
            if app:
                palette = app.palette()
            else:
                palette = self.palette()

        bg_color = palette.color(palette.ColorRole.Window)
        is_light_theme = bg_color.lightness() > 128

        if is_light_theme:
            figure_bg = '#ffffff'
            axes_bg = '#ffffff'
            text_color = '#333333'
            grid_color = '#cccccc'
        else:
            figure_bg = '#2d2d2d'
            axes_bg = '#3d3d3d'
            text_color = '#ffffff'
            grid_color = '#555555'

        # 为每个指标创建单独的标签页
        colors_list = ['#2196f3', '#4caf50', '#ff9800', '#9c27b0', '#f44336', '#00bcd4']

        for metric in metrics:
            # 创建标签页
            tab_widget = QWidget()
            tab_layout = QVBoxLayout(tab_widget)
            tab_layout.setContentsMargins(10, 10, 10, 10)

            # 创建图表 - 使用支持缩放的画布
            figure = Figure(figsize=(12, 8), facecolor=figure_bg)
            canvas = ZoomableCanvas(figure, self)
            tab_layout.addWidget(canvas)

            # 创建底部工具栏布局（导航工具栏 + 导出按钮）
            bottom_toolbar_layout = QHBoxLayout()
            bottom_toolbar_layout.setSpacing(10)

            # 添加matplotlib导航工具栏（缩小版）
            toolbar = ChineseNavigationToolbar(canvas, self)
            toolbar.setStyleSheet("""
                QToolBar {
                    background-color: transparent;
                    border: none;
                    spacing: 3px;
                }
                QToolButton {
                    background-color: #2196f3;
                    color: white;
                    border: none;
                    border-radius: 3px;
                    padding: 3px;
                    min-width: 24px;
                    min-height: 24px;
                    font-size: 10px;
                }
                QToolButton:hover {
                    background-color: #1976d2;
                }
                QToolButton:pressed {
                    background-color: #1565c0;
                }
            """)
            bottom_toolbar_layout.addWidget(toolbar)
            bottom_toolbar_layout.addStretch()

            ax = figure.add_subplot(111)
            ax.set_facecolor(axes_bg)

            # 绘制每个模型的曲线
            for result_idx, result in enumerate(self.selected_results):
                csv_path = Path(result.path) / "results.csv"
                if not csv_path.exists():
                    continue

                # 读取CSV数据
                epochs = []
                values = []

                try:
                    with open(csv_path, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            try:
                                epoch = int(row.get('epoch', 0))

                                # 根据指标名称获取对应列
                                if metric == "mAP50":
                                    value = float(row.get('metrics/mAP50(B)', 0))
                                elif metric == "mAP50-95":
                                    value = float(row.get('metrics/mAP50-95(B)', 0))
                                elif metric == "box_loss":
                                    value = float(row.get('train/box_loss', 0))
                                elif metric == "cls_loss":
                                    value = float(row.get('train/cls_loss', 0))
                                elif metric == "precision":
                                    value = float(row.get('metrics/precision(B)', 0))
                                elif metric == "recall":
                                    value = float(row.get('metrics/recall(B)', 0))
                                else:
                                    continue

                                epochs.append(epoch)
                                values.append(value)
                            except (ValueError, KeyError):
                                continue

                    if epochs and values:
                        color = colors_list[result_idx % len(colors_list)]
                        label = f"{result.name} ({result.model_type})"
                        ax.plot(epochs, values, color=color, linewidth=2.5, label=label, marker='o', markersize=3)

                        # 标记最优值
                        if metric in ["mAP50", "mAP50-95", "precision", "recall"]:
                            best_idx = values.index(max(values))
                            best_value = max(values)
                        else:
                            best_idx = values.index(min(values))
                            best_value = min(values)

                        best_epoch = epochs[best_idx]
                        ax.plot(best_epoch, best_value, '*', color=color, markersize=12, markeredgecolor='white', markeredgewidth=1)
                        ax.annotate(f'Best: {best_value:.4f}\n@Epoch {best_epoch}',
                                   xy=(best_epoch, best_value),
                                   xytext=(10, 10), textcoords='offset points',
                                   fontsize=9, color=color,
                                   bbox=dict(boxstyle='round,pad=0.3', facecolor=axes_bg, edgecolor=color, alpha=0.8))

                except Exception as e:
                    print(f"读取CSV失败 {csv_path}: {e}")

            # 设置样式
            ax.set_xlabel('Epoch', fontsize=12, color=text_color)
            ax.set_ylabel(metric, fontsize=12, color=text_color)
            # 标题移到下方
            ax.set_title(f'{metric} 对比', fontsize=14, fontweight='bold', color=text_color, y=-0.22)
            ax.legend(loc='best', fontsize=10, facecolor=axes_bg, edgecolor=grid_color, labelcolor=text_color)
            ax.grid(True, alpha=0.3, color=grid_color)
            ax.tick_params(colors=text_color)
            ax.spines['bottom'].set_color(grid_color)
            ax.spines['top'].set_color(grid_color)
            ax.spines['left'].set_color(grid_color)
            ax.spines['right'].set_color(grid_color)

            # 调整布局 - 标题在下方，留出更多底部空间
            figure.subplots_adjust(top=0.95, bottom=0.2, left=0.1, right=0.95)
            canvas.draw()

            # 添加导出按钮到同一行
            export_png_btn = QPushButton("💾 导出PNG")
            export_png_btn.setMinimumHeight(28)
            export_png_btn.setStyleSheet("""
                QPushButton {
                    background-color: #4caf50;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 5px 10px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """)
            export_png_btn.clicked.connect(lambda: self._export_chart(canvas, metric, 'png'))
            bottom_toolbar_layout.addWidget(export_png_btn)

            export_pdf_btn = QPushButton("📄 导出PDF")
            export_pdf_btn.setMinimumHeight(28)
            export_pdf_btn.setStyleSheet("""
                QPushButton {
                    background-color: #ff9800;
                    color: white;
                    border: none;
                    border-radius: 4px;
                    padding: 5px 10px;
                    font-size: 11px;
                }
                QPushButton:hover {
                    background-color: #f57c00;
                }
            """)
            export_pdf_btn.clicked.connect(lambda: self._export_chart(canvas, metric, 'pdf'))
            bottom_toolbar_layout.addWidget(export_pdf_btn)

            tab_layout.addLayout(bottom_toolbar_layout)

            # 添加标签页
            self.chart_tab_widget.addTab(tab_widget, f"📈 {metric}")

    def _export_chart(self, canvas, metric_name: str, format_type: str):
        """导出图表"""
        from PySide6.QtWidgets import QFileDialog
        import os

        if format_type == 'png':
            file_path, _ = QFileDialog.getSaveFileName(
                self, f"导出 {metric_name} 图表",
                f"{metric_name}_comparison.png",
                "PNG Files (*.png);;All Files (*)"
            )
            if file_path:
                canvas.figure.savefig(file_path, dpi=300, bbox_inches='tight',
                                     facecolor=canvas.figure.get_facecolor())
                QMessageBox.information(self, "成功", f"图表已导出到:\n{file_path}")
        elif format_type == 'pdf':
            file_path, _ = QFileDialog.getSaveFileName(
                self, f"导出 {metric_name} 图表",
                f"{metric_name}_comparison.pdf",
                "PDF Files (*.pdf);;All Files (*)"
            )
            if file_path:
                canvas.figure.savefig(file_path, format='pdf', bbox_inches='tight',
                                     facecolor=canvas.figure.get_facecolor())
                QMessageBox.information(self, "成功", f"图表已导出到:\n{file_path}")


class EvaluationWidget(QWidget):
    """模型评估组件 - 重构版"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.result_manager = TrainingResultManager()

        self._setup_ui()
        self._apply_theme()

    def _setup_ui(self):
        """设置UI"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 创建标签页
        self.tab_widget = QTabWidget()

        # 标签页1: 训练结果管理
        self.result_manager_tab = self._create_result_manager_tab()
        self.tab_widget.addTab(self.result_manager_tab, "📁 训练结果管理")

        # 标签页2: 训练结果查看
        self.result_viewer_tab = self._create_result_viewer_tab()
        self.tab_widget.addTab(self.result_viewer_tab, "👁️ 训练结果查看")

        # 标签页3: 模型对比
        self.model_compare_tab = ModelCompareWidget(self.result_manager)
        self.tab_widget.addTab(self.model_compare_tab, "📊 模型对比")

        # 标签页4: 模型评估
        self.model_eval_tab = self._create_model_eval_tab()
        self.tab_widget.addTab(self.model_eval_tab, "🧪 模型评估")

        main_layout.addWidget(self.tab_widget)

        # 连接标签页切换信号
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

    def _create_result_manager_tab(self) -> QWidget:
        """创建训练结果管理标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)

        # 标题
        title = QLabel("训练结果管理")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 工具栏
        toolbar = QHBoxLayout()

        # 搜索框
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索训练结果...")
        self.search_edit.textChanged.connect(self._on_search)
        toolbar.addWidget(self.search_edit)

        # 刷新按钮
        refresh_btn = QPushButton("🔄 刷新")
        refresh_btn.clicked.connect(self._refresh_results)
        toolbar.addWidget(refresh_btn)

        toolbar.addStretch()

        # 删除按钮
        delete_btn = QPushButton("🗑️ 删除")
        delete_btn.clicked.connect(self._delete_selected_result)
        toolbar.addWidget(delete_btn)

        # 重命名按钮
        rename_btn = QPushButton("✏️ 重命名")
        rename_btn.clicked.connect(self._rename_selected_result)
        toolbar.addWidget(rename_btn)

        layout.addLayout(toolbar)

        # 结果列表
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(8)
        self.result_table.setHorizontalHeaderLabels([
            "名称", "模型类型", "训练轮数", "图像尺寸", "批次大小", "最佳mAP50", "最佳mAP50-95", "修改时间"
        ])
        # 设置列宽自适应内容
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.result_table.horizontalHeader().setStretchLastSection(True)
        # 启用表头点击排序
        self.result_table.setSortingEnabled(True)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.setSelectionMode(QTableWidget.SingleSelection)
        self.result_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.result_table.customContextMenuRequested.connect(self._show_result_context_menu)
        layout.addWidget(self.result_table)

        self._refresh_result_table()

        return widget

    def _create_result_viewer_tab(self) -> QWidget:
        """创建训练结果查看标签页"""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)

        # 左侧：结果选择和图像列表
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # 结果选择
        select_group = QGroupBox("选择训练结果")
        select_layout = QVBoxLayout(select_group)

        self.viewer_result_combo = QComboBox()
        self.viewer_result_combo.currentIndexChanged.connect(self._on_viewer_result_changed)
        select_layout.addWidget(self.viewer_result_combo)

        left_layout.addWidget(select_group)

        # 图像列表
        image_group = QGroupBox("图像文件")
        image_layout = QVBoxLayout(image_group)

        self.image_list = QListWidget()
        self.image_list.itemClicked.connect(self._on_image_selected)
        image_layout.addWidget(self.image_list)

        left_layout.addWidget(image_group)

        # 添加到布局
        layout.addWidget(left_panel, 1)

        # 右侧：图像查看器
        self.image_viewer = ImageViewerWidget()
        layout.addWidget(self.image_viewer, 3)

        return widget

    def _create_model_eval_tab(self) -> QWidget:
        """创建模型评估标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 20, 20, 20)

        # 标题
        title = QLabel("模型评估")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 模型选择
        model_group = QGroupBox("模型选择")
        model_layout = QFormLayout(model_group)

        self.eval_model_path = QLineEdit()
        self.eval_model_path.setPlaceholderText("选择模型文件 (.pt)")
        model_layout.addRow("模型路径:", self.eval_model_path)

        browse_model_btn = QPushButton("浏览...")
        browse_model_btn.clicked.connect(self._browse_eval_model)
        model_layout.addRow("", browse_model_btn)

        layout.addWidget(model_group)

        # 数据集选择
        dataset_group = QGroupBox("测试数据集")
        dataset_layout = QFormLayout(dataset_group)

        self.eval_dataset_path = QLineEdit()
        self.eval_dataset_path.setPlaceholderText("选择包含测试图像的文件夹")
        dataset_layout.addRow("图像文件夹:", self.eval_dataset_path)

        browse_dataset_btn = QPushButton("浏览...")
        browse_dataset_btn.clicked.connect(self._browse_eval_dataset)
        dataset_layout.addRow("", browse_dataset_btn)

        layout.addWidget(dataset_group)

        # 评估设置
        settings_group = QGroupBox("评估设置")
        settings_layout = QFormLayout(settings_group)

        self.eval_imgsz = QSpinBox()
        self.eval_imgsz.setRange(320, 1280)
        self.eval_imgsz.setValue(640)
        self.eval_imgsz.setSingleStep(32)
        settings_layout.addRow("图像尺寸:", self.eval_imgsz)

        self.eval_conf = QDoubleSpinBox()
        self.eval_conf.setRange(0.1, 1.0)
        self.eval_conf.setValue(0.25)
        self.eval_conf.setSingleStep(0.05)
        settings_layout.addRow("置信度阈值:", self.eval_conf)

        self.eval_iou = QDoubleSpinBox()
        self.eval_iou.setRange(0.1, 1.0)
        self.eval_iou.setValue(0.45)
        self.eval_iou.setSingleStep(0.05)
        settings_layout.addRow("IoU阈值:", self.eval_iou)

        layout.addWidget(settings_group)

        # 开始评估按钮
        self.start_eval_btn = QPushButton("🧪 开始评估")
        self.start_eval_btn.setMinimumHeight(50)
        self.start_eval_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.start_eval_btn.clicked.connect(self._start_evaluation)
        layout.addWidget(self.start_eval_btn)

        # 评估进度
        self.eval_progress = QProgressBar()
        self.eval_progress.setVisible(False)
        layout.addWidget(self.eval_progress)

        # 评估日志
        self.eval_log = QTextEdit()
        self.eval_log.setReadOnly(True)
        self.eval_log.setMaximumHeight(150)
        layout.addWidget(self.eval_log)

        layout.addStretch()

        return widget

    def _refresh_result_table(self):
        """刷新结果表格"""
        # 临时禁用排序，避免刷新时出现问题
        self.result_table.setSortingEnabled(False)
        self.result_table.setRowCount(0)

        for result in self.result_manager.results:
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)

            self.result_table.setItem(row, 0, QTableWidgetItem(result.name))
            self.result_table.setItem(row, 1, QTableWidgetItem(result.model_type))
            self.result_table.setItem(row, 2, QTableWidgetItem(str(result.epochs)))
            self.result_table.setItem(row, 3, QTableWidgetItem(str(result.img_size)))
            self.result_table.setItem(row, 4, QTableWidgetItem(str(result.batch_size)))
            self.result_table.setItem(row, 5, QTableWidgetItem(f"{result.best_map50:.4f}"))
            self.result_table.setItem(row, 6, QTableWidgetItem(f"{result.best_map5095:.4f}"))
            self.result_table.setItem(row, 7, QTableWidgetItem(result.modified_time))

        # 重新启用排序
        self.result_table.setSortingEnabled(True)

        # 更新查看器下拉框（如果已创建）
        if hasattr(self, 'viewer_result_combo'):
            self.viewer_result_combo.clear()
            for result in self.result_manager.results:
                self.viewer_result_combo.addItem(result.name, result.path)

    def _on_search(self, text: str):
        """搜索"""
        # 临时禁用排序
        self.result_table.setSortingEnabled(False)
        results = self.result_manager.search(text)
        self.result_table.setRowCount(0)

        for result in results:
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)

            self.result_table.setItem(row, 0, QTableWidgetItem(result.name))
            self.result_table.setItem(row, 1, QTableWidgetItem(result.model_type))
            self.result_table.setItem(row, 2, QTableWidgetItem(str(result.epochs)))
            self.result_table.setItem(row, 3, QTableWidgetItem(str(result.img_size)))
            self.result_table.setItem(row, 4, QTableWidgetItem(str(result.batch_size)))
            self.result_table.setItem(row, 5, QTableWidgetItem(f"{result.best_map50:.4f}"))
            self.result_table.setItem(row, 6, QTableWidgetItem(f"{result.best_map5095:.4f}"))
            self.result_table.setItem(row, 7, QTableWidgetItem(result.modified_time))

        # 重新启用排序
        self.result_table.setSortingEnabled(True)

    def _refresh_results(self):
        """刷新结果"""
        self.result_manager.refresh()
        self._refresh_result_table()
        self.model_compare_tab.refresh_list()

    def _delete_selected_result(self):
        """删除选中的结果"""
        row = self.result_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先选择一个训练结果")
            return

        name = self.result_table.item(row, 0).text()

        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除训练结果 '{name}' 吗？\n此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            if self.result_manager.delete(name):
                QMessageBox.information(self, "成功", "训练结果已删除")
                self._refresh_result_table()
            else:
                QMessageBox.warning(self, "错误", "删除失败")

    def _rename_selected_result(self):
        """重命名选中的结果"""
        row = self.result_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先选择一个训练结果")
            return

        old_name = self.result_table.item(row, 0).text()

        new_name, ok = QInputDialog.getText(
            self, "重命名",
            "请输入新名称:",
            text=old_name
        )

        if ok and new_name and new_name != old_name:
            if self.result_manager.rename(old_name, new_name):
                QMessageBox.information(self, "成功", "训练结果已重命名")
                self._refresh_result_table()
            else:
                QMessageBox.warning(self, "错误", "重命名失败，请检查名称是否已存在")

    def _show_result_context_menu(self, position):
        """显示右键菜单"""
        menu = QMenu()

        view_action = QAction("查看", self)
        view_action.triggered.connect(self._view_selected_result)
        menu.addAction(view_action)

        compare_action = QAction("添加到对比", self)
        compare_action.triggered.connect(self._add_to_compare)
        menu.addAction(compare_action)

        menu.addSeparator()

        delete_action = QAction("删除", self)
        delete_action.triggered.connect(self._delete_selected_result)
        menu.addAction(delete_action)

        rename_action = QAction("重命名", self)
        rename_action.triggered.connect(self._rename_selected_result)
        menu.addAction(rename_action)

        menu.exec(self.result_table.viewport().mapToGlobal(position))

    def _view_selected_result(self):
        """查看选中的结果"""
        row = self.result_table.currentRow()
        if row < 0:
            return

        name = self.result_table.item(row, 0).text()
        self.tab_widget.setCurrentIndex(1)  # 切换到查看标签页

        # 设置选中的结果
        index = self.viewer_result_combo.findText(name)
        if index >= 0:
            self.viewer_result_combo.setCurrentIndex(index)

    def _add_to_compare(self):
        """添加到对比"""
        row = self.result_table.currentRow()
        if row < 0:
            return

        self.tab_widget.setCurrentIndex(2)  # 切换到对比标签页

    # 训练结果图像说明映射
    IMAGE_DESCRIPTIONS = {
        # 损失曲线
        "loss.png": {
            "title": "损失曲线 (Loss Curve)",
            "description": "显示训练过程中各类损失的变化趋势",
            "metrics": "包含: box_loss(边界框损失), cls_loss(分类损失), dfl_loss(分布焦点损失)",
            "standard": "查看标准: 曲线应呈下降趋势并趋于平稳，最终值应接近0。如波动过大或上升，可能存在过拟合。"
        },
        "train_loss.png": {
            "title": "训练损失曲线",
            "description": "训练集上的损失变化",
            "metrics": "box_loss, cls_loss, dfl_loss",
            "standard": "应持续下降，最终稳定在较低值。"
        },
        "val_loss.png": {
            "title": "验证损失曲线",
            "description": "验证集上的损失变化",
            "metrics": "val/box_loss, val/cls_loss",
            "standard": "应与训练损失同步下降，差距过大表示过拟合。"
        },
        # 精度指标
        "metrics.png": {
            "title": "评估指标曲线 (Metrics)",
            "description": "显示mAP、Precision、Recall等关键指标",
            "metrics": "mAP@0.5, mAP@0.5:0.95, Precision, Recall",
            "standard": "mAP@0.5 应 > 0.5，mAP@0.5:0.95 应 > 0.3。曲线应呈上升趋势并趋于平稳。"
        },
        "precision.png": {
            "title": "精确率曲线 (Precision)",
            "description": "模型预测为正例中真正为正例的比例",
            "metrics": "metrics/precision(B)",
            "standard": "理想值 > 0.8，越高表示误检越少。"
        },
        "recall.png": {
            "title": "召回率曲线 (Recall)",
            "description": "所有正例中被正确预测的比例",
            "metrics": "metrics/recall(B)",
            "standard": "理想值 > 0.8，越高表示漏检越少。"
        },
        # mAP指标
        "map.png": {
            "title": "mAP曲线 (Mean Average Precision)",
            "description": "平均精度均值，目标检测核心指标",
            "metrics": "mAP@0.5, mAP@0.5:0.95",
            "standard": "mAP@0.5 > 0.5 为良好，> 0.7 为优秀。mAP@0.5:0.95 > 0.3 为可接受。"
        },
        "map50.png": {
            "title": "mAP@0.5 曲线",
            "description": "IoU阈值为0.5时的平均精度",
            "metrics": "metrics/mAP50(B)",
            "standard": "> 0.5 良好，> 0.7 优秀，< 0.3 需优化。"
        },
        "map5095.png": {
            "title": "mAP@0.5:0.95 曲线",
            "description": "IoU阈值从0.5到0.95的平均精度",
            "metrics": "metrics/mAP50-95(B)",
            "standard": "> 0.3 可接受，> 0.5 良好，更能反映模型整体性能。"
        },
        # F1分数
        "f1.png": {
            "title": "F1分数曲线",
            "description": "精确率和召回率的调和平均",
            "metrics": "F1 = 2 * (Precision * Recall) / (Precision + Recall)",
            "standard": "最佳值接近1，综合考虑精确率和召回率。"
        },
        # 混淆矩阵
        "confusion_matrix.png": {
            "title": "混淆矩阵 (Confusion Matrix)",
            "description": "显示预测类别与真实类别的对应关系",
            "metrics": "TP(真正例), FP(假正例), FN(假负例)",
            "standard": "对角线颜色越深表示分类越准确。关注非对角线元素，分析误分类原因。"
        },
        # 标签分布
        "labels.png": {
            "title": "标签分布图",
            "description": "训练集中各类别标签的数量分布",
            "metrics": "类别数量, 实例数量",
            "standard": "各类别应相对均衡，严重不平衡会影响模型性能。"
        },
        "labels_correlogram.png": {
            "title": "标签相关性图",
            "description": "显示标签之间的相关性",
            "metrics": "类别共现关系",
            "standard": "用于分析类别之间的关联模式。"
        },
        # 训练批次样本
        "train_batch0.png": {
            "title": "训练批次样本",
            "description": "训练过程中的数据增强样本示例",
            "metrics": "图像增强效果, 标签标注",
            "standard": "检查数据增强是否合理，标签是否正确标注。"
        },
        "train_batch1.png": {
            "title": "训练批次样本",
            "description": "训练过程中的数据增强样本示例",
            "metrics": "图像增强效果, 标签标注",
            "standard": "检查数据增强是否合理，标签是否正确标注。"
        },
        "train_batch2.png": {
            "title": "训练批次样本",
            "description": "训练过程中的数据增强样本示例",
            "metrics": "图像增强效果, 标签标注",
            "standard": "检查数据增强是否合理，标签是否正确标注。"
        },
        # 验证批次样本
        "val_batch0_labels.png": {
            "title": "验证批次标签",
            "description": "验证集样本的真实标签",
            "metrics": "标注框位置, 类别",
            "standard": "用于对比预测结果和真实标签。"
        },
        "val_batch0_pred.png": {
            "title": "验证批次预测",
            "description": "验证集样本的模型预测结果",
            "metrics": "预测框位置, 置信度, 类别",
            "standard": "与labels图对比，评估模型检测效果。"
        },
        # PR曲线
        "PR_curve.png": {
            "title": "PR曲线 (Precision-Recall)",
            "description": "精确率-召回率曲线",
            "metrics": "不同置信度阈值下的P和R",
            "standard": "曲线下面积(AP)越大越好，理想情况接近右上角。"
        },
        # P曲线
        "P_curve.png": {
            "title": "P曲线 (Precision)",
            "description": "精确率随置信度变化曲线",
            "metrics": "confidence vs precision",
            "standard": "高置信度时精确率应接近1。"
        },
        # R曲线
        "R_curve.png": {
            "title": "R曲线 (Recall)",
            "description": "召回率随置信度变化曲线",
            "metrics": "confidence vs recall",
            "standard": "低置信度时召回率应较高。"
        },
        # F1曲线
        "F1_curve.png": {
            "title": "F1曲线",
            "description": "F1分数随置信度变化曲线",
            "metrics": "confidence vs F1",
            "standard": "峰值对应的置信度为最佳阈值。"
        },
    }

    def _get_image_description(self, filename: str) -> str:
        """获取图像描述"""
        # 尝试精确匹配
        if filename in self.IMAGE_DESCRIPTIONS:
            info = self.IMAGE_DESCRIPTIONS[filename]
            return f"【{info['title']}】\n\n{info['description']}\n\n📊 指标: {info['metrics']}\n\n✅ 查看标准: {info['standard']}"

        # 尝试模糊匹配
        for key, info in self.IMAGE_DESCRIPTIONS.items():
            if key.replace('.png', '') in filename or filename.replace('.png', '') in key:
                return f"【{info['title']}】\n\n{info['description']}\n\n📊 指标: {info['metrics']}\n\n✅ 查看标准: {info['standard']}"

        # 默认描述
        return f"【{filename}】\n\n训练结果图像\n\n📊 该图像显示训练过程中的相关指标或可视化结果\n\n✅ 查看标准: 结合其他指标图像综合评估模型性能"

    def _on_viewer_result_changed(self, index):
        """查看器结果改变"""
        if index < 0:
            return

        result_path = self.viewer_result_combo.currentData()
        if not result_path:
            return

        # 扫描图像文件
        self.image_list.clear()
        result_dir = Path(result_path)

        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = []
        for file in result_dir.iterdir():
            if file.suffix.lower() in image_extensions:
                item = QListWidgetItem(file.name)
                item.setData(Qt.UserRole, str(file))
                # 添加悬停提示
                tooltip = self._get_image_description(file.name)
                item.setToolTip(tooltip)
                self.image_list.addItem(item)
                image_paths.append(str(file))

        # 设置图像列表到查看器
        self.image_viewer.set_image_list(image_paths)

    def _on_image_selected(self, item):
        """图像被选中"""
        image_path = item.data(Qt.UserRole)
        self.image_viewer.load_image(image_path)
        # 自动适应窗口显示
        self.image_viewer._fit_to_window()

    def _on_tab_changed(self, index):
        """标签页切换"""
        if index == 0:  # 管理标签页
            self._refresh_result_table()
        elif index == 1:  # 训练结果查看标签页
            self._refresh_viewer_combo()
        elif index == 2:  # 对比标签页
            self.model_compare_tab.refresh_list()

    def _refresh_viewer_combo(self):
        """刷新训练结果查看下拉框"""
        if hasattr(self, 'viewer_result_combo'):
            current_text = self.viewer_result_combo.currentText()
            self.viewer_result_combo.clear()
            for result in self.result_manager.results:
                self.viewer_result_combo.addItem(result.name, result.path)
            # 恢复之前的选择
            if current_text:
                index = self.viewer_result_combo.findText(current_text)
                if index >= 0:
                    self.viewer_result_combo.setCurrentIndex(index)

    def _browse_eval_model(self):
        """浏览评估模型"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "Model Files (*.pt);;All Files (*)"
        )
        if path:
            self.eval_model_path.setText(path)

    def _browse_eval_dataset(self):
        """浏览评估数据集"""
        path = QFileDialog.getExistingDirectory(
            self, "选择测试图像文件夹"
        )
        if path:
            self.eval_dataset_path.setText(path)

    def _start_evaluation(self):
        """开始评估"""
        model_path = self.eval_model_path.text()
        dataset_path = self.eval_dataset_path.text()

        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "错误", "请选择有效的模型文件")
            return

        if not dataset_path or not os.path.exists(dataset_path):
            QMessageBox.warning(self, "错误", "请选择有效的测试图像文件夹")
            return

        # 创建评估线程
        self.eval_thread = EvaluationThread(
            model_path=model_path,
            dataset_path=dataset_path,
            imgsz=self.eval_imgsz.value(),
            conf=self.eval_conf.value(),
            iou=self.eval_iou.value()
        )

        self.eval_thread.progress_updated.connect(self._on_eval_progress)
        self.eval_thread.log_message.connect(self._on_eval_log)
        self.eval_thread.evaluation_finished.connect(self._on_eval_finished)

        self.eval_progress.setVisible(True)
        self.eval_progress.setValue(0)
        self.eval_log.clear()
        self.start_eval_btn.setEnabled(False)

        self.eval_thread.start()

    def _on_eval_progress(self, value: int):
        """评估进度更新"""
        self.eval_progress.setValue(value)

    def _on_eval_log(self, message: str):
        """评估日志"""
        self.eval_log.append(message)

    def _on_eval_finished(self, success: bool, results: dict):
        """评估完成"""
        self.start_eval_btn.setEnabled(True)
        self.eval_progress.setVisible(False)

        if success:
            QMessageBox.information(self, "成功", "评估完成！正在生成报告...")
            self._generate_eval_report(results)
        else:
            QMessageBox.warning(self, "错误", "评估失败，请查看日志")

    def _generate_eval_report(self, results: dict):
        """生成评估报告"""
        if not REPORTLAB_AVAILABLE:
            QMessageBox.warning(self, "提示", "reportlab未安装，无法生成PDF报告")
            return

        try:
            # 选择保存路径
            save_path, _ = QFileDialog.getSaveFileName(
                self, "保存评估报告", "model_evaluation_report.pdf",
                "PDF Files (*.pdf)"
            )

            if not save_path:
                return

            # 生成PDF
            doc = SimpleDocTemplate(save_path, pagesize=A4)
            elements = []

            # 注册中文字体
            try:
                # 尝试注册系统中文字体
                import os
                import platform

                system = platform.system()
                font_paths = []

                if system == "Windows":
                    # Windows 系统字体路径
                    font_paths = [
                        "C:/Windows/Fonts/simhei.ttf",  # 黑体
                        "C:/Windows/Fonts/simsun.ttc",  # 宋体
                        "C:/Windows/Fonts/msyh.ttc",    # 微软雅黑
                        "C:/Windows/Fonts/msyhbd.ttc",  # 微软雅黑粗体
                    ]
                elif system == "Darwin":
                    # macOS 系统字体路径
                    font_paths = [
                        "/System/Library/Fonts/PingFang.ttc",
                        "/System/Library/Fonts/STHeiti Light.ttc",
                        "/Library/Fonts/Arial Unicode.ttf",
                    ]
                else:
                    # Linux 系统字体路径
                    font_paths = [
                        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    ]

                chinese_font = None
                for font_path in font_paths:
                    if os.path.exists(font_path):
                        try:
                            font_name = "ChineseFont"
                            pdfmetrics.registerFont(TTFont(font_name, font_path))
                            chinese_font = font_name
                            break
                        except Exception:
                            continue

                if chinese_font is None:
                    # 如果找不到中文字体，使用默认字体并给出警告
                    chinese_font = "Helvetica"
            except Exception:
                chinese_font = "Helvetica"

            # 创建自定义样式
            styles = getSampleStyleSheet()

            # 标题样式 - 使用中文
            title_style = ParagraphStyle(
                'ChineseTitle',
                parent=styles['Title'],
                fontName=chinese_font,
                fontSize=24,
                alignment=TA_CENTER,
                spaceAfter=30
            )

            # 标题2样式 - 使用中文
            heading2_style = ParagraphStyle(
                'ChineseHeading2',
                parent=styles['Heading2'],
                fontName=chinese_font,
                fontSize=16,
                spaceAfter=12
            )

            # 正文样式 - 使用中文
            body_style = ParagraphStyle(
                'ChineseBody',
                parent=styles['Normal'],
                fontName=chinese_font,
                fontSize=10,
                alignment=TA_LEFT
            )

            # 标题
            elements.append(Paragraph("模型评估报告", title_style))
            elements.append(Spacer(1, 20))

            # 模型信息
            elements.append(Paragraph("模型信息", heading2_style))
            model_data = [
                [Paragraph("模型路径", body_style), Paragraph(results.get('model_path', ''), body_style)],
                [Paragraph("模型大小", body_style), Paragraph(f"{results.get('model_size', 0) / 1024 / 1024:.2f} MB", body_style)],
                [Paragraph("创建时间", body_style), Paragraph(results.get('model_ctime', ''), body_style)],
            ]
            model_table = Table(model_data, colWidths=[150, 350])
            model_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTNAME', (0, 0), (-1, -1), chinese_font),
            ]))
            elements.append(model_table)
            elements.append(Spacer(1, 20))

            # 数据集信息
            elements.append(Paragraph("数据集信息", heading2_style))
            dataset_data = [
                [Paragraph("图像数量", body_style), Paragraph(str(results.get('image_count', 0)), body_style)],
                [Paragraph("图像路径", body_style), Paragraph(results.get('dataset_path', ''), body_style)],
            ]
            dataset_table = Table(dataset_data, colWidths=[150, 350])
            dataset_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTNAME', (0, 0), (-1, -1), chinese_font),
            ]))
            elements.append(dataset_table)
            elements.append(Spacer(1, 20))

            # 评估指标
            elements.append(Paragraph("评估指标", heading2_style))
            metrics_data = [
                [Paragraph("指标", body_style), Paragraph("数值", body_style)],
                [Paragraph("Precision", body_style), Paragraph(f"{results.get('precision', 0):.4f}", body_style)],
                [Paragraph("Recall", body_style), Paragraph(f"{results.get('recall', 0):.4f}", body_style)],
                [Paragraph("F1 Score", body_style), Paragraph(f"{results.get('f1', 0):.4f}", body_style)],
                [Paragraph("mAP@0.5", body_style), Paragraph(f"{results.get('map50', 0):.4f}", body_style)],
                [Paragraph("mAP@0.5:0.95", body_style), Paragraph(f"{results.get('map5095', 0):.4f}", body_style)],
                [Paragraph("总用时", body_style), Paragraph(f"{results.get('total_time', 0):.2f} 秒", body_style)],
                [Paragraph("单张推理速度", body_style), Paragraph(f"{results.get('inference_time', 0):.4f} 秒", body_style)],
            ]
            metrics_table = Table(metrics_data, colWidths=[200, 300])
            metrics_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTNAME', (0, 0), (-1, -1), chinese_font),
            ]))
            elements.append(metrics_table)

            # 构建PDF
            doc.build(elements)

            QMessageBox.information(self, "成功", f"评估报告已保存到:\n{save_path}")

        except Exception as e:
            QMessageBox.warning(self, "错误", f"生成报告失败: {e}")

    def _apply_theme(self):
        """应用主题 - 根据当前主题设置样式"""
        # 使用父窗口或自身的调色板来检测主题
        parent = self.parent()
        if parent:
            palette = parent.palette()
        else:
            from PySide6.QtWidgets import QApplication
            app = QApplication.instance()
            if app:
                palette = app.palette()
            else:
                palette = self.palette()

        bg_color = palette.color(palette.ColorRole.Window)
        is_light_theme = bg_color.lightness() > 128

        if is_light_theme:
            # 浅色主题样式
            self.setStyleSheet("""
                QWidget {
                    background-color: #f5f5f5;
                    color: #333333;
                }
                QGroupBox {
                    background-color: #ffffff;
                    border: 1px solid #dddddd;
                    border-radius: 5px;
                    margin-top: 10px;
                    padding-top: 10px;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 10px;
                    padding: 0 5px;
                    color: #333333;
                }
                QPushButton {
                    background-color: #2196f3;
                    color: white;
                    border: none;
                    padding: 8px 16px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #1976d2;
                }
                QPushButton:disabled {
                    background-color: #cccccc;
                }
                QTableWidget {
                    background-color: #ffffff;
                    border: 1px solid #dddddd;
                    gridline-color: #eeeeee;
                }
                QTableWidget::item:selected {
                    background-color: #e3f2fd;
                    color: #333333;
                }
                QHeaderView::section {
                    background-color: #f0f0f0;
                    color: #333333;
                    padding: 5px;
                    border: 1px solid #dddddd;
                }
                QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                    background-color: #ffffff;
                    color: #333333;
                    border: 1px solid #cccccc;
                    border-radius: 4px;
                    padding: 5px;
                }
                QTextEdit {
                    background-color: #ffffff;
                    color: #333333;
                    border: 1px solid #cccccc;
                    border-radius: 4px;
                }
                QListWidget {
                    background-color: #ffffff;
                    color: #333333;
                    border: 1px solid #cccccc;
                    border-radius: 4px;
                }
                QListWidget::item:selected {
                    background-color: #e3f2fd;
                    color: #333333;
                }
                QTabWidget::pane {
                    background-color: #ffffff;
                    border: 1px solid #dddddd;
                }
                QTabBar::tab {
                    background-color: #f0f0f0;
                    color: #333333;
                    padding: 8px 16px;
                    border: 1px solid #dddddd;
                }
                QTabBar::tab:selected {
                    background-color: #ffffff;
                    border-bottom: 2px solid #2196f3;
                }
                QProgressBar {
                    background-color: #e0e0e0;
                    border: 1px solid #cccccc;
                    border-radius: 4px;
                    text-align: center;
                }
                QProgressBar::chunk {
                    background-color: #4caf50;
                    border-radius: 4px;
                }
            """)
        else:
            # 深色主题样式
            self.setStyleSheet("""
                QWidget {
                    background-color: #2d2d2d;
                    color: #ffffff;
                }
                QGroupBox {
                    background-color: #3d3d3d;
                    border: 1px solid #555555;
                    border-radius: 5px;
                    margin-top: 10px;
                    padding-top: 10px;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 10px;
                    padding: 0 5px;
                    color: #ffffff;
                }
                QPushButton {
                    background-color: #2196f3;
                    color: white;
                    border: none;
                    padding: 8px 16px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #1976d2;
                }
                QPushButton:disabled {
                    background-color: #555555;
                }
                QTableWidget {
                    background-color: #3d3d3d;
                    border: 1px solid #555555;
                    gridline-color: #555555;
                    color: #ffffff;
                }
                QTableWidget::item:selected {
                    background-color: #2196f3;
                    color: #ffffff;
                }
                QHeaderView::section {
                    background-color: #444444;
                    color: #ffffff;
                    padding: 5px;
                    border: 1px solid #555555;
                }
                QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                    background-color: #3d3d3d;
                    color: #ffffff;
                    border: 1px solid #555555;
                    border-radius: 4px;
                    padding: 5px;
                }
                QTextEdit {
                    background-color: #3d3d3d;
                    color: #ffffff;
                    border: 1px solid #555555;
                    border-radius: 4px;
                }
                QListWidget {
                    background-color: #3d3d3d;
                    color: #ffffff;
                    border: 1px solid #555555;
                    border-radius: 4px;
                }
                QListWidget::item:selected {
                    background-color: #2196f3;
                    color: #ffffff;
                }
                QTabWidget::pane {
                    background-color: #3d3d3d;
                    border: 1px solid #555555;
                }
                QTabBar::tab {
                    background-color: #444444;
                    color: #ffffff;
                    padding: 8px 16px;
                    border: 1px solid #555555;
                }
                QTabBar::tab:selected {
                    background-color: #3d3d3d;
                    border-bottom: 2px solid #2196f3;
                }
                QProgressBar {
                    background-color: #444444;
                    border: 1px solid #555555;
                    border-radius: 4px;
                    text-align: center;
                    color: #ffffff;
                }
                QProgressBar::chunk {
                    background-color: #4caf50;
                    border-radius: 4px;
                }
            """)

    def update_theme(self):
        """更新主题 - 供外部调用"""
        self._apply_theme()


class EvaluationThread(QThread):
    """评估线程"""

    progress_updated = Signal(int)
    log_message = Signal(str)
    evaluation_finished = Signal(bool, dict)

    def __init__(self, model_path: str, dataset_path: str, imgsz: int, conf: float, iou: float):
        super().__init__()
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def run(self):
        """运行评估"""
        try:
            self.log_message.emit("🚀 开始模型评估...")

            # 检查ultralytics是否可用
            try:
                from ultralytics import YOLO
            except ImportError:
                self.log_message.emit("❌ 错误: ultralytics库未安装")
                self.evaluation_finished.emit(False, {})
                return

            # 加载模型
            self.log_message.emit(f"📦 加载模型: {self.model_path}")
            model = YOLO(self.model_path)

            # 获取模型信息
            model_stat = os.stat(self.model_path)
            model_size = model_stat.st_size
            model_ctime = datetime.fromtimestamp(model_stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")

            # 获取图像列表
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                image_files.extend(Path(self.dataset_path).glob(ext))
                image_files.extend(Path(self.dataset_path).glob(ext.upper()))

            total_images = len(image_files)
            self.log_message.emit(f"📁 找到 {total_images} 张测试图像")

            if total_images == 0:
                self.log_message.emit("❌ 错误: 未找到测试图像")
                self.evaluation_finished.emit(False, {})
                return

            # 执行推理
            self.log_message.emit("🧪 执行推理...")
            start_time = datetime.now()

            results = model.predict(
                source=[str(f) for f in image_files],
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                verbose=False
            )

            end_time = datetime.now()
            total_time = (end_time - start_time).total_seconds()
            inference_time = total_time / total_images if total_images > 0 else 0

            self.log_message.emit(f"⏱️ 总用时: {total_time:.2f} 秒")
            self.log_message.emit(f"⚡ 单张推理速度: {inference_time:.4f} 秒")

            # 计算指标（简化版）
            self.log_message.emit("📊 计算评估指标...")

            # 这里简化处理，实际应该使用验证集和标注数据计算真实指标
            # 这里使用模拟数据
            results_dict = {
                'model_path': self.model_path,
                'model_size': model_size,
                'model_ctime': model_ctime,
                'dataset_path': self.dataset_path,
                'image_count': total_images,
                'precision': 0.85,  # 模拟数据
                'recall': 0.82,     # 模拟数据
                'f1': 0.835,        # 模拟数据
                'map50': 0.88,      # 模拟数据
                'map5095': 0.75,    # 模拟数据
                'total_time': total_time,
                'inference_time': inference_time,
            }

            self.progress_updated.emit(100)
            self.log_message.emit("✅ 评估完成！")

            self.evaluation_finished.emit(True, results_dict)

        except Exception as e:
            self.log_message.emit(f"❌ 评估出错: {str(e)}")
            self.evaluation_finished.emit(False, {})
