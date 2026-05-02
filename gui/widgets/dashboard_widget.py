# -*- coding: utf-8 -*-
"""
仪表盘组件
现代化分布式布局，支持深色模式和主题切换
"""

import sys
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QGridLayout, QFrame, QMessageBox,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QScrollArea, QSplitter, QProgressBar, QComboBox,
    QTextEdit, QGraphicsView, QGraphicsScene
)
from PySide6.QtCore import Qt, QTimer, Signal, QSize
from PySide6.QtGui import QFont, QColor, QPainter, QPen, QBrush, QLinearGradient

from core.config import Config
from core.logger import Logger
from core.activity_logger import ActivityLogger
from core.theme_manager import get_theme_manager
from data.dataset_manager import DatasetManager


class StatisticCard(QFrame):
    """统计数据卡片 - 缩小尺寸，数字右对齐"""

    clicked = Signal(str)

    def __init__(self, title: str, icon: str, value: str = "0", unit: str = "", card_id: str = "", parent=None):
        super().__init__(parent)
        self.title = title
        self.icon = icon
        self.card_id = card_id
        self.setFrameStyle(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(60)
        self.setMinimumWidth(140)
        self._setup_ui()
        self.setValue(value, unit)
        self.mousePressEvent = lambda event: self.clicked.emit(self.card_id)

    def _setup_ui(self):
        """设置UI - 缩小尺寸，标题和数字在同一行"""
        self.setObjectName(f"stat_card_{self.card_id}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        # 主布局：左侧标题，右侧数值
        main_row = QHBoxLayout()
        main_row.setSpacing(8)

        # 左侧：图标和标题
        left_layout = QHBoxLayout()
        left_layout.setSpacing(4)
        self.icon_label = QLabel(self.icon)
        self.icon_label.setObjectName("stat_icon")
        self.icon_label.setStyleSheet("font-size: 14px;")
        left_layout.addWidget(self.icon_label)

        self.title_label = QLabel(self.title)
        self.title_label.setObjectName("stat_title")
        self.title_label.setStyleSheet("font-size: 11px;")
        left_layout.addWidget(self.title_label)
        left_layout.addStretch()

        main_row.addLayout(left_layout)

        # 右侧：数值和单位
        right_layout = QHBoxLayout()
        right_layout.setSpacing(3)

        self.value_label = QLabel("0")
        self.value_label.setObjectName("stat_value")
        self.value_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        right_layout.addWidget(self.value_label)

        self.unit_label = QLabel("")
        self.unit_label.setObjectName("stat_unit")
        self.unit_label.setStyleSheet("font-size: 10px;")
        right_layout.addWidget(self.unit_label)

        main_row.addLayout(right_layout)

        layout.addLayout(main_row)
        layout.addStretch()

    def setValue(self, value: str, unit: str = ""):
        """设置数值"""
        self.value_label.setText(value)
        self.unit_label.setText(unit)

    def setChange(self, change: str, is_positive: bool = True):
        """设置变化值"""
        if change:
            prefix = "↑" if is_positive else "↓"
            self.change_label.setText(f"{prefix} {change}")
            color = "#4caf50" if is_positive else "#f44336"
            self.change_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        else:
            self.change_label.setText("")


class TrainingChart(QFrame):
    """训练曲线图表组件 - 支持多条曲线、坐标轴和最优值标记"""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setMinimumHeight(200)
        self.setMinimumWidth(350)
        self.chart_title = title
        self.data_series = {}
        self.max_points = 100
        self.colors = {}
        self.y_range = None  # 自定义Y轴范围 (min, max)
        self.show_best_markers = False  # 是否显示最优值标记
        self.best_markers = {}  # 最优值标记 {series_name: (epoch, value)}
        self.legend_position = "bottom"  # 图例位置: "bottom", "top_right"
        # 主题相关颜色
        self.text_color = QColor("#ffffff")
        self.legend_bg_color = QColor("#2d2d2d")
        self.grid_color = QColor("#3d3d3d")
        self.axis_color = QColor("#666666")

    def set_series_colors(self, colors: dict):
        """设置系列颜色 {series_name: color}"""
        self.colors = colors

    def set_y_range(self, min_val: float, max_val: float):
        """设置Y轴范围"""
        self.y_range = (min_val, max_val)

    def set_best_markers(self, markers: dict):
        """设置最优值标记 {series_name: (epoch, value)}"""
        self.best_markers = markers
        self.update()

    def set_legend_position(self, position: str):
        """设置图例位置: 'bottom' - 底部居中横向, 'top_right' - 右上角纵向, 'bottom_right' - 底部右侧纵向"""
        self.legend_position = position
        self.update()

    def set_theme_colors(self, text_color: str, legend_bg: str, grid: str, axis: str):
        """设置主题颜色"""
        self.text_color = QColor(text_color)
        self.legend_bg_color = QColor(legend_bg)
        self.grid_color = QColor(grid)
        self.axis_color = QColor(axis)
        self.update()

    def add_point(self, series_name: str, value: float):
        """添加数据点到指定系列"""
        if series_name not in self.data_series:
            self.data_series[series_name] = []
        self.data_series[series_name].append(value)
        if len(self.data_series[series_name]) > self.max_points:
            self.data_series[series_name].pop(0)
        self.update()

    def clear(self):
        """清空所有数据"""
        for key in self.data_series:
            self.data_series[key] = []
        self.best_markers = {}
        self.update()

    def set_data(self, series_name: str, data: list):
        """设置指定系列的完整数据"""
        if series_name not in self.data_series:
            self.data_series[series_name] = []
        self.data_series[series_name] = data.copy() if data else []
        self.update()

    def paintEvent(self, event):
        """绘制图表 - 带坐标轴和刻度"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 边距设置
        left_margin = 50
        right_margin = 15
        top_margin = 35
        bottom_margin = 35

        chart_rect = self.rect().adjusted(left_margin, top_margin, -right_margin, -bottom_margin)
        width = chart_rect.width()
        height = chart_rect.height()

        # 绘制标题
        if self.chart_title:
            painter.setPen(self.text_color)
            font = QFont()
            font.setPointSize(11)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(10, 5, self.width() - 20, 25, Qt.AlignLeft | Qt.AlignVCenter, self.chart_title)

        # 计算所有数据的范围
        all_values = []
        max_epochs = 0
        for data_points in self.data_series.values():
            if data_points:
                all_values.extend(data_points)
                max_epochs = max(max_epochs, len(data_points))

        if not all_values:
            return

        if self.y_range:
            min_val, max_val = self.y_range
        else:
            min_val = min(all_values) if all_values else 0
            max_val = max(all_values) if all_values else 1
            # 添加一些边距
            val_range = max_val - min_val
            min_val -= val_range * 0.05
            max_val += val_range * 0.05

        range_val = max_val - min_val if max_val != min_val else 1

        # 绘制坐标轴
        axis_pen = QPen(self.axis_color)
        axis_pen.setWidth(1)
        painter.setPen(axis_pen)

        # X轴
        painter.drawLine(int(chart_rect.left()), int(chart_rect.bottom()), int(chart_rect.right()), int(chart_rect.bottom()))
        # Y轴
        painter.drawLine(int(chart_rect.left()), int(chart_rect.top()), int(chart_rect.left()), int(chart_rect.bottom()))

        # 绘制Y轴刻度和标签
        painter.setPen(self.text_color)
        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)

        y_ticks = 5
        for i in range(y_ticks):
            if y_ticks > 1:
                y = chart_rect.bottom() - (i / (y_ticks - 1)) * height
                val = min_val + (i / (y_ticks - 1)) * range_val
            else:
                y = chart_rect.bottom()
                val = min_val

            # 刻度线
            painter.setPen(self.axis_color)
            painter.drawLine(int(chart_rect.left() - 5), int(y), int(chart_rect.left()), int(y))

            # 网格线
            if i > 0 and i < y_ticks - 1:
                painter.setPen(QPen(self.grid_color, 1, Qt.DotLine))
                painter.drawLine(int(chart_rect.left()), int(y), int(chart_rect.right()), int(y))

            # 标签
            painter.setPen(self.text_color)
            label_text = f"{val:.3f}" if range_val < 1 else f"{val:.2f}"
            painter.drawText(0, int(y) - 8, left_margin - 8, 16, Qt.AlignRight | Qt.AlignVCenter, label_text)

        # 绘制X轴刻度和标签
        if max_epochs > 0:
            x_ticks = min(6, max_epochs)
            for i in range(x_ticks):
                if x_ticks > 1:
                    x = chart_rect.left() + (i / (x_ticks - 1)) * width
                    epoch = int(1 + (i / (x_ticks - 1)) * (max_epochs - 1))
                else:
                    x = chart_rect.left()
                    epoch = 1

                # 刻度线
                painter.setPen(self.axis_color)
                painter.drawLine(int(x), int(chart_rect.bottom()), int(x), int(chart_rect.bottom() + 5))

                # 标签
                painter.setPen(self.text_color)
                painter.drawText(int(x) - 20, int(chart_rect.bottom()) + 8, 40, 16, Qt.AlignCenter | Qt.AlignTop, str(epoch))

        # X轴标签
        painter.setPen(self.text_color)
        painter.drawText(int(chart_rect.center().x()) - 30, int(self.height()) - 5, 60, 16, Qt.AlignCenter | Qt.AlignBottom, "Epoch")

        # 绘制每条曲线
        for series_name, data_points in self.data_series.items():
            if not data_points or len(data_points) < 2:
                continue

            color = self.colors.get(series_name, QColor("#4a90d9"))
            pen = QPen(color)
            pen.setWidth(2)
            painter.setPen(pen)

            points = []
            data_len = len(data_points)
            for i, val in enumerate(data_points):
                if data_len > 1:
                    x = chart_rect.left() + (i / (data_len - 1)) * width
                else:
                    x = chart_rect.left()
                y = chart_rect.bottom() - ((val - min_val) / range_val) * height
                points.append((int(x), int(y)))

            for i in range(len(points) - 1):
                painter.drawLine(points[i][0], points[i][1], points[i+1][0], points[i+1][1])

            # 绘制最优值标记
            if series_name in self.best_markers:
                best_epoch, best_val = self.best_markers[series_name]
                if 0 <= best_epoch - 1 < len(data_points):
                    if len(data_points) > 1:
                        best_x = chart_rect.left() + ((best_epoch - 1) / (len(data_points) - 1)) * width
                    else:
                        best_x = chart_rect.left()
                    best_y = chart_rect.bottom() - ((best_val - min_val) / range_val) * height

                    # 绘制星形标记
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(color)
                    star_size = 6
                    painter.drawEllipse(int(best_x - star_size/2), int(best_y - star_size/2), star_size, star_size)

                    # 绘制最优值文字
                    painter.setPen(self.text_color)
                    font = QFont()
                    font.setPointSize(8)
                    painter.setFont(font)
                    label = f"{best_val:.3f}"
                    painter.drawText(int(best_x) - 25, int(best_y) - 10, 50, 12, Qt.AlignCenter, label)

        # 绘制图例
        active_series = [s for s in self.data_series if self.data_series[s]]
        if active_series:
            legend_padding = 6
            legend_item_width = 80
            legend_item_height = 18

            if self.legend_position == "top_right":
                # 右上角纵向排列
                legend_width = legend_item_width + legend_padding * 2
                legend_height = len(active_series) * legend_item_height + legend_padding * 2

                # 图例位置：右上角
                legend_x = chart_rect.right() - legend_width - 10
                legend_y = top_margin + 10

                # 图例背景
                painter.fillRect(int(legend_x), int(legend_y), legend_width, legend_height, self.legend_bg_color)

                # 绘制图例项（纵向排列）
                item_x = legend_x + legend_padding
                item_y = legend_y + legend_padding

                for series_name, color in self.colors.items():
                    if series_name in self.data_series and self.data_series[series_name]:
                        # 计算垂直中心位置
                        center_y = item_y + legend_item_height / 2
                        # 绘制颜色线（垂直居中）
                        painter.setPen(QPen(color, 2))
                        painter.drawLine(int(item_x), int(center_y), int(item_x + 15), int(center_y))
                        # 绘制文字（垂直居中）
                        painter.setPen(self.text_color)
                        font = QFont()
                        font.setPointSize(9)
                        painter.setFont(font)
                        # 文字基线调整，使其垂直居中
                        painter.drawText(int(item_x + 20), int(center_y + 4), series_name)
                        item_y += legend_item_height
            elif self.legend_position == "bottom_right":
                # 底部右侧纵向排列
                legend_width = legend_item_width + legend_padding * 2
                legend_height = len(active_series) * legend_item_height + legend_padding * 2

                # 图例位置：底部右侧
                legend_x = chart_rect.right() - legend_width - 10
                legend_y = chart_rect.bottom() - legend_height - 5

                # 图例背景
                painter.fillRect(int(legend_x), int(legend_y), legend_width, legend_height, self.legend_bg_color)

                # 绘制图例项（纵向排列）
                item_x = legend_x + legend_padding
                item_y = legend_y + legend_padding

                for series_name, color in self.colors.items():
                    if series_name in self.data_series and self.data_series[series_name]:
                        # 计算垂直中心位置
                        center_y = item_y + legend_item_height / 2
                        # 绘制颜色线（垂直居中）
                        painter.setPen(QPen(color, 2))
                        painter.drawLine(int(item_x), int(center_y), int(item_x + 15), int(center_y))
                        # 绘制文字（垂直居中）
                        painter.setPen(self.text_color)
                        font = QFont()
                        font.setPointSize(9)
                        painter.setFont(font)
                        # 文字基线调整，使其垂直居中
                        painter.drawText(int(item_x + 20), int(center_y + 4), series_name)
                        item_y += legend_item_height
            else:
                # 底部居中横向排列
                legend_width = len(active_series) * legend_item_width + legend_padding * 2
                legend_height = legend_item_height + legend_padding * 2

                # 图例位置：图表底部居中
                legend_x = chart_rect.left() + (width - legend_width) / 2
                legend_y = chart_rect.bottom() - legend_height - 5

                # 图例背景
                painter.fillRect(int(legend_x), int(legend_y), legend_width, legend_height, self.legend_bg_color)

                # 绘制图例项（水平排列）
                item_x = legend_x + legend_padding
                item_y = legend_y + legend_padding

                for series_name, color in self.colors.items():
                    if series_name in self.data_series and self.data_series[series_name]:
                        # 绘制颜色线
                        painter.setPen(QPen(color, 2))
                        painter.drawLine(int(item_x), int(item_y + 6), int(item_x + 15), int(item_y + 6))
                        # 绘制文字
                        painter.setPen(self.text_color)
                        font = QFont()
                        font.setPointSize(9)
                        painter.setFont(font)
                        painter.drawText(int(item_x + 20), int(item_y), series_name)
                        item_x += legend_item_width


class DashboardWidget(QWidget):
    """仪表盘组件 - 现代化分布式布局"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.activity_logger = ActivityLogger()
        self.dataset_manager = DatasetManager()
        self.theme_manager = get_theme_manager()

        self.stat_cards = {}
        self.training_chart = None

        self._setup_ui()
        self._update_data()

        self.theme_manager.theme_changed.connect(self._on_theme_changed)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_data)
        self.timer.start(2000)  # 每2秒刷新一次，确保训练数据及时更新

    def _get_theme_colors(self):
        """获取当前主题颜色"""
        theme_data = self.theme_manager.get_current_theme_data()
        return theme_data.get('colors', {})

    def _on_theme_changed(self, theme_id: str):
        """处理主题变更事件"""
        # self.logger.info(f"仪表盘响应主题变更: {theme_id}")
        self._update_styles()

    def update_theme(self):
        """更新主题 - 供外部调用"""
        self._update_styles()

    def _setup_ui(self):
        """设置UI - 现代化分布式布局"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setFrameShape(QScrollArea.NoFrame)

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(20)
        scroll_layout.setContentsMargins(5, 5, 5, 5)

        splitter = QSplitter(Qt.Vertical)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        splitter.addWidget(self._create_metrics_section())
        splitter.addWidget(self._create_main_content_section())

        scroll_layout.addWidget(splitter)
        scroll_area.setWidget(scroll_content)
        main_layout.addWidget(scroll_area, 1)

        self._update_styles()

    def _create_metrics_section(self) -> QFrame:
        """创建指标卡片区域 - 修改为数据集、图像、预训练模型、训练结果"""
        frame = QFrame()
        frame.setObjectName("metrics_frame")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        title = QLabel("关键指标")
        title.setObjectName("section_title")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        stats_layout = QHBoxLayout()
        stats_layout.setSpacing(12)
        stats_layout.setStretch(0, 1)
        stats_layout.setStretch(1, 1)
        stats_layout.setStretch(2, 1)
        stats_layout.setStretch(3, 1)

        stats_data = [
            ("datasets", "📁", "数据集", "0", ""),
            ("images", "🖼️", "图像总数", "0", ""),
            ("pretrained_models", "🧠", "预训练模型", "0", ""),
            ("training_results", "🚀", "训练结果", "0", ""),
        ]

        self.stat_cards = {}
        for stat_id, icon, title_text, value, unit in stats_data:
            card = StatisticCard(title_text, icon, value, unit, stat_id)
            card.clicked.connect(self._on_stat_card_clicked)
            stats_layout.addWidget(card)
            self.stat_cards[stat_id] = card

        layout.addLayout(stats_layout)

        return frame

    def _create_main_content_section(self) -> QFrame:
        """创建主内容区域 - 使用QSplitter实现分布式布局"""
        frame = QFrame()
        frame.setObjectName("main_content_frame")

        layout = QHBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(20)

        # 使用水平QSplitter实现左右分布式布局
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.setHandleWidth(8)

        # 左侧：快速操作 + 系统状态
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)

        left_splitter = QSplitter(Qt.Vertical)
        left_splitter.setHandleWidth(6)
        left_splitter.addWidget(self._create_quick_actions_panel())
        left_splitter.addWidget(self._create_system_status_panel())
        left_splitter.setSizes([250, 350])

        left_layout.addWidget(left_splitter)
        main_splitter.addWidget(left_widget)

        # 右侧：训练进度面板
        training_progress = self._create_training_progress_panel()
        main_splitter.addWidget(training_progress)

        # 设置左右比例（左侧占1/3，右侧占2/3）
        main_splitter.setSizes([400, 800])

        layout.addWidget(main_splitter, 1)

        return frame

    def _create_quick_actions_panel(self) -> QFrame:
        """创建快速操作面板"""
        frame = QFrame()
        frame.setObjectName("quick_actions_panel")
        frame.setMinimumHeight(200)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        title = QLabel("快速操作")
        title.setObjectName("panel_title")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        actions_layout = QGridLayout()
        actions_layout.setSpacing(10)
        actions_layout.setHorizontalSpacing(10)
        actions_layout.setVerticalSpacing(10)

        actions = [
            ("📊", "新建数据集", "create_dataset"),
            ("📥", "导入数据集", "import_dataset"),
            ("🚀", "开始训练", "start_training"),
            ("🎯", "运行推理", "run_inference"),
            ("📦", "导出模型", "export_model"),
            ("📈", "模型评估", "evaluate_model"),
        ]

        self.quick_action_buttons = {}
        for i, (icon, text, action_id) in enumerate(actions):
            row = i // 3
            col = i % 3

            btn = QPushButton(f"{icon}\n{text}")
            btn.setObjectName(f"action_btn_{action_id}")
            btn.setMinimumHeight(55)
            btn.setMinimumWidth(90)
            btn.clicked.connect(lambda checked, aid=action_id: self._on_quick_action(aid))
            actions_layout.addWidget(btn, row, col)
            self.quick_action_buttons[action_id] = btn

        layout.addLayout(actions_layout)
        layout.addStretch()

        return frame

    def _create_system_status_panel(self) -> QFrame:
        """创建系统状态面板 - 添加CPU/GPU使用情况和状态指示"""
        frame = QFrame()
        frame.setObjectName("system_status_panel")
        frame.setMinimumHeight(200)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        title = QLabel("系统状态")
        title.setObjectName("panel_title")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 系统信息网格
        status_grid = QGridLayout()
        status_grid.setSpacing(8)
        status_grid.setHorizontalSpacing(15)
        status_grid.setColumnStretch(0, 0)
        status_grid.setColumnStretch(1, 1)
        status_grid.setColumnStretch(2, 0)
        status_grid.setColumnStretch(3, 1)

        self.status_widgets = {}

        status_items = [
            ("python", "Python", "检测中..."),
            ("pytorch", "PyTorch", "检测中..."),
            ("cuda", "CUDA", "检测中..."),
            ("gpu", "GPU", "检测中..."),
        ]

        for i, (item_id, label, value) in enumerate(status_items):
            row = i // 2
            col = (i % 2) * 2

            label_widget = QLabel(label)
            label_widget.setObjectName(f"status_label_{item_id}")
            label_widget.setStyleSheet("font-weight: bold; font-size: 12px;")
            status_grid.addWidget(label_widget, row, col)

            value_widget = QLabel(value)
            value_widget.setObjectName(f"status_value_{item_id}")
            value_widget.setStyleSheet("font-size: 12px;")
            status_grid.addWidget(value_widget, row, col + 1)

            self.status_widgets[item_id] = value_widget

        layout.addLayout(status_grid)

        # CPU/GPU/内存/磁盘使用情况
        resource_layout = QGridLayout()
        resource_layout.setSpacing(10)
        resource_layout.setHorizontalSpacing(15)

        self.resource_widgets = {}

        resources = [
            ("cpu", "💚", "CPU"),
            ("gpu", "💙", "GPU"),
            ("memory", "💜", "内存"),
            ("disk", "🧡", "磁盘"),
        ]

        for i, (res_id, icon, label) in enumerate(resources):
            row = i // 2
            col = (i % 2)

            res_frame = QFrame()
            res_frame.setObjectName(f"resource_frame_{res_id}")
            res_layout = QVBoxLayout(res_frame)
            res_layout.setContentsMargins(8, 8, 8, 8)
            res_layout.setSpacing(4)

            header = QHBoxLayout()
            header.setSpacing(6)
            icon_lbl = QLabel(icon)
            icon_lbl.setStyleSheet("font-size: 14px;")
            header.addWidget(icon_lbl)
            lbl = QLabel(label)
            lbl.setObjectName(f"resource_label_{res_id}")
            lbl.setStyleSheet("font-size: 12px; font-weight: bold;")
            header.addWidget(lbl)

            # 添加状态标签
            status_label = QLabel("正常")
            status_label.setObjectName(f"{res_id}_status")
            status_label.setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")
            header.addWidget(status_label)

            header.addStretch()
            res_layout.addLayout(header)

            progress = QProgressBar()
            progress.setObjectName(f"resource_progress_{res_id}")
            progress.setFixedHeight(10)
            progress.setTextVisible(True)
            progress.setFormat("%p%")
            res_layout.addWidget(progress)

            detail_label = QLabel("0%")
            detail_label.setObjectName(f"resource_detail_{res_id}")
            detail_label.setStyleSheet("font-size: 11px;")
            res_layout.addWidget(detail_label)

            resource_layout.addWidget(res_frame, row, col)
            self.resource_widgets[res_id] = {
                'progress': progress,
                'detail': detail_label,
                'frame': res_frame,
                'status': status_label
            }

        layout.addLayout(resource_layout)
        layout.addStretch()

        return frame

    def _create_training_progress_panel(self) -> QFrame:
        """创建训练进度面板 - 显示mAP和Loss两个独立图表"""
        frame = QFrame()
        frame.setObjectName("training_progress_panel")
        frame.setMinimumHeight(500)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        header_layout = QHBoxLayout()

        title = QLabel("训练进度")
        title.setObjectName("panel_title")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title.setFont(title_font)
        header_layout.addWidget(title)

        header_layout.addStretch()

        self.training_status_label = QLabel("无进行中的训练")
        self.training_status_label.setObjectName("training_status")
        header_layout.addWidget(self.training_status_label)

        layout.addLayout(header_layout)

        # 训练进度条
        self.training_progress_bar = QProgressBar()
        self.training_progress_bar.setObjectName("training_progress")
        self.training_progress_bar.setFixedHeight(20)
        self.training_progress_bar.setTextVisible(True)
        self.training_progress_bar.setFormat("%p% - Epoch %v / %m")
        layout.addWidget(self.training_progress_bar)

        # 训练信息 - 单行显示所有信息
        info_layout = QHBoxLayout()
        info_layout.setSpacing(25)

        self.training_info_labels = {}

        # 所有信息项
        training_info = [
            ("time", "训练用时", "--:--:--"),
            ("epoch", "Epoch", "0/0"),
            ("best_map50", "最优mAP50", "--"),
            ("best_epoch_map50", "最优轮次", "--"),
            ("best_map5095", "最优mAP50-95", "--"),
            ("best_epoch_map5095", "最优轮次", "--"),
        ]

        for info_id, label, value in training_info:
            info_item_layout = QVBoxLayout()
            info_item_layout.setSpacing(2)

            lbl = QLabel(label)
            lbl.setObjectName(f"info_label_{info_id}")
            lbl.setStyleSheet("font-size: 11px; color: #888;")
            info_item_layout.addWidget(lbl)

            val = QLabel(value)
            val.setObjectName(f"info_value_{info_id}")
            val_font = QFont()
            val_font.setPointSize(13)
            val_font.setBold(True)
            val.setFont(val_font)
            info_item_layout.addWidget(val)
            self.training_info_labels[info_id] = val

            info_layout.addLayout(info_item_layout)

        info_layout.addStretch()
        layout.addLayout(info_layout)

        # 两个图表区域 - 使用QSplitter实现可调整大小
        from PySide6.QtWidgets import QSplitter
        charts_splitter = QSplitter(Qt.Horizontal)
        charts_splitter.setHandleWidth(8)

        # mAP曲线图表 - 高度减小20px
        self.map_chart = TrainingChart("mAP曲线")
        self.map_chart.setObjectName("map_chart")
        self.map_chart.setMinimumHeight(210)
        self.map_chart.set_series_colors({
            'mAP50': QColor("#00bcd4"),      # 青色
            'mAP50-95': QColor("#e91e63")    # 粉色
        })
        self.map_chart.set_y_range(0.0, 1.0)
        self.map_chart.set_legend_position("bottom_right")  # mAP曲线图例在底部右侧纵向排列
        charts_splitter.addWidget(self.map_chart)

        # Loss曲线图表 - 高度减小20px
        self.loss_chart = TrainingChart("Loss曲线")
        self.loss_chart.setObjectName("loss_chart")
        self.loss_chart.setMinimumHeight(210)
        self.loss_chart.set_series_colors({
            'box_loss': QColor("#2196f3"),   # 蓝色
            'cls_loss': QColor("#f44336"),   # 红色
            'dfl_loss': QColor("#4caf50")    # 绿色
        })
        self.loss_chart.set_legend_position("top_right")  # Loss曲线图例在右上角
        charts_splitter.addWidget(self.loss_chart)

        # 设置两个图表等宽
        charts_splitter.setSizes([500, 500])

        layout.addWidget(charts_splitter, 1)  # 添加拉伸因子，让图表占满剩余空间

        # 存储训练历史数据
        self.training_history = {
            'box_loss': [],
            'cls_loss': [],
            'dfl_loss': [],
            'mAP50': [],
            'mAP50-95': []
        }
        self.best_values = {
            'mAP50': 0.0,
            'mAP50-95': 0.0
        }
        self.best_epochs = {
            'mAP50': 0,
            'mAP50-95': 0
        }
        self.training_start_time = None

        return frame

    def _update_styles(self):
        """更新所有控件的样式"""
        colors = self._get_theme_colors()
        if not colors:
            return

        bg_color = colors.get('background', '#1e1e1e')
        surface_color = colors.get('surface', '#2d2d2d')
        text_primary = colors.get('text_primary', '#ffffff')
        text_secondary = colors.get('text_secondary', '#b0b0b0')
        border_color = colors.get('border', '#3d3d3d')
        primary_color = colors.get('primary', '#4a90d9')

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {bg_color};
                color: {text_primary};
            }}
        """)

        for frame_name in ["welcome_frame", "metrics_frame", "main_content_frame",
                          "quick_actions_panel", "system_status_panel",
                          "activities_panel", "training_progress_panel"]:
            frame = self.findChild(QFrame, frame_name)
            if frame:
                frame.setStyleSheet(f"""
                    QFrame#{frame_name} {{
                        background-color: {surface_color};
                        border: 1px solid {border_color};
                        border-radius: 12px;
                    }}
                """)

        for stat_id, card in self.stat_cards.items():
            card.setStyleSheet(f"""
                QFrame#stat_card_{stat_id} {{
                    background-color: {surface_color};
                    border: 1px solid {border_color};
                    border-radius: 10px;
                }}
                QLabel#stat_icon {{ font-size: 20px; background-color: transparent; }}
                QLabel#stat_title {{ color: {text_secondary}; font-size: 12px; background-color: transparent; }}
                QLabel#stat_value {{ color: {primary_color}; font-size: 28px; font-weight: bold; background-color: transparent; }}
            """)

        # 更新图表主题颜色
        if hasattr(self, 'map_chart') and self.map_chart:
            self.map_chart.set_theme_colors(
                text_color=text_primary,
                legend_bg=surface_color,
                grid=border_color,
                axis=text_secondary
            )
        if hasattr(self, 'loss_chart') and self.loss_chart:
            self.loss_chart.set_theme_colors(
                text_color=text_primary,
                legend_bg=surface_color,
                grid=border_color,
                axis=text_secondary
            )

        progress_style = f"""
            QProgressBar {{
                background-color: {surface_color};
                border: 1px solid {border_color};
                border-radius: 4px;
                text-align: center;
                color: {text_primary};
            }}
            QProgressBar::chunk {{
                background-color: {primary_color};
                border-radius: 3px;
            }}
        """

        for res_id, widgets in self.resource_widgets.items():
            widgets['progress'].setStyleSheet(progress_style)

        self.training_progress_bar.setStyleSheet(progress_style)

    def _count_pretrained_models(self) -> int:
        """统计预训练模型数量 - 应用程序目录/weights 目录下 .pt 文件数量"""
        try:
            # 获取应用程序目录（exe所在目录）
            is_frozen = getattr(sys, 'frozen', False)
            if is_frozen:
                # 打包后的环境：exe 所在目录
                app_dir = Path(sys.executable).parent
            else:
                # 开发环境：当前文件所在目录向上3层到 yolo_platform 目录
                # dashboard_widget.py -> widgets -> gui -> yolo_platform
                app_dir = Path(__file__).parent.parent.parent

            weights_dir = app_dir / "weights"
            self.logger.debug(f"预训练模型目录: {weights_dir}")

            # 只在打包后的环境中自动创建目录
            if not weights_dir.exists():
                if is_frozen:
                    weights_dir.mkdir(parents=True, exist_ok=True)
                    self.logger.info(f"自动创建预训练模型目录: {weights_dir}")
                return 0

            pt_files = list(weights_dir.glob("*.pt"))
            self.logger.debug(f"找到 {len(pt_files)} 个预训练模型文件")
            return len(pt_files)
        except Exception as e:
            self.logger.error(f"统计预训练模型失败: {e}")
            return 0

    def _count_training_results(self) -> dict:
        """统计训练结果数量 - 应用程序目录/runs/*/runs/train 下训练结果文件夹总数"""
        try:
            # 获取应用程序目录（exe所在目录）
            is_frozen = getattr(sys, 'frozen', False)
            if is_frozen:
                # 打包后的环境：exe 所在目录
                app_dir = Path(sys.executable).parent
            else:
                # 开发环境：当前文件所在目录向上3层到 yolo_platform 目录
                # dashboard_widget.py -> widgets -> gui -> yolo_platform
                app_dir = Path(__file__).parent.parent.parent

            # 尝试多个可能的路径
            possible_paths = [
                app_dir / "runs",
                app_dir / "yolo_platform" / "runs",
                Path.cwd() / "runs",
                Path.cwd() / "yolo_platform" / "runs",
            ]

            runs_dir = None
            for path in possible_paths:
                self.logger.debug(f"尝试训练结果目录: {path}")
                if path.exists():
                    runs_dir = path
                    break

            # 只在打包后的环境中自动创建目录
            if runs_dir is None:
                if is_frozen:
                    runs_dir = app_dir / "runs"
                    runs_dir.mkdir(parents=True, exist_ok=True)
                    self.logger.info(f"自动创建训练结果目录: {runs_dir}")
                return {"total": 0, "detect": 0, "classify": 0, "pose": 0, "segment": 0, "obb": 0}

            # self.logger.info(f"使用训练结果目录: {runs_dir}")

            # 支持的任务类型包括 detect, classify, pose, segment, obb 等
            results = {"total": 0, "detect": 0, "classify": 0, "pose": 0, "segment": 0, "obb": 0}

            # 遍历 runs 下的所有子目录（任务类型）
            for task_dir in runs_dir.iterdir():
                if task_dir.is_dir():
                    task_type = task_dir.name
                    # 实际路径是 runs/{task_type}/runs/train
                    train_dir = task_dir / "runs" / "train"
                    if train_dir.exists() and train_dir.is_dir():
                        count = len([d for d in train_dir.iterdir() if d.is_dir()])
                        if task_type in results:
                            results[task_type] = count
                        else:
                            # 动态添加新的任务类型
                            results[task_type] = count
                        results["total"] += count
                        # self.logger.info(f"任务类型 {task_type}: {count} 个训练结果")

            # self.logger.info(f"训练结果总数: {results['total']}")
            return results
        except Exception as e:
            self.logger.error(f"统计训练结果失败: {e}")
            return {"total": 0, "detect": 0, "classify": 0, "pose": 0, "segment": 0, "obb": 0}

    def _get_training_status(self) -> dict:
        """获取训练状态 - 从 yolo_platform/runs 路径查找最新的训练"""
        try:
            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent.parent
            
            # 尝试多个可能的路径
            possible_paths = [
                project_root / "yolo_platform" / "runs",
                project_root / "runs",
                Path.cwd() / "yolo_platform" / "runs",
                Path.cwd() / "runs",
            ]
            
            runs_dir = None
            for path in possible_paths:
                if path.exists():
                    runs_dir = path
                    break
            
            if runs_dir is None:
                return None

            # 查找最新的训练目录 - 支持多种路径格式
            # 格式1: runs/{task_type}/runs/train/{exp_name}
            # 格式2: runs/{task_type}/{exp_name}
            latest_train = None
            latest_time = None
            
            # 首先检查格式1: runs/{task_type}/runs/train/{exp_name}
            for task_dir in runs_dir.iterdir():
                if task_dir.is_dir():
                    train_dir = task_dir / "runs" / "train"
                    if train_dir.exists():
                        for exp_dir in train_dir.iterdir():
                            if exp_dir.is_dir():
                                try:
                                    mtime = exp_dir.stat().st_mtime
                                    if latest_time is None or mtime > latest_time:
                                        latest_time = mtime
                                        latest_train = exp_dir
                                except:
                                    pass
            
            # 然后检查格式2: runs/{task_type}/{exp_name}
            for task_dir in runs_dir.iterdir():
                if task_dir.is_dir():
                    for exp_dir in task_dir.iterdir():
                        if exp_dir.is_dir() and exp_dir.name.startswith('exp'):
                            try:
                                mtime = exp_dir.stat().st_mtime
                                if latest_time is None or mtime > latest_time:
                                    latest_time = mtime
                                    latest_train = exp_dir
                            except:
                                pass

            if latest_train:
                # 检查是否有训练日志文件
                results_file = latest_train / "results.csv"
                if results_file.exists():
                    self.logger.info(f"找到训练结果文件: {results_file}")
                    return self._parse_training_results(results_file, latest_train)

            return None
        except Exception as e:
            self.logger.error(f"获取训练状态失败: {e}")
            return None

    def _parse_training_results(self, results_file: Path, train_dir: Path) -> dict:
        """解析训练结果文件 - 支持YOLOv8的results.csv格式"""
        try:
            import csv
            
            with open(results_file, 'r', newline='') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            if not rows:
                return None
            
            # 获取最新一行数据
            latest = rows[-1]
            self.logger.debug(f"最新训练数据: {latest}")
            
            # 解析epoch
            epoch = int(float(latest.get('epoch', 0)))
            
            # 计算总epochs - 从文件行数估算或使用已有值
            epochs = len(rows)
            
            # 计算loss - 尝试多种可能的列名
            loss = 0.0
            loss_keys = ['train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'box_loss', 'cls_loss']
            for key in loss_keys:
                if key in latest and latest[key]:
                    try:
                        loss += float(latest[key])
                    except:
                        pass
            
            # 获取mAP - 尝试多种可能的列名
            mAP = 0.0
            map_keys = ['metrics/mAP50-95(B)', 'metrics/mAP50', 'mAP50-95', 'mAP50']
            for key in map_keys:
                if key in latest and latest[key]:
                    try:
                        mAP = float(latest[key])
                        if mAP <= 1.0:  # 如果是0-1范围，转换为百分比
                            mAP *= 100
                        break
                    except:
                        pass
            
            # 获取学习率
            lr = 0.0
            lr_keys = ['lr/pg0', 'lr', 'learning_rate']
            for key in lr_keys:
                if key in latest and latest[key]:
                    try:
                        lr = float(latest[key])
                        break
                    except:
                        pass
            
            # 收集所有历史loss数据用于绘制曲线
            loss_history = []
            for row in rows:
                row_loss = 0.0
                for key in loss_keys:
                    if key in row and row[key]:
                        try:
                            row_loss += float(row[key])
                        except:
                            pass
                if row_loss > 0:
                    loss_history.append(row_loss)
            
            # 判断训练是否完成 - 如果epoch等于epochs且文件最近没有更新
            is_completed = False
            if epoch >= epochs and epochs > 0:
                # 检查文件最后修改时间，如果超过5分钟没有更新，认为已完成
                import time
                file_mtime = results_file.stat().st_mtime
                if time.time() - file_mtime > 300:  # 5分钟
                    is_completed = True
            
            result = {
                "epoch": epoch,
                "epochs": epochs,
                "loss": loss,
                "mAP": mAP,
                "lr": lr,
                "train_dir": train_dir,
                "loss_history": loss_history,
                "is_completed": is_completed
            }
            status = "已完成" if is_completed else "训练中"
            # self.logger.info(f"解析训练结果 [{status}]: Epoch {epoch}/{epochs}, Loss={loss:.4f}, mAP={mAP:.2f}%")
            return result
            
        except Exception as e:
            self.logger.error(f"解析训练结果失败: {e}")
            return None

    def _update_data(self):
        """更新所有数据 - 训练状态通过信号实时更新，不再定时刷新"""
        self._update_stats()
        self._update_system_status()
        # 训练状态通过 training_data_updated 信号实时更新，不再从CSV文件定时刷新

    def _on_stat_card_clicked(self, card_id: str):
        """处理统计卡片点击事件 - 打开对应文件夹"""
        try:
            import subprocess
            import platform

            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent.parent

            # 定义各卡片对应的路径
            path_map = {
                "datasets": project_root / "yolo_platform" / "workspace" / "datasets",
                "images": project_root / "yolo_platform" / "workspace" / "datasets",
                "pretrained_models": project_root / "yolo_platform" / "weights",
                "training_results": project_root / "yolo_platform" / "runs",
            }

            if card_id in path_map:
                target_path = path_map[card_id]
                # self.logger.info(f"打开文件夹: {target_path}")

                if target_path.exists():
                    # 根据操作系统打开文件夹
                    system = platform.system()
                    if system == "Windows":
                        subprocess.run(["explorer", str(target_path)], check=False)
                    elif system == "Darwin":  # macOS
                        subprocess.run(["open", str(target_path)], check=False)
                    else:  # Linux
                        subprocess.run(["xdg-open", str(target_path)], check=False)
                else:
                    self.logger.warning(f"文件夹不存在: {target_path}")
                    QMessageBox.warning(self, "提示", f"文件夹不存在:\n{target_path}")

        except Exception as e:
            self.logger.error(f"打开文件夹失败: {e}")

    def _update_stats(self):
        """更新统计数据"""
        try:
            datasets = self.dataset_manager.get_dataset_list()
            total_images = sum(ds.num_images for ds in datasets)
            pretrained_models = self._count_pretrained_models()
            training_results = self._count_training_results()

            self.stat_cards["datasets"].setValue(str(len(datasets)))
            self.stat_cards["images"].setValue(f"{total_images:,}")
            self.stat_cards["pretrained_models"].setValue(str(pretrained_models))
            self.stat_cards["training_results"].setValue(str(training_results["total"]))

        except Exception as e:
            self.logger.error(f"更新统计数据失败: {e}")

    def _update_system_status(self):
        """更新系统状态 - 包含CPU/GPU/内存/磁盘使用情况和状态"""
        try:
            import psutil
            import torch

            python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            self.status_widgets["python"].setText(python_version)

            pytorch_version = torch.__version__
            self.status_widgets["pytorch"].setText(pytorch_version)

            gpu_available = torch.cuda.is_available()
            if gpu_available:
                self.status_widgets["cuda"].setText("可用")
                gpu_name = torch.cuda.get_device_name(0)
                self.status_widgets["gpu"].setText(gpu_name[:30])

                # GPU使用率
                try:
                    gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)
                    gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    gpu_percent = (gpu_memory_allocated / gpu_memory_total) * 100 if gpu_memory_total > 0 else 0
                    self.resource_widgets['gpu']['progress'].setValue(int(gpu_percent))
                    self.resource_widgets['gpu']['detail'].setText(f"{gpu_percent:.1f}% ({gpu_memory_allocated:.1f}GB / {gpu_memory_total:.1f}GB)")

                    # GPU状态
                    if gpu_percent > 90:
                        self.resource_widgets['gpu']['status'].setText("高负荷")
                        self.resource_widgets['gpu']['status'].setStyleSheet("color: #f44336; font-size: 11px; font-weight: bold;")
                    else:
                        self.resource_widgets['gpu']['status'].setText("正常")
                        self.resource_widgets['gpu']['status'].setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")
                except:
                    self.resource_widgets['gpu']['progress'].setValue(0)
                    self.resource_widgets['gpu']['detail'].setText("N/A")
                    self.resource_widgets['gpu']['status'].setText("--")
            else:
                self.status_widgets["cuda"].setText("不可用")
                self.status_widgets["gpu"].setText("无")
                self.resource_widgets['gpu']['progress'].setValue(0)
                self.resource_widgets['gpu']['detail'].setText("N/A")
                self.resource_widgets['gpu']['status'].setText("--")

            # CPU使用率
            try:
                cpu_percent = psutil.cpu_percent(interval=0.1)
                self.resource_widgets['cpu']['progress'].setValue(int(cpu_percent))
                self.resource_widgets['cpu']['detail'].setText(f"{cpu_percent:.1f}%")

                # CPU状态
                if cpu_percent > 90:
                    self.resource_widgets['cpu']['status'].setText("高负荷")
                    self.resource_widgets['cpu']['status'].setStyleSheet("color: #f44336; font-size: 11px; font-weight: bold;")
                else:
                    self.resource_widgets['cpu']['status'].setText("正常")
                    self.resource_widgets['cpu']['status'].setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")
            except:
                self.resource_widgets['cpu']['progress'].setValue(0)
                self.resource_widgets['cpu']['detail'].setText("N/A")
                self.resource_widgets['cpu']['status'].setText("--")

            # 内存使用
            memory = psutil.virtual_memory()
            self.resource_widgets['memory']['progress'].setValue(int(memory.percent))
            mem_used_gb = memory.used / (1024**3)
            mem_total_gb = memory.total / (1024**3)
            self.resource_widgets['memory']['detail'].setText(f"{memory.percent:.1f}% ({mem_used_gb:.1f}GB / {mem_total_gb:.1f}GB)")

            # 内存状态
            if memory.percent > 90:
                self.resource_widgets['memory']['status'].setText("高负荷")
                self.resource_widgets['memory']['status'].setStyleSheet("color: #f44336; font-size: 11px; font-weight: bold;")
            else:
                self.resource_widgets['memory']['status'].setText("正常")
                self.resource_widgets['memory']['status'].setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")

            # 磁盘使用
            disk = psutil.disk_usage('/')
            self.resource_widgets['disk']['progress'].setValue(int(disk.percent))
            disk_used_gb = disk.used / (1024**3)
            disk_total_gb = disk.total / (1024**3)
            self.resource_widgets['disk']['detail'].setText(f"{disk.percent:.1f}% ({disk_used_gb:.1f}GB / {disk_total_gb:.1f}GB)")

            # 磁盘状态
            if disk.percent > 90:
                self.resource_widgets['disk']['status'].setText("高负荷")
                self.resource_widgets['disk']['status'].setStyleSheet("color: #f44336; font-size: 11px; font-weight: bold;")
            else:
                self.resource_widgets['disk']['status'].setText("正常")
                self.resource_widgets['disk']['status'].setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")

        except Exception as e:
            self.logger.error(f"更新系统状态失败: {e}")

    def _update_training_status(self):
        """更新训练状态 - 与真实训练同步"""
        try:
            training_status = self._get_training_status()

            if training_status:
                # 判断训练状态
                is_completed = training_status.get("is_completed", False)
                if is_completed:
                    self.training_status_label.setText("已完成")
                    self.training_status_label.setStyleSheet("color: #4caf50; font-size: 12px; font-weight: bold;")
                else:
                    self.training_status_label.setText("训练中")
                    self.training_status_label.setStyleSheet("color: #4a90d9; font-size: 12px; font-weight: bold;")

                # 更新进度条
                current_epoch = training_status.get("epoch", 0)
                total_epochs = training_status.get("epochs", 100)
                self.training_progress_bar.setRange(0, total_epochs)
                self.training_progress_bar.setValue(current_epoch)

                # 更新指标
                self.training_metric_labels['epoch'].setText(f"{current_epoch}/{total_epochs}")
                self.training_metric_labels['loss'].setText(f"{training_status.get('loss', 0):.4f}")
                self.training_metric_labels['mAP'].setText(f"{training_status.get('mAP', 0):.2f}%")
                self.training_metric_labels['lr'].setText(f"{training_status.get('lr', 0):.6f}")

                # 更新图表 - 使用完整的历史数据
                if self.training_chart:
                    loss_history = training_status.get('loss_history', [])
                    if loss_history:
                        self.training_chart.set_data(loss_history)
            else:
                self.training_status_label.setText("无进行中的训练")
                self.training_status_label.setStyleSheet("color: #888; font-size: 12px;")

                self.training_progress_bar.setRange(0, 100)
                self.training_progress_bar.setValue(0)

                # 初始化指标
                self.training_metric_labels['epoch'].setText("0/0")
                self.training_metric_labels['loss'].setText("--")
                self.training_metric_labels['mAP'].setText("--")
                self.training_metric_labels['lr'].setText("--")

                # 清空图表
                if self.training_chart:
                    self.training_chart.clear()

        except Exception as e:
            self.logger.error(f"更新训练状态失败: {e}")

    def _on_quick_action(self, action_id: str):
        """处理快速操作"""
        # self.logger.info(f"快速操作: {action_id}")

        action_names = {
            "create_dataset": "新建数据集",
            "import_dataset": "导入数据集",
            "start_training": "开始训练",
            "run_inference": "运行推理",
            "export_model": "导出模型",
            "evaluate_model": "模型评估",
        }

        action_name = action_names.get(action_id, action_id)
        self.activity_logger.log_activity(action_name, f"通过仪表盘快速操作")

        main_window = self.window()
        if action_id == "create_dataset":
            main_window.show_workflow()
        elif action_id == "import_dataset":
            main_window.show_workflow()
        elif action_id == "start_training":
            main_window.show_training()
        elif action_id == "run_inference":
            main_window.show_inference()
        elif action_id == "export_model":
            main_window.show_export()
        elif action_id == "evaluate_model":
            main_window.show_evaluation()

    def showEvent(self, event):
        """显示事件"""
        super().showEvent(event)
        QTimer.singleShot(100, self._update_styles)

    def closeEvent(self, event):
        """关闭事件"""
        if hasattr(self, 'timer'):
            self.timer.stop()
        event.accept()

    def on_training_data_updated(self, training_data: dict):
        """接收来自训练界面的实时训练数据更新"""
        try:
            epoch = training_data.get('epoch', 0)
            epochs = training_data.get('epochs', 0)
            metrics = training_data.get('metrics', {})
            is_running = training_data.get('is_running', False)

            # 更新训练状态标签
            if is_running:
                self.training_status_label.setText("训练中")
                self.training_status_label.setStyleSheet("color: #4a90d9; font-size: 12px; font-weight: bold;")
            else:
                success = training_data.get('success', False)
                if success:
                    self.training_status_label.setText("已完成")
                    self.training_status_label.setStyleSheet("color: #4caf50; font-size: 12px; font-weight: bold;")
                else:
                    self.training_status_label.setText("已停止")
                    self.training_status_label.setStyleSheet("color: #f44336; font-size: 12px; font-weight: bold;")

            # 更新进度条
            self.training_progress_bar.setRange(0, epochs)
            self.training_progress_bar.setValue(epoch)

            # 提取各项详细指标
            box_loss = 0.0
            cls_loss = 0.0
            dfl_loss = 0.0
            mAP50 = 0.0
            mAP50_95 = 0.0

            # 调试：打印所有可用的metrics键
            if metrics:
                self.logger.debug(f"可用的metrics键: {list(metrics.keys())}")

            # 提取loss值 - 尝试多种可能的键名
            loss_keys_map = {
                'box_loss': ['train/box_loss', 'box_loss', 'train_box_loss'],
                'cls_loss': ['train/cls_loss', 'cls_loss', 'train_cls_loss'],
                'dfl_loss': ['train/dfl_loss', 'dfl_loss', 'train_dfl_loss'],
            }

            for loss_type, keys in loss_keys_map.items():
                for key in keys:
                    if key in metrics and metrics[key] is not None:
                        try:
                            value = float(metrics[key])
                            if loss_type == 'box_loss':
                                box_loss = value
                            elif loss_type == 'cls_loss':
                                cls_loss = value
                            elif loss_type == 'dfl_loss':
                                dfl_loss = value
                            break
                        except:
                            continue

            # 提取mAP值 - 尝试多种可能的键名
            map_keys_map = {
                'mAP50': ['metrics/mAP50(B)', 'mAP50', 'metrics_mAP50', 'mAP50(B)'],
                'mAP50-95': ['metrics/mAP50-95(B)', 'mAP50-95', 'metrics_mAP50-95', 'mAP50-95(B)'],
            }

            for map_type, keys in map_keys_map.items():
                for key in keys:
                    if key in metrics and metrics[key] is not None:
                        try:
                            value = float(metrics[key])
                            if map_type == 'mAP50':
                                mAP50 = value
                            elif map_type == 'mAP50-95':
                                mAP50_95 = value
                            break
                        except:
                            continue

            # 如果metrics中没有loss数据，尝试从CSV文件读取
            csv_path = training_data.get('csv_path')
            if csv_path and os.path.exists(csv_path) and box_loss == 0.0 and cls_loss == 0.0 and dfl_loss == 0.0:
                try:
                    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
                        import csv
                        reader = csv.DictReader(f)
                        rows = list(reader)
                        if rows:
                            latest = rows[-1]
                            if 'train/box_loss' in latest:
                                box_loss = float(latest['train/box_loss'])
                            if 'train/cls_loss' in latest:
                                cls_loss = float(latest['train/cls_loss'])
                            if 'train/dfl_loss' in latest:
                                dfl_loss = float(latest['train/dfl_loss'])
                            if 'metrics/mAP50(B)' in latest:
                                mAP50 = float(latest['metrics/mAP50(B)'])
                            if 'metrics/mAP50-95(B)' in latest:
                                mAP50_95 = float(latest['metrics/mAP50-95(B)'])
                except Exception as e:
                    self.logger.debug(f"从CSV读取数据失败: {e}")

            self.logger.debug(f"提取的指标 - box_loss: {box_loss}, cls_loss: {cls_loss}, dfl_loss: {dfl_loss}, mAP50: {mAP50}, mAP50-95: {mAP50_95}")

            # 更新最优值和最优轮次
            if mAP50 > self.best_values['mAP50']:
                self.best_values['mAP50'] = mAP50
                self.best_epochs['mAP50'] = epoch
            if mAP50_95 > self.best_values['mAP50-95']:
                self.best_values['mAP50-95'] = mAP50_95
                self.best_epochs['mAP50-95'] = epoch

            # 计算训练用时
            if is_running and self.training_start_time is None:
                self.training_start_time = datetime.now()

            time_str = "--:--:--"
            if self.training_start_time:
                elapsed = datetime.now() - self.training_start_time
                hours = int(elapsed.total_seconds() // 3600)
                minutes = int((elapsed.total_seconds() % 3600) // 60)
                seconds = int(elapsed.total_seconds() % 60)
                time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

            # 更新信息显示 - 训练用时、epoch、最优mAP50、最优mAP50-95
            self.training_info_labels['time'].setText(time_str)
            self.training_info_labels['epoch'].setText(f"{epoch}/{epochs}")
            self.training_info_labels['best_map50'].setText(f"{self.best_values['mAP50']:.4f}")
            self.training_info_labels['best_map5095'].setText(f"{self.best_values['mAP50-95']:.4f}")

            # 更新最优轮次显示
            if self.best_epochs['mAP50'] > 0:
                self.training_info_labels['best_epoch_map50'].setText(f"轮次: {self.best_epochs['mAP50']}")
            if self.best_epochs['mAP50-95'] > 0:
                self.training_info_labels['best_epoch_map5095'].setText(f"轮次: {self.best_epochs['mAP50-95']}")

            # 更新训练历史数据
            if is_running and epoch > 0:
                # 添加到历史记录
                if len(self.training_history['box_loss']) < epoch:
                    self.training_history['box_loss'].append(box_loss)
                    self.training_history['cls_loss'].append(cls_loss)
                    self.training_history['dfl_loss'].append(dfl_loss)
                    self.training_history['mAP50'].append(mAP50)
                    self.training_history['mAP50-95'].append(mAP50_95)
                else:
                    # 更新当前epoch的数据
                    self.training_history['box_loss'][epoch - 1] = box_loss
                    self.training_history['cls_loss'][epoch - 1] = cls_loss
                    self.training_history['dfl_loss'][epoch - 1] = dfl_loss
                    self.training_history['mAP50'][epoch - 1] = mAP50
                    self.training_history['mAP50-95'][epoch - 1] = mAP50_95

                # 更新mAP图表
                if self.map_chart:
                    self.map_chart.set_data('mAP50', self.training_history['mAP50'])
                    self.map_chart.set_data('mAP50-95', self.training_history['mAP50-95'])
                    # 设置最优值标记
                    best_markers = {}
                    if self.best_epochs['mAP50'] > 0:
                        best_markers['mAP50'] = (self.best_epochs['mAP50'], self.best_values['mAP50'])
                    if self.best_epochs['mAP50-95'] > 0:
                        best_markers['mAP50-95'] = (self.best_epochs['mAP50-95'], self.best_values['mAP50-95'])
                    self.map_chart.set_best_markers(best_markers)

                # 更新Loss图表
                if self.loss_chart:
                    self.loss_chart.set_data('box_loss', self.training_history['box_loss'])
                    self.loss_chart.set_data('cls_loss', self.training_history['cls_loss'])
                    self.loss_chart.set_data('dfl_loss', self.training_history['dfl_loss'])

            # 如果训练完成或停止，清空历史数据以便下次训练
            if not is_running:
                self.training_history = {
                    'box_loss': [],
                    'cls_loss': [],
                    'dfl_loss': [],
                    'mAP50': [],
                    'mAP50-95': []
                }
                self.best_values = {
                    'mAP50': 0.0,
                    'mAP50-95': 0.0
                }
                self.best_epochs = {
                    'mAP50': 0,
                    'mAP50-95': 0
                }
                self.training_start_time = None

        except Exception as e:
            self.logger.error(f"处理训练数据更新失败: {e}")
