# -*- coding: utf-8 -*-
"""
系统监控面板组件
实时监控系统资源、进程、性能趋势等
支持深色模式和主题切换
"""

import os
import sys
import time
import psutil
import subprocess
from datetime import datetime
from collections import deque
from typing import Dict, List, Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QGridLayout, QFrame, QScrollArea,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QComboBox, QCheckBox, QGroupBox,
    QFormLayout, QSplitter, QTextEdit, QLineEdit,
    QDateTimeEdit, QSpinBox, QTabWidget
)
from PySide6.QtCore import Qt, QTimer, Signal, QSize, QThread
from PySide6.QtGui import QFont, QColor

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager


class SystemMonitorWidget(QWidget):
    """系统监控面板组件"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager()

        self.history_size = 60
        self.cpu_history = deque(maxlen=self.history_size)
        self.memory_history = deque(maxlen=self.history_size)
        self.disk_history = deque(maxlen=self.history_size)
        self.network_sent_history = deque(maxlen=self.history_size)
        self.network_recv_history = deque(maxlen=self.history_size)

        self.alerts = []
        self.alert_thresholds = {
            'cpu': 80.0,
            'memory': 80.0,
            'disk': 90.0
        }

        self.monitor_frames = []
        self.metric_labels = {}
        self.value_labels = {}
        self.cpu_progress = None
        self.memory_progress = None
        self.disk_progress = None

        # 监控状态
        self._is_monitoring = False
        self.monitor_timer = None

        self._setup_ui()
        self._connect_signals()
        # 不自动启动监控，按需启动
        self._update_styles()

    def start_monitoring(self):
        """开始监控 - 当界面显示时调用"""
        if not self._is_monitoring:
            self._is_monitoring = True
            self.monitor_timer = QTimer(self)
            self.monitor_timer.timeout.connect(self._update_monitor_data)
            interval = self.refresh_interval_combo.currentText()
            interval_map = {"1秒": 1000, "2秒": 2000, "5秒": 5000, "10秒": 10000}
            self.monitor_timer.start(interval_map.get(interval, 2000))
            self._update_monitor_data()
            self.logger.info("系统监控已启动")

    def stop_monitoring(self):
        """停止监控 - 当界面隐藏时调用"""
        if self._is_monitoring and self.monitor_timer:
            self.monitor_timer.stop()
            self._is_monitoring = False
            self.logger.info("系统监控已停止")

    def _get_theme_colors(self):
        """获取当前主题颜色"""
        theme_data = self.theme_manager.get_current_theme_data()
        return theme_data.get('colors', {})

    def _on_theme_changed(self, theme_id: str):
        """处理主题变更事件"""
        self.logger.info(f"系统监控面板响应主题变更: {theme_id}")
        self._update_styles()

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
            QLabel {{
                color: {text_primary};
            }}
            QPushButton {{
                background-color: {surface_color};
                color: {text_primary};
                border: 1px solid {border_color};
                border-radius: 6px;
                padding: 8px 16px;
            }}
            QPushButton:hover {{
                background-color: {primary_color};
            }}
            QComboBox {{
                background-color: {surface_color};
                color: {text_primary};
                border: 1px solid {border_color};
                border-radius: 6px;
                padding: 6px;
            }}
            QComboBox::drop-down {{
                border: none;
            }}
            QComboBox QAbstractItemView {{
                background-color: {surface_color};
                color: {text_primary};
                selection-background-color: {primary_color};
            }}
            QLineEdit {{
                background-color: {surface_color};
                color: {text_primary};
                border: 1px solid {border_color};
                border-radius: 6px;
                padding: 6px;
            }}
            QSpinBox {{
                background-color: {surface_color};
                color: {text_primary};
                border: 1px solid {border_color};
                border-radius: 6px;
                padding: 6px;
            }}
        """)

        for frame in self.monitor_frames:
            frame.setStyleSheet(self._get_card_style(colors))

        for label in self.metric_labels.values():
            label.setStyleSheet(f"color: {text_secondary}; font-size: 12px;")

        for value_label in self.value_labels.values():
            value_label.setStyleSheet(f"color: {primary_color}; font-size: 28px; font-weight: bold;")

        self.alert_widget.setStyleSheet(f"""
            QTextEdit {{
                background-color: {surface_color};
                color: {text_primary};
                border: 1px solid {border_color};
                border-radius: 8px;
                padding: 10px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 12px;
            }}
        """)

        self._apply_table_style(colors)
        self._apply_progress_bar_style(colors)

    def _get_card_style(self, colors: dict) -> str:
        """获取卡片样式"""
        return f"""
            QFrame {{
                background-color: {colors.get('surface', '#2d2d2d')};
                border: 1px solid {colors.get('border', '#3d3d3d')};
                border-radius: 12px;
                padding: 15px;
            }}
        """

    def _apply_table_style(self, colors: dict):
        """应用表格样式"""
        style = f"""
            QTableWidget {{
                background-color: {colors.get('surface', '#2d2d2d')};
                color: {colors.get('text_primary', '#ffffff')};
                border: 1px solid {colors.get('border', '#3d3d3d')};
                border-radius: 8px;
                gridline-color: {colors.get('border', '#3d3d3d')};
            }}
            QTableWidget::item {{
                padding: 8px;
            }}
            QTableWidget::item:selected {{
                background-color: {colors.get('primary', '#4a90d9')};
            }}
            QHeaderView::section {{
                background-color: {colors.get('card', '#3d3d3d')};
                color: {colors.get('text_primary', '#ffffff')};
                padding: 8px;
                border: none;
                border-bottom: 1px solid {colors.get('border', '#3d3d3d')};
            }}
        """
        self.process_table.setStyleSheet(style)
        self.alert_table.setStyleSheet(style)

    def _apply_progress_bar_style(self, colors: dict):
        """应用进度条样式"""
        style = f"""
            QProgressBar {{
                background-color: {colors.get('surface', '#2d2d2d')};
                border: 1px solid {colors.get('border', '#3d3d3d')};
                border-radius: 6px;
                text-align: center;
                color: {colors.get('text_primary', '#ffffff')};
            }}
            QProgressBar::chunk {{
                background-color: {colors.get('primary', '#4a90d9')};
                border-radius: 5px;
            }}
        """
        for progress_bar in [self.cpu_progress, self.memory_progress, self.disk_progress]:
            progress_bar.setStyleSheet(style)

    def _setup_ui(self):
        """设置UI"""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        title_label = QLabel("🖥️ 系统监控面板")
        title_font = QFont()
        title_font.setPointSize(20)
        title_font.setBold(True)
        title_label.setFont(title_font)
        main_layout.addWidget(title_label)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(15)
        scroll_layout.setContentsMargins(5, 5, 5, 5)

        splitter = QSplitter(Qt.Vertical)

        splitter.addWidget(self._create_overview_section())
        splitter.addWidget(self._create_resource_section())
        splitter.addWidget(self._create_process_section())
        splitter.addWidget(self._create_alert_section())

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 3)
        splitter.setStretchFactor(3, 1)

        scroll_layout.addWidget(splitter)
        self.scroll_area.setWidget(scroll_content)
        main_layout.addWidget(self.scroll_area, 1)

        self._setup_process_table()
        self._setup_alert_table()

    def _create_overview_section(self) -> QWidget:
        """创建概览区域"""
        colors = self._get_theme_colors()

        frame = QFrame()
        frame.setObjectName("overview_frame")
        self.monitor_frames.append(frame)

        layout = QVBoxLayout(frame)
        layout.setSpacing(15)

        title = QLabel("📊 系统概览")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(15)

        self.cpu_card = self._create_metric_card("CPU 使用率", "cpu", "0%", grid, 0, 0)
        self.memory_card = self._create_metric_card("内存使用率", "memory", "0%", grid, 0, 1)
        self.disk_card = self._create_metric_card("磁盘使用率", "disk", "0%", grid, 0, 2)
        self.network_card = self._create_metric_card("网络状态", "network", "正常", grid, 0, 3)

        layout.addLayout(grid)

        info_layout = QHBoxLayout()
        info_layout.setSpacing(20)

        self.uptime_label = QLabel("运行时间: --")
        self.uptime_label.setObjectName("uptime_label")
        info_layout.addWidget(self.uptime_label)

        self.load_avg_label = QLabel("负载: --")
        self.load_avg_label.setObjectName("load_avg_label")
        info_layout.addWidget(self.load_avg_label)

        info_layout.addStretch()

        self.last_update_label = QLabel("最后更新: --")
        self.last_update_label.setObjectName("last_update_label")
        info_layout.addWidget(self.last_update_label)

        layout.addLayout(info_layout)

        return frame

    def _create_metric_card(self, title: str, metric_id: str, initial_value: str, grid: QGridLayout, row: int, col: int) -> QFrame:
        """创建指标卡片"""
        colors = self._get_theme_colors()

        card = QFrame()
        card.setObjectName(f"{metric_id}_card")

        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(8)
        card_layout.setContentsMargins(15, 15, 15, 15)

        title_label = QLabel(title)
        self.metric_labels[metric_id] = title_label
        card_layout.addWidget(title_label)

        value_label = QLabel(initial_value)
        self.value_labels[metric_id] = value_label
        card_layout.addWidget(value_label)

        if metric_id in ['cpu', 'memory', 'disk']:
            progress = QProgressBar()
            progress.setRange(0, 100)
            progress.setValue(0)
            progress.setFixedHeight(8)
            progress.setTextVisible(False)

            if metric_id == 'cpu':
                self.cpu_progress = progress
            elif metric_id == 'memory':
                self.memory_progress = progress
            elif metric_id == 'disk':
                self.disk_progress = progress

            card_layout.addWidget(progress)

        card_layout.addStretch()

        grid.addWidget(card, row, col)
        return card

    def _create_resource_section(self) -> QWidget:
        """创建资源监控区域 - 使用富文本框显示"""
        colors = self._get_theme_colors()

        frame = QFrame()
        frame.setObjectName("resource_frame")
        self.monitor_frames.append(frame)

        layout = QVBoxLayout(frame)
        layout.setSpacing(15)

        header_layout = QHBoxLayout()

        title = QLabel("资源监控详情")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        header_layout.addWidget(title)

        header_layout.addStretch()

        self.refresh_interval_combo = QComboBox()
        self.refresh_interval_combo.addItems(["1秒", "2秒", "5秒", "10秒"])
        self.refresh_interval_combo.setCurrentText("2秒")
        self.refresh_interval_combo.currentTextChanged.connect(self._on_refresh_interval_changed)
        self.refresh_interval_combo.setFixedWidth(100)
        header_layout.addWidget(self.refresh_interval_combo)

        layout.addLayout(header_layout)

        self.resource_text = QTextEdit()
        self.resource_text.setReadOnly(True)
        self.resource_text.setMinimumHeight(200)
        layout.addWidget(self.resource_text)

        return frame

    def _create_process_section(self) -> QWidget:
        """创建进程监控区域"""
        colors = self._get_theme_colors()

        frame = QFrame()
        frame.setObjectName("process_frame")
        self.monitor_frames.append(frame)

        layout = QVBoxLayout(frame)
        layout.setSpacing(15)

        header_layout = QHBoxLayout()

        title = QLabel("📋 进程监控")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        header_layout.addWidget(title)

        header_layout.addStretch()

        self.process_filter_combo = QComboBox()
        self.process_filter_combo.addItems(["全部进程", "按CPU排序", "按内存排序"])
        self.process_filter_combo.setFixedWidth(120)
        header_layout.addWidget(self.process_filter_combo)

        self.process_search = QLineEdit()
        self.process_search.setPlaceholderText("搜索进程...")
        self.process_search.textChanged.connect(self._filter_processes)
        self.process_search.setFixedWidth(150)
        header_layout.addWidget(self.process_search)

        layout.addLayout(header_layout)

        self.process_table = QTableWidget()
        self.process_table.setColumnCount(6)
        self.process_table.setHorizontalHeaderLabels(["PID", "名称", "CPU%", "内存(MB)", "状态", "用户"])
        self.process_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.process_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.process_table.verticalHeader().setVisible(False)
        self.process_table.setMinimumHeight(250)
        # 使用主题颜色，不设置交替行颜色
        self.process_table.setAlternatingRowColors(False)

        header = self.process_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        header.setSectionResizeMode(5, QHeaderView.Stretch)
        header.setDefaultAlignment(Qt.AlignLeft)
        header.setMinimumHeight(35)

        self.process_table.setColumnWidth(0, 80)
        self.process_table.setColumnWidth(2, 80)
        self.process_table.setColumnWidth(3, 100)
        self.process_table.setColumnWidth(4, 90)

        self.process_table.verticalHeader().setDefaultSectionSize(32)

        layout.addWidget(self.process_table, 1)

        return frame

    def _create_alert_section(self) -> QWidget:
        """创建警报区域"""
        colors = self._get_theme_colors()

        frame = QFrame()
        frame.setObjectName("alert_frame")
        self.monitor_frames.append(frame)

        layout = QVBoxLayout(frame)
        layout.setSpacing(15)

        header_layout = QHBoxLayout()

        title = QLabel("🔔 警报与通知")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        header_layout.addWidget(title)

        header_layout.addStretch()

        self.clear_alerts_btn = QPushButton("清空警报")
        self.clear_alerts_btn.clicked.connect(self._clear_alerts)
        self.clear_alerts_btn.setFixedWidth(100)
        header_layout.addWidget(self.clear_alerts_btn)

        layout.addLayout(header_layout)

        self.alert_widget = QTextEdit()
        self.alert_widget.setReadOnly(True)
        self.alert_widget.setMaximumHeight(150)
        layout.addWidget(self.alert_widget)

        settings_layout = QHBoxLayout()

        settings_layout.addWidget(QLabel("CPU警报阈值:"))

        self.cpu_threshold_spin = QSpinBox()
        self.cpu_threshold_spin.setRange(0, 100)
        self.cpu_threshold_spin.setValue(int(self.alert_thresholds['cpu']))
        self.cpu_threshold_spin.setSuffix("%")
        self.cpu_threshold_spin.setFixedWidth(80)
        self.cpu_threshold_spin.valueChanged.connect(lambda v: self._update_threshold('cpu', v))
        settings_layout.addWidget(self.cpu_threshold_spin)

        settings_layout.addWidget(QLabel("内存警报阈值:"))

        self.memory_threshold_spin = QSpinBox()
        self.memory_threshold_spin.setRange(0, 100)
        self.memory_threshold_spin.setValue(int(self.alert_thresholds['memory']))
        self.memory_threshold_spin.setSuffix("%")
        self.memory_threshold_spin.setFixedWidth(80)
        self.memory_threshold_spin.valueChanged.connect(lambda v: self._update_threshold('memory', v))
        settings_layout.addWidget(self.memory_threshold_spin)

        settings_layout.addStretch()

        layout.addLayout(settings_layout)

        return frame

    def _setup_process_table(self):
        """设置进程表格"""
        self._update_process_list()

    def _setup_alert_table(self):
        """设置警报表格"""
        self.alert_table = QTableWidget()
        self.alert_table.setColumnCount(4)
        self.alert_table.setHorizontalHeaderLabels(["时间", "类型", "内容", "级别"])
        self.alert_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.alert_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.alert_table.verticalHeader().setVisible(False)

    def _find_monitor_widgets(self):
        """查找并存储需要更新的监控控件"""
        pass

    def _connect_signals(self):
        """连接信号"""
        pass

    def _on_refresh_interval_changed(self, interval: str):
        """刷新间隔改变"""
        if self._is_monitoring and self.monitor_timer:
            interval_map = {"1秒": 1000, "2秒": 2000, "5秒": 5000, "10秒": 10000}
            self.monitor_timer.setInterval(interval_map.get(interval, 2000))

    def _update_monitor_data(self):
        """更新监控数据"""
        try:
            self._update_all_metrics()
            self._update_system_uptime()
            self._update_process_list()
            self._check_alerts()
            self._update_last_update_time()
        except Exception as e:
            self.logger.error(f"更新监控数据失败: {e}")

    def _update_all_metrics(self):
        """更新所有指标 - 统一获取数据避免重复调用"""
        try:
            # 一次性获取所有数据
            cpu_percent = psutil.cpu_percent(interval=0.1)
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            net_io = psutil.net_io_counters()

            # 更新历史记录
            self.cpu_history.append(cpu_percent)
            self.memory_history.append(mem.percent)
            self.disk_history.append(disk.percent)
            self.network_sent_history.append(net_io.bytes_sent)
            self.network_recv_history.append(net_io.bytes_recv)

            colors = self._get_theme_colors()

            # 更新CPU卡片
            self.value_labels['cpu'].setText(f"{cpu_percent:.1f}%")
            if self.cpu_progress:
                self.cpu_progress.setValue(int(cpu_percent))
            if cpu_percent > self.alert_thresholds['cpu']:
                self.value_labels['cpu'].setStyleSheet(f"color: #ff5252; font-size: 28px; font-weight: bold;")
            else:
                self.value_labels['cpu'].setStyleSheet(f"color: {colors.get('primary', '#4a90d9')}; font-size: 28px; font-weight: bold;")

            # 更新内存卡片
            self.value_labels['memory'].setText(f"{mem.percent:.1f}%")
            if self.memory_progress:
                self.memory_progress.setValue(int(mem.percent))
            if mem.percent > self.alert_thresholds['memory']:
                self.value_labels['memory'].setStyleSheet(f"color: #ff5252; font-size: 28px; font-weight: bold;")
            else:
                self.value_labels['memory'].setStyleSheet(f"color: {colors.get('primary', '#4a90d9')}; font-size: 28px; font-weight: bold;")

            # 更新磁盘卡片
            self.value_labels['disk'].setText(f"{disk.percent:.1f}%")
            if self.disk_progress:
                self.disk_progress.setValue(int(disk.percent))
            if disk.percent > self.alert_thresholds['disk']:
                self.value_labels['disk'].setStyleSheet(f"color: #ff5252; font-size: 28px; font-weight: bold;")
            else:
                self.value_labels['disk'].setStyleSheet(f"color: {colors.get('primary', '#4a90d9')}; font-size: 28px; font-weight: bold;")

            # 更新网络卡片
            self.value_labels['network'].setText("正常")

            # 更新富文本详情
            freq_text = f"{cpu_freq.current:.0f} MHz" if cpu_freq else "N/A"
            html = f"""
            <table width="100%" cellpadding="8" cellspacing="0">
                <tr>
                    <td width="25%" valign="top">
                        <b>CPU</b><br>
                        核心数: {cpu_count}<br>
                        频率: {freq_text}<br>
                        使用率: {cpu_percent:.1f}%
                    </td>
                    <td width="25%" valign="top">
                        <b>内存</b><br>
                        总计: {self._format_bytes(mem.total)}<br>
                        已用: {self._format_bytes(mem.used)} ({mem.percent:.1f}%)<br>
                        可用: {self._format_bytes(mem.available)}
                    </td>
                    <td width="25%" valign="top">
                        <b>磁盘</b><br>
                        总计: {self._format_bytes(disk.total)}<br>
                        已用: {self._format_bytes(disk.used)} ({disk.percent:.1f}%)<br>
                        可用: {self._format_bytes(disk.free)}
                    </td>
                    <td width="25%" valign="top">
                        <b>网络</b><br>
                        发送: {self._format_bytes(net_io.bytes_sent)}<br>
                        接收: {self._format_bytes(net_io.bytes_recv)}<br>
                        数据包: {net_io.packets_sent + net_io.packets_recv}
                    </td>
                </tr>
            </table>
            """
            self.resource_text.setHtml(html)

        except Exception as e:
            self.logger.error(f"更新指标失败: {e}")

    def _update_system_uptime(self):
        """更新系统运行时间"""
        boot_time = datetime.fromtimestamp(psutil.boot_time())
        uptime = datetime.now() - boot_time

        days = uptime.days
        hours, remainder = divmod(uptime.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        self.uptime_label.setText(f"运行时间: {days}天 {hours}小时 {minutes}分")

        try:
            load_avg = os.getloadavg()
            self.load_avg_label.setText(f"负载: {load_avg[0]:.2f} {load_avg[1]:.2f} {load_avg[2]:.2f}")
        except:
            self.load_avg_label.setText("负载: N/A")

    def _update_process_list(self):
        """更新进程列表"""
        filter_type = self.process_filter_combo.currentText()
        search_text = self.process_search.text().lower()

        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_info', 'status', 'username']):
            try:
                pinfo = proc.info
                if search_text and search_text not in pinfo['name'].lower():
                    continue

                processes.append((
                    pinfo['pid'],
                    pinfo['name'],
                    pinfo['cpu_percent'] or 0,
                    pinfo['memory_info'].rss / (1024 * 1024) if pinfo['memory_info'] else 0,
                    pinfo['status'],
                    pinfo['username'] or 'Unknown'
                ))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        if filter_type == "按CPU排序":
            processes.sort(key=lambda x: x[2], reverse=True)
        elif filter_type == "按内存排序":
            processes.sort(key=lambda x: x[3], reverse=True)

        self.process_table.setRowCount(len(processes))
        for i, proc in enumerate(processes[:100]):
            self.process_table.setItem(i, 0, QTableWidgetItem(str(proc[0])))
            self.process_table.setItem(i, 1, QTableWidgetItem(proc[1]))
            self.process_table.setItem(i, 2, QTableWidgetItem(f"{proc[2]:.1f}"))
            self.process_table.setItem(i, 3, QTableWidgetItem(f"{proc[3]:.1f}"))
            self.process_table.setItem(i, 4, QTableWidgetItem(proc[4]))
            self.process_table.setItem(i, 5, QTableWidgetItem(proc[5]))

    def _filter_processes(self, text: str):
        """筛选进程"""
        self._update_process_list()

    def _check_alerts(self):
        """检查警报"""
        cpu_percent = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage('/')

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if cpu_percent > self.alert_thresholds['cpu']:
            self._add_alert(timestamp, "CPU", f"CPU使用率 {cpu_percent:.1f}% 超过阈值 {self.alert_thresholds['cpu']:.1f}%", "warning")

        if mem.percent > self.alert_thresholds['memory']:
            self._add_alert(timestamp, "内存", f"内存使用率 {mem.percent:.1f}% 超过阈值 {self.alert_thresholds['memory']:.1f}%", "warning")

        if disk.percent > self.alert_thresholds['disk']:
            self._add_alert(timestamp, "磁盘", f"磁盘使用率 {disk.percent:.1f}% 超过阈值 {self.alert_thresholds['disk']:.1f}%", "critical")

    def _add_alert(self, timestamp: str, alert_type: str, message: str, level: str):
        """添加警报"""
        level_icon = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}.get(level, "ℹ️")
        alert_text = f"[{timestamp}] {level_icon} [{alert_type}] {message}\n"

        current_text = self.alert_widget.toPlainText()
        lines = current_text.split('\n') if current_text else []
        lines.insert(0, alert_text.rstrip())

        if len(lines) > 50:
            lines = lines[:50]

        self.alert_widget.setPlainText('\n'.join(lines))

        self.alerts.append({
            'timestamp': timestamp,
            'type': alert_type,
            'message': message,
            'level': level
        })

    def _clear_alerts(self):
        """清空警报"""
        self.alert_widget.clear()
        self.alerts.clear()

    def _update_threshold(self, metric: str, value: float):
        """更新警报阈值"""
        self.alert_thresholds[metric] = value

    def _update_last_update_time(self):
        """更新最后更新时间"""
        self.last_update_label.setText(f"最后更新: {datetime.now().strftime('%H:%M:%S')}")

    def _format_bytes(self, bytes_value: int) -> str:
        """格式化字节数"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_value < 1024.0:
                return f"{bytes_value:.1f} {unit}"
            bytes_value /= 1024.0
        return f"{bytes_value:.1f} PB"

    def closeEvent(self, event):
        """关闭事件"""
        if hasattr(self, 'monitor_timer'):
            self.monitor_timer.stop()
        event.accept()
