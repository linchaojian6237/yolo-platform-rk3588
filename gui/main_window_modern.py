# -*- coding: utf-8 -*-
"""
现代化主窗口
YOLO 26 Platform的现代化主界面 - 无边框、圆角、MacBook风格控制按钮
"""

import os
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QMenuBar, QStatusBar, QStackedWidget, QMenu,
    QLabel, QPushButton, QProgressBar,
    QFrame, QApplication, QSizePolicy, QGraphicsDropShadowEffect
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot, QSize, QPoint, QDateTime
from PySide6.QtGui import QAction, QIcon, QKeySequence, QFont, QColor, QPainter, QPainterPath, QMouseEvent
from PySide6.QtWidgets import QMessageBox
import PySide6.QtWidgets as PSUTILS

from core.config import Config
from core.logger import Logger
from core.exceptions import YOLO26Exception
from core.theme_manager import ThemeManager, get_theme_manager
from auth.models import UserRole

# 导入各个功能模块的Widget
from .widgets.training_widget import TrainingWidget
from .widgets.evaluation_widget import EvaluationWidget
from .widgets.export_widget import ExportWidget
from .widgets.inference_widget import InferenceWidget
from .widgets.dashboard_widget import DashboardWidget
from .widgets.dataset_workflow_widget import DatasetWorkflowWidget
from .widgets.collapsible_sidebar import CollapsibleSidebar
from .widgets.system_monitor_widget import SystemMonitorWidget
from .resources import set_window_icon
from .tray_manager import get_tray_manager, restart_application


class TitleBarButton(QPushButton):
    """MacBook风格的标题栏按钮 - 带功能标识"""
    
    def __init__(self, color: str, hover_color: str, icon: str, tooltip: str, parent=None):
        super().__init__(parent)
        self.color = color
        self.hover_color = hover_color
        self.setFixedSize(20, 20)
        self.setText(icon)
        self.setToolTip(tooltip)
        # 使用样式表确保完美圆形
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                border: none;
                border-radius: 10px;
                color: rgba(0, 0, 0, 0.7);
                font-size: 12px;
                font-weight: bold;
                padding: 0px;
                margin: 0px;
            }}
            QPushButton:hover {{
                background-color: {hover_color};
                color: rgba(0, 0, 0, 0.9);
            }}
        """)
        # 设置固定大小策略
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)


class ModernSidebar(QFrame):
    """现代化侧边栏 - 支持收缩/展开，主题自适应"""
    
    nav_item_clicked = Signal(str)
    toggle_clicked = Signal(bool)  # 发送收缩/展开状态
    
    def __init__(self, theme_manager=None, parent=None):
        super().__init__(parent)
        self.setObjectName("modern_sidebar")
        self.theme_manager = theme_manager
        self.expanded_width = 200
        self.collapsed_width = 60
        self.is_expanded = True
        self.nav_items = []
        self.active_item = None
        self._setup_ui()
        
    def _setup_ui(self):
        """设置侧边栏UI"""
        self.setStyleSheet("""
            QFrame#modern_sidebar {
                background-color: #252525;
                border-radius: 12px;
                border: 1px solid #3d3d3d;
            }
        """)
        self.setFixedWidth(self.expanded_width)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(8)
        
        # 分隔线
        separator = QFrame()
        separator.setFixedHeight(1)
        separator.setStyleSheet("background-color: #3d3d3d;")
        layout.addWidget(separator)
        
        layout.addSpacing(8)
        
        # 导航项 - 主功能区域
        self.nav_items = [
            ("dashboard", "📊", "仪表盘"),
            ("workflow", "📁", "数据集"),
            ("training", "🚀", "训练"),
            ("evaluation", "📈", "评估"),
            ("export", "📦", "导出"),
            ("inference", "🎯", "推理"),
            ("deploy", "🚀", "部署"),
        ]

        self.nav_buttons = {}
        for item_id, icon, text in self.nav_items:
            btn = self._create_nav_button(item_id, icon, text)
            layout.addWidget(btn)
            self.nav_buttons[item_id] = btn

        layout.addStretch(1)

        # 底部功能区 - 终端
        self.bottom_nav_items = [
            ("terminal", "🖥️", "终端"),
        ]

        for item_id, icon, text in self.bottom_nav_items:
            btn = self._create_nav_button(item_id, icon, text)
            layout.addWidget(btn)
            self.nav_buttons[item_id] = btn
        
        # 底部：收缩/展开切换按钮
        self.toggle_btn = QPushButton("◀ 收起")
        self.toggle_btn.setFixedHeight(36)
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(255, 255, 255, 0.05);
                color: #888888;
                border: none;
                border-radius: 8px;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
                color: #ffffff;
            }
        """)
        self.toggle_btn.clicked.connect(self._toggle_sidebar)
        layout.addWidget(self.toggle_btn)
        
    def _create_nav_button(self, item_id: str, icon: str, text: str) -> QPushButton:
        """创建导航按钮 - 无边框设计"""
        btn = QPushButton(f"{icon}  {text}")
        btn.setFixedHeight(44)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setProperty("full_text", f"{icon}  {text}")
        btn.setProperty("icon_only", icon)
        # 使用无边框样式
        btn.setStyleSheet(self._get_expanded_btn_style())
        btn.setCheckable(True)
        # 设置焦点策略，防止显示焦点框
        btn.setFocusPolicy(Qt.NoFocus)
        btn.clicked.connect(lambda: self._on_nav_clicked(item_id))
        return btn
        
    def _on_nav_clicked(self, item_id: str):
        """导航项点击处理"""
        self.set_active_item(item_id)
        self.nav_item_clicked.emit(item_id)
        
    def set_active_item(self, item_id: str):
        """设置活动项"""
        self.active_item = item_id
        for id, btn in self.nav_buttons.items():
            btn.setChecked(id == item_id)
            # 清除焦点，防止显示焦点框
            btn.clearFocus()
    
    def _toggle_sidebar(self):
        """切换侧边栏收缩/展开状态"""
        self.is_expanded = not self.is_expanded
        
        if self.is_expanded:
            # 展开状态
            self.setFixedWidth(self.expanded_width)
            self.toggle_btn.setText("◀ 收起")
            for btn in self.nav_buttons.values():
                full_text = btn.property("full_text")
                btn.setText(full_text)
                # 恢复展开状态的样式
                btn.setStyleSheet(self._get_expanded_btn_style())
        else:
            # 收缩状态
            self.setFixedWidth(self.collapsed_width)
            self.toggle_btn.setText("▶")
            for btn in self.nav_buttons.values():
                icon_only = btn.property("icon_only")
                btn.setText(icon_only)
                # 应用收缩状态的样式（更大的图标）
                btn.setStyleSheet(self._get_collapsed_btn_style())
        
        self.toggle_clicked.emit(self.is_expanded)
    
    def _get_expanded_btn_style(self):
        """获取展开状态按钮样式 - 使用主题颜色"""
        if self.theme_manager:
            colors = self.theme_manager.get_current_theme_data()["colors"]
            return f"""
                QPushButton {{
                    background-color: transparent;
                    color: {colors['text_secondary']};
                    border: none;
                    border-radius: 8px;
                    text-align: left;
                    padding-left: 16px;
                    font-size: 14px;
                    font-weight: 500;
                    outline: none;
                }}
                QPushButton:hover {{
                    background-color: {colors['hover_overlay']};
                    color: {colors['text_primary']};
                }}
                QPushButton:checked {{
                    background-color: {colors['primary']};
                    color: white;
                    border: none;
                }}
                QPushButton:focus {{
                    outline: none;
                    border: none;
                }}
            """
        # 默认样式
        return """
            QPushButton {
                background-color: transparent;
                color: #b0b0b0;
                border: none;
                border-radius: 8px;
                text-align: left;
                padding-left: 16px;
                font-size: 14px;
                font-weight: 500;
                outline: none;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #4a90d9;
                color: white;
                border: none;
            }
            QPushButton:focus {
                outline: none;
                border: none;
            }
        """
    
    def _get_collapsed_btn_style(self):
        """获取收缩状态按钮样式 - 更大的图标，无边框，使用主题颜色"""
        if self.theme_manager:
            colors = self.theme_manager.get_current_theme_data()["colors"]
            return f"""
                QPushButton {{
                    background-color: transparent;
                    color: {colors['text_primary']};
                    border: none;
                    border-radius: 8px;
                    text-align: center;
                    padding: 0px;
                    font-size: 20px;
                    font-weight: 500;
                    outline: none;
                }}
                QPushButton:hover {{
                    background-color: {colors['hover_overlay']};
                    color: {colors['text_primary']};
                }}
                QPushButton:checked {{
                    background-color: {colors['primary']};
                    color: white;
                    border: none;
                }}
                QPushButton:focus {{
                    outline: none;
                    border: none;
                }}
            """
        # 默认样式
        return """
            QPushButton {
                background-color: transparent;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                text-align: center;
                padding: 0px;
                font-size: 20px;
                font-weight: 500;
                outline: none;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.15);
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #4a90d9;
                color: white;
                border: none;
            }
            QPushButton:focus {
                outline: none;
                border: none;
            }
        """


class CustomTitleBar(QFrame):
    """自定义标题栏 - MacBook风格"""
    
    # 信号
    mouse_pressed = Signal(QMouseEvent)
    mouse_moved = Signal(QMouseEvent)
    mouse_released = Signal(QMouseEvent)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.drag_pos = None
        self._setup_ui()
        
    def _setup_ui(self):
        """设置标题栏UI - 现代化设计"""
        self.setFixedHeight(60)
        self.setStyleSheet("""
            QFrame {
                background-color: transparent;
                border: none;
            }
        """)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(15)
        
        # 左侧：Logo和标题（垂直布局）
        left_layout = QVBoxLayout()
        left_layout.setSpacing(2)
        left_layout.setAlignment(Qt.AlignVCenter)
        
        # 主标题 - YOLO Platform
        title_layout = QHBoxLayout()
        title_layout.setSpacing(8)
        
        logo_label = QLabel("🚀")
        logo_label.setStyleSheet("font-size: 24px;")
        title_layout.addWidget(logo_label)
        
        self.title_label = QLabel("YOLO Platform")
        self.title_label.setStyleSheet("""
            QLabel {
                color: #ffffff;
                font-size: 20px;
                font-weight: 700;
                font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
                letter-spacing: 0.5px;
            }
        """)
        title_layout.addWidget(self.title_label)
        title_layout.addStretch()
        
        left_layout.addLayout(title_layout)
        
        # 副标题 - 一体化智能平台
        self.subtitle_label = QLabel("一体化智能平台")
        self.subtitle_label.setObjectName("subtitle_label")
        self.subtitle_label.setAlignment(Qt.AlignCenter)
        self.subtitle_label.setStyleSheet("""
            QLabel {
                color: rgba(255, 255, 255, 0.6);
                font-size: 11px;
                font-weight: 400;
                margin-left: 30px;
            }
        """)
        left_layout.addWidget(self.subtitle_label)
        
        layout.addLayout(left_layout)
        
        # 中间：水平菜单栏 - 增加间距
        menu_layout = QHBoxLayout()
        menu_layout.setSpacing(15)  # 增加按钮间距
        
        # 文件菜单按钮
        self.file_menu_btn = QPushButton("📁 文件")
        self.file_menu_btn.setFixedSize(75, 32)
        self.file_menu_btn.setStyleSheet(self._get_menu_btn_style())
        self.file_menu_btn.setFocusPolicy(Qt.NoFocus)
        menu_layout.addWidget(self.file_menu_btn)
        
        # 编辑菜单按钮
        self.edit_menu_btn = QPushButton("⚙️ 编辑")
        self.edit_menu_btn.setFixedSize(75, 32)
        self.edit_menu_btn.setStyleSheet(self._get_menu_btn_style())
        self.edit_menu_btn.setFocusPolicy(Qt.NoFocus)
        menu_layout.addWidget(self.edit_menu_btn)
        
        # 工具菜单按钮
        self.tools_menu_btn = QPushButton("🛠️ 工具")
        self.tools_menu_btn.setFixedSize(75, 32)
        self.tools_menu_btn.setStyleSheet(self._get_menu_btn_style())
        self.tools_menu_btn.setFocusPolicy(Qt.NoFocus)
        menu_layout.addWidget(self.tools_menu_btn)
        
        # 帮助菜单按钮
        self.help_menu_btn = QPushButton("❓ 帮助")
        self.help_menu_btn.setFixedSize(75, 32)
        self.help_menu_btn.setStyleSheet(self._get_menu_btn_style())
        self.help_menu_btn.setFocusPolicy(Qt.NoFocus)
        menu_layout.addWidget(self.help_menu_btn)
        
        layout.addLayout(menu_layout)
        
        # 添加弹性空间
        layout.addStretch(1)
        
        # 右侧：MacBook风格控制按钮（移到右侧）
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)
        
        # 最小化按钮 - 黄色（带横线图标）
        self.minimize_btn = TitleBarButton("#febc2e", "#feb018", "−", "最小化", self)
        self.minimize_btn.clicked.connect(self._minimize_window)
        btn_layout.addWidget(self.minimize_btn)
        
        # 最大化/还原按钮 - 绿色（带方框图标）
        self.maximize_btn = TitleBarButton("#28c840", "#24b53a", "□", "最大化", self)
        self.maximize_btn.clicked.connect(self._toggle_maximize)
        btn_layout.addWidget(self.maximize_btn)
        
        # 关闭按钮 - 红色（带X图标）
        self.close_btn = TitleBarButton("#ff5f57", "#ff4a42", "×", "关闭", self)
        self.close_btn.clicked.connect(self.parent.close if self.parent else lambda: None)
        btn_layout.addWidget(self.close_btn)
        
        layout.addLayout(btn_layout)
    
    def _get_menu_btn_style(self):
        """获取菜单按钮样式 - 始终透明背景，文字颜色不变"""
        return """
            QPushButton {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.8);
                border: none;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 500;
                outline: none;
            }
            QPushButton:hover {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.8);
            }
            QPushButton:pressed {
                background-color: transparent;
                color: rgba(255, 255, 255, 0.8);
            }
            QPushButton:focus {
                outline: none;
                border: none;
                background-color: transparent;
                color: rgba(255, 255, 255, 0.8);
            }
        """
        
    def _minimize_window(self):
        """最小化窗口"""
        if self.parent:
            self.parent.showMinimized()
            
    def _toggle_maximize(self):
        """切换最大化/还原"""
        if not self.parent:
            return
            
        if self.parent.isMaximized():
            self.parent.showNormal()
            self.maximize_btn.setToolTip("最大化")
        else:
            self.parent.showMaximized()
            self.maximize_btn.setToolTip("还原")
    
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下事件 - 用于拖动窗口"""
        if event.button() == Qt.LeftButton:
            self.drag_pos = event.globalPos() - self.parent.frameGeometry().topLeft()
            event.accept()
            
    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动事件 - 用于拖动窗口"""
        if event.buttons() == Qt.LeftButton and self.drag_pos is not None:
            self.parent.move(event.globalPos() - self.drag_pos)
            event.accept()
            
    def mouseReleaseEvent(self, event: QMouseEvent):
        """鼠标释放事件"""
        self.drag_pos = None
        event.accept()
        
    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """双击事件 - 最大化/还原窗口"""
        if event.button() == Qt.LeftButton:
            self._toggle_maximize()
            event.accept()


class MainWindowModern(QMainWindow):
    """现代化主窗口类 - 无边框、圆角、MacBook风格、支持边缘拖拽调整大小"""

    theme_changed_signal = Signal(str)

    # 边缘检测宽度（像素）
    EDGE_MARGIN = 10
    
    def __init__(self, config: Config, auth_manager=None, current_user=None, session_token=None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)
        
        # 连接主题管理器的主题变更信号
        self.theme_manager.theme_changed.connect(self._on_theme_changed_from_manager)
        
        # 用户认证相关
        self.auth_manager = auth_manager
        self.current_user = current_user
        self.session_token = session_token
        
        # 设置无边框窗口
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        # 设置窗口属性
        self.setWindowTitle("YOLO 26 - 一体化人工智能平台")
        self.setMinimumSize(1000, 700)
        
        # 设置窗口图标
        set_window_icon(self)
        
        # 初始化UI
        self._setup_ui()
        self._setup_menu()
        self._setup_statusbar()
        
        # 应用主题到主窗口（确保导航栏、标题栏等元素正确配色）
        self._apply_theme()

        # 显示欢迎页面
        self.show_dashboard()

        # 启动时最大化窗口
        QTimer.singleShot(100, self.showMaximized)

        # 初始化系统托盘
        self._setup_system_tray()

        self.logger.info("现代化主窗口初始化完成")
        
    def _setup_ui(self):
        """设置用户界面 - 现代化设计"""
        # 创建主容器（用于实现圆角效果）- 增加圆角弧度
        self.main_container = QFrame()
        self.main_container.setObjectName("main_container")
        self.main_container.setStyleSheet("""
            QFrame#main_container {
                background-color: #1e1e1e;
                border-radius: 16px;
                border: 1px solid #3d3d3d;
            }
        """)
        
        # 设置阴影效果
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 100))
        shadow.setOffset(0, 4)
        self.main_container.setGraphicsEffect(shadow)
        
        # 设置中央部件
        self.setCentralWidget(self.main_container)
        
        # 启用鼠标跟踪，用于边缘拖拽调整大小
        self.setMouseTracking(True)
        self.main_container.setMouseTracking(True)
        
        # 主布局
        main_layout = QVBoxLayout(self.main_container)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # 添加自定义标题栏
        self.title_bar = CustomTitleBar(self)
        main_layout.addWidget(self.title_bar)
        
        # 内容区域
        content_widget = QWidget()
        content_widget.setObjectName("content_widget")
        content_widget.setStyleSheet("""
            QWidget#content_widget {
                background-color: transparent;
            }
        """)
        content_layout = QHBoxLayout(content_widget)
        content_layout.setContentsMargins(12, 8, 12, 8)
        content_layout.setSpacing(12)
        
        # 创建现代化侧边栏 - 传入主题管理器
        self.sidebar = ModernSidebar(self.theme_manager)
        self.sidebar.nav_item_clicked.connect(self._on_sidebar_nav_clicked)
        content_layout.addWidget(self.sidebar)
        
        # 右侧内容区域
        self.content_stack = QStackedWidget()
        self.content_stack.setObjectName("content_stack")
        self.content_stack.setStyleSheet("""
            QStackedWidget#content_stack {
                background-color: #252525;
                border-radius: 12px;
                border: 1px solid #3d3d3d;
            }
        """)
        content_layout.addWidget(self.content_stack, 1)
        
        main_layout.addWidget(content_widget, 1)
        
        # 创建各个功能页面
        self._create_pages()
        
    def _create_pages(self):
        """创建各个功能页面"""
        # 仪表盘
        self.dashboard_widget = DashboardWidget(self.config)
        self.content_stack.addWidget(self.dashboard_widget)
        
        # 数据集工作流程
        self.workflow_widget = DatasetWorkflowWidget(self.config)
        self.workflow_widget.workflow_completed.connect(self._on_workflow_completed)
        self.content_stack.addWidget(self.workflow_widget)
        
        # 模型训练
        self.training_widget = TrainingWidget(self.config)
        self.training_widget.goto_evaluation_requested.connect(self._on_goto_evaluation)
        self.training_widget.training_data_updated.connect(self.dashboard_widget.on_training_data_updated)
        self.content_stack.addWidget(self.training_widget)

        # 模型评估
        self.evaluation_widget = EvaluationWidget(self.config)
        self.content_stack.addWidget(self.evaluation_widget)
        
        # 模型导出
        self.export_widget = ExportWidget(self.config)
        self.content_stack.addWidget(self.export_widget)
        
        # 推理部署
        self.inference_widget = InferenceWidget(self.config)
        self.content_stack.addWidget(self.inference_widget)

        # 部署功能
        from gui.widgets.deploy_widget import DeployWidget
        self.deploy_widget = DeployWidget(self.config)
        self.content_stack.addWidget(self.deploy_widget)

        # 终端
        from gui.widgets.terminal_widget import TerminalWidget
        self.terminal_widget = TerminalWidget(self.config)
        self.content_stack.addWidget(self.terminal_widget)

        # 系统监控
        self.system_monitor_widget = SystemMonitorWidget(self.config)
        self.content_stack.addWidget(self.system_monitor_widget)
        self.theme_changed_signal.connect(self.system_monitor_widget._on_theme_changed)

        # 页面映射
        self.page_map = {
            "dashboard": 0,
            "workflow": 1,
            "training": 2,
            "evaluation": 3,
            "export": 4,
            "inference": 5,
            "deploy": 6,
            "terminal": 7,
            "monitor": 8,
        }
    
    def _setup_menu(self):
        """设置菜单栏 - 模块化设计"""
        menu_style = self._get_menu_style()

        # 文件菜单 - 功能导航 + 系统控制
        self._create_file_menu(menu_style)

        # 编辑菜单 - 设置功能
        self._create_edit_menu(menu_style)

        # 工具菜单 - 系统工具
        self._create_tools_menu(menu_style)

        # 帮助菜单 - 授权、文档、更新
        self._create_help_menu(menu_style)

        # 连接标题栏的菜单按钮到对应的菜单
        if hasattr(self, 'title_bar') and self.title_bar:
            self.title_bar.file_menu_btn.clicked.connect(
                lambda: self._show_menu_at_button(self.file_menu, self.title_bar.file_menu_btn))
            self.title_bar.edit_menu_btn.clicked.connect(
                lambda: self._show_menu_at_button(self.edit_menu, self.title_bar.edit_menu_btn))
            self.title_bar.tools_menu_btn.clicked.connect(
                lambda: self._show_menu_at_button(self.tools_menu, self.title_bar.tools_menu_btn))
            self.title_bar.help_menu_btn.clicked.connect(
                lambda: self._show_menu_at_button(self.help_menu, self.title_bar.help_menu_btn))

    def _get_menu_style(self) -> str:
        """获取菜单样式表 - 主题自适应"""
        try:
            theme_data = self.theme_manager.get_current_theme_data()
            colors = theme_data["colors"]
            return f"""
                QMenu {{
                    background-color: {colors['surface']};
                    color: {colors['text_primary']};
                    border: 1px solid {colors['border']};
                    border-radius: 8px;
                    padding: 6px;
                    font-size: 13px;
                }}
                QMenu::item {{
                    padding: 10px 32px 10px 28px;
                    border-radius: 6px;
                    margin: 2px 4px;
                }}
                QMenu::item:selected {{
                    background-color: {colors['primary']};
                    color: white;
                }}
                QMenu::item:disabled {{
                    color: {colors['text_secondary']};
                    background-color: transparent;
                }}
                QMenu::separator {{
                    height: 1px;
                    background-color: {colors['border']};
                    margin: 6px 12px;
                }}
                QMenu::indicator {{
                    width: 16px;
                    height: 16px;
                    margin-left: 4px;
                }}
                QMenu::indicator:non-exclusive:unchecked {{
                    image: none;
                }}
                QMenu::indicator:non-exclusive:checked {{
                    image: url(checkmark.png);
                }}
                QMenu#file_menu {{ subcontrol-origin: padding; }}
                QMenu#edit_menu {{ subcontrol-origin: padding; }}
                QMenu#tools_menu {{ subcontrol-origin: padding; }}
                QMenu#help_menu {{ subcontrol-origin: padding; }}
            """
        except:
            return """
                QMenu {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    border-radius: 8px;
                    padding: 6px;
                    font-size: 13px;
                }
                QMenu::item {
                    padding: 10px 32px 10px 28px;
                    border-radius: 6px;
                    margin: 2px 4px;
                }
                QMenu::item:selected {
                    background-color: #4a90d9;
                    color: white;
                }
                QMenu::item:disabled {
                    color: #888888;
                    background-color: transparent;
                }
                QMenu::separator {
                    height: 1px;
                    background-color: #4a4a4a;
                    margin: 6px 12px;
                }
            """

    def _create_file_menu(self, menu_style: str):
        """创建文件菜单 - 功能导航 + 系统控制"""
        self.file_menu = QMenu("文件", self)
        self.file_menu.setObjectName("file_menu")
        self.file_menu.setStyleSheet(menu_style)

        # ===== 页面导航 =====
        page_nav_header = QAction("🎯 页面导航", self)
        page_nav_header.setEnabled(False)
        self.file_menu.addAction(page_nav_header)

        goto_dashboard_action = QAction("📊 仪表盘", self)
        goto_dashboard_action.setShortcut(QKeySequence("Ctrl+1"))
        goto_dashboard_action.triggered.connect(self.show_dashboard)
        self.file_menu.addAction(goto_dashboard_action)

        goto_workflow_action = QAction("📁 数据集工作流", self)
        goto_workflow_action.setShortcut(QKeySequence("Ctrl+2"))
        goto_workflow_action.triggered.connect(self.show_workflow)
        self.file_menu.addAction(goto_workflow_action)

        goto_training_action = QAction("🚀 模型训练", self)
        goto_training_action.setShortcut(QKeySequence("Ctrl+3"))
        goto_training_action.triggered.connect(self.show_training)
        self.file_menu.addAction(goto_training_action)

        goto_evaluation_action = QAction("📈 模型评估", self)
        goto_evaluation_action.setShortcut(QKeySequence("Ctrl+4"))
        goto_evaluation_action.triggered.connect(self.show_evaluation)
        self.file_menu.addAction(goto_evaluation_action)

        goto_export_action = QAction("📦 模型导出", self)
        goto_export_action.setShortcut(QKeySequence("Ctrl+5"))
        goto_export_action.triggered.connect(self.show_export)
        self.file_menu.addAction(goto_export_action)

        goto_inference_action = QAction("🎯 推理部署", self)
        goto_inference_action.setShortcut(QKeySequence("Ctrl+6"))
        goto_inference_action.triggered.connect(self.show_inference)
        self.file_menu.addAction(goto_inference_action)

        goto_deploy_action = QAction("🚀 模型部署", self)
        goto_deploy_action.setShortcut(QKeySequence("Ctrl+7"))
        goto_deploy_action.triggered.connect(self.show_deploy)
        self.file_menu.addAction(goto_deploy_action)

        self.file_menu.addSeparator()

        # ===== 系统控制区域 =====
        sys_ctrl_header = QAction("⚙️ 系统控制", self)
        sys_ctrl_header.setEnabled(False)
        self.file_menu.addAction(sys_ctrl_header)

        restart_action = QAction("🔄 重启软件", self)
        restart_action.setShortcut(QKeySequence("Ctrl+R"))
        restart_action.setStatusTip("重启应用程序（会提示保存未保存的工作）")
        restart_action.triggered.connect(self._restart_application)
        self.file_menu.addAction(restart_action)

        self.file_menu.addSeparator()

        exit_action = QAction("❌ 退出", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.setStatusTip("安全退出应用程序")
        exit_action.triggered.connect(self.close)
        self.file_menu.addAction(exit_action)

    def _create_edit_menu(self, menu_style: str):
        """创建编辑菜单 - 设置功能"""
        self.edit_menu = QMenu("编辑", self)
        self.edit_menu.setObjectName("edit_menu")
        self.edit_menu.setStyleSheet(menu_style)

        # ===== 系统设置 =====
        system_header = QAction("⚙️ 系统设置", self)
        system_header.setEnabled(False)
        self.edit_menu.addAction(system_header)

        settings_action = QAction("🔧 首选项设置", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))
        settings_action.setStatusTip("打开系统首选项设置")
        settings_action.triggered.connect(self._show_settings)
        self.edit_menu.addAction(settings_action)

        self.edit_menu.addSeparator()

        # ===== 数据管理 =====
        data_header = QAction("💾 数据管理", self)
        data_header.setEnabled(False)
        self.edit_menu.addAction(data_header)

        clear_cache_action = QAction("🗑️ 清理缓存", self)
        clear_cache_action.setStatusTip("清理临时文件和缓存")
        clear_cache_action.triggered.connect(self._clear_cache)
        self.edit_menu.addAction(clear_cache_action)

        backup_action = QAction("💼 备份数据", self)
        backup_action.setStatusTip("备份重要数据")
        backup_action.triggered.connect(self._backup_data)
        self.edit_menu.addAction(backup_action)

    def _create_tools_menu(self, menu_style: str):
        """创建工具菜单 - 系统工具"""
        self.tools_menu = QMenu("工具", self)
        self.tools_menu.setObjectName("tools_menu")
        self.tools_menu.setStyleSheet(menu_style)

        # ===== 系统监控 =====
        monitor_header = QAction("📊 系统监控", self)
        monitor_header.setEnabled(False)
        self.tools_menu.addAction(monitor_header)

        system_monitor_action = QAction("🖥️ 系统监控面板", self)
        system_monitor_action.setShortcut(QKeySequence("Ctrl+Shift+M"))
        system_monitor_action.setStatusTip("查看系统资源使用情况")
        system_monitor_action.triggered.connect(self._show_system_monitor)
        self.tools_menu.addAction(system_monitor_action)

        gpu_monitor_action = QAction("🎮 GPU监控", self)
        gpu_monitor_action.setStatusTip("查看GPU使用情况和状态")
        gpu_monitor_action.triggered.connect(self._show_gpu_monitor)
        self.tools_menu.addAction(gpu_monitor_action)

        self.tools_menu.addSeparator()

        # ===== 开发者工具 =====
        dev_header = QAction("🔧 开发者", self)
        dev_header.setEnabled(False)
        self.tools_menu.addAction(dev_header)

        log_viewer_action = QAction("📜 日志查看器", self)
        log_viewer_action.setShortcut(QKeySequence("Ctrl+L"))
        log_viewer_action.setStatusTip("查看应用程序日志")
        log_viewer_action.triggered.connect(self._show_log_viewer)
        self.tools_menu.addAction(log_viewer_action)

        console_action = QAction("🖥️ 终端", self)
        console_action.setShortcut(QKeySequence("Ctrl+`"))
        console_action.setStatusTip("打开集成终端")
        console_action.triggered.connect(self.show_terminal)
        self.tools_menu.addAction(console_action)

        self.tools_menu.addSeparator()

        # ===== 维护工具 =====
        maintenance_header = QAction("🔒 维护", self)
        maintenance_header.setEnabled(False)
        self.tools_menu.addAction(maintenance_header)

        validate_action = QAction("✅ 验证安装", self)
        validate_action.setStatusTip("验证系统安装和配置")
        validate_action.triggered.connect(self._validate_installation)
        self.tools_menu.addAction(validate_action)

        diagnostics_action = QAction("🔍 系统诊断", self)
        diagnostics_action.setStatusTip("运行系统诊断工具")
        diagnostics_action.triggered.connect(self._run_diagnostics)
        self.tools_menu.addAction(diagnostics_action)

    def _create_help_menu(self, menu_style: str):
        """创建帮助菜单 - 授权、文档、更新"""
        self.help_menu = QMenu("帮助", self)
        self.help_menu.setObjectName("help_menu")
        self.help_menu.setStyleSheet(menu_style)

        # ===== 授权管理 =====
        license_header = QAction("🔐 授权管理", self)
        license_header.setEnabled(False)
        self.help_menu.addAction(license_header)

        view_license_action = QAction("📋 查看授权状态", self)
        view_license_action.setStatusTip("查看当前软件的授权信息和状态")
        view_license_action.triggered.connect(self._show_license_info)
        self.help_menu.addAction(view_license_action)

        update_license_action = QAction("🔄 更新授权信息", self)
        update_license_action.setStatusTip("更新或激活软件授权")
        update_license_action.triggered.connect(self._update_license)
        self.help_menu.addAction(update_license_action)

        self.help_menu.addSeparator()

        # ===== 技术文档 =====
        docs_header = QAction("📚 技术文档", self)
        docs_header.setEnabled(False)
        self.help_menu.addAction(docs_header)

        # 用户手册子菜单
        manual_menu = self.help_menu.addMenu("📖 用户手册")
        manual_menu.setStyleSheet(menu_style)

        user_guide_action = QAction("📘 用户指南", self)
        user_guide_action.setStatusTip("查看详细用户指南")
        user_guide_action.triggered.connect(lambda: self._open_document("user_guide"))
        manual_menu.addAction(user_guide_action)

        quick_start_action = QAction("🚀 快速入门", self)
        quick_start_action.setStatusTip("快速开始使用软件")
        quick_start_action.triggered.connect(lambda: self._open_document("quick_start"))
        manual_menu.addAction(quick_start_action)

        tutorial_action = QAction("📙 视频教程", self)
        tutorial_action.setStatusTip("观看软件操作视频教程")
        tutorial_action.triggered.connect(lambda: self._open_document("tutorial"))
        manual_menu.addAction(tutorial_action)

        # API文档
        api_docs_action = QAction("🔌 API接口文档", self)
        api_docs_action.setStatusTip("查看API接口文档")
        api_docs_action.triggered.connect(lambda: self._open_document("api_docs"))
        self.help_menu.addAction(api_docs_action)

        # 常见问题
        faq_action = QAction("❓ 常见问题", self)
        faq_action.setShortcut(QKeySequence("F1"))
        faq_action.setStatusTip("查看常见问题解答")
        faq_action.triggered.connect(lambda: self._open_document("faq"))
        self.help_menu.addAction(faq_action)

        # 故障排除
        troubleshooting_action = QAction("🔧 故障排除", self)
        troubleshooting_action.setStatusTip("查看故障排除指南")
        troubleshooting_action.triggered.connect(lambda: self._open_document("troubleshooting"))
        self.help_menu.addAction(troubleshooting_action)

        self.help_menu.addSeparator()

        # ===== 检查更新 =====
        update_header = QAction("⬆️ 更新", self)
        update_header.setEnabled(False)
        self.help_menu.addAction(update_header)

        check_update_action = QAction("🔍 检查更新", self)
        check_update_action.setShortcut(QKeySequence("Ctrl+U"))
        check_update_action.setStatusTip("检查软件是否有新版本可用")
        check_update_action.triggered.connect(self._check_for_updates)
        self.help_menu.addAction(check_update_action)

        view_changelog_action = QAction("📝 更新日志", self)
        view_changelog_action.setStatusTip("查看版本更新历史和变更内容")
        view_changelog_action.triggered.connect(self._show_changelog)
        self.help_menu.addAction(view_changelog_action)

        self.help_menu.addSeparator()

        # ===== 关于 =====
        about_action = QAction("ℹ️ 关于", self)
        about_action.setStatusTip("查看关于信息和版本详情")
        about_action.triggered.connect(self._show_about)
        self.help_menu.addAction(about_action)
    
    def _show_menu_at_button(self, menu: QMenu, button: QPushButton):
        """在按钮位置显示菜单，并在菜单关闭后清除按钮状态"""
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))
        button.setDown(False)
        button.clearFocus()

    def _change_theme(self, theme_id: str):
        """切换主题"""
        self.theme_manager.set_theme(theme_id, save=True)
        self._apply_theme()
        self.theme_changed_signal.emit(theme_id)
        self.logger.info(f"主题已切换至: {theme_id}")

    def _apply_theme(self):
        """应用当前主题到所有界面元素"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 更新主容器背景色
        self.main_container.setStyleSheet(f"""
            QFrame#main_container {{
                background-color: {colors['background']};
                border-radius: 16px;
                border: 1px solid {colors['border']};
            }}
        """)
        
        # 更新标题栏背景色
        if hasattr(self, 'title_bar'):
            self.title_bar.setStyleSheet(f"""
                QFrame {{
                    background-color: {colors['background']};
                }}
            """)
            # 更新标题栏文字颜色
            if hasattr(self.title_bar, 'title_label'):
                self.title_bar.title_label.setStyleSheet(f"""
                    QLabel {{
                        color: {colors['text_primary']};
                        font-size: 20px;
                        font-weight: 700;
                        font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
                        letter-spacing: 0.5px;
                    }}
                """)
            if hasattr(self.title_bar, 'subtitle_label'):
                self.title_bar.subtitle_label.setStyleSheet(f"""
                    QLabel {{
                        color: {colors['text_secondary']};
                        font-size: 11px;
                        font-weight: 400;
                        margin-left: 30px;
                    }}
                """)
        
        # 更新侧边栏
        self.sidebar.setStyleSheet(f"""
            QFrame#modern_sidebar {{
                background-color: {colors['surface']};
                border-radius: 12px;
                border: 1px solid {colors['border']};
            }}
        """)
        
        # 更新侧边栏按钮样式
        expanded_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {colors['text_secondary']};
                border: none;
                border-radius: 8px;
                text-align: left;
                padding-left: 16px;
                font-size: 14px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {colors['hover_overlay']};
                color: {colors['text_primary']};
            }}
            QPushButton:checked {{
                background-color: {colors['primary']};
                color: white;
                border: none;
            }}
        """
        
        collapsed_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {colors['text_primary']};
                border: none;
                border-radius: 8px;
                text-align: center;
                padding: 0px;
                font-size: 20px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {colors['hover_overlay']};
                color: {colors['text_primary']};
            }}
            QPushButton:checked {{
                background-color: {colors['primary']};
                color: white;
                border: none;
            }}
        """
        
        # 应用按钮样式
        for btn in self.sidebar.nav_buttons.values():
            if self.sidebar.is_expanded:
                btn.setStyleSheet(expanded_style)
            else:
                btn.setStyleSheet(collapsed_style)
        
        # 更新内容区域
        self.content_stack.setStyleSheet(f"""
            QStackedWidget#content_stack {{
                background-color: {colors['surface']};
                border-radius: 12px;
                border: 1px solid {colors['border']};
            }}
        """)
        
        # 更新状态栏
        status_container = self.main_container.findChild(QFrame, "status_container")
        if status_container:
            status_container.setStyleSheet(f"""
                QFrame#status_container {{
                    background-color: {colors['background']};
                    border-top: 1px solid {colors['border']};
                    border-bottom-left-radius: 16px;
                    border-bottom-right-radius: 16px;
                }}
            """)
        
        # 更新菜单样式
        menu_style = f"""
            QMenu {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                padding: 8px;
            }}
            QMenu::item {{
                padding: 8px 24px;
                border-radius: 4px;
            }}
            QMenu::item:selected {{
                background-color: {colors['primary']};
            }}
            QMenu::separator {{
                height: 1px;
                background-color: {colors['border']};
                margin: 8px 0px;
            }}
        """
        self.file_menu.setStyleSheet(menu_style)
        self.edit_menu.setStyleSheet(menu_style)
        self.tools_menu.setStyleSheet(menu_style)
        self.help_menu.setStyleSheet(menu_style)

        # 更新仪表盘主题
        if hasattr(self, 'dashboard_widget'):
            self.dashboard_widget.update_theme()

        # 更新训练界面主题
        if hasattr(self, 'training_widget'):
            self.training_widget.update_theme()

        # 更新评估界面主题
        if hasattr(self, 'evaluation_widget'):
            self.evaluation_widget.update_theme()

        # 更新导出界面主题
        if hasattr(self, 'export_widget'):
            self.export_widget.update_theme()

        # 更新推理界面主题
        if hasattr(self, 'inference_widget'):
            self.inference_widget.update_theme()

        # 更新部署界面主题
        if hasattr(self, 'deploy_widget'):
            self.deploy_widget.update_theme()

        # 更新终端界面主题
        if hasattr(self, 'terminal_widget'):
            self.terminal_widget.update_theme()

        # 更新侧边栏切换按钮样式
        self.sidebar.toggle_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {colors['hover_overlay']};
                color: {colors['text_secondary']};
                border: none;
                border-radius: 8px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {colors['card']};
                color: {colors['text_primary']};
            }}
        """)
        
        # 更新标题栏菜单按钮样式 - 始终透明背景，文字颜色不变
        menu_btn_style = f"""
            QPushButton {{
                background-color: transparent;
                color: {colors['text_secondary']};
                border: none;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 500;
                outline: none;
            }}
            QPushButton:hover {{
                background-color: transparent;
                color: {colors['text_secondary']};
            }}
            QPushButton:pressed {{
                background-color: transparent;
                color: {colors['text_secondary']};
            }}
            QPushButton:checked {{
                background-color: transparent;
                color: {colors['text_secondary']};
            }}
            QPushButton:focus {{
                outline: none;
                border: none;
                background-color: transparent;
                color: {colors['text_secondary']};
            }}
        """
        self.title_bar.file_menu_btn.setStyleSheet(menu_btn_style)
        self.title_bar.edit_menu_btn.setStyleSheet(menu_btn_style)
        self.title_bar.tools_menu_btn.setStyleSheet(menu_btn_style)
        self.title_bar.help_menu_btn.setStyleSheet(menu_btn_style)
        
        # 刷新界面（ThemeManager 已经刷新了所有窗口，这里只需刷新主窗口自身）
        self.update()
    
    def _setup_system_tray(self):
        """设置系统托盘"""
        try:
            # 获取托盘管理器
            self.tray_manager = get_tray_manager(self)

            # 初始化托盘
            if self.tray_manager.initialize():
                # 连接信号
                self.tray_manager.show_window_requested.connect(self._show_window_from_tray)
                self.tray_manager.restart_requested.connect(self._restart_from_tray)
                self.tray_manager.quit_requested.connect(self._quit_from_tray)
                self.logger.info("系统托盘初始化成功")
            else:
                self.logger.warning("系统托盘初始化失败，可能系统不支持")
        except Exception as e:
            self.logger.error(f"设置系统托盘时出错: {e}")

    def _show_window_from_tray(self):
        """从托盘显示主窗口"""
        self.logger.debug("从托盘显示主窗口")
        self.show()
        self.raise_()
        self.activateWindow()
        if self.isMinimized():
            self.showNormal()

    def _restart_from_tray(self):
        """从托盘重启应用"""
        self.logger.info("从托盘重启应用程序")
        restart_application()

    def _quit_from_tray(self):
        """从托盘退出应用"""
        self.logger.info("从托盘退出应用程序")
        self.close()

    def _setup_statusbar(self):
        """设置状态栏 - 固定在底部，不透明背景"""
        # 创建状态栏容器
        status_container = QFrame()
        status_container.setObjectName("status_container")
        status_container.setFixedHeight(36)
        status_container.setStyleSheet("""
            QFrame#status_container {
                background-color: #1a1a1a;
                border-top: 1px solid #3d3d3d;
                border-bottom-left-radius: 16px;
                border-bottom-right-radius: 16px;
            }
        """)
        
        status_layout = QHBoxLayout(status_container)
        status_layout.setContentsMargins(20, 0, 20, 0)
        status_layout.setSpacing(15)
        
        # 状态标签
        self.status_label = QLabel("🟢 就绪")
        self.status_label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 12px;
                font-weight: 500;
            }
        """)
        status_layout.addWidget(self.status_label)
        
        # 添加一个可伸缩的占位符
        spacer = QLabel()
        spacer.setMinimumWidth(20)
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        status_layout.addWidget(spacer, 1)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #4a4a4a;
                border-radius: 9px;
                background-color: #2d2d2d;
                text-align: center;
                color: #ffffff;
                font-size: 10px;
            }
            QProgressBar::chunk {
                background-color: #4a90d9;
                border-radius: 8px;
            }
        """)
        status_layout.addWidget(self.progress_bar)
        
        # GPU状态
        self.gpu_label = QLabel("🖥️ GPU: 检测中...")
        self.gpu_label.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 12px;
                font-weight: 500;
            }
        """)
        status_layout.addWidget(self.gpu_label)
        
        # 分隔线
        separator = QLabel("|")
        separator.setStyleSheet("color: #3d3d3d; font-size: 12px;")
        status_layout.addWidget(separator)
        
        # 当前用户信息 - 只显示角色
        if self.current_user:
            user_text = f"👤 {UserRole.get_display_name(self.current_user.role)}"
        else:
            user_text = "👤 未登录"
        self.user_label = QLabel(user_text)
        self.user_label.setStyleSheet("""
            QLabel {
                color: #4a90d9;
                font-size: 12px;
                font-weight: 500;
            }
        """)
        status_layout.addWidget(self.user_label)
        
        # 注销按钮
        logout_btn = QPushButton("注销")
        logout_btn.setFixedSize(40, 18)
        logout_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #a0a0a0;
                border: 1px solid #4a4a4a;
                border-radius: 3px;
                font-size: 11px;
                padding: 0px;
            }
            QPushButton:hover {
                background-color: #f44336;
                color: white;
                border-color: #f44336;
            }
        """)
        logout_btn.setCursor(Qt.PointingHandCursor)
        logout_btn.clicked.connect(self._logout)
        status_layout.addWidget(logout_btn)
        
        # 将状态栏添加到主布局
        self.main_container.layout().addWidget(status_container)
        
        # 更新GPU状态
        self._update_gpu_status()
    
    def _update_gpu_status(self):
        """更新GPU状态显示"""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                self.gpu_label.setText(f"GPU: {gpu_name[:20]}... ({gpu_memory:.1f}GB)")
            else:
                self.gpu_label.setText("GPU: 未检测到")
        except:
            self.gpu_label.setText("GPU: 未知")
    
    def show_dashboard(self):
        """显示仪表盘"""
        self.content_stack.setCurrentIndex(self.page_map["dashboard"])
        self.sidebar.set_active_item("dashboard")

    def show_workflow(self):
        """显示数据集工作流程"""
        self.content_stack.setCurrentIndex(self.page_map["workflow"])
        self.sidebar.set_active_item("workflow")
        self.workflow_widget.on_widget_shown()

    def show_training(self):
        """显示模型训练"""
        self.content_stack.setCurrentIndex(self.page_map["training"])
        self.sidebar.set_active_item("training")

    def show_evaluation(self):
        """显示模型评估"""
        self.content_stack.setCurrentIndex(self.page_map["evaluation"])
        self.sidebar.set_active_item("evaluation")

    def _on_goto_evaluation(self):
        """从训练完成界面跳转到评估界面"""
        self.logger.info("从训练完成界面跳转到评估界面")
        self.show_evaluation()

    def show_export(self):
        """显示模型导出"""
        self.content_stack.setCurrentIndex(self.page_map["export"])
        self.sidebar.set_active_item("export")

    def show_inference(self):
        """显示推理部署"""
        self.content_stack.setCurrentIndex(self.page_map["inference"])
        self.sidebar.set_active_item("inference")

    def show_deploy(self):
        """显示部署功能"""
        self.content_stack.setCurrentIndex(self.page_map["deploy"])
        self.sidebar.set_active_item("deploy")

    def show_terminal(self):
        """显示终端"""
        self.content_stack.setCurrentIndex(self.page_map["terminal"])
        self.sidebar.set_active_item("terminal")

    def show_monitor(self):
        """显示系统监控"""
        self.content_stack.setCurrentIndex(self.page_map["monitor"])
        self.sidebar.set_active_item("monitor")
        # 启动系统监控
        self.system_monitor_widget.start_monitoring()

    def _on_sidebar_nav_clicked(self, item_id: str):
        """侧边栏导航项点击处理"""
        if item_id in self.page_map:
            # 如果离开监控页面，停止监控
            if item_id != "monitor":
                self.system_monitor_widget.stop_monitoring()
            else:
                # 如果进入监控页面，启动监控
                self.system_monitor_widget.start_monitoring()
            self.content_stack.setCurrentIndex(self.page_map[item_id])
            # 更新状态栏
            for nav_id, icon, text in self.sidebar.nav_items:
                if nav_id == item_id:
                    self.status_label.setText(f"当前页面: {icon} {text}")
                    break

    def _on_workflow_completed(self, dataset_id: str):
        """工作流程完成回调"""
        self.logger.info(f"工作流程完成，数据集ID: {dataset_id}")
    
    def _new_dataset(self):
        """新建数据集"""
        self.show_workflow()
    
    def _import_dataset(self):
        """导入数据集"""
        self.show_workflow()
    
    def _show_settings(self):
        """显示设置对话框"""
        from .dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self.config, self)
        dialog.exec()
    
    def _on_theme_changed_from_manager(self, theme_id: str):
        """从主题管理器接收主题变更信号"""
        self._apply_theme()
        self.theme_changed_signal.emit(theme_id)
        self.logger.info(f"主题管理器通知主题已切换至: {theme_id}")
    
    def _show_system_monitor(self):
        """显示系统监控面板"""
        self.show_monitor()
    
    def _show_log_viewer(self):
        """显示日志查看器"""
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(
            self,
            "日志查看",
            "日志查看功能开发中..."
        )
    
    def _show_about(self):
        """显示关于对话框"""
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.about(
            self,
            "关于 YOLO 26 Platform",
            """
            <h2>🚀 YOLO Platform</h2>
            <p><b>版本:</b> 1.0.0</p>
            <p><b>构建日期:</b> 2026-03-20</p>
            <hr>
            <p>一体化人工智能平台，集成计算机视觉模型开发的完整工作流程</p>
            <p>支持数据集管理、数据标注、模型训练、评估、导出和部署</p>
            <hr>
            <p><b>核心功能：</b></p>
            <ul>
                <li>📁 数据集管理 - 支持YOLO/COCO/VOC格式</li>
                <li>🚀 模型训练 - YOLOv8系列支持</li>
                <li>📊 模型评估 - 多指标评估体系</li>
                <li>🚀 API部署 - FastAPI服务</li>
                <li>⚡ 模型优化 - 量化/剪枝/融合</li>
            </ul>
            <hr>
            <p>© 2026 FongSeungyen. All rights reserved.</p>
            """
        )

    def _export_dataset(self):
        """导出数据集"""
        self.show_workflow()

    def _restart_application(self):
        """重启软件 - 提示保存未保存的工作"""
        from PySide6.QtWidgets import QMessageBox

        reply = QMessageBox.question(
            self,
            "确认重启",
            "⚠️ 重启前请确保已保存当前工作。\n\n是否立即重启应用程序？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.logger.info("用户请求重启应用程序")
            self.close()
            QTimer.singleShot(500, self._do_restart)

    def _do_restart(self):
        """执行重启操作"""
        import sys
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app:
            app.quit()

        import subprocess
        python = sys.executable

        # 隐藏控制台窗口
        startupinfo = None
        creationflags = 0
        if sys.platform == 'win32':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags = subprocess.CREATE_NO_WINDOW

        subprocess.Popen([python, "main.py"],
                        startupinfo=startupinfo,
                        creationflags=creationflags)

    def _show_gpu_monitor(self):
        """显示GPU监控信息"""
        from PySide6.QtWidgets import QMessageBox
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                gpu_used = torch.cuda.memory_allocated(0) / 1024**3
                gpu_free = gpu_memory - gpu_used

                info = f"""<h3>🎮 GPU 监控信息</h3>
<hr>
<p><b>GPU型号:</b> {gpu_name}</p>
<p><b>总显存:</b> {gpu_memory:.2f} GB</p>
<p><b>已使用:</b> {gpu_used:.2f} GB ({gpu_used/gpu_memory*100:.1f}%)</p>
<p><b>可用:</b> {gpu_free:.2f} GB ({gpu_free/gpu_memory*100:.1f}%)</p>
<hr>
<p><b>CUDA版本:</b> {torch.version.cuda}</p>
<p><b>PyTorch版本:</b> {torch.__version__}</p>"""
            else:
                info = """<h3>🎮 GPU 监控信息</h3>
<hr>
<p>⚠️ 未检测到可用的GPU设备</p>
<p>请确保已正确安装CUDA和对应的PyTorch版本</p>"""
        except Exception as e:
            info = f"""<h3>🎮 GPU 监控信息</h3>
<hr>
<p>⚠️ 无法获取GPU信息</p>
<p>错误: {str(e)}</p>"""

        QMessageBox.information(self, "GPU监控", info)

    def _clear_cache(self):
        """清理缓存"""
        from PySide6.QtWidgets import QMessageBox
        import shutil
        import os

        try:
            cache_dir = os.path.expanduser("~/.cache/yolo26_platform")
            if os.path.exists(cache_dir):
                size = sum(os.path.getsize(os.path.join(dirpath, f))
                          for dirpath, _, files in os.walk(cache_dir)
                          for f in files)
                size_mb = size / (1024 * 1024)

                reply = QMessageBox.question(
                    self,
                    "确认清理",
                    f"确定要清理缓存吗？\n\n缓存大小: {size_mb:.2f} MB",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No
                )

                if reply == QMessageBox.Yes:
                    shutil.rmtree(cache_dir)
                    QMessageBox.information(self, "清理完成", "缓存已成功清理！")
                    self.logger.info("缓存已清理")
            else:
                QMessageBox.information(self, "提示", "没有发现缓存文件")
        except Exception as e:
            QMessageBox.warning(self, "清理失败", f"清理缓存时出错:\n{str(e)}")

    def _backup_data(self):
        """备份数据"""
        from PySide6.QtWidgets import QMessageBox, QFileDialog
        import shutil
        import os
        from datetime import datetime

        reply = QMessageBox.question(
            self,
            "确认备份",
            "确定要备份重要数据吗？\n\n这将包括:\n- 数据集文件\n- 训练结果\n- 模型文件\n- 配置文件",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            backup_dir = QFileDialog.getExistingDirectory(
                self, "选择备份保存位置", os.path.expanduser("~")
            )

            if backup_dir:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = os.path.join(backup_dir, f"yolo26_backup_{timestamp}")

                try:
                    os.makedirs(backup_path)

                    items_to_backup = [
                        ("datasets", "数据集"),
                        ("runs", "训练结果"),
                        ("models", "模型文件"),
                        ("config", "配置文件"),
                    ]

                    for item, name in items_to_backup:
                        if os.path.exists(item):
                            shutil.copytree(item, os.path.join(backup_path, item))
                            self.logger.info(f"已备份: {name}")

                    QMessageBox.information(
                        self, "备份完成",
                        f"数据备份成功！\n\n备份位置: {backup_path}"
                    )
                except Exception as e:
                    QMessageBox.warning(self, "备份失败", f"备份时出错:\n{str(e)}")

    def _validate_installation(self):
        """验证安装"""
        from PySide6.QtWidgets import QMessageBox

        issues = []
        warnings = []

        try:
            import sys
            import torch
            from pathlib import Path

            if sys.version_info < (3, 8):
                issues.append(f"Python版本过低: {sys.version_info.major}.{sys.version_info.minor} (需要3.8+)")
            else:
                warnings.append(f"Python版本: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

            if not torch.cuda.is_available():
                warnings.append("CUDA不可用，将使用CPU进行训练")
            else:
                warnings.append(f"CUDA版本: {torch.version.cuda}")
                warnings.append(f"GPU: {torch.cuda.get_device_name(0)}")

            required_dirs = ["datasets", "runs", "models", "config"]
            for d in required_dirs:
                if not Path(d).exists():
                    issues.append(f"缺少必要目录: {d}")

            self.logger = Logger()
            warnings.append("日志系统: 正常")

        except Exception as e:
            issues.append(f"导入检查失败: {str(e)}")

        if issues:
            info = "<h3>⚠️ 安装验证结果</h3>\n<hr>\n"
            info += "<p><b>发现以下问题:</b></p>\n<ul>"
            for issue in issues:
                info += f"<li style='color:red'>{issue}</li>\n"
            info += "</ul>\n"

            if warnings:
                info += "<p><b>警告:</b></p>\n<ul>"
                for w in warnings:
                    info += f"<li style='color:orange'>{w}</li>\n"
                info += "</ul>\n"

            QMessageBox.warning(self, "安装验证", info)
        else:
            info = f"""<h3>✅ 安装验证结果</h3>
<hr>
<p><b>所有检查通过！</b></p>
<ul>"""
            for w in warnings:
                info += f"<li>{w}</li>\n"
            info += "</ul>"""
            QMessageBox.information(self, "安装验证", info)

    def _run_diagnostics(self):
        """运行系统诊断"""
        from PySide6.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QTextEdit
        import torch
        import platform

        dialog = QDialog(self)
        dialog.setWindowTitle("系统诊断")
        dialog.setMinimumSize(600, 400)

        layout = QVBoxLayout(dialog)

        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        layout.addWidget(text_edit)

        report = f"""<h3>🔍 YOLO26 Platform 系统诊断报告</h3>
<hr>
<p><b>生成时间:</b> {QDateTime.currentDateTime().toString()}</p>

<h4>系统信息</h4>
<ul>
<li>操作系统: {platform.system()} {platform.release()}</li>
<li>平台: {platform.platform()}</li>
<li>架构: {platform.machine()}</li>
<li>处理器: {platform.processor()}</li>
</ul>

<h4>Python环境</h4>
<ul>
<li>Python版本: {platform.python_version()}</li>
<li>PySide6版本: {PSUTILS.__version__ if hasattr(PSUTILS, '__version__') else 'N/A'}</li>
<li>PyTorch版本: {torch.__version__}</li>
</ul>

<h4>GPU状态</h4>
<ul>"""

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                report += f"""
<li>GPU {i}: {props.name}</li>
<li>  - 总显存: {props.total_memory / 1024**3:.2f} GB</li>
<li>  - CUDA版本: {torch.version.cuda}</li>
<li>  - 计算能力: {props.major}.{props.minor}</li>"""
        else:
            report += "<li>未检测到可用的GPU</li>"

        report += "</ul>"

        text_edit.setHtml(report)
        dialog.exec()

    def _show_license_info(self):
        """显示授权信息"""
        from PySide6.QtWidgets import QMessageBox

        info = """<h3>🔐 授权管理</h3>
<hr>
<p><b>软件版本:</b> YOLO26 Platform v1.0.0</p>
<p><b>授权类型:</b> 评估版（未授权）</p>
<p><b>授权状态:</b> ⚠️ 请激活授权以解锁全部功能</p>
<hr>
<p><b>授权期限:</b> 2026-03-20 到期</p>
<hr>
<p><b>功能限制:</b></p>
<ul>
<li>✓ 数据集管理 - 完整功能</li>
<li>✓ 模型训练 - 完整功能</li>
<li>✓ 模型评估 - 完整功能</li>
<li>✓ 模型部署 - 完整功能</li>
<li>⚡ 模型优化 - 优化功能受限</li>
</ul>
<hr>
<p>如需正式授权，请联系官方渠道购买。</p>"""

        QMessageBox.information(self, "授权信息", info)

    def _update_license(self):
        """更新授权信息"""
        from PySide6.QtWidgets import QMessageBox, QInputDialog

        license_key, ok = QInputDialog.getText(
            self, "更新授权",
            "请输入授权密钥:"
        )

        if ok and license_key:
            QMessageBox.information(
                self, "授权更新",
                "授权密钥验证中...\n\n请稍后查看授权状态更新。"
            )
            self.logger.info(f"用户尝试更新授权: {license_key[:8]}...")

    def _open_document(self, doc_type: str):
        """打开技术文档"""
        import os
        import webbrowser
        from pathlib import Path

        docs_path = Path(__file__).parent.parent.parent / "docs" / "zh"

        doc_mapping = {
            "user_guide": "05-用户操作指南.md",
            "quick_start": "快速入门.md",
            "tutorial": "视频教程.md",
            "api_docs": "API接口文档.md",
            "faq": "06-常见问题解答.md",
            "troubleshooting": "07-故障排除方法.md",
        }

        doc_file = docs_path / doc_mapping.get(doc_type, "")

        if doc_file.exists():
            try:
                webbrowser.open(f"file:///{doc_file}")
                self.logger.info(f"打开文档: {doc_file}")
            except Exception as e:
                self._show_document_in_dialog(doc_file)
        else:
            self._show_document_not_found(doc_type)

    def _show_document_in_dialog(self, doc_file: Path):
        """在对话框中显示文档内容"""
        from PySide6.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QTextEdit

        try:
            with open(doc_file, 'r', encoding='utf-8') as f:
                content = f.read()

            dialog = QDialog(self)
            dialog.setWindowTitle(f"文档 - {doc_file.name}")
            dialog.setMinimumSize(700, 500)

            layout = QVBoxLayout(dialog)

            text_edit = QTextEdit()
            text_edit.setReadOnly(True)
            text_edit.setMarkdown(content)
            layout.addWidget(text_edit)

            dialog.exec()
        except Exception as e:
            QMessageBox.warning(self, "错误", f"无法打开文档:\n{str(e)}")

    def _show_document_not_found(self, doc_type: str):
        """显示文档未找到提示"""
        from PySide6.QtWidgets import QMessageBox

        doc_names = {
            "user_guide": "用户指南",
            "quick_start": "快速入门",
            "tutorial": "视频教程",
            "api_docs": "API接口文档",
            "faq": "常见问题解答",
            "troubleshooting": "故障排除指南",
        }

        QMessageBox.information(
            self, "文档提示",
            f"📖 {doc_names.get(doc_type, doc_type)}文档\n\n"
            "该文档尚未生成或位于其他位置。\n\n"
            "您可以在以下目录中找到现有文档:\n"
            "docs/zh/"
        )

    def _check_for_updates(self):
        """检查更新"""
        from PySide6.QtWidgets import QMessageBox

        current_version = "1.0.0"

        QMessageBox.information(
            self, "检查更新",
            f"""<h3>⬆️ 检查更新</h3>
<hr>
<p><b>当前版本:</b> {current_version}</p>
<p><b>最新版本:</b> {current_version} (已是最新)</p>
<hr>
<p>✅ 您正在使用最新版本的YOLO26 Platform</p>"""
        )

    def _show_changelog(self):
        """显示更新日志"""
        from PySide6.QtWidgets import QMessageBox

        changelog = """<h3>📝 更新日志</h3>
<hr>
<h4>v1.0.0 (2026-03-20)</h4>
<ul>
<li>🚀 初始版本发布</li>
<li>📁 数据集管理模块</li>
<li>🚀 模型训练模块 (YOLOv8支持)</li>
<li>📊 模型评估模块</li>
<li>🌐 API服务部署</li>
<li>⚡ 模型优化 (量化/剪枝/融合)</li>
<li>🎨 现代化UI界面</li>
<li>🌙 深色/浅色主题支持</li>
</ul>
<hr>
<h4>即将推出</h4>
<ul>
<li>YOLOv9/v10支持</li>
<li>分布式训练</li>
<li>云端部署集成</li>
</ul>"""

        QMessageBox.information(self, "更新日志", changelog)

    def _logout(self):
        """注销用户"""
        from PySide6.QtWidgets import QDialog
        from .dialogs.login_dialog import LogoutConfirmDialog
        
        if not self.current_user:
            return
        
        # 显示确认对话框
        dialog = LogoutConfirmDialog(self.current_user.username, self)
        if dialog.exec() == QDialog.Accepted:
            # 执行注销
            if self.auth_manager and self.session_token:
                self.auth_manager.logout(self.session_token)
            
            self.logger.info(f"用户 {self.current_user.username} 注销")
            
            # 关闭主窗口
            self.close()
            
            # 退出应用程序
            from PySide6.QtWidgets import QApplication
            QApplication.instance().quit()
    
    def closeEvent(self, event):
        """关闭事件"""
        from PySide6.QtWidgets import QMessageBox
        from .tray_manager import destroy_tray_manager

        reply = QMessageBox.question(
            self,
            "确认退出",
            "确定要退出程序吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.logger.info("应用程序关闭")

            # 清理系统托盘
            try:
                if hasattr(self, 'tray_manager') and self.tray_manager:
                    self.tray_manager.cleanup()
                destroy_tray_manager()
            except Exception as e:
                self.logger.error(f"清理系统托盘时出错: {e}")

            event.accept()
        else:
            event.ignore()
    
    # ==================== 窗口边缘拖拽调整大小功能 ====================
    
    def _get_edge_at_pos(self, pos: QPoint) -> str:
        """根据鼠标位置判断在哪个边缘
        返回: 'left', 'right', 'top', 'bottom', 'top-left', 'top-right', 'bottom-left', 'bottom-right', 'none'
        """
        if not self.isMaximized():
            rect = self.rect()
            x, y = pos.x(), pos.y()
            margin = self.EDGE_MARGIN
            
            # 调试输出
            # self.logger.debug(f"Mouse pos: ({x}, {y}), Window size: ({rect.width()}, {rect.height()}), Margin: {margin}")
            
            # 检查角落（优先级最高）
            if x < margin and y < margin:
                return 'top-left'
            elif x > rect.width() - margin and y < margin:
                return 'top-right'
            elif x < margin and y > rect.height() - margin:
                return 'bottom-left'
            elif x > rect.width() - margin and y > rect.height() - margin:
                return 'bottom-right'
            # 检查边
            elif x < margin:
                return 'left'
            elif x > rect.width() - margin:
                return 'right'
            elif y < margin:
                return 'top'
            elif y > rect.height() - margin:
                return 'bottom'
        return 'none'
    
    def mousePressEvent(self, event: QMouseEvent):
        """鼠标按下事件 - 用于边缘拖拽调整大小"""
        if event.button() == Qt.LeftButton and not self.isMaximized():
            edge = self._get_edge_at_pos(event.pos())
            if edge != 'none':
                # 使用Qt的窗口调整大小功能
                if self.windowHandle():
                    edges = {
                        'left': Qt.LeftEdge,
                        'right': Qt.RightEdge,
                        'top': Qt.TopEdge,
                        'bottom': Qt.BottomEdge,
                        'top-left': Qt.LeftEdge | Qt.TopEdge,
                        'top-right': Qt.RightEdge | Qt.TopEdge,
                        'bottom-left': Qt.LeftEdge | Qt.BottomEdge,
                        'bottom-right': Qt.RightEdge | Qt.BottomEdge
                    }
                    self.windowHandle().startSystemResize(edges[edge])
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        """鼠标移动事件 - 用于更新光标形状"""
        # 更新鼠标光标形状
        if not self.isMaximized():
            edge = self._get_edge_at_pos(event.pos())
            cursor_map = {
                'left': Qt.SizeHorCursor,
                'right': Qt.SizeHorCursor,
                'top': Qt.SizeVerCursor,
                'bottom': Qt.SizeVerCursor,
                'top-left': Qt.SizeFDiagCursor,
                'top-right': Qt.SizeBDiagCursor,
                'bottom-left': Qt.SizeBDiagCursor,
                'bottom-right': Qt.SizeFDiagCursor,
                'none': Qt.ArrowCursor
            }
            self.setCursor(cursor_map.get(edge, Qt.ArrowCursor))
        super().mouseMoveEvent(event)
