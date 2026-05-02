# -*- coding: utf-8 -*-
"""
数据集工作流程组件
整合图像导入、标注、划分功能，提供统一的工作流程体验
"""

import os
import json
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QStackedWidget, QFrame, QProgressBar,
    QFileDialog, QMessageBox, QDialog, QLineEdit,
    QTextEdit, QComboBox, QFormLayout, QDialogButtonBox,
    QGroupBox, QSplitter, QListWidget, QListWidgetItem,
    QSpinBox, QDoubleSpinBox, QGridLayout, QScrollArea,
    QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox,
    QSlider, QSizePolicy, QMenu
)
from PySide6.QtCore import Qt, Signal, QThread, QTimer, QRectF
from PySide6.QtGui import QFont, QPixmap, QIcon, QKeyEvent, QColor

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager
from data.dataset_manager import DatasetManager, DatasetInfo
from gui.widgets.image_viewer import ImageViewer


@dataclass
class WorkflowState:
    """工作流程状态"""
    dataset_id: Optional[str] = None
    dataset_name: str = ""
    dataset_desc: str = ""
    current_step: int = 0
    completed_steps: List[int] = None
    image_paths: List[str] = None
    classes: List[str] = None
    annotations_count: int = 0
    split_ratios: Dict[str, float] = None
    import_path: str = ""  # 导入图像的路径
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        if self.completed_steps is None:
            self.completed_steps = []
        if self.image_paths is None:
            self.image_paths = []
        if self.classes is None:
            self.classes = []
        if self.split_ratios is None:
            self.split_ratios = {"train": 0.7, "val": 0.2, "test": 0.1}
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'WorkflowState':
        # 处理可能缺失的字段（向后兼容）
        defaults = {
            'dataset_desc': '',
            'classes': [],
            'import_path': ''
        }
        for key, value in defaults.items():
            if key not in data:
                data[key] = value
        return cls(**data)


class LoadingWorker(QThread):
    """后台加载工作线程"""
    progress = Signal(int, str)  # 进度值，进度文本
    finished = Signal(object)  # 加载结果
    error = Signal(str)  # 错误信息
    
    def __init__(self, load_func, *args, **kwargs):
        super().__init__()
        self.load_func = load_func
        self.args = args
        self.kwargs = kwargs
    
    def run(self):
        try:
            result = self.load_func(*self.args, **self.kwargs, progress_callback=self.progress.emit)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class LoadingOverlay(QWidget):
    """加载覆盖层，显示在目标 widget 上方"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
    
    def setup_ui(self):
        """设置 UI"""
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Overlay)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        
        # 加载标签
        self.loading_label = QLabel("加载中...")
        self.loading_label.setAlignment(Qt.AlignCenter)
        self.loading_label.setStyleSheet("""
            QLabel {
                background-color: rgba(0, 0, 0, 0.7);
                color: white;
                padding: 20px 40px;
                border-radius: 10px;
                font-size: 16px;
                font-weight: bold;
            }
        """)
        
        layout.addWidget(self.loading_label)
        
        # 进度条（可选）
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # 不确定模式
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedSize(200, 6)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: rgba(255, 255, 255, 0.3);
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #4caf50;
                border-radius: 3px;
            }
        """)
        layout.addWidget(self.progress_bar)
        
        self.hide()
    
    def set_text(self, text: str):
        """设置加载文本"""
        self.loading_label.setText(text)
    
    def set_progress_mode(self, determinate: bool, max_value: int = 0):
        """设置进度条模式
        
        Args:
            determinate: True=确定模式（显示具体进度），False=不确定模式（动画）
            max_value: 确定模式下的最大值
        """
        if determinate:
            self.progress_bar.setRange(0, max_value)
        else:
            self.progress_bar.setRange(0, 0)
    
    def set_progress_value(self, value: int):
        """设置进度值"""
        self.progress_bar.setValue(value)
    
    def showEvent(self, event):
        """显示事件"""
        super().showEvent(event)
        if self.parent():
            self.resize(self.parent().size())
    
    def resizeEvent(self, event):
        """调整大小事件"""
        super().resizeEvent(event)
        if self.parent():
            self.resize(self.parent().size())


class AnnotationItemWidget(QFrame):
    """自定义标注项 Widget，支持右键菜单和键盘事件"""

    clicked = Signal(int)  # 点击信号，传递索引
    delete_requested = Signal(int)  # 删除请求信号

    def __init__(self, index: int, class_id: int, text: str, color: QColor, parent=None):
        super().__init__(parent)
        self.index = index
        self.class_id = class_id
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(36)  # 增加高度以更好显示选中状态
        self.setFocusPolicy(Qt.StrongFocus)  # 允许接收键盘事件

        # 计算文字颜色（根据背景亮度）
        brightness = color.red() * 0.299 + color.green() * 0.587 + color.blue() * 0.114
        self.text_color = "white" if brightness < 128 else "black"
        self.bg_color = color

        # 设置基础样式
        self._update_style(False)

        # 创建布局
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(10, 6, 10, 6)  # 增加内边距
        self.main_layout.setSpacing(0)

        # 创建标签
        self.label = QLabel(text)
        self.label.setStyleSheet(f"""
            color: {self.text_color};
            font-weight: bold;
            font-size: 13px;
            background-color: transparent;
            border: none;
        """)
        self.main_layout.addWidget(self.label)
        self.main_layout.addStretch()

    def _update_style(self, selected: bool):
        """更新样式 - 根据选中状态"""
        c = self.bg_color
        if selected:
            # 选中状态：更高、更亮的背景，粗边框，发光效果
            self.setStyleSheet(f"""
                QFrame {{
                    background-color: rgba({c.red()}, {c.green()}, {c.blue()}, 240);
                    border-radius: 6px;
                    border: 3px solid rgba(255, 255, 255, 200);
                }}
                QFrame:hover {{
                    background-color: rgba({c.red()}, {c.green()}, {c.blue()}, 255);
                    border: 3px solid rgba(255, 255, 255, 255);
                }}
            """)
            self.setFixedHeight(42)  # 选中时更高
        else:
            # 未选中状态
            self.setStyleSheet(f"""
                QFrame {{
                    background-color: rgba({c.red()}, {c.green()}, {c.blue()}, 180);
                    border-radius: 4px;
                    border: 1px solid rgba({c.red()}, {c.green()}, {c.blue()}, 220);
                }}
                QFrame:hover {{
                    background-color: rgba({c.red()}, {c.green()}, {c.blue()}, 220);
                    border: 2px solid rgba({c.red()}, {c.green()}, {c.blue()}, 255);
                }}
            """)
            self.setFixedHeight(36)  # 未选中时正常高度

    def set_text(self, text: str):
        """更新标签文本"""
        self.label.setText(text)

    def mousePressEvent(self, event):
        """鼠标点击事件"""
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.index)
            self.setFocus()  # 获取焦点以接收键盘事件
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        """右键菜单事件"""
        self.clicked.emit(self.index)  # 先选中该项
        self.setFocus()  # 获取焦点

        # 创建菜单，使用父窗口作为父对象
        parent_window = self.window()
        menu = QMenu(parent_window if parent_window else self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #404040;
                padding: 5px;
            }
            QMenu::item {
                padding: 5px 20px;
                border-radius: 3px;
            }
            QMenu::item:selected {
                background-color: #0078d4;
            }
            QMenu::separator {
                height: 1px;
                background-color: #404040;
                margin: 5px 0px;
            }
        """)

        # 图层管理菜单
        layer_menu = menu.addMenu("📚 图层管理")

        bring_to_front = layer_menu.addAction("⬆️ 置于顶层")
        bring_to_front.triggered.connect(lambda: self._bring_to_front())

        bring_to_back = layer_menu.addAction("⬇️ 置于底层")
        bring_to_back.triggered.connect(lambda: self._bring_to_back())

        layer_menu.addSeparator()

        move_up = layer_menu.addAction("🔼 上移一层")
        move_up.triggered.connect(lambda: self._move_up())

        move_down = layer_menu.addAction("🔽 下移一层")
        move_down.triggered.connect(lambda: self._move_down())

        menu.addSeparator()

        delete_action = menu.addAction("🗑️ 删除标注")
        delete_action.triggered.connect(lambda: self.delete_requested.emit(self.index))

        copy_action = menu.addAction("📋 复制标注")
        copy_action.triggered.connect(lambda: self._copy_annotation())

        change_class_action = menu.addAction("🏷️ 修改类别")
        change_class_action.triggered.connect(lambda: self._change_class())

        # 在鼠标位置显示菜单
        menu.exec(event.globalPos())

    def keyPressEvent(self, event):
        """键盘事件 - 将未处理的按键事件传递给父窗口"""
        key = event.key()
        
        # 处理Delete键
        if key == Qt.Key_Delete:
            self.delete_requested.emit(self.index)
            event.accept()
            return
        
        # 将其他按键事件（如Z/X撤销重做）传递给父窗口处理
        # 获取主窗口的ImageViewer并让其处理快捷键
        parent_widget = self.parent()
        while parent_widget:
            if hasattr(parent_widget, 'workflow_image_viewer'):
                # 找到DatasetWorkflowWidget，将事件传递给ImageViewer
                parent_widget.workflow_image_viewer.keyPressEvent(event)
                if event.isAccepted():
                    return
                break
            parent_widget = parent_widget.parent()
        
        # 如果父窗口没有处理，继续向上传递
        super().keyPressEvent(event)

    def set_selected(self, selected: bool):
        """设置选中状态 - 更新样式和高度"""
        self._update_style(selected)

    def set_annotation_actions_callback(self, callback):
        """设置标注操作回调函数"""
        self._actions_callback = callback

    def _bring_to_front(self):
        """置于顶层"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'bring_to_front')

    def _bring_to_back(self):
        """置于底层"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'bring_to_back')

    def _move_up(self):
        """上移一层"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'move_up')

    def _move_down(self):
        """下移一层"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'move_down')

    def _copy_annotation(self):
        """复制标注"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'copy')

    def _change_class(self):
        """修改类别"""
        if hasattr(self, '_actions_callback') and self._actions_callback:
            self._actions_callback(self.index, 'change_class')


class DatasetWorkflowWidget(QWidget):
    """
    数据集工作流程组件
    
    提供6步工作流程：
    1. 创建数据集 - 设置基本信息和类别
    2. 导入图像 - 选择并导入图像文件
    3. 图像标注 - 交互式标注工具
    4. 数据划分 - 设置训练/验证/测试比例
    5. 生成数据集 - 自动处理和验证
    6. 完成 - 开始训练或导出
    """
    
    workflow_completed = Signal(str)  # 数据集ID
    
    # 步骤定义
    STEPS = [
        {"id": "create", "name": "创建数据集", "icon": "📁"},
        {"id": "import", "name": "导入图像", "icon": "🖼️"},
        {"id": "annotate", "name": "图像标注", "icon": "✏️"},
        {"id": "check", "name": "标注检查", "icon": "🔍"},
        {"id": "split", "name": "数据划分", "icon": "⚡"},
        {"id": "generate", "name": "生成数据集", "icon": "⚙️"},
        {"id": "complete", "name": "完成", "icon": "✅"},
    ]
    
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.dataset_manager = DatasetManager()
        self.theme_manager = get_theme_manager()
        
        # 工作流程状态
        self.workflow_state = WorkflowState()
        self.current_dataset: Optional[DatasetInfo] = None
        
        # 临时存储
        self.temp_classes: List[str] = []
        self.temp_images: List[str] = []
        self.temp_annotations: Dict[str, List] = {}
        
        # 异步加载相关
        self.loading_worker: Optional[LoadingWorker] = None
        self.loading_overlay: Optional[LoadingOverlay] = None

        self._setup_ui()
        # 注意：不再在__init__中自动加载工作流程
        # 工作流程加载将在用户主动选择流程界面时通过 on_widget_shown() 触发

        # 连接主题变更
        self.theme_manager.theme_changed.connect(self._on_theme_changed)
    
    def _setup_ui(self):
        """设置UI - 显示完整按钮文字的导航栏"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        # 顶部导航栏 - 卡片式设计
        top_card = QFrame()
        top_card.setObjectName("workflow_header")
        top_card.setFrameStyle(QFrame.StyledPanel)
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(15, 10, 15, 10)
        top_layout.setSpacing(12)

        # 标题
        title_label = QLabel("📊 数据集准备流程")
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        title_label.setFont(title_font)
        top_layout.addWidget(title_label)

        # 垂直分隔线
        vline = QFrame()
        vline.setFrameShape(QFrame.VLine)
        vline.setFrameShadow(QFrame.Sunken)
        top_layout.addWidget(vline)

        # 步骤按钮组 - 显示完整文字
        steps_widget = QWidget()
        steps_layout = QHBoxLayout(steps_widget)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(8)

        self.step_buttons = []
        for i, step in enumerate(self.STEPS):
            btn = QPushButton(f"{step['icon']} {step['name']}")
            btn.setCheckable(True)
            btn.setFixedHeight(38)
            btn.setMinimumWidth(100)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setObjectName(f"step_btn_{i}")
            btn.clicked.connect(lambda checked, idx=i: self._go_to_step(idx))
            steps_layout.addWidget(btn)
            self.step_buttons.append(btn)

        top_layout.addWidget(steps_widget)

        top_layout.addStretch()

        # 步骤指示器
        self.step_indicator = QLabel("步骤 1/6")
        top_layout.addWidget(self.step_indicator)

        # 操作按钮
        btn_widget = QWidget()
        btn_layout = QHBoxLayout(btn_widget)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(8)

        self.save_workflow_btn = QPushButton("💾 保存")
        self.save_workflow_btn.setFixedHeight(34)
        self.save_workflow_btn.setMinimumWidth(70)
        self.save_workflow_btn.clicked.connect(self._save_workflow_state)
        btn_layout.addWidget(self.save_workflow_btn)

        self.load_workflow_btn = QPushButton("📂 加载")
        self.load_workflow_btn.setFixedHeight(34)
        self.load_workflow_btn.setMinimumWidth(70)
        self.load_workflow_btn.clicked.connect(self._load_workflow_state)
        btn_layout.addWidget(self.load_workflow_btn)

        self.reset_btn = QPushButton("🔄 重置")
        self.reset_btn.setFixedHeight(34)
        self.reset_btn.setMinimumWidth(70)
        self.reset_btn.clicked.connect(self._reset_workflow)
        btn_layout.addWidget(self.reset_btn)

        top_layout.addWidget(btn_widget)

        # 设置按钮初始样式（跟随当前主题）
        self._update_action_buttons_style()

        layout.addWidget(top_card)

        # 内容区域
        self.content_stack = QStackedWidget()
        self._setup_steps()
        layout.addWidget(self.content_stack, 1)

        # 更新UI
        self._update_step_ui()

        # 应用当前主题样式
        self._apply_current_theme()
        
        # 标记是否需要自动加载工作流程
        self._pending_auto_load = True

    def _apply_current_theme(self):
        """应用当前主题到所有控件"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 更新顶部导航栏背景
        top_card = self.findChild(QFrame, "workflow_header")
        if top_card:
            top_card.setStyleSheet(f"""
                #workflow_header {{
                    background-color: {colors['card']};
                    border-radius: 8px;
                    border: 1px solid {colors['border']};
                }}
            """)

        # 注意：步骤按钮样式由 _update_step_ui 统一管理，这里不覆盖
        # 只更新其他控件的样式

        # 更新步骤指示器
        if hasattr(self, 'step_indicator'):
            self.step_indicator.setStyleSheet(f"""
                font-weight: bold;
                color: {colors['primary']};
                font-size: 12px;
                padding: 4px 10px;
                background-color: {colors['surface']};
                border-radius: 4px;
            """)

        # 更新保存、加载和重置按钮样式
        self._update_action_buttons_style()

    def _update_action_buttons_style(self):
        """更新操作按钮样式（保存、加载、重置）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        button_style = f"""
            QPushButton {{
                border: 1px solid {colors['border']};
                border-radius: 6px;
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                padding: 0 10px;
            }}
            QPushButton:hover {{
                background-color: {colors['card']};
                border-color: {colors['primary']};
            }}
        """
        
        if hasattr(self, 'save_workflow_btn'):
            self.save_workflow_btn.setStyleSheet(button_style)

        if hasattr(self, 'load_workflow_btn'):
            self.load_workflow_btn.setStyleSheet(button_style)

        if hasattr(self, 'reset_btn'):
            self.reset_btn.setStyleSheet(button_style)

    def _update_workflow_image_list_style(self):
        """更新图像列表样式（跟随主题）"""
        if not hasattr(self, 'workflow_image_list'):
            return
        
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        self.logger.info(f"[Theme] Updating workflow_image_list style with card color: {colors['card']}")
        
        # 使用 !important 强制覆盖全局样式
        stylesheet = f"""
            QListWidget {{
                background-color: {colors['background']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 4px;
            }}
            QListWidget::item {{
                padding: 6px 8px;
                margin: 2px 0px;
                border-radius: 3px;
                color: {colors['text_secondary']};
                background-color: transparent;
            }}
            QListWidget::item:selected {{
                background-color: {colors['primary']} !important;
                color: white !important;
            }}
            QListWidget::item:hover {{
                background-color: {colors['card']} !important;
            }}
            QListWidget::item:hover:!selected {{
                background-color: {colors['card']} !important;
            }}
        """
        self.workflow_image_list.setStyleSheet(stylesheet)
        self.logger.info("[Theme] workflow_image_list style updated")

    def _setup_steps(self):
        """设置所有步骤页面"""
        # 步骤1: 创建数据集
        self.content_stack.addWidget(self._create_step_create())

        # 步骤2: 导入图像
        self.content_stack.addWidget(self._create_step_import())

        # 步骤3: 图像标注
        self.content_stack.addWidget(self._create_step_annotate())

        # 步骤4: 标注检查
        self.content_stack.addWidget(self._create_step_check())

        # 步骤5: 数据划分
        self.content_stack.addWidget(self._create_step_split())

        # 步骤6: 生成数据集
        self.content_stack.addWidget(self._create_step_generate())

        # 步骤7: 完成
        self.content_stack.addWidget(self._create_step_complete())
    
    # ==================== 步骤1: 创建数据集 ====================
    
    def _create_step_create(self) -> QWidget:
        """创建数据集步骤 - 优化布局"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 20, 30, 30)
        layout.setSpacing(20)

        # 顶部标题栏 - 包含说明和管理数据集按钮
        header_layout = QHBoxLayout()
        header_layout.setSpacing(15)

        # 说明文字
        desc = QLabel("首先，创建一个新的数据集并定义类别。")
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 14px; color: #666;")
        header_layout.addWidget(desc, stretch=1)

        # 管理数据集按钮 - 右上角
        manage_dataset_btn = QPushButton("📁 管理数据集")
        manage_dataset_btn.setFixedHeight(36)
        manage_dataset_btn.setMinimumWidth(130)
        manage_dataset_btn.setToolTip("打开数据集管理器")
        manage_dataset_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
            QPushButton:pressed {
                background-color: #2a6299;
            }
        """)
        manage_dataset_btn.clicked.connect(self._open_dataset_manager)
        header_layout.addWidget(manage_dataset_btn)

        layout.addLayout(header_layout)

        # 表单
        form_group = QGroupBox("数据集信息")
        form_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        form_layout = QFormLayout(form_group)
        form_layout.setSpacing(12)
        form_layout.setContentsMargins(15, 20, 15, 15)

        self.dataset_name_edit = QLineEdit()
        self.dataset_name_edit.setPlaceholderText("输入数据集名称")
        self.dataset_name_edit.setFixedHeight(32)
        form_layout.addRow("名称 *:", self.dataset_name_edit)

        self.dataset_desc_edit = QTextEdit()
        self.dataset_desc_edit.setPlaceholderText("输入数据集描述（可选）")
        self.dataset_desc_edit.setMaximumHeight(80)
        form_layout.addRow("描述:", self.dataset_desc_edit)

        layout.addWidget(form_group)

        # 类别定义
        classes_group = QGroupBox("类别定义")
        classes_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        classes_layout = QVBoxLayout(classes_group)
        classes_layout.setSpacing(12)
        classes_layout.setContentsMargins(15, 20, 15, 15)

        classes_desc = QLabel("每行输入一个类别名称，类别ID将按行号自动分配（从0开始）")
        classes_desc.setStyleSheet("color: #888; font-size: 12px;")
        classes_layout.addWidget(classes_desc)

        self.classes_edit = QTextEdit()
        self.classes_edit.setPlaceholderText("例如：\nperson\ncar\nbicycle\ndog")
        self.classes_edit.setMaximumHeight(180)
        self.classes_edit.setMinimumHeight(120)
        classes_layout.addWidget(self.classes_edit, stretch=1)

        # 按钮区域 - 整合快速添加和类别管理按钮
        buttons_container = QWidget()
        buttons_layout = QHBoxLayout(buttons_container)
        buttons_layout.setSpacing(8)
        buttons_layout.setContentsMargins(0, 0, 0, 0)

        # 快速添加按钮组 - 使用下拉框
        quick_label = QLabel("快速添加:")
        quick_label.setStyleSheet("color: #666; font-size: 12px;")
        buttons_layout.addWidget(quick_label)

        # 类别预设下拉框
        self.class_preset_combo = QComboBox()
        self.class_preset_combo.setFixedHeight(28)
        self.class_preset_combo.setMinimumWidth(150)
        self.class_preset_combo.addItem("选择预设类别...", None)
        self.class_preset_combo.addItem("📊 COCO80 (80 类)", "COCO80")
        self.class_preset_combo.addItem("🏛️ VOC20 (20 类)", "VOC20")
        self.class_preset_combo.addItem("🚗 COCO Vehicles (车辆)", "COCO_VEHICLES")
        self.class_preset_combo.addItem("👤 COCO People (人物)", "COCO_PEOPLE")
        self.class_preset_combo.addItem("🏠 COCO Indoor (室内)", "COCO_INDOOR")
        self.class_preset_combo.addItem("🍎 COCO Food (食物)", "COCO_FOOD")
        self.class_preset_combo.addItem("🐾 COCO Animals (动物)", "COCO_ANIMALS")
        # 初始样式（将在_on_theme_changed 中根据主题更新）
        self._update_class_preset_combo_style()
        self.class_preset_combo.currentTextChanged.connect(self._on_class_preset_selected)
        buttons_layout.addWidget(self.class_preset_combo)

        # 分隔线
        separator = QFrame()
        separator.setFrameShape(QFrame.VLine)
        separator.setFrameShadow(QFrame.Sunken)
        separator.setStyleSheet("color: #444;")
        buttons_layout.addWidget(separator)

        # 类别管理按钮组
        manage_label = QLabel("类别管理:")
        manage_label.setStyleSheet("color: #666; font-size: 12px;")
        buttons_layout.addWidget(manage_label)

        manage_classes_btn = QPushButton("🏷️ 管理")
        manage_classes_btn.setFixedHeight(28)
        manage_classes_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 4px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
        """)
        manage_classes_btn.setToolTip("打开类别管理器")
        manage_classes_btn.clicked.connect(self._open_class_manager)
        buttons_layout.addWidget(manage_classes_btn)

        import_classes_btn = QPushButton("📥 导入")
        import_classes_btn.setFixedHeight(28)
        import_classes_btn.setStyleSheet("""
            QPushButton {
                background-color: #5cb85c;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 4px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #4cae4c;
            }
        """)
        import_classes_btn.setToolTip("从txt文件导入类别")
        import_classes_btn.clicked.connect(self._import_classes)
        buttons_layout.addWidget(import_classes_btn)

        export_classes_btn = QPushButton("📤 导出")
        export_classes_btn.setFixedHeight(28)
        export_classes_btn.setStyleSheet("""
            QPushButton {
                background-color: #f0ad4e;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 4px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #ec971f;
            }
        """)
        export_classes_btn.setToolTip("导出类别到txt文件")
        export_classes_btn.clicked.connect(self._export_classes)
        buttons_layout.addWidget(export_classes_btn)

        buttons_layout.addStretch()
        classes_layout.addWidget(buttons_container)

        layout.addWidget(classes_group, stretch=1)

        return widget
    
    def _add_common_classes(self, class_type: str):
        """添加常用类别"""
        common = {
            "COCO80": """person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush""",
            "VOC20": """aeroplane
bicycle
bird
boat
bottle
bus
car
cat
chair
cow
dining table
dog
horse
motorbike
person
potted plant
sheep
sofa
train
tvmonitor""",
            "COCO_VEHICLES": """bicycle
car
motorcycle
airplane
bus
train
truck
boat""",
            "COCO_PEOPLE": """person""",
            "COCO_INDOOR": """chair
couch
potted plant
bed
dining table
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush
toilet""",
            "COCO_FOOD": """banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake""",
            "COCO_ANIMALS": """bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe""",
        }
        
        if class_type in common:
            self.classes_edit.setText(common[class_type])
    
    def _on_class_preset_selected(self, text: str):
        """处理类别预设选择"""
        # 获取当前选中的 userData
        index = self.class_preset_combo.currentIndex()
        class_type = self.class_preset_combo.itemData(index)
        
        if class_type:
            self._add_common_classes(class_type)
            # 重置为默认文本
            self.class_preset_combo.setCurrentIndex(0)
    
    def _update_class_preset_combo_style(self):
        """更新类别预设下拉框样式（跟随主题）"""
        if not hasattr(self, 'class_preset_combo'):
            return
        
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        self.class_preset_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 4px 12px;
                font-size: 12px;
            }}
            QComboBox:hover {{
                background-color: {colors['card']};
                border-color: {colors['primary']};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            QComboBox::down-arrow {{
                width: 12px;
                height: 12px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {colors['background']};
                border: 1px solid {colors['border']};
                selection-background-color: {colors['primary']};
                selection-color: white;
                color: {colors['text_primary']};
            }}
            QComboBox QAbstractItemView::item {{
                height: 30px;
                padding: 4px 8px;
            }}
            QComboBox QAbstractItemView::item:hover {{
                background-color: {colors['card']};
            }}
        """)
    
    def _update_check_ui_style(self):
        """更新标注检查界面样式（跟随主题）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 更新类别列表样式
        if hasattr(self, 'check_class_list'):
            self.check_class_list.setStyleSheet(f"""
                QListWidget {{
                    background-color: {colors['surface']};
                    border: 1px solid {colors['border']};
                    border-radius: 4px;
                    padding: 4px;
                }}
                QListWidget::item {{
                    padding: 8px 10px;
                    margin: 2px 0px;
                    border-radius: 4px;
                    color: {colors['text_secondary']};
                }}
                QListWidget::item:selected {{
                    background-color: {colors['primary']};
                    color: white;
                }}
                QListWidget::item:hover {{
                    background-color: {colors['hover_overlay']};
                }}
            """)
        
        # 更新滚动区域样式
        if hasattr(self, 'check_scroll_area'):
            self.check_scroll_area.setStyleSheet(f"""
                QScrollArea {{
                    background-color: {colors['surface']};
                    border: 1px solid {colors['border']};
                    border-radius: 4px;
                }}
            """)
    
    def _update_split_ui_style(self):
        """更新数据划分界面样式（跟随主题）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 更新结果组样式
        if hasattr(self, 'split_result_group'):
            self.split_result_group.setStyleSheet(f"""
                QFrame {{
                    background-color: {colors['card']};
                    border: 1px solid {colors['border']};
                    border-radius: 4px;
                    padding: 8px;
                }}
            """)
        
        # 更新说明文字样式
        if hasattr(self, 'split_desc_label'):
            self.split_desc_label.setStyleSheet(f"font-size: 14px; color: {colors['text_secondary']};")
        
        # 更新百分比标签样式
        if hasattr(self, 'train_percent_label'):
            self.train_percent_label.setStyleSheet(f"color: {colors['text_secondary']};")
        if hasattr(self, 'val_percent_label'):
            self.val_percent_label.setStyleSheet(f"color: {colors['text_secondary']};")
        if hasattr(self, 'test_percent_label'):
            self.test_percent_label.setStyleSheet(f"color: {colors['text_secondary']};")
        
        # 更新状态标签样式
        if hasattr(self, 'split_status_label'):
            self.split_status_label.setStyleSheet(f"color: {colors['success']}; font-weight: bold;")
    
    def _update_complete_ui_style(self):
        """更新完成界面样式（跟随主题）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 更新信息标签样式
        if hasattr(self, 'complete_name'):
            self.complete_name.setStyleSheet(f"font-size: 13px; color: {colors['text_primary']};")
        if hasattr(self, 'complete_path'):
            self.complete_path.setStyleSheet(f"font-size: 13px; color: {colors['text_primary']};")
        if hasattr(self, 'complete_stats'):
            self.complete_stats.setStyleSheet(f"font-size: 13px; color: {colors['text_primary']};")
    
    def _update_check_grid_item_style(self, widget: QFrame):
        """更新单个网格项样式（跟随主题）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 获取保存的类别颜色
        color = widget.property("class_color")
        if not color:
            color = (128, 128, 128)  # 默认灰色
        
        # 确保颜色是元组类型
        if hasattr(color, '__iter__') and len(color) >= 3:
            r, g, b = int(color[0]), int(color[1]), int(color[2])
        else:
            r, g, b = 128, 128, 128
        
        widget.setStyleSheet(f"""
            QFrame {{
                background-color: {colors['card']};
                border-radius: 6px;
                border: 2px solid rgb({r}, {g}, {b});
            }}
            QFrame:hover {{
                border: 3px solid rgb({r}, {g}, {b});
                background-color: {colors['surface']};
            }}
        """)
    
    def _update_check_grid_more_btn_style(self, btn: QPushButton = None):
        """更新"查看更多"按钮样式（跟随主题）"""
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        style = f"""
            QPushButton {{
                background-color: {colors['card']};
                color: {colors['primary']};
                border: 1px solid {colors['primary']};
                border-radius: 6px;
                padding: 8px 16px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {colors['primary']};
                color: white;
            }}
        """
        
        if btn:
            btn.setStyleSheet(style)
        elif hasattr(self, 'check_grid_widget'):
            # 更新所有已有的"查看更多"按钮
            for i in range(self.check_grid_layout.count()):
                item = self.check_grid_layout.itemAt(i)
                if item and item.widget():
                    widget = item.widget()
                    if isinstance(widget, QPushButton) and "点击查看全部" in widget.text():
                        widget.setStyleSheet(style)
    
    def _update_all_check_grid_items(self):
        """更新所有网格项的样式"""
        if not hasattr(self, 'check_grid_widget'):
            self.logger.warning("[Theme] check_grid_widget not found")
            return
        
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        updated_count = 0
        total_items = self.check_grid_layout.count()
        self.logger.info(f"[Theme] Processing {total_items} grid layout items")
        
        for i in range(total_items):
            item = self.check_grid_layout.itemAt(i)
            if item and item.widget():
                widget = item.widget()
                widget_type = type(widget).__name__
                has_class_color = widget.property("class_color") is not None
                self.logger.debug(f"[Theme] Item {i}: type={widget_type}, has_class_color={has_class_color}")
                
                # 更新网格项（截图卡片）
                if isinstance(widget, QFrame) and widget.property("class_color"):
                    self._update_check_grid_item_style(widget)
                    # 同时更新卡片内部的图像标签
                    img_label_found = False
                    for child in widget.findChildren(QLabel):
                        if child.objectName() == "check_img_label":
                            child.setStyleSheet(f"background-color: {colors['background']}; border-radius: 4px;")
                            img_label_found = True
                            break
                    self.logger.debug(f"[Theme] Updated QFrame item {i}, img_label_found={img_label_found}")
                    updated_count += 1
                # 更新空标签
                elif isinstance(widget, QLabel):
                    text = widget.text()
                    if text == "暂无标注数据":
                        widget.setStyleSheet(f"color: {colors['text_secondary']}; font-size: 14px;")
                        updated_count += 1
                        self.logger.debug(f"[Theme] Updated empty label item {i}")
                # 更新"查看更多"按钮
                elif isinstance(widget, QPushButton):
                    text = widget.text()
                    if "点击查看全部" in text:
                        self._update_check_grid_more_btn_style(widget)
                        updated_count += 1
                        self.logger.debug(f"[Theme] Updated more button item {i}")
        
        self.logger.info(f"[Theme] Updated {updated_count} grid items")
    
    # ==================== 步骤 2: 导入图像 ====================
    
    def _create_step_import(self) -> QWidget:
        """导入图像步骤"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # 说明
        desc = QLabel("选择要导入的图像文件或文件夹。支持的格式：JPG, PNG, BMP, TIFF, WebP")
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 14px; color: #666;")
        layout.addWidget(desc)
        
        # 导入选项
        import_group = QGroupBox("导入选项")
        import_layout = QVBoxLayout(import_group)
        
        # 文件选择
        file_layout = QHBoxLayout()
        self.import_path_edit = QLineEdit()
        self.import_path_edit.setPlaceholderText("选择图像文件或文件夹...")
        self.import_path_edit.setReadOnly(True)
        file_layout.addWidget(self.import_path_edit)
        
        browse_file_btn = QPushButton("📁 选择文件")
        browse_file_btn.clicked.connect(self._browse_images)
        file_layout.addWidget(browse_file_btn)
        
        browse_folder_btn = QPushButton("📂 选择文件夹")
        browse_folder_btn.clicked.connect(self._browse_folder)
        file_layout.addWidget(browse_folder_btn)
        
        import_layout.addLayout(file_layout)
        
        # 选项
        self.copy_images_check = QCheckBox("复制图像到数据集目录（推荐）")
        self.copy_images_check.setChecked(True)
        import_layout.addWidget(self.copy_images_check)
        
        self.skip_invalid_check = QCheckBox("跳过损坏的图像文件")
        self.skip_invalid_check.setChecked(True)
        import_layout.addWidget(self.skip_invalid_check)
        
        layout.addWidget(import_group)
        
        # 图像列表预览
        preview_group = QGroupBox("图像预览")
        preview_layout = QVBoxLayout(preview_group)
        
        self.image_count_label = QLabel("已选择: 0 张图像")
        preview_layout.addWidget(self.image_count_label)
        
        self.image_list_widget = QListWidget()
        self.image_list_widget.setMaximumHeight(300)
        self.image_list_widget.itemDoubleClicked.connect(self._preview_image_in_list)
        preview_layout.addWidget(self.image_list_widget)

        # 图像操作按钮
        image_ops_layout = QHBoxLayout()

        preprocess_btn = QPushButton("🎨 图像预处理")
        preprocess_btn.setToolTip("对导入的图像进行预处理（滤镜、调整等）")
        preprocess_btn.clicked.connect(self._open_preprocessing)
        image_ops_layout.addWidget(preprocess_btn)

        clear_images_btn = QPushButton("🗑️ 清空列表")
        clear_images_btn.clicked.connect(self._clear_imported_images)
        image_ops_layout.addWidget(clear_images_btn)

        image_ops_layout.addStretch()
        preview_layout.addLayout(image_ops_layout)

        layout.addWidget(preview_group)
        layout.addStretch()
        
        return widget
    
    def _browse_images(self):
        """浏览图像文件"""
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图像文件", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp);;所有文件 (*.*)"
        )
        if files:
            self.logger.info(f"选择了 {len(files)} 个文件")
            # 转换为绝对路径
            self.temp_images = [str(Path(f).resolve()) for f in files]
            self._update_image_preview()
    
    def _browse_folder(self):
        """浏览文件夹"""
        folder = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if folder:
            self.logger.info(f"选择文件夹: {folder}")
            # 递归查找图像文件
            image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
            self.temp_images = []
            folder_path = Path(folder)
            for ext in image_exts:
                # 同时查找小写和大写扩展名
                self.temp_images.extend(folder_path.rglob(f'*{ext}'))
                self.temp_images.extend(folder_path.rglob(f'*{ext.upper()}'))
            # 去重并转换为字符串路径
            seen = set()
            unique_images = []
            for p in self.temp_images:
                path_str = str(p.resolve())  # 使用绝对路径
                if path_str not in seen:
                    seen.add(path_str)
                    unique_images.append(path_str)
            self.temp_images = unique_images
            self.logger.info(f"找到 {len(self.temp_images)} 张图像")
            self._update_image_preview()
    
    def _update_image_preview(self):
        """更新图像预览"""
        self._refresh_imported_images_list()

    def _refresh_imported_images_list(self):
        """刷新导入的图像列表"""
        self.image_list_widget.clear()
        for img_path in self.temp_images[:100]:  # 最多显示100个
            item = QListWidgetItem(os.path.basename(img_path))
            item.setToolTip(img_path)
            item.setData(Qt.UserRole, img_path)
            self.image_list_widget.addItem(item)

        if len(self.temp_images) > 100:
            self.image_list_widget.addItem(f"... 还有 {len(self.temp_images) - 100} 张图像")
        
        self.image_count_label.setText(f"已选择: {len(self.temp_images)} 张图像")
        self.import_path_edit.setText(f"{len(self.temp_images)} 张图像已选择")
        
        # 保存到工作流程状态
        self.workflow_state.image_paths = self.temp_images.copy()
        self.logger.info(f"图像预览已更新: {len(self.temp_images)} 张图像")
    
    # ==================== 步骤3: 图像标注 ====================
    
    def _create_step_annotate(self) -> QWidget:
        """图像标注步骤 - 优化布局，操作控件整合到顶部"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 顶部功能栏 - 整合所有操作控件（使用主题颜色）
        top_toolbar = QFrame()
        top_toolbar.setObjectName("annotate_toolbar")
        top_layout = QHBoxLayout(top_toolbar)
        top_layout.setContentsMargins(10, 6, 10, 6)
        top_layout.setSpacing(6)

        # 左侧：快捷键提示信息（彩色标签样式）
        shortcut_items = [
            ("A/D", "上一张/下一张"),
            ("R", "开始绘制"),
            ("Shift+点击", "重叠标注"),
            ("Ctrl+点击", "多选标注"),
            ("Z/X", "撤销/重做"),
            ("Ctrl C/V", "复制/粘贴"),
            ("N/M", "上/下一标注"),
            ("1/2", "上/下一类别"),
            ("Del", "删除标注"),
            ("Esc", "取消选择"),
            ("+/-/0", "缩放/重置"),
            ("S", "保存标注"),
        ]

        self.shortcut_labels = []  # 存储快捷键标签以便主题切换时更新

        # 获取当前主题颜色用于初始样式
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        for key, desc in shortcut_items:
            item_widget = QWidget()
            item_layout = QHBoxLayout(item_widget)
            item_layout.setSpacing(2)
            item_layout.setContentsMargins(0, 0, 0, 0)

            # 快捷键标签 - 使用主色（浅蓝色）
            key_label = QLabel(f"<b>{key}</b>")
            key_label.setProperty("shortcut_key", True)
            key_label.setStyleSheet(f"color: {colors['primary']}; font-size: 11px;")

            # 描述标签 - 使用次要文本色
            desc_label = QLabel(desc)
            desc_label.setProperty("shortcut_desc", True)
            desc_label.setStyleSheet(f"color: {colors['text_secondary']}; font-size: 11px;")

            item_layout.addWidget(key_label)
            item_layout.addWidget(desc_label)
            top_layout.addWidget(item_widget)
            self.shortcut_labels.append((key_label, desc_label))

        top_layout.addStretch(1)

        # 中间：功能按钮组
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)

        # 删除图像按钮 - 重构样式，更紧凑美观
        self.delete_image_btn = QPushButton("🗑️ 删除")
        self.delete_image_btn.setFixedSize(70, 24)
        self.delete_image_btn.setToolTip("从标注队列中移除当前图像")
        self.delete_image_btn.setStyleSheet("""
            QPushButton {
                background-color: #d32f2f;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #b71c1c;
            }
            QPushButton:pressed {
                background-color: #9a0007;
            }
        """)
        self.delete_image_btn.clicked.connect(self._delete_current_image)
        btn_layout.addWidget(self.delete_image_btn)

        top_layout.addLayout(btn_layout)

        # 右侧：选项组
        options_layout = QHBoxLayout()
        options_layout.setSpacing(10)

        # 自动保存选项
        self.auto_save_check = QCheckBox("自动保存")
        self.auto_save_check.setChecked(True)
        self.auto_save_check.setToolTip("标注后自动保存")
        options_layout.addWidget(self.auto_save_check)

        # 辅助十字线选项
        self.crosshair_check = QCheckBox("辅助十字线")
        self.crosshair_check.setChecked(True)  # 默认开启
        self.crosshair_check.setToolTip("显示鼠标位置的辅助十字线")
        self.crosshair_check.stateChanged.connect(self._on_crosshair_changed)
        options_layout.addWidget(self.crosshair_check)

        top_layout.addLayout(options_layout)

        layout.addWidget(top_toolbar)

        # 标注工作区
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：图像列表 - 使用QFrame保持一致的边框样式
        left_frame = QFrame()
        left_frame.setObjectName("left_panel")
        left_frame.setMinimumWidth(180)
        left_frame.setMaximumWidth(250)
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(4)

        self.left_title = QLabel("📁 图像列表")
        self.left_title.setStyleSheet("font-weight: bold; font-size: 12px;")
        left_layout.addWidget(self.left_title)

        self.workflow_image_list = QListWidget()
        # 使用lambda在点击时先保存当前行，再调用处理函数
        self.workflow_image_list.itemClicked.connect(self._on_image_list_item_clicked)
        # 初始化_last_current_row
        self._last_current_row = -1
        # 设置图像列表样式（将在_on_theme_changed中根据主题更新）
        self._update_workflow_image_list_style()
        left_layout.addWidget(self.workflow_image_list, 1)  # 设置stretch factor为1

        # 标注统计
        self.anno_stats_label = QLabel("已标注: 0/0")
        left_layout.addWidget(self.anno_stats_label)

        splitter.addWidget(left_frame)

        # 中间：图像查看器
        self.workflow_image_viewer = ImageViewer()
        # 连接新的信号
        self.workflow_image_viewer.image_changed.connect(self._on_image_changed)
        self.workflow_image_viewer.class_changed.connect(self._on_class_changed_delta)
        self.workflow_image_viewer.mode_changed.connect(self._on_mode_changed)
        self.workflow_image_viewer.annotation_created.connect(self._on_annotation_created_auto)
        self.workflow_image_viewer.annotation_selected.connect(self._on_annotation_selected_in_viewer)
        self.workflow_image_viewer.annotation_class_change_requested.connect(self._on_annotation_class_change_requested)
        self.workflow_image_viewer.annotations_cleared.connect(self._on_annotations_cleared)
        self.workflow_image_viewer.save_requested.connect(self._on_save_requested)
        self.workflow_image_viewer.mouse_position_changed.connect(self._on_mouse_position_changed)
        # 连接多选相关信号
        self.workflow_image_viewer.annotations_selection_changed.connect(self._on_annotations_selection_changed)
        # 连接撤销/重做信号
        self.workflow_image_viewer.undo_redo_state_changed.connect(self._on_undo_redo_state_changed)
        # 连接复制粘贴信号
        self.workflow_image_viewer.copy_paste_message.connect(self._on_copy_paste_message)
        # 同步十字辅助线初始状态
        self.workflow_image_viewer.set_show_crosshair(self.crosshair_check.isChecked())
        splitter.addWidget(self.workflow_image_viewer)

        # 右侧：仅保留类别和标注信息
        right_widget = QWidget()
        right_widget.setMinimumWidth(200)
        right_widget.setMaximumWidth(320)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(8)

        # 当前类别信息 - 紧凑布局
        class_card = QFrame()
        class_card.setObjectName("class_card")
        class_card_layout = QVBoxLayout(class_card)
        class_card_layout.setSpacing(4)
        class_card_layout.setContentsMargins(6, 6, 6, 6)

        # 类别标题和选择器在同一行
        class_header_layout = QHBoxLayout()
        class_header_layout.setSpacing(6)

        self.class_title = QLabel("🏷️ 当前类别")
        self.class_title.setStyleSheet("font-weight: bold; font-size: 12px;")
        class_header_layout.addWidget(self.class_title)

        self.workflow_class_combo = QComboBox()
        self.workflow_class_combo.setFixedHeight(28)
        self.workflow_class_combo.currentIndexChanged.connect(self._on_class_changed)
        class_header_layout.addWidget(self.workflow_class_combo, 1)

        # 类别编辑按钮
        self.edit_classes_btn = QPushButton("编辑")
        self.edit_classes_btn.setFixedHeight(28)
        self.edit_classes_btn.setToolTip("编辑类别")
        self.edit_classes_btn.setStyleSheet("""
            QPushButton {
                background-color: #0078d4;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #005a9e;
            }
        """)
        self.edit_classes_btn.clicked.connect(self._show_class_editor_dialog)
        class_header_layout.addWidget(self.edit_classes_btn)

        class_card_layout.addLayout(class_header_layout)
        right_layout.addWidget(class_card)

        # 复制粘贴操作信息提示区域 - 位于类别面板下方
        self.copy_paste_info_label = QLabel("")
        self.copy_paste_info_label.setStyleSheet("""
            font-size: 11px;
            color: #4caf50;
            padding: 4px 8px;
            background-color: #1e3a1e;
            border-radius: 4px;
            border: 1px solid #4caf50;
        """)
        self.copy_paste_info_label.setVisible(False)
        right_layout.addWidget(self.copy_paste_info_label)

        # 标注内容信息 - 紧凑布局
        anno_header_layout = QHBoxLayout()
        anno_header_layout.setSpacing(6)

        self.anno_title = QLabel("📋 标注列表")
        self.anno_title.setStyleSheet("font-weight: bold; font-size: 12px;")
        anno_header_layout.addWidget(self.anno_title)

        # 标注计数显示在标题右侧
        self.anno_stats_detail_label = QLabel("0")
        self.anno_stats_detail_label.setStyleSheet("""
            font-size: 11px;
            color: #888888;
            padding: 2px 6px;
            background-color: #2d2d2d;
            border-radius: 3px;
        """)
        anno_header_layout.addWidget(self.anno_stats_detail_label)
        anno_header_layout.addStretch()

        right_layout.addLayout(anno_header_layout)

        # 使用 QScrollArea + QWidget 替代 QListWidget，以更好地控制样式
        self.anno_scroll_area = QScrollArea()
        self.anno_scroll_area.setWidgetResizable(True)
        self.anno_scroll_area.setFrameShape(QFrame.NoFrame)
        self.anno_scroll_area.setStyleSheet("background-color: transparent; border: none;")

        self.anno_container = QWidget()
        self.anno_container_layout = QVBoxLayout(self.anno_container)
        self.anno_container_layout.setSpacing(4)
        self.anno_container_layout.setContentsMargins(0, 0, 0, 0)
        self.anno_container_layout.addStretch()

        self.anno_scroll_area.setWidget(self.anno_container)
        right_layout.addWidget(self.anno_scroll_area, 1)  # 设置stretch factor为1

        # 底部状态栏 - 缩放比例和鼠标坐标（同一行）
        status_layout = QHBoxLayout()
        status_layout.setSpacing(8)

        # 缩放比例显示
        self.zoom_label = QLabel("100%")
        self.zoom_label.setStyleSheet("""
            font-size: 11px;
            color: #888888;
            padding: 5px 8px;
            background-color: #2d2d2d;
            border-radius: 4px;
        """)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.zoom_label, 1)  # 设置stretch factor为1

        # 鼠标坐标显示
        self.mouse_pos_label = QLabel("X: 0, Y: 0")
        self.mouse_pos_label.setStyleSheet("""
            font-size: 11px;
            color: #888888;
            padding: 5px 8px;
            background-color: #2d2d2d;
            border-radius: 4px;
        """)
        self.mouse_pos_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.mouse_pos_label, 1)  # 设置stretch factor为1

        right_layout.addLayout(status_layout)

        splitter.addWidget(right_widget)

        # 调整分割比例 - 确保三个面板高度一致
        splitter.setSizes([200, 680, 220])
        layout.addWidget(splitter, 1)  # 设置stretch factor为1

        return widget
    
    def _on_workflow_image_selected(self, item: QListWidgetItem, skip_save: bool = False):
        """工作流程中的图像被选中 - 使用统一的切换逻辑
        
        Args:
            item: 选中的图像列表项
            skip_save: 是否跳过保存（已废弃，保留参数兼容性）
        """
        index = self.workflow_image_list.row(item)
        old_row = self.workflow_image_list.currentRow()
        
        # 使用统一的切换逻辑
        self._switch_to_image(item, old_row, index)

    def _on_image_list_item_clicked(self, item: QListWidgetItem):
        """图像列表项被点击 - 处理图像切换"""
        index = self.workflow_image_list.row(item)
        
        # 使用_last_current_row作为旧行（在currentRow改变前保存的）
        old_row = getattr(self, '_last_current_row', -1)
        
        # 如果_last_current_row未初始化或无效，尝试从其他方式获取
        if old_row < 0:
            old_row = self.workflow_image_list.currentRow()
        
        # 使用统一的切换逻辑
        self._switch_to_image(item, old_row, index)
        
        # 更新_last_current_row为当前行供下次使用
        self._last_current_row = index

    def _save_annotations_for_image_at_index(self, image_index: int, annotations: list):
        """保存指定索引图像的标注到文件 - 标注为空时创建空文件"""
        try:
            images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths

            if image_index < 0 or image_index >= len(images_to_load):
                return

            img_path = images_to_load[image_index]
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            img_dir = os.path.dirname(img_path)

            # YOLO标准格式：标注文件与图像在同一目录，文件名相同，扩展名为.txt
            label_path = os.path.join(img_dir, f"{img_name}.txt")

            # 写入YOLO格式标注文件（标注为空时创建空文件）
            with open(label_path, 'w', encoding='utf-8') as f:
                if annotations:
                    for anno in annotations:
                        norm = anno.get('normalized', (0, 0, 0, 0))
                        class_id = anno.get('class_id', 0)
                        f.write(f"{class_id} {norm[0]:.6f} {norm[1]:.6f} {norm[2]:.6f} {norm[3]:.6f}\n")

            if annotations:
                self.logger.info(f"自动保存标注: {label_path}, 共 {len(annotations)} 个标注")
            else:
                self.logger.info(f"创建空标注文件: {label_path}")

        except Exception as e:
            self.logger.error(f"自动保存标注失败: {e}")

    def _save_annotations_to_file(self, annotations: list):
        """将标注保存到文件（不显示对话框）- 标注为空时创建空文件"""
        try:
            # 获取当前图像路径
            current_row = self.workflow_image_list.currentRow()
            images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths

            if current_row < 0 or current_row >= len(images_to_load):
                return

            img_path = images_to_load[current_row]
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            img_dir = os.path.dirname(img_path)

            # YOLO标准格式：标注文件与图像在同一目录，文件名相同，扩展名为.txt
            label_path = os.path.join(img_dir, f"{img_name}.txt")

            # 写入YOLO格式标注文件（标注为空时创建空文件）
            with open(label_path, 'w', encoding='utf-8') as f:
                if annotations:
                    for anno in annotations:
                        norm = anno.get('normalized', (0, 0, 0, 0))
                        class_id = anno.get('class_id', 0)
                        f.write(f"{class_id} {norm[0]:.6f} {norm[1]:.6f} {norm[2]:.6f} {norm[3]:.6f}\n")

            if annotations:
                self.logger.info(f"自动保存标注: {label_path}, 共 {len(annotations)} 个标注")
            else:
                self.logger.info(f"创建空标注文件: {label_path}")

        except Exception as e:
            self.logger.error(f"自动保存标注失败: {e}")

    def _load_annotations_for_image(self, img_path: str):
        """加载指定图像的标注 - 支持多种标签文件路径格式"""
        try:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            img_dir = os.path.dirname(img_path)

            # 尝试多种可能的标签文件路径
            possible_label_paths = [
                # 标准YOLO格式：与图像同目录
                os.path.join(img_dir, f"{img_name}.txt"),
                # labels子目录
                os.path.join(img_dir, "labels", f"{img_name}.txt"),
                # 上一级目录的labels
                os.path.join(os.path.dirname(img_dir), "labels", f"{img_name}.txt"),
            ]

            # 首先清空当前标注（无论是否有标签文件都要清空）
            self.workflow_image_viewer.annotations.clear()
            self.workflow_image_viewer.selected_annotation_idx = -1  # 重置选中状态

            # 查找标签文件（包括空文件）
            label_path = None
            is_empty_file = False
            for path in possible_label_paths:
                if os.path.exists(path):
                    label_path = path
                    is_empty_file = os.path.getsize(path) == 0
                    break

            # 如果没有标签文件，直接刷新并返回
            if not label_path:
                self.logger.info(f"该图像没有标注文件，尝试路径: {possible_label_paths}")
                self.workflow_image_viewer.update()
                return

            # 如果标签文件存在但为空，刷新并返回（已经清空了标注）
            if is_empty_file:
                self.logger.info(f"标签文件为空: {label_path}")
                self.workflow_image_viewer.update()
                return

            self.logger.info(f"找到标注文件: {label_path}")

            # 读取标签文件
            with open(label_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # 解析每一行
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    self.logger.warning(f"标注格式错误，期望5个值，实际{len(parts)}个: {line}")
                    continue

                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    # 验证归一化坐标范围
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
                        self.logger.warning(f"坐标值超出范围: {line}")
                        continue

                    # 转换为像素坐标
                    if self.workflow_image_viewer.pixmap:
                        img_width = self.workflow_image_viewer.pixmap.width()
                        img_height = self.workflow_image_viewer.pixmap.height()

                        x = (x_center - width / 2) * img_width
                        y = (y_center - height / 2) * img_height
                        w = width * img_width
                        h = height * img_height

                        rect = QRectF(x, y, w, h)

                        annotation = {
                            'rect': rect,
                            'class_id': class_id,
                            'normalized': (x_center, y_center, width, height)
                        }
                        self.workflow_image_viewer.annotations.append(annotation)

                except ValueError as e:
                    self.logger.warning(f"解析标注值失败: {line}, 错误: {e}")
                    continue

            self.logger.info(f"加载标注成功: {label_path}, 共 {len(self.workflow_image_viewer.annotations)} 个标注")
            self.workflow_image_viewer.update()

        except Exception as e:
            self.logger.error(f"加载标注失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
    
    def _on_class_changed(self, index: int):
        """类别选择改变"""
        if index >= 0:
            self.workflow_image_viewer.set_current_class_id(index)
            self.logger.info(f"切换到类别 {index}: {self.workflow_class_combo.currentText()}")
            # 设置焦点到图像查看器，确保快捷键正常工作
            self.workflow_image_viewer.setFocus()

    def _set_annotation_mode(self, mode: str):
        """设置标注操作模式"""
        # 更新按钮状态
        self.mode_draw_btn.setChecked(mode == "draw")
        self.mode_move_btn.setChecked(mode == "move")

        # 设置图像查看器模式
        self.workflow_image_viewer.set_mode(mode)

        # 设置焦点到图像查看器以接收键盘事件
        self.workflow_image_viewer.setFocus()

        mode_names = {"draw": "绘制模式", "move": "移动模式"}
        self.logger.info(f"切换到{mode_names.get(mode, mode)}")

    def _on_zoom_changed(self, scale: float):
        """缩放比例改变"""
        percentage = int(scale * 100)
        self.zoom_label.setText(f"{percentage}%")
    
    def _save_current_annotation(self):
        """保存当前图像的标注到YOLO格式文件 - 标准YOLO数据集格式"""
        try:
            annotations = self.workflow_image_viewer.get_annotations()
            if not annotations:
                QMessageBox.warning(self, "警告", "当前图像没有标注内容")
                return

            # 获取当前图像路径
            current_row = self.workflow_image_list.currentRow()
            images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths

            if current_row < 0 or current_row >= len(images_to_load):
                QMessageBox.warning(self, "警告", "请先选择一张图像")
                return

            img_path = images_to_load[current_row]
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            img_dir = os.path.dirname(img_path)

            # YOLO标准格式：标注文件与图像在同一目录，文件名相同，扩展名为.txt
            label_path = os.path.join(img_dir, f"{img_name}.txt")

            # 验证标注数据并写入YOLO格式
            valid_annotations = []
            errors = []

            for idx, anno in enumerate(annotations):
                # 获取归一化坐标
                norm = anno.get('normalized', (0, 0, 0, 0))
                class_id = anno.get('class_id', 0)

                # 验证数据格式
                validation_result = self._validate_yolo_annotation(
                    class_id, norm, idx + 1, img_name
                )

                if validation_result['valid']:
                    valid_annotations.append({
                        'class_id': class_id,
                        'norm': norm
                    })
                else:
                    errors.extend(validation_result['errors'])

            # 如果有错误，显示警告但继续保存有效的标注
            if errors:
                error_msg = "\n".join(errors[:5])  # 最多显示5个错误
                if len(errors) > 5:
                    error_msg += f"\n... 还有 {len(errors) - 5} 个错误"

                reply = QMessageBox.question(
                    self, "标注验证警告",
                    f"发现以下问题:\n{error_msg}\n\n是否继续保存有效的标注？",
                    QMessageBox.Yes | QMessageBox.No
                )

                if reply == QMessageBox.No:
                    return

            if not valid_annotations:
                QMessageBox.warning(self, "警告", "没有有效的标注可以保存")
                return

            # 写入YOLO格式标注文件
            with open(label_path, 'w', encoding='utf-8') as f:
                for anno in valid_annotations:
                    class_id = anno['class_id']
                    norm = anno['norm']
                    f.write(f"{class_id} {norm[0]:.6f} {norm[1]:.6f} {norm[2]:.6f} {norm[3]:.6f}\n")

            self.workflow_state.annotations_count += 1
            self._update_annotation_stats()
            self._update_annotation_list()

            # 只在有错误时显示信息，成功时不显示对话框
            if errors:
                self.logger.info(f"标注已保存: {label_path}, 共 {len(valid_annotations)} 个有效标注, 跳过 {len(errors)} 个错误")
            else:
                self.logger.info(f"标注已保存: {label_path}, 共 {len(valid_annotations)} 个有效标注")

        except PermissionError as e:
            self.logger.error(f"保存标注失败 - 权限错误: {e}")
            QMessageBox.critical(self, "错误", f"保存标注失败: 没有权限访问该目录。\n请尝试将图像复制到其他位置（如文档文件夹）后再进行标注。")
        except Exception as e:
            self.logger.error(f"保存标注失败: {e}")
            QMessageBox.critical(self, "错误", f"保存标注失败: {str(e)}")

    def _validate_yolo_annotation(self, class_id: int, norm: tuple, anno_idx: int, img_name: str) -> dict:
        """
        验证YOLO格式标注数据

        返回: {'valid': bool, 'errors': list}
        """
        errors = []

        # 1. 验证类别ID
        num_classes = self.workflow_class_combo.count()
        if class_id < 0 or class_id >= num_classes:
            errors.append(f"标注 #{anno_idx}: 类别ID {class_id} 超出范围 [0, {num_classes-1}]")

        # 2. 验证归一化坐标格式
        if not isinstance(norm, (tuple, list)) or len(norm) != 4:
            errors.append(f"标注 #{anno_idx}: 坐标格式错误，应为4个值的元组")
            return {'valid': False, 'errors': errors}

        x_center, y_center, width, height = norm

        # 3. 验证坐标值是否在0-1范围内
        if not (0 <= x_center <= 1):
            errors.append(f"标注 #{anno_idx}: x_center {x_center:.4f} 超出范围 [0, 1]")
        if not (0 <= y_center <= 1):
            errors.append(f"标注 #{anno_idx}: y_center {y_center:.4f} 超出范围 [0, 1]")
        if not (0 <= width <= 1):
            errors.append(f"标注 #{anno_idx}: width {width:.4f} 超出范围 [0, 1]")
        if not (0 <= height <= 1):
            errors.append(f"标注 #{anno_idx}: height {height:.4f} 超出范围 [0, 1]")

        # 4. 验证宽度和高度不为零
        if width <= 0:
            errors.append(f"标注 #{anno_idx}: width 必须大于0")
        if height <= 0:
            errors.append(f"标注 #{anno_idx}: height 必须大于0")

        return {
            'valid': len(errors) == 0,
            'errors': errors
        }

    def _validate_dataset_integrity(self) -> dict:
        """
        验证数据集完整性 - 检查标注文件与图像文件的匹配情况

        返回: {
            'valid': bool,
            'total_images': int,
            'annotated_images': int,
            'missing_labels': list,
            'orphan_labels': list,
            'errors': list
        }
        """
        result = {
            'valid': True,
            'total_images': 0,
            'annotated_images': 0,
            'missing_labels': [],
            'orphan_labels': [],
            'errors': []
        }

        try:
            images_to_check = self.temp_images if self.temp_images else self.workflow_state.image_paths
            result['total_images'] = len(images_to_check)

            if not images_to_check:
                result['errors'].append("没有图像需要检查")
                result['valid'] = False
                return result

            # 获取图像目录
            img_dir = os.path.dirname(images_to_check[0])

            # 收集所有图像文件名（不含扩展名）
            image_names = set()
            for img_path in images_to_check:
                img_name = os.path.splitext(os.path.basename(img_path))[0]
                image_names.add(img_name)

            # 收集所有标注文件名（不含扩展名）
            label_names = set()
            for img_path in images_to_check:
                img_name = os.path.splitext(os.path.basename(img_path))[0]
                label_path = os.path.join(os.path.dirname(img_path), f"{img_name}.txt")
                if os.path.exists(label_path):
                    label_names.add(img_name)
                    result['annotated_images'] += 1

            # 检查缺失的标注文件
            result['missing_labels'] = list(image_names - label_names)

            # 检查孤立的标注文件（没有对应图像）
            result['orphan_labels'] = list(label_names - image_names)

            if result['missing_labels']:
                result['errors'].append(f"{len(result['missing_labels'])} 个图像没有标注文件")

            if result['orphan_labels']:
                result['errors'].append(f"{len(result['orphan_labels'])} 个标注文件没有对应图像")

            # 验证每个标注文件的格式
            for label_name in label_names:
                label_path = os.path.join(img_dir, f"{label_name}.txt")
                format_errors = self._check_label_file_format(label_path)
                if format_errors:
                    result['errors'].extend(format_errors)

            result['valid'] = len(result['errors']) == 0

        except Exception as e:
            result['errors'].append(f"验证过程中出错: {str(e)}")
            result['valid'] = False

        return result

    def _check_label_file_format(self, label_path: str) -> list:
        """检查单个标注文件的格式"""
        errors = []

        try:
            with open(label_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{os.path.basename(label_path)} 第{line_num}行: 格式错误，应为5个值")
                    continue

                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    # 验证类别ID
                    num_classes = self.workflow_class_combo.count()
                    if class_id < 0 or class_id >= num_classes:
                        errors.append(f"{os.path.basename(label_path)} 第{line_num}行: 类别ID {class_id} 超出范围")

                    # 验证坐标范围
                    for val, name in [(x_center, 'x_center'), (y_center, 'y_center'),
                                      (width, 'width'), (height, 'height')]:
                        if not (0 <= val <= 1):
                            errors.append(f"{os.path.basename(label_path)} 第{line_num}行: {name} {val:.4f} 超出范围 [0,1]")

                    if width <= 0 or height <= 0:
                        errors.append(f"{os.path.basename(label_path)} 第{line_num}行: width/height 必须大于0")

                except ValueError:
                    errors.append(f"{os.path.basename(label_path)} 第{line_num}行: 数值格式错误")

        except Exception as e:
            errors.append(f"读取 {os.path.basename(label_path)} 时出错: {str(e)}")

        return errors
    
    def _delete_selected_annotation(self):
        """删除选中的标注"""
        self.workflow_image_viewer.delete_selected_annotation()
        self._update_annotation_list()
    
    def _copy_selected_annotation(self):
        """复制选中的标注"""
        idx = self.workflow_image_viewer.selected_annotation_idx
        if idx >= 0:
            self.workflow_image_viewer.copy_annotation(idx)
            self._update_annotation_list()
        else:
            QMessageBox.information(self, "提示", "请先选择一个标注框")
    
    def _update_annotation_list(self):
        """更新标注列表显示和统计信息 - 为每个类别项添加背景色"""
        # 清除旧的项目（保留最后的 stretch）
        while self.anno_container_layout.count() > 1:
            item = self.anno_container_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # 获取当前图像的标注数量
        annotation_count = len(self.workflow_image_viewer.annotations)

        for idx, anno in enumerate(self.workflow_image_viewer.annotations):
            class_id = anno.get('class_id', 0)
            class_name = self.workflow_class_combo.itemText(class_id) if class_id < self.workflow_class_combo.count() else f"Class {class_id}"
            rect = anno.get('rect')
            if rect:
                item_text = f"#{idx+1} {class_name} ({rect.width():.0f}x{rect.height():.0f})"
            else:
                item_text = f"#{idx+1} {class_name}"

            # 创建自定义 widget 作为标注项
            anno_item = self._create_annotation_item_widget(idx, class_id, item_text)
            self.anno_container_layout.insertWidget(idx, anno_item)

        # 更新标注计数（显示在标题右侧）
        if hasattr(self, 'anno_stats_detail_label'):
            self.anno_stats_detail_label.setText(str(annotation_count))

        # 更新左下角的图像统计信息
        self._update_annotation_stats()

    def _create_annotation_item_widget(self, idx: int, class_id: int, text: str) -> AnnotationItemWidget:
        """创建带有类别背景色的标注项 widget"""
        # 获取类别颜色
        color = self.workflow_image_viewer._get_color_for_class(class_id)

        # 创建自定义标注项 widget
        item_widget = AnnotationItemWidget(idx, class_id, text, color, self.anno_container)

        # 连接信号
        item_widget.clicked.connect(self._on_annotation_item_clicked)
        item_widget.delete_requested.connect(self._on_annotation_item_delete)
        item_widget.set_annotation_actions_callback(self._on_annotation_item_action)

        return item_widget

    def _on_annotation_item_clicked(self, index: int):
        """标注项被点击 - 支持多选（Ctrl点选、Shift范围选择）"""
        if 0 <= index < len(self.workflow_image_viewer.annotations):
            # 获取键盘修饰键状态
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QApplication
            modifiers = QApplication.keyboardModifiers()
            ctrl_pressed = bool(modifiers & Qt.ControlModifier)
            shift_pressed = bool(modifiers & Qt.ShiftModifier)
            
            # 在标注列表面板中：
            # - Ctrl+点击：添加/移除单个标注到多选
            # - Shift+点击：范围选择（从上次选中的到当前的范围）
            # - 普通点击：单选
            self.workflow_image_viewer.toggle_annotation_selection(index, ctrl_pressed, shift_pressed)
            self._highlight_annotation_items()

    def _on_annotation_item_delete(self, index: int):
        """删除标注项 - 支持多选删除"""
        # 获取所有选中的索引
        selected_indices = self.workflow_image_viewer.get_selected_indices()
        
        if selected_indices:
            # 有多个选中项，批量删除
            self.workflow_image_viewer.delete_selected_annotations()
        elif 0 <= index < len(self.workflow_image_viewer.annotations):
            # 单选删除
            # 保存撤销状态
            self.workflow_image_viewer._save_undo_state()
            # 删除标注
            self.workflow_image_viewer.annotations.pop(index)
            # 更新选中索引
            if self.workflow_image_viewer.selected_annotation_idx == index:
                self.workflow_image_viewer.selected_annotation_idx = -1
            elif self.workflow_image_viewer.selected_annotation_idx > index:
                self.workflow_image_viewer.selected_annotation_idx -= 1
            # 发射信号并更新
            self.workflow_image_viewer.annotation_deleted.emit(index)
            self.workflow_image_viewer.update()
        
        self._update_annotation_list()
        # 触发自动保存
        self._trigger_auto_save()

    def _on_annotation_item_action(self, index: int, action: str):
        """处理标注项的右键菜单操作"""
        # 获取所有选中的索引
        selected_indices = self.workflow_image_viewer.get_selected_indices()
        if not selected_indices:
            selected_indices = [index]
        
        # 检查是否支持多选操作
        multi_select_actions = ['bring_to_front', 'bring_to_back', 'move_up', 'move_down', 'copy', 'delete', 'change_class']
        
        self.workflow_image_viewer._save_undo_state()

        if action == 'bring_to_front':
            # 置于顶层：移到列表末尾（仅对第一个选中的项生效，避免顺序混乱）
            if index < len(self.workflow_image_viewer.annotations):
                anno = self.workflow_image_viewer.annotations.pop(index)
                self.workflow_image_viewer.annotations.append(anno)
                self.workflow_image_viewer.clear_selection()
                self.workflow_image_viewer.selected_annotation_idx = len(self.workflow_image_viewer.annotations) - 1

        elif action == 'bring_to_back':
            # 置于底层：移到列表开头
            if index < len(self.workflow_image_viewer.annotations):
                anno = self.workflow_image_viewer.annotations.pop(index)
                self.workflow_image_viewer.annotations.insert(0, anno)
                self.workflow_image_viewer.clear_selection()
                self.workflow_image_viewer.selected_annotation_idx = 0

        elif action == 'move_up':
            # 上移一层
            if index < len(self.workflow_image_viewer.annotations) - 1:
                self.workflow_image_viewer.annotations[index], self.workflow_image_viewer.annotations[index + 1] = \
                    self.workflow_image_viewer.annotations[index + 1], self.workflow_image_viewer.annotations[index]
                self.workflow_image_viewer.selected_annotation_idx = index + 1

        elif action == 'move_down':
            # 下移一层
            if index > 0:
                self.workflow_image_viewer.annotations[index], self.workflow_image_viewer.annotations[index - 1] = \
                    self.workflow_image_viewer.annotations[index - 1], self.workflow_image_viewer.annotations[index]
                self.workflow_image_viewer.selected_annotation_idx = index - 1

        elif action == 'copy':
            # 复制标注 - 使用ImageViewer的复制粘贴功能
            copied = self.workflow_image_viewer.copy_selected_annotations()
            if copied:
                from PySide6.QtCore import QRectF
                for anno in copied:
                    new_anno = anno.copy()
                    rect = new_anno.get('rect')
                    if rect:
                        new_rect = QRectF(rect.x() + 20, rect.y() + 20, rect.width(), rect.height())
                        new_anno['rect'] = new_rect
                        new_anno['normalized'] = self.workflow_image_viewer._normalize_rect(new_rect)
                        self.workflow_image_viewer.annotations.append(new_anno)
                # 选中新复制的标注
                new_count = len(copied)
                total = len(self.workflow_image_viewer.annotations)
                self.workflow_image_viewer.selected_annotation_indices = set(range(total - new_count, total))
                self.workflow_image_viewer.annotations_selection_changed.emit(list(self.workflow_image_viewer.selected_annotation_indices))

        elif action == 'change_class':
            # 修改类别 - 弹出类别选择对话框
            self._show_change_class_dialog(index)

        self.workflow_image_viewer.update()
        self._update_annotation_list()
        self._highlight_annotation_items()

        # 触发自动保存
        self._trigger_auto_save()

    def _trigger_auto_save(self):
        """触发自动保存 - 如果启用了自动保存"""
        if hasattr(self, 'auto_save_check') and self.auto_save_check.isChecked():
            current_row = self.workflow_image_list.currentRow()
            if current_row >= 0:
                annotations = self.workflow_image_viewer.get_annotations()
                self._save_annotations_for_image_at_index(current_row, annotations)

    def _highlight_annotation_item(self, index: int):
        """高亮显示选中的标注项（单选）"""
        # 遍历所有子 widget 并更新样式
        for i in range(self.anno_container_layout.count() - 1):  # 排除最后的 stretch
            widget = self.anno_container_layout.itemAt(i).widget()
            if isinstance(widget, AnnotationItemWidget):
                widget.set_selected(i == index)

    def _highlight_annotation_items(self):
        """高亮显示所有选中的标注项（多选）"""
        # 获取所有选中的索引
        selected_indices = self.workflow_image_viewer.get_selected_indices()
        
        # 遍历所有子 widget 并更新样式
        for i in range(self.anno_container_layout.count() - 1):  # 排除最后的 stretch
            widget = self.anno_container_layout.itemAt(i).widget()
            if isinstance(widget, AnnotationItemWidget):
                widget.set_selected(i in selected_indices)

    def _show_change_class_dialog(self, index: int):
        """显示类别选择对话框"""
        if index < 0 or index >= len(self.workflow_image_viewer.annotations):
            return

        current_class_id = self.workflow_image_viewer.annotations[index].get('class_id', 0)

        # 使用统一的类别选择对话框
        new_class_id = self._show_class_selection_dialog(current_class_id)

        if new_class_id is not None and new_class_id != current_class_id:
            # 保存撤销状态
            self.workflow_image_viewer._save_undo_state()
            # 修改类别
            self.workflow_image_viewer.annotations[index]['class_id'] = new_class_id
            # 更新归一化数据
            rect = self.workflow_image_viewer.annotations[index].get('rect')
            if rect:
                self.workflow_image_viewer.annotations[index]['normalized'] = self.workflow_image_viewer._normalize_rect(rect)
            self.workflow_image_viewer.annotation_updated.emit(index, self.workflow_image_viewer.annotations[index])
            self.workflow_image_viewer.update()
            self._update_annotation_list()
            self._highlight_annotation_item(index)

    def _show_class_selection_dialog(self, current_class_id: int = 0) -> Optional[int]:
        """显示统一的类别选择对话框

        Args:
            current_class_id: 当前类别ID

        Returns:
            新类别ID，如果取消则返回None
        """
        # 创建对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("修改类别")
        dialog.setFixedSize(300, 400)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        dialog.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
            QLabel {
                color: #ffffff;
                font-size: 14px;
                font-weight: bold;
            }
            QListWidget {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #404040;
                border-radius: 4px;
                padding: 5px;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 4px;
                margin: 2px 0px;
            }
            QListWidget::item:selected {
                background-color: #0078d4;
            }
            QListWidget::item:hover {
                background-color: #3d3d3d;
            }
            QPushButton {
                background-color: #0078d4;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #005a9e;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        # 标题
        title = QLabel("选择新类别:")
        layout.addWidget(title)

        # 类别列表
        class_list = QListWidget()
        for i, class_name in enumerate(self.workflow_image_viewer.class_names):
            item = QListWidgetItem(f"{i}: {class_name}")
            item.setData(Qt.UserRole, i)
            class_list.addItem(item)
            if i == current_class_id:
                class_list.setCurrentItem(item)
                item.setSelected(True)

        layout.addWidget(class_list)

        # 按钮区域
        button_layout = QHBoxLayout()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        button_layout.addWidget(cancel_btn)

        confirm_btn = QPushButton("确定")
        confirm_btn.setDefault(True)
        confirm_btn.clicked.connect(dialog.accept)
        button_layout.addWidget(confirm_btn)

        layout.addLayout(button_layout)

        # 显示对话框并返回结果
        if dialog.exec() == QDialog.Accepted:
            selected_item = class_list.currentItem()
            if selected_item:
                return selected_item.data(Qt.UserRole)
        return None

    def _on_annotation_selected_in_viewer(self, index: int):
        """图像查看器中的标注被选中 - 同步到右侧面板"""
        if 0 <= index < len(self.workflow_image_viewer.annotations):
            self._highlight_annotation_items()
            # 滚动到选中的项
            widget = self.anno_container_layout.itemAt(index).widget()
            if widget:
                self.anno_scroll_area.ensureWidgetVisible(widget)

    def _on_undo_redo_state_changed(self):
        """撤销/重做状态改变 - 同步更新右侧面板"""
        # 更新标注列表显示
        self._update_annotation_list()
        # 清除高亮状态
        self._highlight_annotation_items()

    def _on_copy_paste_message(self, message: str, msg_type: str):
        """复制粘贴消息显示 - 在右侧类别面板下方显示"""
        if hasattr(self, 'copy_paste_info_label'):
            # 根据消息类型设置样式
            if msg_type == 'success':
                self.copy_paste_info_label.setStyleSheet("""
                    font-size: 11px;
                    color: #4caf50;
                    padding: 4px 8px;
                    background-color: #1e3a1e;
                    border-radius: 4px;
                    border: 1px solid #4caf50;
                """)
            else:  # warning
                self.copy_paste_info_label.setStyleSheet("""
                    font-size: 11px;
                    color: #ff9800;
                    padding: 4px 8px;
                    background-color: #3a2a1e;
                    border-radius: 4px;
                    border: 1px solid #ff9800;
                """)
            self.copy_paste_info_label.setText(message)
            self.copy_paste_info_label.setVisible(True)

            # 3秒后自动隐藏
            from PySide6.QtCore import QTimer
            QTimer.singleShot(3000, lambda: self.copy_paste_info_label.setVisible(False))

    def _on_annotations_selection_changed(self, selected_indices: list):
        """多选状态改变 - 同步高亮右侧面板"""
        self._highlight_annotation_items()
        # 如果有选中的项，滚动到第一个选中的项
        if selected_indices:
            first_widget = self.anno_container_layout.itemAt(selected_indices[0]).widget()
            if first_widget:
                self.anno_scroll_area.ensureWidgetVisible(first_widget)

    def _on_annotation_class_change_requested(self, index: int):
        """图像查看器请求修改标注类别"""
        self._show_change_class_dialog(index)

    def _on_annotations_cleared(self):
        """所有标注被清除 - 同步更新右侧面板"""
        self._update_annotation_list()
        # 如果启用了自动保存，保存空文件
        if hasattr(self, 'auto_save_check') and self.auto_save_check.isChecked():
            current_row = self.workflow_image_list.currentRow()
            if current_row >= 0:
                self._save_annotations_for_image_at_index(current_row, [])

    def _on_save_requested(self):
        """手动保存请求 - 保存当前图像的标注"""
        current_row = self.workflow_image_list.currentRow()
        if current_row < 0:
            QMessageBox.information(self, "提示", "请先选择图像")
            return

        annotations = self.workflow_image_viewer.get_annotations()
        self._save_annotations_for_image_at_index(current_row, annotations)

        # 显示保存成功提示
        img_path = self.workflow_image_list.item(current_row).text()
        img_name = os.path.splitext(img_path)[0]
        self.logger.info(f"手动保存成功: {img_name}.txt, 共 {len(annotations)} 个标注")

    def _skip_current_image(self):
        """跳转到下一张图像"""
        current_row = self.workflow_image_list.currentRow()
        if current_row < self.workflow_image_list.count() - 1:
            self.workflow_image_list.setCurrentRow(current_row + 1)

    def _prev_image(self):
        """上一张图像"""
        current_row = self.workflow_image_list.currentRow()
        if current_row > 0:
            new_row = current_row - 1
            item = self.workflow_image_list.item(new_row)
            if item:
                # 使用与点击相同的逻辑，传入current_row作为旧行
                self._switch_to_image(item, current_row, new_row)

    def _next_image(self):
        """下一张图像"""
        current_row = self.workflow_image_list.currentRow()
        if current_row < self.workflow_image_list.count() - 1:
            new_row = current_row + 1
            item = self.workflow_image_list.item(new_row)
            if item:
                # 使用与点击相同的逻辑，传入current_row作为旧行
                self._switch_to_image(item, current_row, new_row)

    def _switch_to_image(self, item: QListWidgetItem, old_row: int, new_row: int):
        """切换到指定图像 - 统一的图像切换逻辑
        
        Args:
            item: 目标图像的列表项
            old_row: 当前行索引
            new_row: 目标行索引
        """
        try:
            images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths
            
            if new_row < 0 or new_row >= len(images_to_load):
                return
            
            # 获取当前标注（在清空之前）
            current_annotations = self.workflow_image_viewer.get_annotations()
            self.logger.info(f"切换图像: 从 {old_row} 到 {new_row}, 当前有 {len(current_annotations)} 个标注")
            
            # 1. 自动保存当前图像的标注（如果启用了自动保存）
            if hasattr(self, 'auto_save_check') and self.auto_save_check.isChecked():
                if old_row >= 0 and old_row != new_row:  # 确保是切换图像，不是点击当前图像
                    self._save_annotations_for_image_at_index(old_row, current_annotations)
                    self.logger.info(f"自动保存: 图像 {old_row}, {len(current_annotations)} 个标注")
            
            # 2. 设置新行并加载新图像
            self.workflow_image_list.setCurrentRow(new_row)
            
            img_path = images_to_load[new_row]
            if not os.path.exists(img_path):
                QMessageBox.warning(self, "错误", f"图像文件不存在: {img_path}")
                return
            
            pixmap = QPixmap(img_path)
            if pixmap.isNull():
                QMessageBox.warning(self, "错误", f"无法加载图像: {img_path}")
                return
            
            self.workflow_image_viewer.set_image(pixmap)
            self.workflow_image_viewer.setFocus()
            self.logger.info(f"加载图像: {img_path}")
            
            # 3. 加载新图像的标注
            self._load_annotations_for_image(img_path)
            
            # 4. 更新UI
            self._update_annotation_list()
            self._update_annotation_stats()
            
            # 更新_last_current_row为当前行供下次使用
            self._last_current_row = new_row
            
        except Exception as e:
            self.logger.error(f"切换图像时出错: {e}")
            import traceback
            self.logger.error(traceback.format_exc())

    def _delete_current_image(self):
        """删除当前图像"""
        current_row = self.workflow_image_list.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "警告", "请先选择要删除的图像")
            return

        reply = QMessageBox.question(
            self, "确认删除",
            "确定要从标注队列中移除当前图像吗？\n注意：这不会删除原始文件。",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 从列表中移除
            item = self.workflow_image_list.takeItem(current_row)
            img_path = item.toolTip() if item else None

            # 从temp_images中移除
            if img_path and img_path in self.temp_images:
                self.temp_images.remove(img_path)

            # 从workflow_state中移除
            if img_path and img_path in self.workflow_state.image_paths:
                self.workflow_state.image_paths.remove(img_path)

            # 选择下一项
            if self.workflow_image_list.count() > 0:
                new_row = min(current_row, self.workflow_image_list.count() - 1)
                self.workflow_image_list.setCurrentRow(new_row)

            self._update_annotation_stats()
            self.logger.info(f"从队列中移除图像: {img_path}")

    def _on_image_changed(self, delta: int):
        """图像切换信号处理"""
        if delta < 0:
            self._prev_image()
        else:
            self._next_image()

    def _on_class_changed_delta(self, delta: int):
        """类别切换信号处理"""
        current_idx = self.workflow_class_combo.currentIndex()
        new_idx = current_idx + delta
        if 0 <= new_idx < self.workflow_class_combo.count():
            self.workflow_class_combo.setCurrentIndex(new_idx)

    def _change_class(self, delta: int):
        """切换类别"""
        current_idx = self.workflow_class_combo.currentIndex()
        new_idx = current_idx + delta
        if 0 <= new_idx < self.workflow_class_combo.count():
            self.workflow_class_combo.setCurrentIndex(new_idx)

    def _on_mode_changed(self, mode: str):
        """模式切换信号处理"""
        self._set_annotation_mode(mode)

    def _on_annotation_created_auto(self, annotation: dict):
        """标注创建自动保存"""
        self._on_annotation_created(annotation)
        # 触发自动保存
        self._trigger_auto_save()

    def _on_crosshair_changed(self, state):
        """辅助十字线选项改变"""
        is_checked = self.crosshair_check.isChecked()
        if hasattr(self, 'workflow_image_viewer'):
            self.workflow_image_viewer.set_show_crosshair(is_checked)

    def _on_mouse_position_changed(self, x: int, y: int):
        """鼠标位置改变 - 更新坐标显示"""
        if hasattr(self, 'mouse_pos_label'):
            self.mouse_pos_label.setText(f"X: {x}, Y: {y}")

    def _clear_all_annotations(self):
        """清除所有标注"""
        reply = QMessageBox.question(
            self, "确认清除",
            "确定要清除当前图像的所有标注吗？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.workflow_image_viewer.clear_annotations()
            self._update_annotation_list()

    def _update_annotation_stats(self):
        """更新标注统计 - 计算已标注的图像总张数（检查所有可能的标签文件路径）"""
        # 优先从 temp_images 获取，如果没有则从 workflow_state 获取
        images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths
        total = len(images_to_load)

        # 计算已标注的图像总张数（检查每张图像是否有对应的标签文件）
        annotated_count = 0
        if images_to_load:
            for idx, image_path in enumerate(images_to_load):
                # 获取对应的标签文件路径（尝试多种路径）
                image_dir = os.path.dirname(image_path)
                image_name = os.path.splitext(os.path.basename(image_path))[0]

                # 尝试多种可能的标签文件路径
                possible_label_paths = [
                    os.path.join(image_dir, f"{image_name}.txt"),  # 与图像同目录
                    os.path.join(image_dir, "labels", f"{image_name}.txt"),  # labels子目录
                    os.path.join(os.path.dirname(image_dir), "labels", f"{image_name}.txt"),  # 上一级labels
                ]

                # 检查任一标签文件是否存在且非空
                is_annotated = False
                for label_path in possible_label_paths:
                    if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
                        annotated_count += 1
                        is_annotated = True
                        break

                # 更新图像列表项的视觉标识
                self._update_image_list_item_style(idx, is_annotated)

        self.anno_stats_label.setText(f"已标注: {annotated_count} / {total} 张图像")

    def _update_image_list_item_style(self, index: int, is_annotated: bool):
        """更新图像列表项的样式 - 已标注图像特殊标识（增强视觉辨识度）"""
        item = self.workflow_image_list.item(index)
        if not item:
            return

        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 获取原始文件名（去除图标前缀）
        original_text = item.text().replace('✓ ', '').replace('○ ', '').replace('📌 ', '').replace('📝 ', '')

        if is_annotated:
            # 已标注：使用主题成功色，添加特殊图标
            item.setText(f"📌 {original_text}")
            # 使用背景色设置，但使用半透明效果避免覆盖悬停样式
            success_color = QColor(colors['success'])
            item.setBackground(success_color)
            item.setForeground(QColor(colors['text_on_primary']))  # 使用主题文字色
            # 设置字体加粗
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            # 添加提示信息
            item.setToolTip(f"✓ 已标注 - {original_text}")
        else:
            # 未标注：清除背景色，让样式表控制
            item.setText(f"📝 {original_text}")
            item.setBackground(QColor())  # 清除背景色
            item.setForeground(QColor(colors['text_secondary']))  # 使用主题次要文字色
            # 恢复普通字体
            font = item.font()
            font.setBold(False)
            item.setFont(font)
            # 添加提示信息
            item.setToolTip(f"○ 未标注 - {original_text}")

    def _show_class_editor_dialog(self):
        """显示类别编辑器对话框 - 支持新增/删除/修改类别"""
        from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                        QLineEdit, QPushButton, QListWidget, QListWidgetItem,
                                        QMessageBox, QFrame, QScrollArea, QWidget)
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor

        dialog = QDialog(self)
        dialog.setWindowTitle("编辑类别")
        dialog.setFixedSize(400, 500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        dialog.setStyleSheet("""
            QDialog {
                background-color: #2d2d2d;
            }
            QLabel {
                color: #ffffff;
                font-size: 12px;
            }
            QLineEdit {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #404040;
                border-radius: 4px;
                padding: 6px;
            }
            QLineEdit:focus {
                border-color: #0078d4;
            }
            QListWidget {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #404040;
                border-radius: 4px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 8px;
                border-radius: 4px;
                margin: 2px 0px;
            }
            QListWidget::item:selected {
                background-color: #0078d4;
            }
            QListWidget::item:hover {
                background-color: #3d3d3d;
            }
            QPushButton {
                background-color: #0078d4;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #005a9e;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
            QPushButton#danger {
                background-color: #f44336;
                color: white;
                font-weight: bold;
                border: 2px solid #d32f2f;
            }
            QPushButton#danger:hover {
                background-color: #e53935;
                border-color: #b71c1c;
            }
            QPushButton#danger:pressed {
                background-color: #c62828;
            }
            QPushButton#delete-all {
                background-color: #ff5722;
                color: white;
                font-weight: bold;
                border: 2px solid #e64a19;
                padding: 8px 16px;
            }
            QPushButton#delete-all:hover {
                background-color: #f4511e;
                border-color: #d84315;
            }
            QPushButton#delete-all:pressed {
                background-color: #bf360c;
            }
            QPushButton#delete-all:disabled {
                background-color: #757575;
                border-color: #616161;
                color: #bdbdbd;
            }
        """)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        # 标题
        title = QLabel("类别管理")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)

        # 说明
        desc = QLabel("管理标注类别：添加新类别、修改或删除现有类别")
        desc.setStyleSheet("color: #888888; font-size: 11px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        layout.addSpacing(10)

        # 新增类别区域
        add_layout = QHBoxLayout()
        add_layout.setSpacing(8)

        self.new_class_input = QLineEdit()
        self.new_class_input.setPlaceholderText("输入新类别名称...")
        add_layout.addWidget(self.new_class_input, 1)

        add_btn = QPushButton("➕ 添加")
        add_btn.clicked.connect(lambda: self._add_new_class(dialog))
        add_layout.addWidget(add_btn)

        layout.addLayout(add_layout)

        layout.addSpacing(10)

        # 现有类别列表
        list_title = QLabel("现有类别（双击名称可编辑）：")
        layout.addWidget(list_title)

        # 使用滚动区域
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background-color: transparent;")

        list_container = QWidget()
        self.class_list_layout = QVBoxLayout(list_container)
        self.class_list_layout.setSpacing(4)
        self.class_list_layout.setContentsMargins(0, 0, 0, 0)

        # 存储类别项的引用
        self.class_editor_items = []

        # 添加现有类别
        class_names = self.workflow_image_viewer.class_names
        for i, class_name in enumerate(class_names):
            self._create_class_editor_item(i, class_name)

        self.class_list_layout.addStretch()
        scroll.setWidget(list_container)
        layout.addWidget(scroll, 1)

        layout.addSpacing(10)

        # 文件操作按钮区域（保存/加载）
        file_layout = QHBoxLayout()

        export_btn = QPushButton("📤 导出到文件")
        export_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff9800;
                color: white;
            }
            QPushButton:hover {
                background-color: #f57c00;
            }
        """)
        export_btn.clicked.connect(lambda: self._export_classes_to_file(dialog))
        file_layout.addWidget(export_btn)

        import_btn = QPushButton("📥 从文件导入")
        import_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """)
        import_btn.clicked.connect(lambda: self._import_classes_from_file(dialog))
        file_layout.addWidget(import_btn)

        layout.addLayout(file_layout)

        layout.addSpacing(10)

        # 危险操作区域（删除所有类别）
        danger_layout = QHBoxLayout()
        danger_layout.setSpacing(8)

        # 一键删除所有类别按钮
        delete_all_btn = QPushButton("🗑️ 删除所有类别")
        delete_all_btn.setObjectName("delete-all")
        delete_all_btn.setFixedHeight(40)
        delete_all_btn.setMinimumWidth(200)
        delete_all_btn.setToolTip("⚠️ 危险操作：将删除所有类别及其相关标注")
        delete_all_btn.clicked.connect(lambda: self._delete_all_classes(dialog))
        # 如果类别少于2个，禁用此按钮
        delete_all_btn.setEnabled(len(class_names) >= 2)
        danger_layout.addWidget(delete_all_btn, 1)

        danger_layout.addStretch()

        layout.addLayout(danger_layout)

        layout.addSpacing(10)

        # 按钮区域
        button_layout = QHBoxLayout()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        button_layout.addWidget(cancel_btn)

        button_layout.addStretch()

        save_btn = QPushButton("保存更改")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        save_btn.clicked.connect(lambda: self._save_class_changes(dialog))
        button_layout.addWidget(save_btn)

        layout.addLayout(button_layout)

        # 存储对话框引用
        self._class_editor_dialog = dialog

        dialog.exec()

    def _create_class_editor_item(self, index: int, class_name: str):
        """创建类别编辑器中的类别项"""
        from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton
        from PySide6.QtCore import Qt

        item_widget = QWidget()
        item_layout = QHBoxLayout(item_widget)
        item_layout.setSpacing(8)
        item_layout.setContentsMargins(4, 4, 4, 4)

        # 类别ID
        id_label = QLabel(f"{index}:")
        id_label.setFixedWidth(25)
        id_label.setStyleSheet("color: #888888;")
        item_layout.addWidget(id_label)

        # 类别名称输入框（双击可编辑）
        name_input = QLineEdit(class_name)
        name_input.setProperty("class_id", index)
        name_input.setProperty("original_name", class_name)
        name_input.setStyleSheet("""
            QLineEdit {
                background-color: transparent;
                border: 1px solid transparent;
                padding: 4px;
            }
            QLineEdit:focus {
                background-color: #1e1e1e;
                border-color: #0078d4;
            }
        """)
        item_layout.addWidget(name_input, 1)

        # 删除按钮 - 优化视觉呈现
        delete_btn = QPushButton("✕")
        delete_btn.setFixedSize(36, 32)
        delete_btn.setObjectName("danger")
        delete_btn.setProperty("class_id", index)
        delete_btn.setProperty("class_name", class_name)
        delete_btn.setToolTip(f"删除类别 '{class_name}' (ID: {index})")
        delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-weight: bold;
                font-size: 16px;
                border: 2px solid #d32f2f;
                border-radius: 4px;
                padding: 0px;
                min-width: 36px;
                max-width: 36px;
            }
            QPushButton:hover {
                background-color: #e53935;
                border-color: #b71c1c;
            }
            QPushButton:pressed {
                background-color: #c62828;
            }
        """)
        delete_btn.clicked.connect(lambda: self._delete_class_item(index, class_name))
        item_layout.addWidget(delete_btn)

        self.class_list_layout.addWidget(item_widget)
        self.class_editor_items.append({
            'widget': item_widget,
            'id_label': id_label,
            'name_input': name_input,
            'delete_btn': delete_btn,
            'original_index': index,
            'original_name': class_name
        })

    def _add_new_class(self, dialog):
        """添加新类别"""
        class_name = self.new_class_input.text().strip()
        if not class_name:
            QMessageBox.warning(dialog, "警告", "类别名称不能为空")
            return

        # 获取当前类别列表
        class_names = self.workflow_image_viewer.class_names

        if class_name in class_names:
            QMessageBox.warning(dialog, "警告", f"类别 '{class_name}' 已存在")
            return

        # 添加到类别列表
        new_index = len(class_names)
        class_names.append(class_name)

        # 更新图像查看器
        self.workflow_image_viewer.class_names = class_names

        # 在编辑器中添加新项
        self._create_class_editor_item(new_index, class_name)

        # 清空输入框
        self.new_class_input.clear()

        QMessageBox.information(dialog, "成功", f"已添加类别: {class_name}")

    def _delete_class_item(self, index: int, class_name: str):
        """删除类别项"""
        from PySide6.QtWidgets import QMessageBox

        # 统计使用该类别标注的数量
        annotation_count = 0
        for anno in self.workflow_image_viewer.annotations:
            if anno.get('class_id') == index:
                annotation_count += 1

        # 显示警告对话框
        warning_msg = f"确定要删除类别 '{class_name}' 吗？\n\n"
        if annotation_count > 0:
            warning_msg += f"⚠️ 警告：当前图像中有 {annotation_count} 个标注使用此类别，删除后将同时移除这些标注！\n\n"
        warning_msg += "此操作不可撤销，是否继续？"

        reply = QMessageBox.question(
            self._class_editor_dialog,
            "确认删除",
            warning_msg,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 执行删除
            self._execute_class_deletion(index, class_name)

    def _execute_class_deletion(self, index: int, class_name: str):
        """执行类别删除"""
        from PySide6.QtWidgets import QMessageBox

        try:
            # 1. 从当前图像中移除使用该类别标注
            self.workflow_image_viewer.annotations = [
                anno for anno in self.workflow_image_viewer.annotations
                if anno.get('class_id') != index
            ]

            # 更新选中索引
            if self.workflow_image_viewer.selected_annotation_idx >= len(self.workflow_image_viewer.annotations):
                self.workflow_image_viewer.selected_annotation_idx = -1

            # 2. 调整剩余标注的类别ID（大于被删除ID的减1）
            for anno in self.workflow_image_viewer.annotations:
                class_id = anno.get('class_id', 0)
                if class_id > index:
                    anno['class_id'] = class_id - 1

            # 3. 从类别列表中删除
            class_names = self.workflow_image_viewer.class_names
            del class_names[index]

            # 4. 更新图像查看器
            self.workflow_image_viewer.class_names = class_names
            self.workflow_image_viewer.update()

            # 5. 更新类别选择器
            self._update_class_combo()

            # 6. 更新标注列表显示
            self._update_annotation_list()

            # 7. 重新构建编辑器列表
            # 清除现有项
            for item in self.class_editor_items:
                item['widget'].deleteLater()
            self.class_editor_items.clear()

            # 重新添加
            for i, name in enumerate(class_names):
                self._create_class_editor_item(i, name)

            QMessageBox.information(self._class_editor_dialog, "成功", f"已删除类别: {class_name}")

        except Exception as e:
            QMessageBox.critical(self._class_editor_dialog, "错误", f"删除类别失败: {str(e)}")

    def _delete_all_classes(self, dialog):
        """一键删除所有类别 - 带二次确认和错误处理"""
        from PySide6.QtWidgets import QMessageBox

        try:
            class_names = self.workflow_image_viewer.class_names
            total_classes = len(class_names)

            if total_classes == 0:
                QMessageBox.information(dialog, "提示", "当前没有类别可删除")
                return

            # 统计使用该类别标注的总数量
            total_annotations = len(self.workflow_image_viewer.annotations)

            # 构建警告消息
            warning_msg = "⚠️⚠️⚠️ 危险操作警告 ⚠️⚠️⚠️\n\n"
            warning_msg += f"您即将删除所有 {total_classes} 个类别！\n\n"

            if total_annotations > 0:
                warning_msg += f"📊 当前图像中有 {total_annotations} 个标注将同时被移除！\n\n"

            warning_msg += "💡 此操作将：\n"
            warning_msg += "  • 删除所有类别定义\n"
            warning_msg += "  • 移除所有相关标注\n"
            warning_msg += "  • 清空类别选择器\n\n"
            warning_msg += "❗ 此操作不可撤销，是否继续？\n\n"
            warning_msg += "建议：在执行此操作前，请确保已导出类别列表备份。"

            # 第一次确认
            reply = QMessageBox.warning(
                dialog,
                "⚠️ 确认删除所有类别",
                warning_msg,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply != QMessageBox.Yes:
                return

            # 第二次确认（防止误操作）
            confirm_msg = "请再次确认：您确定要删除所有类别吗？\n\n"
            confirm_msg += "输入 'DELETE' 以确认此操作："

            # 使用自定义对话框进行文本确认
            from PySide6.QtWidgets import QInputDialog
            text, ok = QInputDialog.getText(
                dialog,
                "二次确认",
                confirm_msg,
                QLineEdit.Normal,
                ""
            )

            if not ok or text.strip().upper() != "DELETE":
                QMessageBox.information(dialog, "取消", "操作已取消，未删除任何类别")
                return

            # 执行批量删除
            self._execute_delete_all_classes(dialog)

        except Exception as e:
            QMessageBox.critical(dialog, "错误", f"删除所有类别时发生错误: {str(e)}")
            import traceback
            self.logger.error(f"删除所有类别失败: {e}")
            self.logger.error(traceback.format_exc())

    def _execute_delete_all_classes(self, dialog):
        """执行删除所有类别的操作"""
        from PySide6.QtWidgets import QMessageBox

        try:
            class_names = self.workflow_image_viewer.class_names
            total_classes = len(class_names)
            total_annotations = len(self.workflow_image_viewer.annotations)

            # 1. 清空所有标注
            self.workflow_image_viewer.annotations.clear()
            self.workflow_image_viewer.selected_annotation_idx = -1
            self.workflow_image_viewer.selected_annotation_indices.clear()

            # 2. 清空类别列表
            class_names.clear()
            self.workflow_image_viewer.class_names = class_names

            # 3. 更新图像查看器
            self.workflow_image_viewer.update()

            # 4. 更新类别选择器
            self._update_class_combo()

            # 5. 更新标注列表显示
            self._update_annotation_list()

            # 6. 清空编辑器列表
            for item in self.class_editor_items:
                item['widget'].deleteLater()
            self.class_editor_items.clear()

            # 7. 禁用删除所有按钮（因为没有类别了）
            # 查找删除所有按钮并禁用
            for child in dialog.findChildren(QPushButton):
                if child.objectName() == "delete-all":
                    child.setEnabled(False)
                    break

            # 显示成功消息
            success_msg = f"✅ 成功删除所有类别！\n\n"
            success_msg += f"📊 删除统计：\n"
            success_msg += f"  • 类别数量: {total_classes}\n"
            success_msg += f"  • 标注数量: {total_annotations}"

            QMessageBox.information(dialog, "成功", success_msg)

            self.logger.info(f"用户删除了所有类别: {total_classes} 个类别, {total_annotations} 个标注")

        except Exception as e:
            QMessageBox.critical(dialog, "错误", f"删除所有类别失败: {str(e)}")
            import traceback
            self.logger.error(f"执行删除所有类别失败: {e}")
            self.logger.error(traceback.format_exc())
            raise  # 重新抛出异常以便上层处理

    def _save_class_changes(self, dialog):
        """保存类别更改"""
        from PySide6.QtWidgets import QMessageBox

        try:
            # 收集所有更改
            name_changes = {}  # {old_index: new_name}

            for item in self.class_editor_items:
                name_input = item['name_input']
                original_index = item['original_index']
                original_name = item['original_name']
                new_name = name_input.text().strip()

                if new_name != original_name:
                    if not new_name:
                        QMessageBox.warning(dialog, "警告", f"类别 {original_index} 的名称不能为空")
                        return
                    name_changes[original_index] = new_name

            # 应用名称更改
            class_names = self.workflow_image_viewer.class_names
            for old_index, new_name in name_changes.items():
                if old_index < len(class_names):
                    class_names[old_index] = new_name

            # 更新图像查看器
            self.workflow_image_viewer.class_names = class_names

            # 更新类别选择器
            self._update_class_combo()

            # 更新标注列表显示
            self._update_annotation_list()

            # 刷新绘制面板
            self.workflow_image_viewer.update()

            QMessageBox.information(dialog, "成功", "类别更改已保存")
            dialog.accept()

        except Exception as e:
            QMessageBox.critical(dialog, "错误", f"保存更改失败: {str(e)}")

    def _update_class_combo(self):
        """更新类别选择器"""
        current_index = self.workflow_class_combo.currentIndex()
        self.workflow_class_combo.clear()
        class_names = self.workflow_image_viewer.class_names
        self.workflow_class_combo.addItems(class_names)
        if current_index >= 0 and current_index < len(class_names):
            self.workflow_class_combo.setCurrentIndex(current_index)
        elif len(class_names) > 0:
            self.workflow_class_combo.setCurrentIndex(0)

    def _export_classes_to_file(self, dialog):
        """导出类别列表到文件"""
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        try:
            # 获取当前类别列表
            class_names = self.workflow_image_viewer.class_names

            if not class_names:
                QMessageBox.warning(dialog, "警告", "当前没有类别可导出")
                return

            # 打开文件保存对话框
            file_path, _ = QFileDialog.getSaveFileName(
                dialog,
                "保存类别列表",
                "classes.txt",
                "文本文件 (*.txt);;所有文件 (*.*)"
            )

            if not file_path:
                return  # 用户取消

            # 写入文件
            with open(file_path, 'w', encoding='utf-8') as f:
                for class_name in class_names:
                    f.write(f"{class_name}\n")

            QMessageBox.information(dialog, "成功", f"类别列表已保存到:\n{file_path}\n\n共 {len(class_names)} 个类别")

        except Exception as e:
            QMessageBox.critical(dialog, "错误", f"导出类别列表失败:\n{str(e)}")

    def _import_classes_from_file(self, dialog):
        """从文件导入类别列表"""
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        try:
            # 打开文件选择对话框
            file_path, _ = QFileDialog.getOpenFileName(
                dialog,
                "选择类别列表文件",
                "",
                "文本文件 (*.txt);;所有文件 (*.*)"
            )

            if not file_path:
                return  # 用户取消

            # 读取文件
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # 解析类别名称
            new_class_names = []
            for line in lines:
                class_name = line.strip()
                if class_name:  # 跳过空行
                    new_class_names.append(class_name)

            if not new_class_names:
                QMessageBox.warning(dialog, "警告", "文件中没有找到有效的类别名称")
                return

            # 确认导入
            reply = QMessageBox.question(
                dialog,
                "确认导入",
                f"确定要导入新的类别列表吗？\n\n"
                f"文件: {file_path}\n"
                f"类别数量: {len(new_class_names)}\n\n"
                f"⚠️ 警告：这将完全替换现有的类别列表，\n"
                f"现有标注的类别ID可能需要重新调整。\n\n"
                f"是否继续？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply != QMessageBox.Yes:
                return

            # 完全清除原有类别列表
            self.workflow_image_viewer.class_names.clear()
            # 添加新类别
            self.workflow_image_viewer.class_names.extend(new_class_names)

            # 更新类别选择器
            self._update_class_combo()

            # 更新绘制面板
            self.workflow_image_viewer.update()

            # 重新构建编辑器列表 - 先删除所有旧项
            while self.class_list_layout.count():
                item = self.class_list_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            
            # 清空编辑器项列表
            self.class_editor_items.clear()

            # 重新添加所有新类别项
            for i, name in enumerate(new_class_names):
                self._create_class_editor_item(i, name)
            
            # 添加弹性空间
            self.class_list_layout.addStretch()

            QMessageBox.information(dialog, "成功", f"已成功导入 {len(new_class_names)} 个类别")

        except UnicodeDecodeError:
            QMessageBox.critical(dialog, "错误", "文件编码错误，请确保文件使用UTF-8编码")
        except Exception as e:
            QMessageBox.critical(dialog, "错误", f"导入类别列表失败:\n{str(e)}")

    # ==================== 步骤4: 标注检查 ====================

    def _create_step_check(self) -> QWidget:
        """标注检查步骤 - 可视化检查所有标注"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        # 顶部工具栏
        toolbar = QFrame()
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(10, 8, 10, 8)
        toolbar_layout.setSpacing(10)

        # 标题
        title = QLabel("🔍 标注检查")
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)
        toolbar_layout.addWidget(title)

        toolbar_layout.addStretch()

        # 裁剪阈值设置
        threshold_label = QLabel("裁剪阈值:")
        toolbar_layout.addWidget(threshold_label)

        self.check_threshold_left = QSpinBox()
        self.check_threshold_left.setRange(0, 200)
        self.check_threshold_left.setValue(20)
        self.check_threshold_left.setSuffix("px")
        self.check_threshold_left.setFixedWidth(70)
        toolbar_layout.addWidget(QLabel("左:"))
        toolbar_layout.addWidget(self.check_threshold_left)

        self.check_threshold_right = QSpinBox()
        self.check_threshold_right.setRange(0, 200)
        self.check_threshold_right.setValue(20)
        self.check_threshold_right.setSuffix("px")
        self.check_threshold_right.setFixedWidth(70)
        toolbar_layout.addWidget(QLabel("右:"))
        toolbar_layout.addWidget(self.check_threshold_right)

        self.check_threshold_top = QSpinBox()
        self.check_threshold_top.setRange(0, 200)
        self.check_threshold_top.setValue(20)
        self.check_threshold_top.setSuffix("px")
        self.check_threshold_top.setFixedWidth(70)
        toolbar_layout.addWidget(QLabel("上:"))
        toolbar_layout.addWidget(self.check_threshold_top)

        self.check_threshold_bottom = QSpinBox()
        self.check_threshold_bottom.setRange(0, 200)
        self.check_threshold_bottom.setValue(20)
        self.check_threshold_bottom.setSuffix("px")
        self.check_threshold_bottom.setFixedWidth(70)
        toolbar_layout.addWidget(QLabel("下:"))
        toolbar_layout.addWidget(self.check_threshold_bottom)

        # 应用阈值按钮
        apply_btn = QPushButton("应用")
        apply_btn.setFixedHeight(28)
        apply_btn.clicked.connect(self._on_check_threshold_changed)
        toolbar_layout.addWidget(apply_btn)

        toolbar_layout.addSpacing(20)

        # 刷新按钮
        refresh_btn = QPushButton("🔄 刷新")
        refresh_btn.setFixedHeight(28)
        refresh_btn.clicked.connect(self._load_annotation_check_data)
        toolbar_layout.addWidget(refresh_btn)

        layout.addWidget(toolbar)

        # 主内容区 - 左右分割
        splitter = QSplitter(Qt.Horizontal)

        # 左侧面板 - 类别选择
        left_panel = QFrame()
        left_panel.setMaximumWidth(280)
        left_panel.setMinimumWidth(200)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        # 类别列表标题
        class_title = QLabel("📋 类别筛选")
        class_title.setStyleSheet("font-weight: bold; font-size: 12px;")
        left_layout.addWidget(class_title)

        # 类别列表
        self.check_class_list = QListWidget()
        # 样式将在_on_theme_changed 中根据主题更新
        self._update_check_ui_style()
        self.check_class_list.itemClicked.connect(self._on_check_class_selected)
        left_layout.addWidget(self.check_class_list)

        # 统计信息
        self.check_stats_label = QLabel("总计: 0 个标注")
        self.check_stats_label.setStyleSheet("color: #888888; font-size: 11px;")
        left_layout.addWidget(self.check_stats_label)

        splitter.addWidget(left_panel)

        # 右侧主显示区 - 网格布局
        right_panel = QFrame()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(8)

        # 网格滚动区域
        self.check_scroll_area = QScrollArea()
        self.check_scroll_area.setWidgetResizable(True)
        # 样式将在_on_theme_changed 中根据主题更新
        self._update_check_ui_style()

        # 网格容器
        self.check_grid_widget = QWidget()
        self.check_grid_layout = QGridLayout(self.check_grid_widget)
        self.check_grid_layout.setSpacing(10)
        self.check_grid_layout.setContentsMargins(10, 10, 10, 10)
        self.check_grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.check_scroll_area.setWidget(self.check_grid_widget)
        right_layout.addWidget(self.check_scroll_area)

        splitter.addWidget(right_panel)
        splitter.setSizes([250, 750])

        layout.addWidget(splitter, 1)

        # 初始化数据存储
        self.check_annotations_data = []  # 存储所有标注数据
        self.check_current_class = None  # 当前选中的类别

        return widget

    def _load_annotation_check_data(self):
        """加载标注检查数据"""
        self.logger.info("加载标注检查数据...")

        # 清空现有数据
        self.check_annotations_data.clear()
        self.check_class_list.clear()

        # 获取所有类别
        classes_text = self.classes_edit.toPlainText().strip()
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]

        if not classes:
            QMessageBox.warning(self, "警告", "请先定义类别")
            return

        if not self.temp_images:
            QMessageBox.warning(self, "警告", "请先导入图像")
            return

        # 加载所有标注
        total_annotations = 0
        class_counts = {i: 0 for i in range(len(classes))}

        for img_idx, img_path in enumerate(self.temp_images):
            # 查找对应的标注文件
            label_path = self._get_label_path(img_path)
            if label_path and os.path.exists(label_path):
                annotations = self._load_annotations_from_file(label_path)
                for anno in annotations:
                    class_id = anno.get('class_id', 0)
                    if class_id < len(classes):
                        self.check_annotations_data.append({
                            'image_path': img_path,
                            'image_idx': img_idx,
                            'class_id': class_id,
                            'class_name': classes[class_id],
                            'bbox': anno.get('bbox', [0, 0, 0, 0]),
                            'annotation': anno
                        })
                        class_counts[class_id] += 1
                        total_annotations += 1

        # 添加"全部"选项
        all_item = QListWidgetItem(f"📁 全部类别 ({total_annotations})")
        all_item.setData(Qt.UserRole, -1)
        self.check_class_list.addItem(all_item)

        # 添加各类别
        for i, class_name in enumerate(classes):
            color = self._get_color_for_class(i)
            count = class_counts.get(i, 0)
            item = QListWidgetItem(f"● {class_name} ({count})")
            item.setForeground(QColor(color[0], color[1], color[2]))
            item.setData(Qt.UserRole, i)
            self.check_class_list.addItem(item)

        self.check_stats_label.setText(f"总计: {total_annotations} 个标注 | {len(self.temp_images)} 张图像")

        # 默认选中"全部"
        self.check_class_list.setCurrentRow(0)
        self._on_check_class_selected()

        self.logger.info(f"标注检查数据加载完成: {total_annotations} 个标注")

    def _on_check_class_selected(self):
        """类别选择变更"""
        current_item = self.check_class_list.currentItem()
        if not current_item:
            return

        class_id = current_item.data(Qt.UserRole)
        self.check_current_class = class_id

        # 筛选标注
        if class_id == -1:
            filtered = self.check_annotations_data
        else:
            filtered = [a for a in self.check_annotations_data if a['class_id'] == class_id]

        self._display_check_grid(filtered)

    def _display_check_grid(self, annotations, show_all=False):
        """显示标注网格
        
        Args:
            annotations: 标注数据列表
            show_all: 是否显示全部标注（默认最多显示100个）
        """
        # 清空现有网格
        while self.check_grid_layout.count():
            item = self.check_grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not annotations:
            empty_label = QLabel("暂无标注数据")
            empty_label.setAlignment(Qt.AlignCenter)
            # 设置初始样式
            theme_data = self.theme_manager.get_current_theme_data()
            colors = theme_data["colors"]
            empty_label.setStyleSheet(f"color: {colors['text_secondary']}; font-size: 14px;")
            self.check_grid_layout.addWidget(empty_label, 0, 0)
            return

        # 获取阈值
        left_th = self.check_threshold_left.value()
        right_th = self.check_threshold_right.value()
        top_th = self.check_threshold_top.value()
        bottom_th = self.check_threshold_bottom.value()

        # 计算列数（根据窗口宽度自适应）
        from PySide6.QtCore import QTimer

        def load_grid_items():
            # 每行显示4-6个，根据宽度自适应
            columns = max(4, min(6, self.check_scroll_area.width() // 160))

            # 确定显示数量
            display_count = len(annotations) if show_all else min(100, len(annotations))

            for idx, anno_data in enumerate(annotations[:display_count]):
                row = idx // columns
                col = idx % columns

                # 创建裁剪图项
                item_widget = self._create_check_grid_item(anno_data, left_th, right_th, top_th, bottom_th)
                self.check_grid_layout.addWidget(item_widget, row, col)

            # 如果有更多数据且未显示全部，显示"查看更多"按钮
            if len(annotations) > 100 and not show_all:
                more_btn = QPushButton(f"📂 还有 {len(annotations) - 100} 个标注，点击查看全部")
                more_btn.setFixedHeight(40)
                # 样式将在创建后根据主题更新
                self._update_check_grid_more_btn_style(more_btn)
                more_btn.setCursor(Qt.PointingHandCursor)
                more_btn.clicked.connect(lambda: self._display_check_grid(annotations, show_all=True))
                self.check_grid_layout.addWidget(more_btn, (100 // columns) + 1, 0, 1, columns)

        # 延迟加载以避免阻塞UI
        QTimer.singleShot(10, load_grid_items)

    def _create_check_grid_item(self, anno_data, left_th, right_th, top_th, bottom_th):
        """创建单个网格项"""
        from PySide6.QtGui import QImage, QPixmap

        widget = QFrame()
        widget.setFixedSize(140, 160)
        # 样式将在创建后根据主题更新
        widget.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        # 加载并裁剪图像
        img_path = anno_data['image_path']
        bbox = anno_data['bbox']  # [x_center, y_center, width, height] normalized
        class_id = anno_data['class_id']

        # 颜色标识
        color = self._get_color_for_class(class_id)
        # 保存颜色信息以便后续更新样式
        widget.setProperty("class_color", color)
        widget.setProperty("class_id", class_id)
        # 设置初始样式
        self._update_check_grid_item_style(widget)

        # 图像标签
        img_label = QLabel()
        img_label.setFixedSize(128, 128)
        img_label.setAlignment(Qt.AlignCenter)
        img_label.setObjectName("check_img_label")
        # 设置初始样式
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        img_label.setStyleSheet(f"background-color: {colors['background']}; border-radius: 4px;")
        layout.addWidget(img_label)

        # 异步加载裁剪图像
        def load_cropped_image():
            try:
                image = QImage(img_path)
                if image.isNull():
                    return

                img_w = image.width()
                img_h = image.height()

                # 转换归一化坐标为像素坐标
                x_center = bbox[0] * img_w
                y_center = bbox[1] * img_h
                w = bbox[2] * img_w
                h = bbox[3] * img_h

                x1 = int(x_center - w / 2 - left_th)
                y1 = int(y_center - h / 2 - top_th)
                x2 = int(x_center + w / 2 + right_th)
                y2 = int(y_center + h / 2 + bottom_th)

                # 边界检查
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_w, x2)
                y2 = min(img_h, y2)

                # 裁剪
                cropped = image.copy(x1, y1, x2 - x1, y2 - y1)

                # 缩放显示
                scaled = cropped.scaled(128, 128, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                pixmap = QPixmap.fromImage(scaled)
                img_label.setPixmap(pixmap)

            except Exception as e:
                self.logger.warning(f"加载裁剪图像失败: {e}")

        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, load_cropped_image)

        # 信息标签
        info_label = QLabel(f"{anno_data['class_name']}")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet(f"color: rgb({color[0]}, {color[1]}, {color[2]}); font-size: 10px;")
        layout.addWidget(info_label)

        # 设置鼠标悬停提示信息
        self._set_check_item_tooltip(widget, anno_data, bbox)

        # 存储数据用于双击跳转
        widget.annotation_data = anno_data
        widget.mouseDoubleClickEvent = lambda e, data=anno_data: self._on_check_item_doubleclicked(data)

        return widget

    def _set_check_item_tooltip(self, widget, anno_data, bbox):
        """设置裁剪图项的悬停提示信息"""
        img_path = anno_data['image_path']
        class_id = anno_data['class_id']
        class_name = anno_data['class_name']
        image_idx = anno_data['image_idx']

        # 获取图像信息
        try:
            from PIL import Image as PILImage
            with PILImage.open(img_path) as img:
                img_w, img_h = img.size
        except:
            img_w, img_h = 0, 0

        # 计算矩形框的像素坐标
        x_center = bbox[0] * img_w
        y_center = bbox[1] * img_h
        w = bbox[2] * img_w
        h = bbox[3] * img_h

        x1 = x_center - w / 2
        y1 = y_center - h / 2
        x2 = x_center + w / 2
        y2 = y_center + h / 2

        # 构建提示信息
        tooltip_text = f"""<table cellspacing="5">
<tr><td><b>图像名称:</b></td><td>{os.path.basename(img_path)}</td></tr>
<tr><td><b>图像路径:</b></td><td>{img_path}</td></tr>
<tr><td><b>图像序号:</b></td><td>{image_idx + 1}</td></tr>
<tr><td><b>类别序号:</b></td><td>{class_id}</td></tr>
<tr><td><b>类别名称:</b></td><td>{class_name}</td></tr>
<tr><td colspan="2"><hr></td></tr>
<tr><td><b>矩形框坐标:</b></td><td></td></tr>
<tr><td>· 左上 (x1, y1):</td><td>({x1:.1f}, {y1:.1f})</td></tr>
<tr><td>· 右上 (x2, y1):</td><td>({x2:.1f}, {y1:.1f})</td></tr>
<tr><td>· 左下 (x1, y2):</td><td>({x1:.1f}, {y2:.1f})</td></tr>
<tr><td>· 右下 (x2, y2):</td><td>({x2:.1f}, {y2:.1f})</td></tr>
<tr><td colspan="2"><hr></td></tr>
<tr><td><b>矩形框尺寸:</b></td><td></td></tr>
<tr><td>· 宽度:</td><td>{w:.1f} px</td></tr>
<tr><td>· 高度:</td><td>{h:.1f} px</td></tr>
<tr><td>· 面积:</td><td>{w * h:.1f} px²</td></tr>
<tr><td colspan="2"><hr></td></tr>
<tr><td><b>归一化坐标:</b></td><td></td></tr>
<tr><td>· 中心 (x, y):</td><td>({bbox[0]:.4f}, {bbox[1]:.4f})</td></tr>
<tr><td>· 宽高 (w, h):</td><td>({bbox[2]:.4f}, {bbox[3]:.4f})</td></tr>
</table>
<p style='color: #888; font-size: 11px; margin-top: 5px;'>💡 双击可跳转至原图像标注界面</p>"""

        widget.setToolTip(tooltip_text)
        widget.setToolTipDuration(10000)  # 提示显示10秒

    def _on_check_item_doubleclicked(self, anno_data):
        """双击裁剪图项 - 跳转至原图像标注界面"""
        self.logger.info(f"双击跳转至图像索引: {anno_data['image_idx']}")

        # 跳转至标注步骤
        self._go_to_step(2)  # 步骤索引2是图像标注

        # 加载对应图像
        img_idx = anno_data['image_idx']
        if 0 <= img_idx < self.workflow_image_list.count():
            self.workflow_image_list.setCurrentRow(img_idx)
            item = self.workflow_image_list.item(img_idx)
            if item:
                self._on_workflow_image_selected(item)

                # 高亮对应的标注（如果有）
                # TODO: 根据bbox位置选中对应的标注

    def _on_check_threshold_changed(self):
        """裁剪阈值变更"""
        # 重新加载当前类别的网格
        self._on_check_class_selected()

    def _get_label_path(self, image_path: str) -> Optional[str]:
        """根据图像路径获取对应的标注文件路径"""
        path = Path(image_path)
        # 尝试在同目录下的labels文件夹中查找
        label_dir = path.parent / "labels"
        if label_dir.exists():
            label_path = label_dir / f"{path.stem}.txt"
            if label_path.exists():
                return str(label_path)
        # 尝试在同目录下查找
        label_path = path.parent / f"{path.stem}.txt"
        if label_path.exists():
            return str(label_path)
        return None

    def _load_annotations_for_dataset(self, image_path: str) -> List[Dict]:
        """加载图像对应的标注信息（用于生成数据集）

        Args:
            image_path: 图像路径

        Returns:
            标注列表，每个标注包含class_id和bbox
        """
        label_path = self._get_label_path(image_path)
        annotations = []

        if label_path and os.path.exists(label_path):
            try:
                with open(label_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if len(parts) >= 5:
                                class_id = int(parts[0])
                                # YOLO格式: class_id x_center y_center width height (归一化)
                                bbox = [
                                    float(parts[1]),  # x_center
                                    float(parts[2]),  # y_center
                                    float(parts[3]),  # width
                                    float(parts[4])   # height
                                ]
                                annotations.append({
                                    'class_id': class_id,
                                    'bbox': bbox
                                })
            except Exception as e:
                self.logger.warning(f"加载标注文件失败 {label_path}: {e}")

        return annotations

    def _load_annotations_from_file(self, label_path: str) -> List[dict]:
        """从文件加载标注"""
        annotations = []
        try:
            with open(label_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                            annotations.append({
                                'class_id': class_id,
                                'bbox': bbox
                            })
        except Exception as e:
            self.logger.warning(f"加载标注文件失败 {label_path}: {e}")
        return annotations

    def _get_color_for_class(self, class_id: int) -> tuple:
        """获取类别的颜色"""
        colors = [
            (255, 99, 71),    # 番茄红
            (60, 179, 113),   # 中海绿
            (30, 144, 255),   # 道奇蓝
            (255, 215, 0),    # 金色
            (238, 130, 238),  # 紫罗兰
            (255, 140, 0),    # 深橙
            (123, 104, 238),  # 中紫
            (0, 206, 209),    # 深青
            (255, 105, 180),  # 热粉
            (50, 205, 50),    # 酸橙绿
        ]
        return colors[class_id % len(colors)]

    # ==================== 步骤5: 数据划分 ====================
    
    def _create_step_split(self) -> QWidget:
        """数据划分步骤"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # 说明
        desc = QLabel("设置训练集、验证集和测试集的比例。建议：训练70%、验证20%、测试10%")
        desc.setWordWrap(True)
        self.split_desc_label = desc
        # 样式将在_on_theme_changed 中根据主题更新
        layout.addWidget(desc)
        
        # 划分设置
        split_group = QGroupBox("数据集划分")
        split_layout = QVBoxLayout(split_group)

        # 总图像数显示
        self.split_total_label = QLabel("总图像数: 0")
        self.split_total_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #4a90d9;")
        split_layout.addWidget(self.split_total_label)

        # 比例输入区域
        ratio_layout = QHBoxLayout()
        ratio_layout.addWidget(QLabel("划分比例 (训练:验证:测试):"))

        self.ratio_input = QLineEdit()
        self.ratio_input.setPlaceholderText("例如: 7:2:1 或 8:1:1")
        self.ratio_input.setText("7:2:1")
        self.ratio_input.setFixedWidth(100)
        self.ratio_input.setStyleSheet("font-size: 12px; padding: 4px;")
        self.ratio_input.textChanged.connect(self._on_ratio_changed)
        ratio_layout.addWidget(self.ratio_input)

        # 常用比例预设
        self.ratio_preset_combo = QComboBox()
        self.ratio_preset_combo.setFixedWidth(120)
        self.ratio_preset_combo.addItem("自定义", None)
        self.ratio_preset_combo.addItem("9:1:0 (90/10/0)", (9, 1, 0))
        self.ratio_preset_combo.addItem("8:2:0 (80/20/0)", (8, 2, 0))
        self.ratio_preset_combo.addItem("7:2:1 (70/20/10)", (7, 2, 1))
        self.ratio_preset_combo.addItem("8:1:1 (80/10/10)", (8, 1, 1))
        self.ratio_preset_combo.addItem("6:2:2 (60/20/20)", (6, 2, 2))
        self.ratio_preset_combo.addItem("5:3:2 (50/30/20)", (5, 3, 2))
        self.ratio_preset_combo.currentIndexChanged.connect(self._on_ratio_preset_changed)
        ratio_layout.addWidget(self.ratio_preset_combo)
        ratio_layout.addStretch()

        split_layout.addLayout(ratio_layout)

        # 划分结果显示
        result_group = QFrame()
        # 样式将在_on_theme_changed 中根据主题更新
        self.split_result_group = result_group
        self._update_split_ui_style()
        result_layout = QVBoxLayout(result_group)
        result_layout.setSpacing(6)

        # 训练集
        train_result = QHBoxLayout()
        train_result.addWidget(QLabel("🟢 训练集 (Train):"))
        self.train_count_label = QLabel("0 张")
        self.train_count_label.setStyleSheet("font-weight: bold; color: #4caf50;")
        train_result.addWidget(self.train_count_label)
        self.train_percent_label = QLabel("(0%)")
        # 样式将在_on_theme_changed 中根据主题更新
        train_result.addWidget(self.train_percent_label)
        train_result.addStretch()
        result_layout.addLayout(train_result)

        # 验证集
        val_result = QHBoxLayout()
        val_result.addWidget(QLabel("🟡 验证集 (Val):"))
        self.val_count_label = QLabel("0 张")
        self.val_count_label.setStyleSheet("font-weight: bold; color: #ff9800;")
        val_result.addWidget(self.val_count_label)
        self.val_percent_label = QLabel("(0%)")
        # 样式将在_on_theme_changed 中根据主题更新
        val_result.addWidget(self.val_percent_label)
        val_result.addStretch()
        result_layout.addLayout(val_result)

        # 测试集
        test_result = QHBoxLayout()
        test_result.addWidget(QLabel("🔵 测试集 (Test):"))
        self.test_count_label = QLabel("0 张")
        self.test_count_label.setStyleSheet("font-weight: bold; color: #2196f3;")
        test_result.addWidget(self.test_count_label)
        self.test_percent_label = QLabel("(0%)")
        # 样式将在_on_theme_changed 中根据主题更新
        test_result.addWidget(self.test_percent_label)
        test_result.addStretch()
        result_layout.addLayout(test_result)

        split_layout.addWidget(result_group)

        # 状态提示
        self.split_status_label = QLabel("✅ 比例有效")
        # 样式将在_on_theme_changed 中根据主题更新
        split_layout.addWidget(self.split_status_label)

        layout.addWidget(split_group)
        
        # 高级选项
        advanced_group = QGroupBox("高级选项")
        advanced_layout = QVBoxLayout(advanced_group)
        
        self.stratified_split_check = QCheckBox("分层划分（保持类别比例）")
        self.stratified_split_check.setChecked(True)
        advanced_layout.addWidget(self.stratified_split_check)
        
        self.shuffle_check = QCheckBox("随机打乱数据")
        self.shuffle_check.setChecked(True)
        advanced_layout.addWidget(self.shuffle_check)
        
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        advanced_layout.addWidget(QLabel("随机种子:"))
        advanced_layout.addWidget(self.seed_spin)
        
        layout.addWidget(advanced_group)
        layout.addStretch()
        
        return widget
    
    def _get_total_images_for_split(self) -> int:
        """获取用于拆分的总图像数 - 统一使用此方法来获取图像数量"""
        # 优先从 temp_images 获取，如果没有则从 workflow_state 获取
        images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths
        return len(images_to_load)

    def _on_ratio_changed(self):
        """比例输入改变时更新显示"""
        self._update_split_display()

    def _on_ratio_preset_changed(self, index: int):
        """比例预设改变"""
        preset_data = self.ratio_preset_combo.currentData()
        if preset_data:
            train_ratio, val_ratio, test_ratio = preset_data
            self.ratio_input.setText(f"{train_ratio}:{val_ratio}:{test_ratio}")

    def _parse_ratio(self) -> Tuple[int, int, int]:
        """解析比例输入，返回 (train, val, test) 的整数比例"""
        text = self.ratio_input.text().strip()
        if not text:
            return (7, 2, 1)  # 默认比例

        try:
            # 支持多种分隔符：: , ; 空格
            import re
            parts = re.split(r'[:;,\s]+', text)
            parts = [p for p in parts if p]

            if len(parts) >= 3:
                train = int(parts[0])
                val = int(parts[1])
                test = int(parts[2])
                return (train, val, test)
            elif len(parts) == 2:
                train = int(parts[0])
                val = int(parts[1])
                return (train, val, 0)
            elif len(parts) == 1:
                train = int(parts[0])
                return (train, 0, 0)
        except (ValueError, IndexError):
            pass

        return (7, 2, 1)  # 默认比例

    def _update_split_display(self):
        """更新划分显示"""
        train_ratio, val_ratio, test_ratio = self._parse_ratio()
        total_ratio = train_ratio + val_ratio + test_ratio

        total_images = self._get_total_images_for_split()
        self.split_total_label.setText(f"总图像数: {total_images}")

        if total_ratio > 0:
            # 计算实际数量 - 使用round确保总数正确
            train_count = round(total_images * train_ratio / total_ratio)
            val_count = round(total_images * val_ratio / total_ratio)
            test_count = total_images - train_count - val_count  # 测试集取剩余

            # 确保非负
            train_count = max(0, train_count)
            val_count = max(0, val_count)
            test_count = max(0, test_count)

            # 计算百分比
            train_percent = train_ratio / total_ratio * 100
            val_percent = val_ratio / total_ratio * 100
            test_percent = test_ratio / total_ratio * 100

            # 更新显示
            self.train_count_label.setText(f"{train_count} 张")
            self.train_percent_label.setText(f"({train_percent:.1f}%)")

            self.val_count_label.setText(f"{val_count} 张")
            self.val_percent_label.setText(f"({val_percent:.1f}%)")

            self.test_count_label.setText(f"{test_count} 张")
            self.test_percent_label.setText(f"({test_percent:.1f}%)")

            # 更新状态
            if train_count + val_count + test_count == total_images:
                self.split_status_label.setText(f"✅ 比例有效 (总和: {total_images} 张)")
                self.split_status_label.setStyleSheet("color: green; font-weight: bold;")
            else:
                self.split_status_label.setText(f"⚠️ 分配错误")
                self.split_status_label.setStyleSheet("color: orange; font-weight: bold;")
        else:
            self.split_status_label.setText("❌ 比例无效")
            self.split_status_label.setStyleSheet("color: red; font-weight: bold;")

    def _get_split_ratios(self) -> Tuple[float, float, float]:
        """获取划分比例，返回 (train_ratio, val_ratio, test_ratio)"""
        train_ratio, val_ratio, test_ratio = self._parse_ratio()
        total_ratio = train_ratio + val_ratio + test_ratio

        if total_ratio > 0:
            return (
                train_ratio / total_ratio,
                val_ratio / total_ratio,
                test_ratio / total_ratio
            )
        return (0.7, 0.2, 0.1)  # 默认比例

    def _ratios_to_text(self, train_ratio: float, val_ratio: float, test_ratio: float) -> str:
        """将浮点比例转换为文本格式 (如 0.7, 0.2, 0.1 -> 7:2:1)"""
        # 转换为整数比例（乘以10并四舍五入）
        train_int = round(train_ratio * 10)
        val_int = round(val_ratio * 10)
        test_int = round(test_ratio * 10)

        # 确保最小值为1（避免全为0的情况）
        if train_int == 0 and val_int == 0 and test_int == 0:
            return "7:2:1"  # 默认比例

        # 不再简化比例，保持原始比例显示（确保保存和加载时一致）
        # 例如 6:2:2 保持为 6:2:2，而不是简化为 3:1:1

        return f"{train_int}:{val_int}:{test_int}"
    
    def _auto_balance_split(self):
        """自动平衡划分 - 重置为默认比例"""
        self.ratio_input.setText("7:2:1")
        self._update_split_display()
    
    # ==================== 步骤5: 生成数据集 ====================
    
    def _create_step_generate(self) -> QWidget:
        """生成数据集步骤"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # 说明
        desc = QLabel("系统将自动处理图像、生成标注文件并创建数据集。")
        desc.setWordWrap(True)
        desc.setStyleSheet("font-size: 14px; color: #666;")
        layout.addWidget(desc)
        
        # 处理选项
        process_group = QGroupBox("处理选项")
        process_layout = QVBoxLayout(process_group)
        
        self.resize_images_check = QCheckBox("调整图像尺寸为统一大小")
        process_layout.addWidget(self.resize_images_check)
        
        resize_layout = QHBoxLayout()
        resize_layout.addWidget(QLabel("目标尺寸:"))
        self.target_width = QSpinBox()
        self.target_width.setRange(64, 4096)
        self.target_width.setValue(640)
        self.target_width.setSuffix(" px")
        resize_layout.addWidget(self.target_width)
        resize_layout.addWidget(QLabel("x"))
        self.target_height = QSpinBox()
        self.target_height.setRange(64, 4096)
        self.target_height.setValue(640)
        self.target_height.setSuffix(" px")
        resize_layout.addWidget(self.target_height)
        resize_layout.addStretch()
        process_layout.addLayout(resize_layout)
        
        self.normalize_check = QCheckBox("归一化标注坐标")
        self.normalize_check.setChecked(True)
        process_layout.addWidget(self.normalize_check)
        
        self.validate_check = QCheckBox("验证数据集完整性")
        self.validate_check.setChecked(True)
        process_layout.addWidget(self.validate_check)
        
        layout.addWidget(process_group)
        
        # 摘要信息
        self.generate_summary = QGroupBox("数据集摘要")
        summary_layout = QFormLayout(self.generate_summary)
        
        self.summary_name = QLabel("-")
        summary_layout.addRow("名称:", self.summary_name)
        
        self.summary_classes = QLabel("-")
        summary_layout.addRow("类别数:", self.summary_classes)
        
        self.summary_images = QLabel("-")
        summary_layout.addRow("图像数:", self.summary_images)
        
        self.summary_split = QLabel("-")
        summary_layout.addRow("划分:", self.summary_split)
        
        layout.addWidget(self.generate_summary)
        
        # 生成按钮
        self.generate_btn = QPushButton("⚙️ 开始生成数据集")
        self.generate_btn.setMinimumHeight(50)
        self.generate_btn.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.generate_btn.clicked.connect(self._generate_dataset)
        layout.addWidget(self.generate_btn)
        
        # 进度显示
        self.generate_progress = QProgressBar()
        self.generate_progress.setVisible(False)
        layout.addWidget(self.generate_progress)
        
        self.generate_status = QLabel("")
        self.generate_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.generate_status)
        
        layout.addStretch()
        
        return widget
    
    def _generate_dataset(self):
        """生成数据集"""
        # 获取设置
        name = self.dataset_name_edit.text().strip()
        classes_text = self.classes_edit.toPlainText().strip()
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]

        if not name or not classes:
            QMessageBox.warning(self, "警告", "请填写数据集名称和类别")
            return

        # 检查是否已存在同名数据集
        existing_dataset = None
        try:
            # 尝试获取所有数据集并查找同名数据集
            all_datasets = self.dataset_manager.get_dataset_list()
            for ds in all_datasets:
                if ds.name == name:
                    existing_dataset = ds
                    break
        except Exception as e:
            self.logger.warning(f"检查数据集列表失败: {e}")

        if existing_dataset:
            # 创建自定义消息框，提供三个选项
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("数据集已存在")
            msg_box.setText(f"数据集 '{name}' 已存在。\n\n您想要：")
            msg_box.setIcon(QMessageBox.Question)

            # 添加三个按钮
            replace_btn = msg_box.addButton("替换 (删除原数据集)", QMessageBox.DestructiveRole)
            rename_btn = msg_box.addButton("保留 (改名再生成)", QMessageBox.AcceptRole)
            cancel_btn = msg_box.addButton("取消", QMessageBox.RejectRole)

            msg_box.setDefaultButton(rename_btn)
            msg_box.exec()

            clicked_btn = msg_box.clickedButton()

            if clicked_btn == cancel_btn:
                return
            elif clicked_btn == rename_btn:
                # 用户选择保留，要求修改名称
                QMessageBox.information(self, "提示", "请修改数据集名称后重试")
                return
            elif clicked_btn == replace_btn:
                # 删除原数据集，重新生成
                self.logger.info(f"删除原数据集: {existing_dataset.id}")
                try:
                    self.dataset_manager.delete_dataset(existing_dataset.id, permanent=True)
                    self.logger.info(f"原数据集已删除: {existing_dataset.name}")
                except Exception as e:
                    self.logger.error(f"删除原数据集失败: {e}")
                    QMessageBox.warning(self, "错误", f"删除原数据集失败: {e}")
                    return

        # 禁用按钮，显示加载状态
        self.generate_progress.setVisible(True)
        self.generate_progress.setMaximum(len(self.temp_images))
        self.generate_progress.setValue(0)
        self.generate_btn.setEnabled(False)
        
        # 使用异步方式生成数据集
        self._generate_dataset_async(name, classes)

    def _save_workflow_to_dataset(self, dataset_path: str):
        """保存工作流程信息到数据集目录，以便后续加载时可以复原"""
        try:
            workflow_info = {
                "dataset_name": self.workflow_state.dataset_name,
                "dataset_desc": self.workflow_state.dataset_desc,
                "classes": self.workflow_state.classes,
                "image_paths": self.workflow_state.image_paths,
                "import_path": self.workflow_state.import_path,
                "split_ratios": self.workflow_state.split_ratios,
                "completed_steps": self.workflow_state.completed_steps,
                "current_step": self.workflow_state.current_step,
                "created_at": self.workflow_state.created_at,
                "updated_at": datetime.now().isoformat()
            }

            workflow_file = Path(dataset_path) / "workflow_info.json"
            with open(workflow_file, 'w', encoding='utf-8') as f:
                json.dump(workflow_info, f, indent=2, ensure_ascii=False)

            self.logger.info(f"工作流程信息已保存到: {workflow_file}")
        except Exception as e:
            self.logger.warning(f"保存工作流程信息失败: {e}")

    # ==================== 步骤6: 完成 ====================
    
    def _create_step_complete(self) -> QWidget:
        """完成步骤"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setAlignment(Qt.AlignCenter)
        
        # 成功图标和消息
        success_label = QLabel("")
        success_font = QFont()
        success_font.setPointSize(120)
        success_label.setFont(success_font)
        success_label.setAlignment(Qt.AlignCenter)
        success_label.setStyleSheet("margin: 20px 0;")
        layout.addWidget(success_label)

        # 完成标题 - 更大的字体
        title = QLabel("✅ 数据集创建完成！🎉")
        title_font = QFont()
        title_font.setPointSize(50)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 40px; color: #4caf50; margin: 10px 0;")
        layout.addWidget(title)

        desc = QLabel("您的数据集已准备就绪，可以开始训练模型或导出使用。")
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("font-size: 14px; color: #888; margin-bottom: 20px;")
        layout.addWidget(desc)

        # 数据集信息
        info_group = QGroupBox("📊 数据集信息")
        info_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 2px solid #4a90d9;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 10px;
                color: #4a90d9;
            }
        """)
        info_layout = QFormLayout(info_group)
        info_layout.setSpacing(10)

        self.complete_name = QLabel("-")
        # 样式将在_on_theme_changed 中根据主题更新
        info_layout.addRow("📁 名称:", self.complete_name)

        self.complete_path = QLabel("-")
        # 样式将在_on_theme_changed 中根据主题更新
        info_layout.addRow("📂 路径:", self.complete_path)

        self.complete_stats = QLabel("-")
        # 样式将在_on_theme_changed 中根据主题更新
        info_layout.addRow("📈 统计:", self.complete_stats)

        layout.addWidget(info_group)

        layout.addSpacing(30)

        # 操作按钮 - 同一行显示，按照指定顺序：打开数据集、导出数据集、返回管理、开始训练
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)
        btn_layout.setContentsMargins(20, 0, 20, 0)

        # 1. 打开数据集按钮
        self.complete_path_btn = QPushButton("📂 打开数据集")
        self.complete_path_btn.setMinimumHeight(48)
        self.complete_path_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
        """)
        self.complete_path_btn.clicked.connect(self._open_dataset_folder)
        btn_layout.addWidget(self.complete_path_btn)

        # 2. 导出数据集按钮
        self.export_dataset_btn = QPushButton("📦 导出数据集")
        self.export_dataset_btn.setMinimumHeight(48)
        self.export_dataset_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff9800;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background-color: #e68900;
            }
        """)
        self.export_dataset_btn.clicked.connect(self._export_final_dataset)
        btn_layout.addWidget(self.export_dataset_btn)

        # 3. 返回管理按钮
        self.back_manage_btn = QPushButton("📁 返回管理")
        self.back_manage_btn.setMinimumHeight(48)
        self.back_manage_btn.setStyleSheet("""
            QPushButton {
                background-color: #607d8b;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background-color: #546e7a;
            }
        """)
        self.back_manage_btn.clicked.connect(self._back_to_manage)
        btn_layout.addWidget(self.back_manage_btn)

        # 4. 开始训练按钮（突出显示）
        self.start_train_btn = QPushButton("🚀 开始训练")
        self.start_train_btn.setMinimumHeight(48)
        self.start_train_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: 2px solid #45a049;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background-color: #45a049;
                border: 2px solid #3d8b40;
            }
        """)
        self.start_train_btn.clicked.connect(self._start_training)
        btn_layout.addWidget(self.start_train_btn)

        layout.addLayout(btn_layout)
        layout.addStretch()
        
        return widget
    
    def _start_training(self):
        """开始训练 - 自动重置数据集准备界面"""
        if not self.workflow_state.dataset_id:
            QMessageBox.warning(self, "警告", "请先完成数据集准备")
            return
        
        # 保存当前数据集ID
        dataset_id = self.workflow_state.dataset_id
        
        try:
            # 1. 系统资源优化
            self._optimize_system_resources()
            
            # 2. 自动重置工作流程（不弹出确认对话框）
            self._auto_reset_workflow()
            
            # 3. 发出训练开始信号
            self.workflow_completed.emit(dataset_id)
            main_window = self.window()
            main_window.show_training()
            # 设置数据集并跳转到环境检测界面
            main_window.training_widget.set_dataset(dataset_id)
            main_window.training_widget.show_environment_page()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"训练准备失败: {str(e)}")
    
    def _auto_reset_workflow(self):
        """自动重置工作流程 - 用于开始训练时，不弹出确认对话框"""
        # 重置工作流状态（保留dataset_id在训练方法中处理）
        self.workflow_state = WorkflowState()
        self.temp_images = []
        self.temp_classes = []
        self.current_dataset = None
        
        # 清空UI
        self.dataset_name_edit.clear()
        self.dataset_desc_edit.clear()
        self.classes_edit.clear()
        self.import_path_edit.clear()
        self.image_list_widget.clear()
        self.image_count_label.setText("已选择: 0 张图像")
        
        # 重置图像查看器
        if hasattr(self, 'workflow_image_viewer'):
            self.workflow_image_viewer.annotations.clear()
            self.workflow_image_viewer.selected_annotation_idx = -1
            self.workflow_image_viewer.selected_annotation_indices.clear()
            self.workflow_image_viewer.current_image = None
            self.workflow_image_viewer.update()
        
        # 删除状态文件
        try:
            state_file = Path(self.config.data_dir) / "workflow_state.json"
            if state_file.exists():
                state_file.unlink()
        except:
            pass
        
        self._update_step_ui()
    
    def _optimize_system_resources(self):
        """优化系统资源 - 释放内存和计算资源"""
        import gc
        import subprocess
        
        self.logger.info("开始系统资源优化...")
        
        # 1. 强制垃圾回收
        gc.collect()
        
        # 2. 尝试清理PyTorch缓存（如果已加载）
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                self.logger.info("已清理GPU缓存")
        except ImportError:
            pass
        
        # 3. 清理图像缓存
        if hasattr(self, 'workflow_image_viewer'):
            self.workflow_image_viewer.clear_cache()
        
        # 4. 释放临时数据
        self.temp_images.clear()
        self.temp_annotations.clear()
        
        self.logger.info("系统资源优化完成")
    
    def _reset_dataset_ui(self):
        """重置数据集准备界面 - 恢复到初始状态"""
        self.logger.info("重置数据集准备界面...")
        
        # 1. 重置工作流状态（保留dataset_id）
        dataset_id = self.workflow_state.dataset_id
        self.workflow_state = WorkflowState()
        self.workflow_state.dataset_id = dataset_id
        
        # 2. 清空临时数据
        self.temp_images = []
        self.temp_classes = []
        self.current_dataset = None
        
        # 3. 清空UI组件
        self.dataset_name_edit.clear()
        self.dataset_desc_edit.clear()
        self.classes_edit.clear()
        self.import_path_edit.clear()
        self.image_list_widget.clear()
        self.image_count_label.setText("已选择: 0 张图像")
        
        # 4. 重置图像查看器
        if hasattr(self, 'workflow_image_viewer'):
            self.workflow_image_viewer.annotations.clear()
            self.workflow_image_viewer.selected_annotation_idx = -1
            self.workflow_image_viewer.selected_annotation_indices.clear()
            self.workflow_image_viewer.current_image = None
            self.workflow_image_viewer.update()
        
        # 5. 重置预处理参数
        if hasattr(self, 'preprocess_combo'):
            self.preprocess_combo.setCurrentIndex(0)
        if hasattr(self, 'augment_check'):
            self.augment_check.setChecked(False)
        
        # 6. 清理缓存文件
        self._clean_temp_files()
        
        self.logger.info("数据集准备界面重置完成")
    
    def _clean_temp_files(self):
        """清理临时文件"""
        import shutil
        from pathlib import Path
        
        temp_dirs = [
            Path(self.config.data_dir) / "temp",
            Path(self.config.data_dir) / "cache",
        ]
        
        for temp_dir in temp_dirs:
            if temp_dir.exists():
                try:
                    for file in temp_dir.iterdir():
                        if file.is_file():
                            file.unlink()
                        elif file.is_dir():
                            shutil.rmtree(file)
                    self.logger.info(f"已清理临时目录: {temp_dir}")
                except Exception as e:
                    self.logger.warning(f"清理临时文件失败: {e}")
    
    def _check_resource_availability(self) -> bool:
        """检查系统资源是否满足训练需求"""
        import psutil
        
        self.logger.info("检查系统资源可用性...")
        
        # 1. 检查内存
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        available_gb = memory.available / (1024**3)
        
        self.logger.info(f"内存使用率: {memory_percent}%, 可用: {available_gb:.2f}GB")
        
        # 内存阈值：使用率低于85%且可用大于2GB
        memory_ok = memory_percent < 85 and available_gb > 2.0
        
        # 2. 检查GPU（如果可用）
        gpu_ok = True
        try:
            import torch
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                gpu_allocated = torch.cuda.memory_allocated(0)
                gpu_free = (gpu_memory - gpu_allocated) / (1024**3)
                
                self.logger.info(f"GPU可用显存: {gpu_free:.2f}GB")
                
                # GPU显存阈值：至少1GB可用
                gpu_ok = gpu_free > 1.0
        except ImportError:
            pass
        
        # 3. 检查CPU负载
        cpu_percent = psutil.cpu_percent(interval=1)
        self.logger.info(f"CPU使用率: {cpu_percent}%")
        
        # CPU阈值：使用率低于80%
        cpu_ok = cpu_percent < 80
        
        # 综合判断
        resources_ok = memory_ok and gpu_ok and cpu_ok
        
        if not resources_ok:
            if not memory_ok:
                self.logger.warning("内存资源不足")
            if not gpu_ok:
                self.logger.warning("GPU显存不足")
            if not cpu_ok:
                self.logger.warning("CPU负载过高")
        
        return resources_ok
    
    def _export_final_dataset(self):
        """导出最终数据集"""
        if self.workflow_state.dataset_id:
            # 询问是否导出拆分后的数据集
            reply = QMessageBox.question(
                self,
                "导出选项",
                "是否导出拆分后的数据集（train/val/test）？\n\n"
                "• 是：导出划分后的训练集、验证集和测试集\n"
                "• 否：导出完整数据集（不划分）",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.Yes
            )

            if reply == QMessageBox.Cancel:
                return

            export_split = (reply == QMessageBox.Yes)

            path = QFileDialog.getExistingDirectory(self, "选择导出目录")
            if path:
                try:
                    if export_split:
                        # 导出拆分后的数据集
                        self._export_split_dataset(path)
                    else:
                        # 导出完整数据集
                        self.dataset_manager.export_dataset(
                            dataset_id=self.workflow_state.dataset_id,
                            target_path=path,
                            target_format="yolo"
                        )
                    QMessageBox.information(self, "成功", "数据集导出成功！")
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")

    def _export_split_dataset(self, target_path: str):
        """导出拆分后的数据集"""
        import shutil
        from pathlib import Path

        dataset = self.dataset_manager.load_dataset(self.workflow_state.dataset_id)
        if not dataset:
            raise ValueError("数据集不存在")

        dataset_path = Path(dataset.path)
        target_path = Path(target_path)

        # 检查是否存在拆分目录
        splits = ['train', 'val', 'test']
        has_split = any((dataset_path / split).exists() for split in splits)

        if not has_split:
            # 如果没有拆分，先进行拆分
            self.logger.info("数据集未拆分，先执行拆分...")
            images_dir = dataset_path / "images"
            if images_dir.exists():
                image_files = list(images_dir.iterdir())
                # 获取当前比例
                train_ratio, val_ratio, test_ratio = self._get_split_ratios()
                classes = dataset.classes
                self._split_dataset_files(str(dataset_path), image_files, train_ratio, val_ratio, test_ratio, classes)

        # 复制拆分后的数据集
        for split in splits:
            split_dir = dataset_path / split
            if split_dir.exists():
                target_split_dir = target_path / split
                target_split_dir.mkdir(parents=True, exist_ok=True)

                # 复制 images 和 labels
                for subdir in ['images', 'labels']:
                    src_dir = split_dir / subdir
                    if src_dir.exists():
                        dst_dir = target_split_dir / subdir
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        for file in src_dir.iterdir():
                            if file.is_file():
                                shutil.copy2(file, dst_dir / file.name)

                # 注意：不复制 classes.txt 到子目录，只在根目录保留一份

        # 复制根目录的 classes.txt 和 dataset_info.json
        classes_file = dataset_path / "classes.txt"
        if classes_file.exists():
            shutil.copy2(classes_file, target_path / "classes.txt")

        info_file = dataset_path / "dataset_info.json"
        if info_file.exists():
            shutil.copy2(info_file, target_path / "dataset_info.json")

        self.logger.info(f"拆分数据集已导出到: {target_path}")
    
    def _back_to_manage(self):
        """返回数据集管理 - 重置工作流程并跳转到创建数据集步骤，打开数据集管理"""
        # 使用与重置按钮相同的逻辑重置工作流程
        self.workflow_state = WorkflowState()
        self.temp_images = []
        self.temp_classes = []
        self.current_dataset = None
        
        # 清空所有UI输入
        if hasattr(self, 'dataset_name_edit'):
            self.dataset_name_edit.clear()
        if hasattr(self, 'dataset_desc_edit'):
            self.dataset_desc_edit.clear()
        if hasattr(self, 'classes_edit'):
            self.classes_edit.clear()
        if hasattr(self, 'import_path_edit'):
            self.import_path_edit.clear()
        if hasattr(self, 'image_list_widget'):
            self.image_list_widget.clear()
        if hasattr(self, 'image_count_label'):
            self.image_count_label.setText("已选择: 0 张图像")
        if hasattr(self, 'import_image_list'):
            self.import_image_list.clear()
        if hasattr(self, 'workflow_image_list'):
            self.workflow_image_list.clear()
        if hasattr(self, 'check_image_list'):
            self.check_image_list.clear()
        
        # 删除状态文件
        try:
            state_file = Path(self.config.data_dir) / "workflow_state.json"
            if state_file.exists():
                state_file.unlink()
        except:
            pass
        
        # 更新步骤UI
        self._update_step_ui()
        
        # 打开数据集管理对话框
        self._open_dataset_manager()

    def _reset_workflow_state(self):
        """重置工作流程状态 - 清除临时数据但保留已保存的数据集"""
        # 清除临时图像列表
        self.temp_images = []
        self.temp_labels = {}
        
        # 清除当前数据集引用（但保留 workflow_state.dataset_id 以便后续使用）
        self.current_dataset = None
        
        # 重置各个步骤的界面状态
        if hasattr(self, 'dataset_name_edit'):
            self.dataset_name_edit.clear()
        if hasattr(self, 'dataset_desc_edit'):
            self.dataset_desc_edit.clear()
        if hasattr(self, 'classes_edit'):
            self.classes_edit.clear()
        if hasattr(self, 'import_image_list'):
            self.import_image_list.clear()
        if hasattr(self, 'workflow_image_list'):
            self.workflow_image_list.clear()
        if hasattr(self, 'check_image_list'):
            self.check_image_list.clear()
        
        self.logger.info("工作流程状态已重置")

    def _open_dataset_folder(self):
        """打开数据集文件夹"""
        if self.workflow_state.dataset_id:
            try:
                dataset = self.dataset_manager.load_dataset(self.workflow_state.dataset_id)
                if dataset and dataset.path:
                    import subprocess
                    import platform
                    import os
                    # 转换为绝对路径
                    path = os.path.abspath(dataset.path)
                    self.logger.info(f"打开数据集文件夹: {path}")
                    if platform.system() == 'Windows':
                        # 使用 startfile 或 explorer 打开
                        try:
                            os.startfile(path)
                        except AttributeError:
                            subprocess.run(['explorer', path], check=True)
                    elif platform.system() == 'Darwin':  # macOS
                        subprocess.run(['open', path], check=True)
                    else:  # Linux
                        subprocess.run(['xdg-open', path], check=True)
            except Exception as e:
                self.logger.error(f"打开数据集文件夹失败: {e}")
                QMessageBox.warning(self, "错误", f"打开文件夹失败: {str(e)}")

    def _split_dataset_files(self, dataset_path: str, image_paths: List[str],
                             train_ratio: float, val_ratio: float, test_ratio: float,
                             classes: List[str]):
        """
        划分数据集文件到 train/val/test 目录

        Args:
            dataset_path: 数据集根目录路径
            image_paths: 图像路径列表
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            classes: 类别列表
        """
        import random
        import shutil
        from pathlib import Path

        dataset_path = Path(dataset_path)
        images_dir = dataset_path / "images"
        labels_dir = dataset_path / "labels"

        # 获取所有图像文件
        image_files = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
        total = len(image_files)

        if total == 0:
            self.logger.warning("没有找到图像文件进行划分")
            return

        self.logger.info(f"开始划分数据集: 总共 {total} 张图像")

        # 随机打乱
        random.seed(42)
        random.shuffle(image_files)

        # 计算划分数量 - 使用四舍五入确保所有图像都被分配
        train_num = round(total * train_ratio)
        val_num = round(total * val_ratio)
        test_num = total - train_num - val_num  # 测试集取剩余部分

        # 调整数量以确保总和等于总数（处理四舍五入误差）
        if train_num + val_num + test_num != total:
            # 将差值加到数量最多的集合中
            diff = total - (train_num + val_num + test_num)
            if train_num >= val_num and train_num >= test_num:
                train_num += diff
            elif val_num >= train_num and val_num >= test_num:
                val_num += diff
            else:
                test_num += diff

        # 划分数据集
        splits = {
            'train': image_files[:train_num],
            'val': image_files[train_num:train_num + val_num],
            'test': image_files[train_num + val_num:train_num + val_num + test_num]
        }

        self.logger.info(f"训练集: {len(splits['train'])} 张, 验证集: {len(splits['val'])} 张, 测试集: {len(splits['test'])} 张")

        # 创建划分目录并复制文件
        for split_name, files in splits.items():
            # 创建 images 和 labels 子目录
            split_images_dir = dataset_path / split_name / 'images'
            split_labels_dir = dataset_path / split_name / 'labels'
            split_images_dir.mkdir(parents=True, exist_ok=True)
            split_labels_dir.mkdir(parents=True, exist_ok=True)

            # 复制文件
            for img_file in files:
                # 复制图像
                shutil.copy2(img_file, split_images_dir / img_file.name)

                # 复制对应的标签文件
                label_file = labels_dir / f"{img_file.stem}.txt"
                if label_file.exists():
                    shutil.copy2(label_file, split_labels_dir / label_file.name)

            self.logger.info(f"{split_name}: 已复制 {len(files)} 个图像和标签")

        # 创建 classes.txt 文件（仅在根目录）
        classes_file = dataset_path / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        self.logger.info(f"已创建 classes.txt: {len(classes)} 个类别")

        # 创建 data.yaml 文件供训练使用
        self._create_data_yaml(dataset_path, classes, splits)

        # 删除空的 annotations 和 versions 文件夹（如果存在）
        for folder_name in ['annotations', 'versions']:
            folder_path = dataset_path / folder_name
            if folder_path.exists() and folder_path.is_dir():
                try:
                    # 检查是否为空文件夹
                    if not any(folder_path.iterdir()):
                        folder_path.rmdir()
                        self.logger.info(f"已删除空文件夹: {folder_name}")
                except Exception as e:
                    self.logger.warning(f"删除文件夹 {folder_name} 失败: {e}")

        self.logger.info("数据集划分完成!")

    def _create_data_yaml(self, dataset_path: Path, classes: List[str], splits: dict):
        """创建YOLO训练所需的data.yaml配置文件

        Args:
            dataset_path: 数据集根目录路径
            classes: 类别名称列表
            splits: 包含train/val/test划分的字典
        """
        try:
            # 获取绝对路径
            dataset_path = Path(dataset_path).resolve()

            # 构建data.yaml内容
            data_yaml = {
                # 训练集和验证集路径（使用绝对路径）
                'train': str(dataset_path / 'train' / 'images'),
                'val': str(dataset_path / 'val' / 'images'),
            }

            # 如果有测试集，添加test路径
            if splits.get('test') and len(splits['test']) > 0:
                data_yaml['test'] = str(dataset_path / 'test' / 'images')

            # 类别数量
            data_yaml['nc'] = len(classes)

            # 类别名称列表
            data_yaml['names'] = {i: name for i, name in enumerate(classes)}

            # 写入data.yaml文件
            yaml_path = dataset_path / 'data.yaml'
            with open(yaml_path, 'w', encoding='utf-8') as f:
                # 手动写入以保持格式清晰
                f.write(f"# YOLO Dataset Configuration\n")
                f.write(f"# Generated by YOLO26 Platform\n")
                f.write(f"# Dataset Path: {dataset_path}\n")
                f.write(f"# Total Classes: {len(classes)}\n\n")

                f.write(f"# Train/Val/Test paths\n")
                f.write(f"train: {data_yaml['train']}\n")
                f.write(f"val: {data_yaml['val']}\n")
                if 'test' in data_yaml:
                    f.write(f"test: {data_yaml['test']}\n")
                f.write(f"\n")

                f.write(f"# Number of classes\n")
                f.write(f"nc: {data_yaml['nc']}\n")
                f.write(f"\n")

                f.write(f"# Class names\n")
                f.write(f"names:\n")
                for i, name in enumerate(classes):
                    f.write(f"  {i}: {name}\n")

            self.logger.info(f"✅ 已创建 data.yaml: {yaml_path}")
            self.logger.info(f"   - 训练集: {len(splits.get('train', []))} 张图像")
            self.logger.info(f"   - 验证集: {len(splits.get('val', []))} 张图像")
            if 'test' in data_yaml:
                self.logger.info(f"   - 测试集: {len(splits.get('test', []))} 张图像")

        except Exception as e:
            self.logger.error(f"创建 data.yaml 失败: {e}")
            raise

    # ==================== 步骤导航 ====================
    
    def _go_to_step(self, step_index: int):
        """跳转到指定步骤"""
        if step_index < 0 or step_index >= len(self.STEPS):
            return
        
        # 检查是否可以跳转
        if step_index > 0 and not self._can_go_to_step(step_index):
            QMessageBox.information(
                self, "提示",
                f"请先完成前面的步骤"
            )
            return
        
        # 如果跳转到后面的步骤，标记当前步骤为已完成
        if step_index > self.workflow_state.current_step:
            self._mark_step_completed(self.workflow_state.current_step)
        
        self.workflow_state.current_step = step_index
        self._update_step_ui()
        
        # 初始化目标步骤
        self._init_step(step_index)
    
    def _can_go_to_step(self, step_index: int) -> bool:
        """检查是否可以跳转到指定步骤"""
        current = self.workflow_state.current_step
        
        # 允许返回之前的任何步骤（包括当前步骤）
        if step_index <= current:
            return True
        
        # 允许跳转到已完成的步骤
        if step_index in self.workflow_state.completed_steps:
            return True
        
        # 允许跳转到下一步（如果当前步骤已验证通过）
        if step_index == current + 1:
            return self._validate_current_step()
        
        # 允许跳转到已完成步骤的下一步
        max_completed = max(self.workflow_state.completed_steps + [0])
        if step_index <= max_completed + 1:
            return True
        
        return False
    
    def _validate_current_step(self) -> bool:
        """验证当前步骤是否完成"""
        step = self.workflow_state.current_step
        
        if step == 0:  # 创建数据集
            name = self.dataset_name_edit.text().strip()
            classes = self.classes_edit.toPlainText().strip()
            if not name:
                QMessageBox.warning(self, "警告", "请输入数据集名称")
                return False
            if not classes:
                QMessageBox.warning(self, "警告", "请至少定义一个类别")
                return False
            return True
        
        elif step == 1:  # 导入图像
            if len(self.temp_images) == 0:
                QMessageBox.warning(self, "警告", "请至少导入一张图像")
                return False
            return True
        
        elif step == 3:  # 数据划分
            # 验证比例是否有效（使用新的比例输入方式）
            train_ratio, val_ratio, test_ratio = self._parse_ratio()
            total_ratio = train_ratio + val_ratio + test_ratio
            if total_ratio <= 0:
                QMessageBox.warning(self, "警告", "划分比例无效，请检查比例输入")
                return False
            return True
        
        return True
    
    def _prev_step(self):
        """上一步"""
        if self.workflow_state.current_step > 0:
            self.workflow_state.current_step -= 1
            self._update_step_ui()
            
            # 初始化目标步骤
            self._init_step(self.workflow_state.current_step)
    
    def _next_step(self):
        """下一步"""
        if self._validate_current_step():
            self._mark_step_completed(self.workflow_state.current_step)
            
            if self.workflow_state.current_step < len(self.STEPS) - 1:
                self.workflow_state.current_step += 1
                self._update_step_ui()
                
                # 步骤特定初始化
                self._init_step(self.workflow_state.current_step)
    
    def _mark_step_completed(self, step_index: int):
        """标记步骤为已完成"""
        if step_index not in self.workflow_state.completed_steps:
            self.workflow_state.completed_steps.append(step_index)
            self.workflow_state.completed_steps.sort()
    
    def _init_step(self, step_index: int):
        """初始化步骤"""
        if step_index == 2:  # 图像标注步骤
            self._init_annotation_step()
        elif step_index == 3:  # 标注检查步骤
            self._init_check_step()
        elif step_index == 4:  # 数据划分步骤
            self._init_split_step()
        elif step_index == 5:  # 生成数据集步骤
            self._init_generate_step()
        elif step_index == 6:  # 完成步骤
            self._init_complete_step()

    def _init_check_step(self):
        """初始化标注检查步骤 - 自动刷新数据"""
        self.logger.info("初始化标注检查步骤，自动刷新数据...")
        if self.temp_images and hasattr(self, 'check_class_list'):
            # 加载标注检查数据
            self._load_annotation_check_data()
            self.logger.info(f"标注检查数据已刷新: {len(self.temp_images)} 张图像")
    
    def _init_annotation_step(self):
        """初始化标注步骤"""
        # 优先从 temp_images 获取，如果没有则从 workflow_state 获取
        images_to_load = self.temp_images if self.temp_images else self.workflow_state.image_paths
        
        self.logger.info(f"初始化标注步骤，temp_images: {len(self.temp_images)}, workflow_state: {len(self.workflow_state.image_paths)}")
        self.logger.info(f"实际加载图像数量: {len(images_to_load)}")
        
        # 加载类别
        classes_text = self.classes_edit.toPlainText().strip()
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
        self.workflow_class_combo.clear()
        if classes:
            self.workflow_class_combo.addItems(classes)
            self.logger.info(f"加载了 {len(classes)} 个类别")
            # 设置图像查看器的类别名称
            self.workflow_image_viewer.set_class_names(classes)
            # 设置默认类别为第一个
            self.workflow_image_viewer.set_current_class_id(0)
        else:
            self.logger.warning("未定义任何类别")
        
        # 连接图像查看器的信号
        self.workflow_image_viewer.annotation_created.connect(self._on_annotation_created)
        self.workflow_image_viewer.annotation_deleted.connect(self._on_annotation_deleted)
        self.workflow_image_viewer.scale_changed.connect(self._on_zoom_changed)
        
        # 加载图像列表
        self.workflow_image_list.clear()
        if images_to_load:
            for img_path in images_to_load:
                self.workflow_image_list.addItem(os.path.basename(img_path))
            self.logger.info(f"图像列表已加载: {len(images_to_load)} 张图像")
            
            # 选中并加载第一张图像
            self.workflow_image_list.setCurrentRow(0)
            first_item = self.workflow_image_list.item(0)
            if first_item:
                self._on_workflow_image_selected(first_item)
        else:
            self.logger.warning("没有可用的图像")
            # 显示提示
            QMessageBox.warning(self, "警告", "没有可用的图像，请返回上一步导入图像。")
        
        self._update_annotation_stats()
    
    def _on_annotation_created(self, annotation: dict):
        """标注创建回调"""
        self._update_annotation_list()
    
    def _on_annotation_deleted(self, idx: int):
        """标注删除回调"""
        self._update_annotation_list()
    
    def _init_split_step(self):
        """初始化划分步骤"""
        # 使用统一的方法获取图像数量
        total = self._get_total_images_for_split()
        self.split_total_label.setText(f"总图像数: {total}")
        self._update_split_display()
    
    def _init_generate_step(self):
        """初始化生成步骤"""
        # 使用统一的方法获取图像数量
        images = self._get_total_images_for_split()

        name = self.dataset_name_edit.text().strip()
        classes = len([c for c in self.classes_edit.toPlainText().split('\n') if c.strip()])

        # 获取划分比例
        train_ratio, val_ratio, test_ratio = self._get_split_ratios()
        split = f"训练:{train_ratio*100:.0f}% 验证:{val_ratio*100:.0f}% 测试:{test_ratio*100:.0f}%"

        self.summary_name.setText(name)
        self.summary_classes.setText(str(classes))
        self.summary_images.setText(str(images))
        self.summary_split.setText(split)
    
    def _init_complete_step(self):
        """初始化完成步骤"""
        if self.current_dataset:
            self.complete_name.setText(self.current_dataset.name)
            self.complete_path.setText(str(self.current_dataset.path))
            stats = f"类别: {self.current_dataset.num_classes} | 图像: {self.current_dataset.num_images}"
            self.complete_stats.setText(stats)
    
    def _update_step_ui(self):
        """更新步骤UI - 统一步骤按钮状态样式"""
        current = self.workflow_state.current_step

        # 更新内容显示
        self.content_stack.setCurrentIndex(current)

        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 调试日志
        self.logger.debug(f"_update_step_ui: current={current}, completed_steps={self.workflow_state.completed_steps}")

        for i, btn in enumerate(self.step_buttons):
            btn.setChecked(i == current)

            # 判断按钮状态
            is_completed = i in self.workflow_state.completed_steps
            is_current = (i == current)
            is_next = (i == current + 1)
            is_future = (i > current + 1)

            # 调试日志
            if i <= current + 2:
                self.logger.debug(f"  Step {i}: is_completed={is_completed}, is_current={is_current}, is_next={is_next}")

            # 设置可点击状态：已完成、当前、下一个可点击，后续不可点击
            can_access = is_completed or is_current or is_next
            btn.setEnabled(can_access)
            
            # 强制更新按钮状态（确保样式正确应用）
            btn.update()
            
            # 调试日志
            if i <= 3:
                self.logger.info(f"[STEP UI] Step {i}: enabled={btn.isEnabled()}, can_access={can_access}, is_completed={is_completed}")

            # 根据状态应用不同的样式
            self.logger.debug(f"  Step {i}: applying style - is_current={is_current}, is_completed={is_completed}")
            
            if is_current:
                # 当前选中步骤 - 浅蓝色背景
                btn.setStyleSheet(f"""
                    QPushButton {{
                        border: 2px solid #5c9bd6;
                        border-radius: 6px;
                        background-color: #5c9bd6;
                        color: white;
                        padding: 0 12px;
                        font-size: 12px;
                        font-weight: bold;
                    }}
                    QPushButton:hover {{
                        background-color: #6aa8e0;
                    }}
                """)
            elif is_completed:
                # 之前的流程（已完成）- 绿色背景
                btn.setStyleSheet("""
                    QPushButton {
                        border: 2px solid #4caf50;
                        border-radius: 6px;
                        background-color: #4caf50;
                        color: white;
                        padding: 0 12px;
                        font-size: 12px;
                    }
                    QPushButton:hover {
                        background-color: #5cb85c;
                    }
                """)
            elif is_next:
                # 下一个流程（可点击）- 无颜色背景，但可点击
                btn.setStyleSheet(f"""
                    QPushButton {{
                        border: 2px solid {colors['border']};
                        border-radius: 6px;
                        background-color: {colors['surface']};
                        color: {colors['text_primary']};
                        padding: 0 12px;
                        font-size: 12px;
                    }}
                    QPushButton:hover {{
                        background-color: {colors['card']};
                        border-color: {colors['primary']};
                    }}
                """)
            else:
                # 再后续（不可点击）- 无颜色背景，不可点击
                btn.setStyleSheet(f"""
                    QPushButton {{
                        border: 2px solid {colors['border']};
                        border-radius: 6px;
                        background-color: {colors['background']};
                        color: {colors['text_secondary']};
                        padding: 0 12px;
                        font-size: 12px;
                    }}
                    QPushButton:disabled {{
                        background-color: {colors['background']};
                        color: {colors['text_secondary']};
                    }}
                """)

        # 更新步骤指示器
        self.step_indicator.setText(f"步骤 {current + 1}/{len(self.STEPS)}")
    
    # ==================== 状态持久化 ====================
    
    def _update_workflow_state_from_ui(self):
        """从UI更新工作流程状态"""
        # 更新数据集信息
        self.workflow_state.dataset_name = self.dataset_name_edit.text()
        self.workflow_state.dataset_desc = self.dataset_desc_edit.toPlainText()

        # 更新类别信息
        classes_text = self.classes_edit.toPlainText().strip()
        if classes_text:
            self.workflow_state.classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
        else:
            self.workflow_state.classes = []

        # 更新图像路径
        self.workflow_state.image_paths = self.temp_images.copy()

        # 更新导入路径
        self.workflow_state.import_path = self.import_path_edit.text()

        # 更新划分比例
        train_ratio, val_ratio, test_ratio = self._get_split_ratios()
        self.workflow_state.split_ratios = {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio
        }

        # 更新时间戳
        self.workflow_state.updated_at = datetime.now().isoformat()

    def _save_workflow_state(self):
        """保存工作流程状态"""
        try:
            # 先从UI更新状态
            self._update_workflow_state_from_ui()

            state_file = Path(self.config.data_dir) / "workflow_state.json"
            with open(state_file, 'w', encoding='utf-8') as f:
                json.dump(self.workflow_state.to_dict(), f, indent=2)
            QMessageBox.information(self, "成功", "工作流程进度已保存")
        except Exception as e:
            self.logger.error(f"保存工作流程状态失败: {e}")
            QMessageBox.warning(self, "警告", f"保存失败: {str(e)}")
    
    def _load_workflow_state(self):
        """加载工作流程状态"""
        try:
            state_file = Path(self.config.data_dir) / "workflow_state.json"
            if state_file.exists():
                with open(state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.workflow_state = WorkflowState.from_dict(data)
                    self._restore_workflow_state()
                    QMessageBox.information(self, "成功", "工作流程进度已加载")
            else:
                QMessageBox.information(self, "提示", "没有找到保存的工作流程")
        except Exception as e:
            self.logger.error(f"加载工作流程状态失败: {e}")
            QMessageBox.warning(self, "错误", f"加载工作流程失败: {str(e)}")
    
    def _auto_load_workflow(self):
        """自动加载工作流程（启动时使用，不显示提示）"""
        try:
            state_file = Path(self.config.data_dir) / "workflow_state.json"
            if state_file.exists():
                with open(state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.workflow_state = WorkflowState.from_dict(data)
                    self._restore_workflow_state()
                    self.logger.info("自动加载工作流程成功")
        except Exception as e:
            self.logger.warning(f"自动加载工作流程失败: {e}")
    
    def on_widget_shown(self):
        """当流程界面被显示时调用"""
        # 如果刚从管理器加载了数据集，跳过自动加载
        if hasattr(self, '_loaded_from_manager') and self._loaded_from_manager:
            self._loaded_from_manager = False
            self.logger.info("刚从管理器加载数据集，跳过自动加载工作流程")
            return
            
        if hasattr(self, '_pending_auto_load') and self._pending_auto_load:
            self._pending_auto_load = False
            # 检查是否有保存的工作流程
            state_file = Path(self.config.data_dir) / "workflow_state.json"
            if state_file.exists():
                reply = QMessageBox.question(
                    self, "恢复工作流程",
                    "检测到上次未完成的工作流程，是否恢复？",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes
                )
                if reply == QMessageBox.Yes:
                    self._load_workflow_state()
    
    def _restore_workflow_state(self):
        """恢复工作流程状态 - 确保三个区域（数据准备、导入图像、标注界面）完全同步"""
        self.logger.info("开始恢复工作流程状态")

        # ==================== 恢复步骤1: 创建数据集（数据准备区域）====================
        if self.workflow_state.dataset_name:
            self.dataset_name_edit.setText(self.workflow_state.dataset_name)
            self.logger.info(f"恢复数据集名称: {self.workflow_state.dataset_name}")

        if self.workflow_state.dataset_desc:
            self.dataset_desc_edit.setText(self.workflow_state.dataset_desc)
            self.logger.info(f"恢复数据集描述")

        # 恢复类别（优先使用保存的类别，如果没有则尝试从数据集加载）
        if self.workflow_state.classes:
            self.classes_edit.setText('\n'.join(self.workflow_state.classes))
            self.temp_classes = self.workflow_state.classes.copy()
            self.logger.info(f"恢复类别: {len(self.workflow_state.classes)} 个")
        elif self.workflow_state.dataset_id:
            try:
                dataset = self.dataset_manager.load_dataset(self.workflow_state.dataset_id)
                if dataset:
                    self.classes_edit.setText('\n'.join(dataset.classes))
                    self.temp_classes = dataset.classes.copy()
                    self.current_dataset = dataset
                    self.logger.info(f"从数据集恢复类别: {len(dataset.classes)} 个")
            except Exception as e:
                self.logger.warning(f"恢复数据集信息失败: {e}")

        # ==================== 恢复步骤2: 导入图像（导入图像区域）====================
        if self.workflow_state.import_path:
            self.import_path_edit.setText(self.workflow_state.import_path)
            self.logger.info(f"恢复导入路径: {self.workflow_state.import_path}")

        if self.workflow_state.image_paths:
            # 验证路径是否仍然有效
            valid_paths = []
            invalid_paths = []
            for path in self.workflow_state.image_paths:
                if os.path.exists(path):
                    valid_paths.append(path)
                else:
                    invalid_paths.append(path)

            if invalid_paths:
                self.logger.warning(f"{len(invalid_paths)} 个图像路径已失效")

            self.temp_images = valid_paths
            self._refresh_imported_images_list()
            self.logger.info(f"恢复图像列表: {len(valid_paths)} 张有效图像")

        # ==================== 恢复划分比例 ====================
        if self.workflow_state.split_ratios:
            ratios = self.workflow_state.split_ratios
            train_ratio = ratios.get('train', 0.7)
            val_ratio = ratios.get('val', 0.2)
            test_ratio = ratios.get('test', 0.1)
            # 转换为比例字符串 (如 7:2:1)
            ratio_text = self._ratios_to_text(train_ratio, val_ratio, test_ratio)
            self.ratio_input.setText(ratio_text)
            self.logger.info(f"恢复划分比例: {ratios} -> {ratio_text}")

        # ==================== 恢复步骤3: 标注界面（关键修复）====================
        # 根据当前步骤和已完成步骤，初始化相应的界面
        current_step = self.workflow_state.current_step
        completed_steps = self.workflow_state.completed_steps

        # 如果已完成步骤1（创建数据集）或更后面的步骤，确保类别已同步到标注界面
        if 0 in completed_steps or current_step >= 1:
            classes_text = self.classes_edit.toPlainText().strip()
            classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
            if classes and hasattr(self, 'workflow_class_combo'):
                self.workflow_class_combo.clear()
                self.workflow_class_combo.addItems(classes)
                self.workflow_image_viewer.set_class_names(classes)
                self.workflow_image_viewer.set_current_class_id(0)
                self.logger.info(f"同步类别到标注界面: {len(classes)} 个")

        # 如果已完成步骤2（导入图像）或更后面的步骤，确保图像列表已同步到标注界面
        if 1 in completed_steps or current_step >= 2:
            if self.temp_images and hasattr(self, 'workflow_image_list'):
                # 重新初始化标注步骤，确保图像列表和第一张图像正确加载
                self._init_annotation_step()
                self.logger.info(f"同步图像列表到标注界面: {len(self.temp_images)} 张图像")

        # ==================== 恢复步骤4: 标注检查界面 ====================
        # 如果已完成步骤3（图像标注）或更后面的步骤，确保标注检查界面数据已加载
        if 2 in completed_steps or current_step >= 3:
            if self.temp_images and hasattr(self, 'check_class_list'):
                # 加载标注检查数据
                self._load_annotation_check_data()
                self.logger.info(f"同步标注检查界面数据: {len(self.temp_images)} 张图像")

        # ==================== 恢复步骤5: 数据划分界面 ====================
        # 如果已完成步骤4（数据划分）或更后面的步骤，确保划分界面数据已刷新
        if 3 in completed_steps or current_step >= 4:
            self._update_split_display()
            self.logger.info("同步数据划分界面")

        # ==================== 恢复步骤6: 生成数据集界面 ====================
        # 如果已完成步骤5（生成数据集）或更后面的步骤，确保生成界面数据已刷新
        if 4 in completed_steps or current_step >= 5:
            self._init_generate_step()
            self.logger.info("同步生成数据集界面")

        # ==================== 恢复步骤7: 完成界面 ====================
        # 如果已完成步骤6（完成）或当前步骤是完成步骤，确保完成界面数据已刷新
        if 5 in completed_steps or current_step >= 6:
            if self.workflow_state.dataset_id:
                try:
                    dataset = self.dataset_manager.load_dataset(self.workflow_state.dataset_id)
                    if dataset:
                        self.current_dataset = dataset
                        self._init_complete_step()
                        self.logger.info(f"同步完成界面: {dataset.name}")
                except Exception as e:
                    self.logger.warning(f"恢复完成界面信息失败: {e}")

        # ==================== 恢复当前步骤UI ====================
        self._update_step_ui()
        self.content_stack.setCurrentIndex(current_step)
        self.logger.info(f"恢复当前步骤: {current_step + 1}")

        self.logger.info("工作流程状态恢复完成")
    
    def _reset_workflow(self):
        """重置工作流程"""
        reply = QMessageBox.question(
            self, "确认重置",
            "确定要重置工作流程吗？所有未保存的进度将丢失。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.workflow_state = WorkflowState()
            self.temp_images = []
            self.temp_classes = []
            self.current_dataset = None
            
            # 清空UI
            self.dataset_name_edit.clear()
            self.dataset_desc_edit.clear()
            self.classes_edit.clear()
            self.import_path_edit.clear()
            self.image_list_widget.clear()
            self.image_count_label.setText("已选择: 0 张图像")
            
            # 删除状态文件
            try:
                state_file = Path(self.config.data_dir) / "workflow_state.json"
                if state_file.exists():
                    state_file.unlink()
            except:
                pass
            
            self._update_step_ui()
            QMessageBox.information(self, "成功", "工作流程已重置")
    
    def _load_annotation_check_data_async(self):
        """异步加载标注检查数据"""
        # 显示加载覆盖层
        self._show_loading_overlay("正在加载标注数据...", len(self.temp_images))
        
        # 创建工作线程
        self.loading_worker = LoadingWorker(
            self._load_annotation_check_data_worker,
            self.temp_images,
            self.classes_edit.toPlainText().strip()
        )
        self.loading_worker.progress.connect(self._on_annotation_load_progress)
        self.loading_worker.finished.connect(self._on_annotation_load_finished)
        self.loading_worker.error.connect(self._on_annotation_load_error)
        self.loading_worker.start()
    
    def _load_annotation_check_data_worker(self, images, classes_text, progress_callback=None):
        """标注检查数据加载工作线程（在后台运行）"""
        from PySide6.QtWidgets import QListWidgetItem
        from PySide6.QtGui import QColor
        
        # 处理类别
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
        if not classes:
            raise ValueError("请先定义类别")
        
        # 加载所有标注
        total_annotations = 0
        class_counts = {i: 0 for i in range(len(classes))}
        annotations_data = []
        
        for img_idx, img_path in enumerate(images):
            # 查找对应的标注文件
            label_path = self._get_label_path(img_path)
            if label_path and os.path.exists(label_path):
                annotations = self._load_annotations_from_file(label_path)
                for anno in annotations:
                    class_id = anno.get('class_id', 0)
                    if class_id < len(classes):
                        annotations_data.append({
                            'image_path': img_path,
                            'image_idx': img_idx,
                            'class_id': class_id,
                            'class_name': classes[class_id],
                            'bbox': anno.get('bbox', [0, 0, 0]),
                            'annotation': anno
                        })
                        class_counts[class_id] += 1
                        total_annotations += 1
            
            # 更新进度
            if progress_callback:
                progress_callback(img_idx + 1, f"正在处理：{img_idx + 1}/{len(images)}")
        
        return {
            'annotations': annotations_data,
            'total_annotations': total_annotations,
            'class_counts': class_counts,
            'classes': classes
        }
    
    def _on_annotation_load_progress(self, value, text):
        """处理标注加载进度"""
        if self.loading_overlay:
            self.loading_overlay.set_text(text)
            self.loading_overlay.set_progress_value(value)
    
    def _on_annotation_load_finished(self, result):
        """处理标注加载完成"""
        # 隐藏加载覆盖层
        self._hide_loading_overlay()
        
        try:
            # 清空现有数据
            self.check_annotations_data.clear()
            self.check_class_list.clear()
            
            # 填充数据
            self.check_annotations_data.extend(result['annotations'])
            
            classes = result['classes']
            total_annotations = result['total_annotations']
            class_counts = result['class_counts']
            
            # 添加"全部"选项
            all_item = QListWidgetItem(f"📁 全部类别 ({total_annotations})")
            all_item.setData(Qt.UserRole, -1)
            self.check_class_list.addItem(all_item)
            
            # 添加各类别
            for i, class_name in enumerate(classes):
                color = self._get_color_for_class(i)
                count = class_counts.get(i, 0)
                item = QListWidgetItem(f"● {class_name} ({count})")
                item.setForeground(QColor(color[0], color[1], color[2]))
                item.setData(Qt.UserRole, i)
                self.check_class_list.addItem(item)
            
            self.check_stats_label.setText(f"总计：{total_annotations} 个标注 | {len(self.temp_images)} 张图像")
            
            # 默认选中"全部"
            self.check_class_list.setCurrentRow(0)
            self._on_check_class_selected()
            
            self.logger.info(f"标注检查数据加载完成：{total_annotations} 个标注")
        except Exception as e:
            self.logger.error(f"处理标注数据失败：{e}")
            QMessageBox.warning(self, "错误", f"处理标注数据失败：{e}")
    
    def _on_annotation_load_error(self, error_msg):
        """处理标注加载错误"""
        self._hide_loading_overlay()
        self.logger.error(f"标注加载失败：{error_msg}")
        QMessageBox.warning(self, "错误", f"加载标注数据失败：{error_msg}")
    
    def _show_loading_overlay(self, text: str = "加载中...", max_value: int = 0):
        """显示加载覆盖层"""
        if not self.loading_overlay:
            # 创建覆盖层（以 check_content 为父窗口，如果没有则使用自身）
            parent_widget = self.findChild(QWidget, "check_content")
            if not parent_widget:
                parent_widget = self
            self.loading_overlay = LoadingOverlay(parent_widget)
        
        self.loading_overlay.set_text(text)
        if max_value > 0:
            self.loading_overlay.set_progress_mode(True, max_value)
        else:
            self.loading_overlay.set_progress_mode(False)
        
        self.loading_overlay.show()
        self.loading_overlay.raise_()
    
    def _hide_loading_overlay(self):
        """隐藏加载覆盖层"""
        if self.loading_overlay:
            self.loading_overlay.hide()
    
    def _generate_dataset_async(self, name: str, classes: List[str]):
        """异步生成数据集"""
        # 准备工作线程的参数
        desc = self.dataset_desc_edit.toPlainText().strip()
        train_ratio, val_ratio, test_ratio = self._get_split_ratios()

        # 更新 workflow_state 中的划分比例（确保保存时使用的是当前设置的比例）
        self.workflow_state.split_ratios = {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio
        }

        # 创建工作线程
        self.loading_worker = LoadingWorker(
            self._generate_dataset_worker,
            name,
            desc,
            classes,
            self.temp_images.copy(),
            train_ratio,
            val_ratio,
            test_ratio
        )
        self.loading_worker.progress.connect(self._on_generate_progress)
        self.loading_worker.finished.connect(self._on_generate_finished)
        self.loading_worker.error.connect(self._on_generate_error)
        self.loading_worker.start()
    
    def _generate_dataset_worker(self, name, desc, classes, images, train_ratio, val_ratio, test_ratio, progress_callback=None):
        """数据集生成工作线程（在后台运行）"""
        # 创建新数据集
        if progress_callback:
            progress_callback(0, "正在创建数据集...")
        
        dataset = self.dataset_manager.create_dataset(
            name=name,
            description=desc,
            classes=classes
        )
        
        # 添加图像和标注
        if progress_callback:
            progress_callback(0, "正在导入图像和标注...")
        
        for i, img_path in enumerate(images):
            # 读取对应的标注文件
            annotations = self._load_annotations_for_dataset(img_path)
            self.dataset_manager.add_image(dataset.id, img_path, annotations)
            
            # 更新进度
            if progress_callback:
                progress_callback(i + 1, f"正在处理：{i + 1}/{len(images)}")
        
        # 执行数据集划分
        if progress_callback:
            progress_callback(len(images), "正在划分数据集...")
        
        self._split_dataset_files(dataset.path, images, train_ratio, val_ratio, test_ratio, classes)
        
        # 重新加载数据集以获取最新信息
        dataset = self.dataset_manager.load_dataset(dataset.id)
        
        # 保存工作流程信息到数据集目录
        self._save_workflow_to_dataset(dataset.path)
        
        return {
            'dataset': dataset,
            'name': name,
            'classes': classes,
            'desc': desc
        }
    
    def _on_generate_progress(self, value, text):
        """处理生成进度"""
        self.generate_progress.setValue(value)
        self.generate_status.setText(text)
    
    def _on_generate_finished(self, result):
        """处理生成完成"""
        try:
            # 更新状态
            self.workflow_state.dataset_id = result['dataset'].id
            self.current_dataset = result['dataset']
            self.workflow_state.dataset_desc = result['desc']
            self.workflow_state.classes = result['classes']
            self.workflow_state.dataset_name = result['name']
            
            # 更新 UI
            self.generate_status.setText("✅ 数据集生成成功！")
            self.generate_btn.setEnabled(True)
            
            self.logger.info(f"数据集 '{result['name']}' 生成成功！")
            
            # 刷新完成界面数据
            self._init_complete_step()
            # 刷新 UI 显示
            self._update_step_ui()
            
            # 自动跳转至完成界面
            self._go_to_step(6)  # 步骤 6 是完成界面
        except Exception as e:
            self.logger.error(f"处理生成结果失败：{e}")
            self._on_generate_error(str(e))
    
    def _on_generate_error(self, error_msg):
        """处理生成错误"""
        self.generate_btn.setEnabled(True)
        self.logger.error(f"生成数据集失败：{error_msg}")
        QMessageBox.critical(self, "错误", f"生成数据集失败：{error_msg}")
        self.generate_status.setText(f"❌ 生成失败：{error_msg}")
    
    def _on_theme_changed(self, theme_id: str):
        """处理主题变更 - 更新所有控件的样式以匹配新主题"""
        self.logger.info(f"[Theme] Theme changed to: {theme_id}")
        
        # 获取主题颜色
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 更新顶部导航栏背景
        top_card = self.findChild(QFrame, "workflow_header")
        if top_card:
            top_card.setStyleSheet(f"""
                #workflow_header {{
                    background-color: {colors['card']};
                    border-radius: 8px;
                    border: 1px solid {colors['border']};
                }}
            """)

        # 更新步骤指示器
        if hasattr(self, 'step_indicator'):
            self.step_indicator.setStyleSheet(f"""
                font-weight: bold;
                color: {colors['primary']};
                font-size: 12px;
                padding: 4px 10px;
                background-color: {colors['surface']};
                border-radius: 4px;
            """)

        # 更新保存和重置按钮
        if hasattr(self, 'save_workflow_btn'):
            self.save_workflow_btn.setStyleSheet(f"""
                QPushButton {{
                    border: 1px solid {colors['border']};
                    border-radius: 6px;
                    background-color: {colors['surface']};
                    color: {colors['text_primary']};
                    padding: 0 10px;
                }}
                QPushButton:hover {{
                    background-color: {colors['card']};
                    border-color: {colors['primary']};
                }}
            """)

        if hasattr(self, 'reset_btn'):
            self.reset_btn.setStyleSheet(f"""
                QPushButton {{
                    border: 1px solid {colors['border']};
                    border-radius: 6px;
                    background-color: {colors['surface']};
                    color: {colors['text_primary']};
                    padding: 0 10px;
                }}
                QPushButton:hover {{
                    background-color: {colors['card']};
                    border-color: {colors['primary']};
                }}
            """)

        # 更新加载按钮样式
        if hasattr(self, 'load_workflow_btn'):
            self.load_workflow_btn.setStyleSheet(f"""
                QPushButton {{
                    border: 1px solid {colors['border']};
                    border-radius: 6px;
                    background-color: {colors['surface']};
                    color: {colors['text_primary']};
                    padding: 0 10px;
                }}
                QPushButton:hover {{
                    background-color: {colors['card']};
                    border-color: {colors['primary']};
                }}
            """)

        # 更新左侧面板标题样式
        if hasattr(self, 'left_title'):
            self.left_title.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {colors['primary']};")

        # 更新右侧面板标题样式
        if hasattr(self, 'class_title'):
            self.class_title.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {colors['primary']};")
        if hasattr(self, 'anno_title'):
            self.anno_title.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {colors['primary']};")

        # 更新快捷键标签样式
        self._update_shortcut_labels(colors)

        # 更新统计标签样式
        if hasattr(self, 'anno_stats_label'):
            self.anno_stats_label.setStyleSheet(f"font-size: 11px; color: {colors['text_secondary']};")
        if hasattr(self, 'anno_stats_detail_label'):
            self.anno_stats_detail_label.setStyleSheet(f"font-size: 11px; color: {colors['text_secondary']};")

        # 更新缩放比例控件样式
        if hasattr(self, 'zoom_label'):
            self.zoom_label.setStyleSheet(f"""
                font-size: 11px;
                color: {colors['text_secondary']};
                padding: 5px 8px;
                background-color: {colors['card']};
                border-radius: 4px;
            """)

        # 更新鼠标坐标控件样式
        if hasattr(self, 'mouse_pos_label'):
            self.mouse_pos_label.setStyleSheet(f"""
                font-size: 11px;
                color: {colors['text_secondary']};
                padding: 5px 8px;
                background-color: {colors['card']};
                border-radius: 4px;
            """)

        # 更新图像列表样式
        self._update_workflow_image_list_style()
        # 重新更新图像列表项的视觉标识
        if hasattr(self, 'workflow_image_list'):
            self._update_annotation_stats()

        # 更新类别预设下拉框样式
        if hasattr(self, 'class_preset_combo'):
            self._update_class_preset_combo_style()

        # 更新标注检查界面样式
        if hasattr(self, 'check_class_list') or hasattr(self, 'check_scroll_area'):
            self._update_check_ui_style()

        # 更新标注检查网格项样式
        if hasattr(self, 'check_grid_widget'):
            self.logger.info(f"[Theme] Updating check grid items, count: {self.check_grid_layout.count()}")
            self._update_all_check_grid_items()
            # 强制刷新网格区域
            self.check_grid_widget.update()
            if hasattr(self, 'check_scroll_area'):
                self.check_scroll_area.update()
            self.logger.info("[Theme] Check grid items updated")

        # 更新数据划分界面样式
        if hasattr(self, 'split_result_group'):
            self._update_split_ui_style()

        # 更新完成界面样式
        if hasattr(self, 'complete_name'):
            self._update_complete_ui_style()

        # 更新绘制面板背景色
        if hasattr(self, 'workflow_image_viewer'):
            from PySide6.QtGui import QColor
            self.workflow_image_viewer.set_background_color(QColor(colors['background']))

        # 刷新UI（更新步骤按钮样式）
        self._update_step_ui()

    def _update_shortcut_labels(self, colors: dict):
        """更新快捷键标签的样式"""
        # 更新存储的快捷键标签
        if hasattr(self, 'shortcut_labels'):
            for key_label, desc_label in self.shortcut_labels:
                key_label.setStyleSheet(f"color: {colors['primary']}; font-size: 11px;")
                desc_label.setStyleSheet(f"color: {colors['text_secondary']}; font-size: 11px;")

    # ==================== 数据集管理功能 ====================

    def _open_dataset_manager(self):
        """打开数据集管理器"""
        from gui.dialogs import DatasetManagerDialog

        dialog = DatasetManagerDialog(self.config, parent=self)
        dialog.dataset_loaded.connect(self._on_dataset_loaded_from_manager)
        dialog.exec()

    def _on_dataset_loaded_from_manager(self, dataset_id: str):
        """从管理器加载数据集 - 复原完整工作流程"""
        try:
            # 设置标志，防止 on_widget_shown 自动加载工作流程
            self._loaded_from_manager = True
            
            # 重新加载数据集列表以确保同步
            self.dataset_manager._load_existing_datasets()

            dataset = self.dataset_manager.load_dataset(dataset_id)
            self.current_dataset = dataset

            # 尝试加载工作流程信息
            workflow_info = self._load_workflow_from_dataset(dataset.path)

            if workflow_info:
                # 从 workflow_info.json 恢复完整工作流程
                self.logger.info(f"从 workflow_info.json 恢复工作流程: {dataset.name}")

                # 恢复工作流程状态
                # 注意：如果 workflow_info 中的值为空，使用数据集中的信息作为后备
                self.workflow_state.dataset_id = dataset_id
                self.workflow_state.dataset_name = workflow_info.get("dataset_name") or dataset.name
                self.workflow_state.dataset_desc = workflow_info.get("dataset_desc") or dataset.description or ""
                self.workflow_state.classes = workflow_info.get("classes") or dataset.classes or []
                self.workflow_state.image_paths = workflow_info.get("image_paths") or []
                self.workflow_state.import_path = workflow_info.get("import_path") or ""
                self.workflow_state.split_ratios = workflow_info.get("split_ratios") or {"train": 0.7, "val": 0.2, "test": 0.1}
                self.workflow_state.completed_steps = workflow_info.get("completed_steps") or [0, 1, 2, 3, 4, 5]  # 默认所有步骤已完成
                self.workflow_state.current_step = workflow_info.get("current_step", 6)  # 默认完成界面

                # 恢复临时数据
                self.temp_images = self.workflow_state.image_paths.copy()
                self.temp_classes = self.workflow_state.classes.copy()

                # 更新UI
                self.logger.info(f"更新UI - 名称: {self.workflow_state.dataset_name}")
                self.logger.info(f"更新UI - 描述: {self.workflow_state.dataset_desc}")
                self.logger.info(f"更新UI - 类别: {self.workflow_state.classes}")
                self.dataset_name_edit.setText(self.workflow_state.dataset_name)
                self.dataset_desc_edit.setText(self.workflow_state.dataset_desc)
                self.classes_edit.setPlainText('\n'.join(self.workflow_state.classes))

                # 恢复图像列表
                if self.temp_images:
                    self._refresh_imported_images_list()

                # 恢复比例显示
                if self.workflow_state.split_ratios:
                    ratio_text = self._ratios_to_text(
                        self.workflow_state.split_ratios.get("train", 0.7),
                        self.workflow_state.split_ratios.get("val", 0.2),
                        self.workflow_state.split_ratios.get("test", 0.1)
                    )
                    self.ratio_input.setText(ratio_text)

                # 标记所有步骤为已完成（因为数据集已生成）
                for step in range(6):  # 0-5 步骤
                    self._mark_step_completed(step)

                # 切换到完成界面
                self._go_to_step(6)

                QMessageBox.information(
                    self,
                    "成功",
                    f"已加载数据集并复原工作流程: {dataset.name}\n"
                    f"类别数: {len(self.workflow_state.classes)}\n"
                    f"图像数: {len(self.temp_images)}\n"
                    f"划分比例: {ratio_text}"
                )
            else:
                # 没有 workflow_info.json，使用原有逻辑
                self.logger.info(f"未找到 workflow_info.json，使用基本加载: {dataset.name}")

                self.workflow_state.dataset_id = dataset_id
                self.workflow_state.dataset_name = dataset.name
                self.workflow_state.image_paths = []
                self.temp_images = []

                # 更新UI
                self.dataset_name_edit.setText(dataset.name)
                self.dataset_desc_edit.setText(dataset.description or "")
                self.classes_edit.setPlainText('\n'.join(dataset.classes))

                # 标记步骤0（创建数据集）为已完成
                self._mark_step_completed(0)

                # 切换到导入步骤
                self._go_to_step(1)

                QMessageBox.information(
                    self,
                    "成功",
                    f"已加载数据集: {dataset.name}\n"
                    f"类别数: {len(dataset.classes)}\n"
                    f"图像数: {dataset.num_images}\n\n"
                    f"提示：此数据集没有保存工作流程信息，\n"
                    f"请重新导入图像并配置划分比例。"
                )
        except Exception as e:
            self.logger.error(f"加载数据集失败: {e}")
            QMessageBox.critical(self, "错误", f"加载数据集失败: {str(e)}")

    def _load_workflow_from_dataset(self, dataset_path: str) -> Optional[Dict]:
        """从数据集目录加载工作流程信息"""
        try:
            workflow_file = Path(dataset_path) / "workflow_info.json"
            if workflow_file.exists():
                with open(workflow_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            self.logger.warning(f"加载工作流程信息失败: {e}")
        return None

    def _open_class_manager(self):
        """打开类别管理器"""
        from gui.dialogs import ClassManagerDialog

        # 获取当前类别
        current_text = self.classes_edit.toPlainText().strip()
        current_classes = [c.strip() for c in current_text.split('\n') if c.strip()]

        dialog = ClassManagerDialog(classes=current_classes, parent=self)
        if dialog.exec() == QDialog.Accepted:
            new_classes = dialog.get_classes()
            self.classes_edit.setPlainText('\n'.join(new_classes))

    def _import_classes(self):
        """导入类别标签文件"""
        from gui.dialogs import ClassManagerDialog

        dialog = ClassManagerDialog(classes=[], parent=self)
        # 直接调用导入功能
        dialog._import_classes()
        if dialog.classes:
            current_text = self.classes_edit.toPlainText().strip()
            current_classes = [c.strip() for c in current_text.split('\n') if c.strip()]

            # 合并类别
            for cls in dialog.classes:
                if cls not in current_classes:
                    current_classes.append(cls)

            self.classes_edit.setPlainText('\n'.join(current_classes))

    def _export_classes(self):
        """导出类别标签文件"""
        from gui.dialogs import ClassManagerDialog

        current_text = self.classes_edit.toPlainText().strip()
        current_classes = [c.strip() for c in current_text.split('\n') if c.strip()]

        if not current_classes:
            QMessageBox.warning(self, "提示", "当前没有类别可导出")
            return

        dialog = ClassManagerDialog(classes=current_classes, parent=self)
        dialog._export_classes()

    def _preview_image_in_list(self, item):
        """预览图像列表中的图像"""
        from gui.dialogs import ImagePreviewDialog

        image_path = item.data(Qt.UserRole)
        if image_path and Path(image_path).exists():
            dialog = ImagePreviewDialog(image_path, parent=self)
            dialog.exec()

    def _open_preprocessing(self):
        """打开图像预处理对话框"""
        from gui.dialogs import ImagePreprocessingDialog

        if not self.temp_images:
            QMessageBox.warning(self, "提示", "请先导入图像")
            return

        # 获取数据集路径
        dataset_path = None
        if self.current_dataset:
            dataset_path = self.current_dataset.path
        elif self.workflow_state.dataset_id:
            # 尝试从数据集管理器获取路径
            try:
                dataset = self.dataset_manager.load_dataset(self.workflow_state.dataset_id)
                dataset_path = dataset.path
            except:
                pass

        dialog = ImagePreprocessingDialog(
            image_paths=self.temp_images,
            dataset_path=dataset_path,
            parent=self
        )
        dialog.processing_completed.connect(self._on_preprocessing_completed)
        dialog.load_processed_images.connect(self._on_load_processed_images)
        dialog.exec()

    def _on_preprocessing_completed(self, output_dir: str):
        """预处理完成"""
        reply = QMessageBox.question(
            self,
            "预处理完成",
            f"图像已处理并保存到:\n{output_dir}\n\n"
            "是否使用处理后的图像替换当前图像？",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 更新图像列表
            processed_images = [str(p) for p in Path(output_dir).glob("*")
                              if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp']]
            self.temp_images = processed_images
            self._refresh_imported_images_list()

    def _on_load_processed_images(self, output_dir: str):
        """从预处理对话框加载处理后的图像"""
        # 获取处理后的图像文件
        processed_images = [str(p) for p in Path(output_dir).glob("*")
                          if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp']]
        
        if not processed_images:
            QMessageBox.warning(self, "提示", f"未在目录中找到图像文件:\n{output_dir}")
            return
        
        # 更新图像列表
        self.temp_images = processed_images
        self._refresh_imported_images_list()
        
        # 更新导入路径显示
        self.import_path_edit.setText(output_dir)
        
        # 显示成功消息
        QMessageBox.information(
            self, "图像已加载",
            f"成功加载 {len(processed_images)} 张处理后的图像\n来源: {output_dir}"
        )
        
        # 更新工作流状态
        self.workflow_state.image_paths = processed_images.copy()
        self._update_workflow_state()

    def _clear_imported_images(self):
        """清空导入的图像列表"""
        if not self.temp_images:
            return

        reply = QMessageBox.question(
            self,
            "确认清空",
            f"确定要清空已选择的 {len(self.temp_images)} 张图像吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.temp_images.clear()
            self._refresh_imported_images_list()
            self.image_count_label.setText("已选择: 0 张图像")
            self.import_path_edit.clear()
            self.workflow_state.image_paths = []
