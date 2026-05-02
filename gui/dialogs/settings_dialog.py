# -*- coding: utf-8 -*-
"""
设置对话框
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTabWidget, QWidget, QFormLayout,
    QLineEdit, QComboBox, QSpinBox, QCheckBox,
    QFileDialog, QDialogButtonBox, QGroupBox,
    QListWidget, QListWidgetItem, QStackedWidget,
    QFrame, QMessageBox
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette

from core.config import Config
from core.theme_manager import get_theme_manager
from ..resources import set_dialog_icon


class SettingsDialog(QDialog):
    """设置对话框"""
    
    # 主题变更信号
    theme_changed = Signal(str)
    
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.theme_manager = get_theme_manager(config)
        
        self.setWindowTitle("设置")
        self.setMinimumSize(700, 550)
        
        # 设置对话框图标
        set_dialog_icon(self)
        
        self._setup_ui()
        self._load_settings()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        
        # 选项卡
        tabs = QTabWidget()
        
        # 常规设置
        general_tab = self._create_general_tab()
        tabs.addTab(general_tab, "常规")
        
        # 界面设置（包含主题）
        ui_tab = self._create_ui_tab()
        tabs.addTab(ui_tab, "界面")
        
        # 主题设置（单独选项卡）
        theme_tab = self._create_theme_tab()
        tabs.addTab(theme_tab, "主题")
        
        # 训练设置
        training_tab = self._create_training_tab()
        tabs.addTab(training_tab, "训练")
        
        # 导出设置
        export_tab = self._create_export_tab()
        tabs.addTab(export_tab, "导出")
        
        layout.addWidget(tabs)
        
        # 按钮
        button_layout = QHBoxLayout()
        
        # 重置为默认按钮
        self.reset_btn = QPushButton("重置为默认")
        self.reset_btn.clicked.connect(self._reset_to_default)
        button_layout.addWidget(self.reset_btn)
        
        button_layout.addStretch()
        
        # 保存和取消按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._save_settings)
        buttons.rejected.connect(self.reject)
        button_layout.addWidget(buttons)
        
        layout.addLayout(button_layout)
    
    def _create_general_tab(self) -> QWidget:
        """创建常规设置选项卡"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(15)
        
        # 工作目录
        self.workspace_edit = QLineEdit()
        layout.addRow("工作目录:", self.workspace_edit)
        
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_workspace)
        layout.addRow("", browse_btn)
        
        # 日志级别
        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        layout.addRow("日志级别:", self.log_level_combo)
        
        # 自动保存
        self.auto_save_check = QCheckBox("启用自动保存")
        layout.addRow("", self.auto_save_check)
        
        return widget
    
    def _create_ui_tab(self) -> QWidget:
        """创建界面设置选项卡"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(15)
        
        # 语言
        self.language_combo = QComboBox()
        self.language_combo.addItems(["简体中文", "English"])
        layout.addRow("语言:", self.language_combo)
        
        # 字体大小
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 24)
        self.font_size_spin.setValue(10)
        layout.addRow("字体大小:", self.font_size_spin)
        
        # 当前主题显示（只读）
        self.current_theme_label = QLabel()
        layout.addRow("当前主题:", self.current_theme_label)
        
        # 提示信息
        hint_label = QLabel('💡 提示：在"主题"选项卡中可以切换主题')
        hint_label.setStyleSheet("color: #666; font-style: italic;")
        layout.addRow("", hint_label)
        
        return widget
    
    def _create_theme_tab(self) -> QWidget:
        """创建主题设置选项卡"""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setSpacing(20)
        
        # 左侧：主题列表
        left_panel = QGroupBox("选择主题")
        left_layout = QVBoxLayout(left_panel)
        
        self.theme_list = QListWidget()
        self.theme_list.setMaximumWidth(250)
        
        # 获取所有可用主题
        themes = self.theme_manager.get_available_themes()
        for theme_id, theme_info in themes.items():
            item = QListWidgetItem(f"{theme_info['name']}\n{theme_info['description']}")
            item.setData(Qt.UserRole, theme_id)
            self.theme_list.addItem(item)
        
        self.theme_list.currentItemChanged.connect(self._on_theme_selected)
        left_layout.addWidget(self.theme_list)
        
        # 重置按钮
        reset_theme_btn = QPushButton("重置为默认主题")
        reset_theme_btn.clicked.connect(self._reset_theme)
        left_layout.addWidget(reset_theme_btn)
        
        layout.addWidget(left_panel)
        
        # 右侧：预览区域
        right_panel = QGroupBox("主题预览")
        right_layout = QVBoxLayout(right_panel)
        
        # 预览说明
        preview_label = QLabel("选择主题后将即时预览效果")
        preview_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(preview_label)
        
        # 预览示例组件
        preview_frame = QFrame()
        preview_frame.setFrameStyle(QFrame.StyledPanel)
        preview_layout = QVBoxLayout(preview_frame)
        
        # 示例按钮
        preview_btn = QPushButton("示例按钮")
        preview_layout.addWidget(preview_btn)
        
        # 示例输入框
        preview_input = QLineEdit()
        preview_input.setPlaceholderText("示例输入框")
        preview_layout.addWidget(preview_input)
        
        # 示例下拉框
        preview_combo = QComboBox()
        preview_combo.addItems(["选项1", "选项2", "选项3"])
        preview_layout.addWidget(preview_combo)
        
        # 示例分组框
        preview_group = QGroupBox("示例分组")
        group_layout = QVBoxLayout(preview_group)
        group_layout.addWidget(QLabel("示例文本内容"))
        preview_layout.addWidget(preview_group)
        
        right_layout.addWidget(preview_frame)
        right_layout.addStretch()
        
        layout.addWidget(right_panel, 1)
        
        return widget
    
    def _create_training_tab(self) -> QWidget:
        """创建训练设置选项卡"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(15)
        
        # 默认设备
        self.device_combo = QComboBox()
        self.device_combo.addItems(["自动", "CPU", "GPU"])
        layout.addRow("默认设备:", self.device_combo)
        
        # 默认模型
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "YOLOv8n", "YOLOv8s", "YOLOv8m", "YOLOv8l", "YOLOv8x"
        ])
        layout.addRow("默认模型:", self.model_combo)
        
        # 默认批次大小
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        layout.addRow("默认批次大小:", self.batch_spin)
        
        return widget
    
    def _create_export_tab(self) -> QWidget:
        """创建导出设置选项卡"""
        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(15)
        
        # 默认格式
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems([
            "ONNX", "TensorRT", "OpenVINO", "CoreML", "TFLite"
        ])
        layout.addRow("默认导出格式:", self.export_format_combo)
        
        # 默认图像尺寸
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["320", "416", "640", "768", "1024"])
        self.imgsz_combo.setCurrentText("640")
        layout.addRow("默认图像尺寸:", self.imgsz_combo)
        
        return widget
    
    def _on_theme_selected(self, current: QListWidgetItem, previous: QListWidgetItem):
        """处理主题选择变更"""
        if current:
            theme_id = current.data(Qt.UserRole)
            
            # 即时预览主题并保存设置
            self.theme_manager.set_theme(theme_id, save=True)
            
            # 更新当前主题显示
            theme_data = self.theme_manager.get_current_theme_data()
            colors = theme_data['colors']
            self.current_theme_label.setText(theme_data['name'])
            
            # 更新设置对话框自身的样式
            self._apply_theme_to_dialog(colors)
            
            # 发射主题变更信号，通知主窗口更新样式
            self.theme_changed.emit(theme_id)
    
    def _apply_theme_to_dialog(self, colors: dict):
        """应用主题到设置对话框自身"""
        # 更新对话框背景色
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {colors['background']};
            }}
            QLabel {{
                color: {colors['text_primary']};
            }}
            QGroupBox {{
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 12px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
            QPushButton {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px 12px;
            }}
            QPushButton:hover {{
                background-color: {colors['card']};
            }}
            QLineEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px;
            }}
            QComboBox {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px;
            }}
            QListWidget {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
            }}
            QListWidget::item {{
                padding: 8px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QListWidget::item:hover {{
                background-color: {colors['hover_overlay']};
            }}
            QTabWidget::pane {{
                border: 1px solid {colors['border']};
                border-radius: 4px;
                background-color: {colors['surface']};
            }}
            QTabBar::tab {{
                background-color: {colors['surface']};
                color: {colors['text_secondary']};
                border: 1px solid {colors['border']};
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 8px 16px;
            }}
            QTabBar::tab:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QTabBar::tab:hover:!selected {{
                background-color: {colors['hover_overlay']};
            }}
        """)
        
        # 刷新对话框样式（ThemeManager 已经刷新了所有窗口，这里只需刷新对话框自身）
        self.update()
    
    def _reset_theme(self):
        """重置为默认主题"""
        self.theme_manager.reset_to_default()
        
        # 更新列表选中状态
        for i in range(self.theme_list.count()):
            item = self.theme_list.item(i)
            if item.data(Qt.UserRole) == "light":
                self.theme_list.setCurrentItem(item)
                break
        
        # 更新显示
        self.current_theme_label.setText("浅色主题")
        
        # 应用主题到对话框
        theme_data = self.theme_manager.get_current_theme_data()
        self._apply_theme_to_dialog(theme_data['colors'])
        
        # 发射主题变更信号
        self.theme_changed.emit("light")
    
    def _browse_workspace(self):
        """浏览工作目录"""
        path = QFileDialog.getExistingDirectory(self, "选择工作目录")
        if path:
            self.workspace_edit.setText(path)
    
    def _load_settings(self):
        """加载设置"""
        # 常规设置
        self.workspace_edit.setText(self.config.get("system.workspace_dir", "workspace"))
        self.log_level_combo.setCurrentText(self.config.get("system.log_level", "INFO"))
        self.auto_save_check.setChecked(self.config.get("ui.auto_save", True))
        
        # 界面设置
        current_theme = self.theme_manager.get_current_theme()
        theme_data = self.theme_manager.get_current_theme_data()
        self.current_theme_label.setText(theme_data['name'])
        
        # 设置主题列表选中状态
        for i in range(self.theme_list.count()):
            item = self.theme_list.item(i)
            if item.data(Qt.UserRole) == current_theme:
                self.theme_list.setCurrentItem(item)
                break
        
        self.language_combo.setCurrentText(
            "简体中文" if self.config.get("ui.language", "zh_CN") == "zh_CN" else "English"
        )
        self.font_size_spin.setValue(self.config.get("ui.font_size", 10))
        
        # 训练设置
        device = self.config.get("model.device", "auto")
        device_map = {"auto": "自动", "cpu": "CPU", "cuda": "GPU"}
        self.device_combo.setCurrentText(device_map.get(device, "自动"))
        
        self.model_combo.setCurrentText(self.config.get("model.default_model", "YOLOv8n").upper())
        self.batch_spin.setValue(self.config.get("training.batch_size", 16))
        
        # 导出设置
        self.export_format_combo.setCurrentText(
            self.config.get("export.default_format", "onnx").upper()
        )
        self.imgsz_combo.setCurrentText(str(self.config.get("training.image_size", 640)))
    
    def _save_settings(self):
        """保存设置"""
        # 常规设置
        self.config.set("system.workspace_dir", self.workspace_edit.text())
        self.config.set("system.log_level", self.log_level_combo.currentText())
        self.config.set("ui.auto_save", self.auto_save_check.isChecked())
        
        # 界面设置
        self.config.set("ui.language", "zh_CN" if self.language_combo.currentText() == "简体中文" else "en_US")
        self.config.set("ui.font_size", self.font_size_spin.value())
        
        # 主题设置（保存当前选中的主题）
        current_item = self.theme_list.currentItem()
        if current_item:
            theme_id = current_item.data(Qt.UserRole)
            self.config.set("ui.theme", theme_id)
        
        # 训练设置
        device_map = {"自动": "auto", "CPU": "cpu", "GPU": "cuda"}
        self.config.set("model.device", device_map.get(self.device_combo.currentText(), "auto"))
        
        self.config.set("model.default_model", self.model_combo.currentText().lower())
        self.config.set("training.batch_size", self.batch_spin.value())
        
        # 导出设置
        self.config.set("export.default_format", self.export_format_combo.currentText().lower())
        self.config.set("training.image_size", int(self.imgsz_combo.currentText()))
        
        self.accept()
    
    def _reset_to_default(self):
        """重置所有设置为默认值"""
        reply = QMessageBox.question(
            self,
            "确认重置",
            "确定要将所有设置重置为默认值吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # 重置配置
            self.config.reset_to_default()
            
            # 重置主题
            self.theme_manager.reset_to_default()
            
            # 重新加载设置
            self._load_settings()
            
            QMessageBox.information(self, "完成", "设置已重置为默认值")
