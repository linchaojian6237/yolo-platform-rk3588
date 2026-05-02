# -*- coding: utf-8 -*-
"""
数据集管理组件 - 重构版
与 DatasetManagerDialog 保持一致的界面和功能
支持主题动态切换
"""

import os
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QLineEdit, QTextEdit,
    QMessageBox, QFileDialog, QGroupBox, QFormLayout,
    QSplitter, QTableWidget, QTableWidgetItem, QHeaderView,
    QMenu, QFrame, QGridLayout, QComboBox,
    QDialogButtonBox, QCheckBox, QProgressBar, QTabWidget,
    QScrollArea, QDialog
)
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QFont, QIcon, QAction

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager
from data.dataset_manager import DatasetManager, DatasetInfo


class DatasetWidget(QWidget):
    """数据集管理组件 - 重构版"""
    
    dataset_selected = Signal(str)  # 数据集ID
    
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)
        self.dataset_manager = DatasetManager()
        
        self._setup_ui()
        self._connect_theme_signals()
        self._refresh_dataset_list()
    
    def _setup_ui(self):
        """设置UI - 与 DatasetManagerDialog 保持一致"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("📁 数据集管理")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)
        
        # 副标题
        self.subtitle_label = QLabel("管理您的数据集：创建新数据集、查看已有数据集或删除不需要的数据集")
        layout.addWidget(self.subtitle_label)
        
        layout.addSpacing(10)
        
        # 主分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧：数据集列表
        left_panel = self._create_left_panel()
        splitter.addWidget(left_panel)
        
        # 右侧：详情和操作
        right_panel = self._create_right_panel()
        splitter.addWidget(right_panel)
        
        splitter.setSizes([400, 600])
        layout.addWidget(splitter, stretch=1)
    
    def _create_left_panel(self) -> QWidget:
        """创建左侧面板 - 与 DatasetManagerDialog 保持一致"""
        panel = QFrame()
        panel.setObjectName("left_panel")
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # 工具栏
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        self.new_btn = QPushButton("➕ 新建")
        self.new_btn.setToolTip("创建新数据集")
        self.new_btn.setMinimumWidth(70)
        self.new_btn.setFixedHeight(32)
        self.new_btn.clicked.connect(self._create_new_dataset)
        toolbar.addWidget(self.new_btn)

        self.import_btn = QPushButton("📥 导入")
        self.import_btn.setToolTip("从文件夹导入数据集")
        self.import_btn.setMinimumWidth(70)
        self.import_btn.setFixedHeight(32)
        self.import_btn.clicked.connect(self._import_dataset)
        toolbar.addWidget(self.import_btn)

        self.refresh_btn = QPushButton("🔄 刷新")
        self.refresh_btn.setToolTip("刷新列表")
        self.refresh_btn.setMinimumWidth(60)
        self.refresh_btn.setFixedHeight(32)
        self.refresh_btn.clicked.connect(self._refresh_dataset_list)
        toolbar.addWidget(self.refresh_btn)

        toolbar.addStretch()
        layout.addLayout(toolbar)

        # 搜索框
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("🔍 搜索数据集...")
        self.search_edit.setFixedHeight(32)
        self.search_edit.textChanged.connect(self._filter_datasets)
        layout.addWidget(self.search_edit)

        # 数据集列表
        list_label = QLabel("📋 数据集列表")
        list_label.setObjectName("list_label")
        layout.addWidget(list_label)

        self.dataset_list = QListWidget()
        self.dataset_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.dataset_list.customContextMenuRequested.connect(self._show_context_menu)
        self.dataset_list.itemClicked.connect(self._on_dataset_selected)
        self.dataset_list.itemDoubleClicked.connect(self._on_dataset_double_clicked)
        layout.addWidget(self.dataset_list, stretch=1)

        # 统计信息
        self.stats_label = QLabel("共 0 个数据集")
        self.stats_label.setObjectName("stats_label")
        self.stats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.stats_label)

        return panel
    
    def _create_right_panel(self) -> QWidget:
        """创建右侧面板 - 与 DatasetManagerDialog 保持一致"""
        panel = QFrame()
        panel.setObjectName("right_panel")
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # 详情标题
        detail_title = QLabel("📊 数据集详情")
        detail_title.setObjectName("detail_title")
        layout.addWidget(detail_title)

        # 详情内容区域 - 使用滚动区域
        detail_scroll = QScrollArea()
        detail_scroll.setWidgetResizable(True)
        detail_scroll.setFrameShape(QFrame.NoFrame)
        detail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        detail_widget = QWidget()
        self.detail_layout = QFormLayout(detail_widget)
        self.detail_layout.setSpacing(6)
        self.detail_layout.setContentsMargins(0, 0, 0, 0)
        self.detail_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # 创建详情字段
        self.detail_name = QLabel("-")
        self.detail_name.setObjectName("detail_name")
        self.detail_name.setWordWrap(True)
        self.detail_layout.addRow("名称:", self.detail_name)

        self.detail_id = QLabel("-")
        self.detail_id.setObjectName("detail_id")
        self.detail_layout.addRow("ID:", self.detail_id)

        self.detail_desc = QLabel("-")
        self.detail_desc.setObjectName("detail_desc")
        self.detail_desc.setWordWrap(True)
        self.detail_layout.addRow("描述:", self.detail_desc)

        self.detail_format = QLabel("-")
        self.detail_format.setObjectName("detail_format")
        self.detail_layout.addRow("格式:", self.detail_format)

        self.detail_images = QLabel("-")
        self.detail_images.setObjectName("detail_images")
        self.detail_layout.addRow("图像数量:", self.detail_images)

        self.detail_classes = QLabel("-")
        self.detail_classes.setObjectName("detail_classes")
        self.detail_layout.addRow("类别数量:", self.detail_classes)

        self.detail_created = QLabel("-")
        self.detail_created.setObjectName("detail_created")
        self.detail_layout.addRow("创建时间:", self.detail_created)

        self.detail_updated = QLabel("-")
        self.detail_updated.setObjectName("detail_updated")
        self.detail_layout.addRow("更新时间:", self.detail_updated)

        self.detail_path = QLabel("-")
        self.detail_path.setObjectName("detail_path")
        self.detail_path.setWordWrap(True)
        self.detail_layout.addRow("路径:", self.detail_path)

        detail_scroll.setWidget(detail_widget)
        layout.addWidget(detail_scroll, stretch=0)

        # 类别列表
        classes_title = QLabel("🏷️ 类别列表")
        classes_title.setObjectName("classes_title")
        layout.addWidget(classes_title)

        self.classes_list = QListWidget()
        self.classes_list.setMaximumHeight(120)
        layout.addWidget(self.classes_list, stretch=0)

        # 操作按钮区域
        ops_widget = QWidget()
        ops_layout = QVBoxLayout(ops_widget)
        ops_layout.setSpacing(8)
        ops_layout.setContentsMargins(0, 0, 0, 0)

        ops_title = QLabel("⚙️ 操作")
        ops_title.setObjectName("ops_title")
        ops_layout.addWidget(ops_title)

        # 使用流式布局
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)

        self.edit_btn = QPushButton("✏️ 编辑")
        self.edit_btn.setFixedHeight(32)
        self.edit_btn.setMinimumWidth(70)
        self.edit_btn.clicked.connect(self._edit_dataset)
        self.edit_btn.setEnabled(False)
        btn_layout.addWidget(self.edit_btn)

        self.export_btn = QPushButton("📤 导出")
        self.export_btn.setFixedHeight(32)
        self.export_btn.setMinimumWidth(70)
        self.export_btn.clicked.connect(self._export_dataset)
        self.export_btn.setEnabled(False)
        btn_layout.addWidget(self.export_btn)

        self.duplicate_btn = QPushButton("📋 复制")
        self.duplicate_btn.setFixedHeight(32)
        self.duplicate_btn.setMinimumWidth(70)
        self.duplicate_btn.clicked.connect(self._duplicate_dataset)
        self.duplicate_btn.setEnabled(False)
        btn_layout.addWidget(self.duplicate_btn)

        self.delete_btn = QPushButton("🗑️ 删除")
        self.delete_btn.setFixedHeight(32)
        self.delete_btn.setMinimumWidth(70)
        self.delete_btn.setObjectName("delete_btn")
        self.delete_btn.clicked.connect(self._delete_dataset)
        self.delete_btn.setEnabled(False)
        btn_layout.addWidget(self.delete_btn)

        btn_layout.addStretch()
        ops_layout.addLayout(btn_layout)
        layout.addWidget(ops_widget)

        return panel
    
    def _connect_theme_signals(self):
        """连接主题变更信号"""
        self.theme_manager.theme_changed.connect(self._on_theme_changed)
        # 立即应用当前主题
        self._on_theme_changed()
    
    def _on_theme_changed(self):
        """主题变更处理"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        # 应用样式
        self._apply_theme(colors)
    
    def _apply_theme(self, colors: dict):
        """应用主题样式"""
        # 主样式
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {colors['background']};
                color: {colors['text_primary']};
            }}
            QLabel {{
                color: {colors['text_primary']};
            }}
            QLabel#subtitle_label {{
                color: {colors['text_secondary']};
                font-size: 12px;
            }}
            QLabel#list_label, QLabel#detail_title, QLabel#classes_title, QLabel#ops_title {{
                font-weight: bold;
                color: {colors['text_primary']};
                font-size: 12px;
            }}
            QLabel#stats_label {{
                color: {colors['text_secondary']};
                font-size: 11px;
            }}
            QLabel#detail_name {{
                font-weight: bold;
                color: {colors['primary']};
                font-size: 18px;
            }}
            QLabel#detail_id {{
                color: {colors['text_secondary']};
                font-size: 12px;
            }}
            QLabel#detail_desc, QLabel#detail_format, QLabel#detail_images, 
            QLabel#detail_classes, QLabel#detail_created, QLabel#detail_updated {{
                font-size: 14px;
                color: {colors['text_primary']};
            }}
            QLabel#detail_path {{
                color: {colors['text_secondary']};
                font-size: 12px;
            }}
            QFrame#left_panel, QFrame#right_panel {{
                background-color: {colors['surface']};
                border: 1px solid {colors['border']};
                border-radius: 8px;
            }}
            QPushButton {{
                background-color: {colors['primary']};
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {colors['primary_light']};
            }}
            QPushButton:pressed {{
                background-color: {colors['primary_dark']};
            }}
            QPushButton:disabled {{
                background-color: {colors['border']};
                color: {colors['text_disabled']};
            }}
            QPushButton#delete_btn {{
                background-color: #f44336;
            }}
            QPushButton#delete_btn:hover {{
                background-color: #d32f2f;
            }}
            QLineEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px;
            }}
            QLineEdit:focus {{
                border: 1px solid {colors['primary']};
            }}
            QListWidget {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                outline: none;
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
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
        """)
    
    def _refresh_dataset_list(self):
        """刷新数据集列表 - 与 DatasetManagerDialog 保持一致"""
        self.dataset_list.clear()
        
        datasets = self.dataset_manager.get_dataset_list()
        
        for dataset in datasets:
            item = QListWidgetItem()
            item.setText(f"{dataset.name}")
            item.setData(Qt.UserRole, dataset.id)
            
            # 设置工具提示
            tooltip = f"名称: {dataset.name}\n"
            tooltip += f"图像: {dataset.num_images} 张\n"
            tooltip += f"类别: {dataset.num_classes} 个\n"
            tooltip += f"更新: {dataset.updated_at[:10]}"
            item.setToolTip(tooltip)
            
            self.dataset_list.addItem(item)
        
        # 更新统计
        self.stats_label.setText(f"共 {len(datasets)} 个数据集")
        
        # 清空详情
        self._clear_details()
    
    def _filter_datasets(self, text: str):
        """过滤数据集列表"""
        for i in range(self.dataset_list.count()):
            item = self.dataset_list.item(i)
            item.setHidden(text.lower() not in item.text().lower())
    
    def _on_dataset_selected(self):
        """数据集被选中"""
        item = self.dataset_list.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            self._show_dataset_details(dataset)
            self._enable_operations(True)
            self.dataset_selected.emit(dataset_id)
        except Exception as e:
            self.logger.error(f"加载数据集详情失败: {e}")
            QMessageBox.warning(self, "错误", f"无法加载数据集详情: {str(e)}")
    
    def _on_dataset_double_clicked(self):
        """数据集被双击"""
        # 可以在这里添加双击打开数据集的逻辑
        pass
    
    def _show_dataset_details(self, dataset: DatasetInfo):
        """显示数据集详情"""
        self.detail_name.setText(dataset.name)
        self.detail_id.setText(dataset.id)
        self.detail_desc.setText(dataset.description or "无描述")
        self.detail_format.setText(dataset.format.upper())
        self.detail_images.setText(str(dataset.num_images))
        self.detail_classes.setText(str(dataset.num_classes))
        self.detail_created.setText(dataset.created_at[:10])
        self.detail_updated.setText(dataset.updated_at[:10])
        self.detail_path.setText(dataset.path)
        
        # 更新类别列表
        self.classes_list.clear()
        for i, cls in enumerate(dataset.classes):
            self.classes_list.addItem(f"{i}: {cls}")
    
    def _clear_details(self):
        """清空详情显示"""
        self.detail_name.setText("-")
        self.detail_id.setText("-")
        self.detail_desc.setText("-")
        self.detail_format.setText("-")
        self.detail_images.setText("-")
        self.detail_classes.setText("-")
        self.detail_created.setText("-")
        self.detail_updated.setText("-")
        self.detail_path.setText("-")
        self.classes_list.clear()
        
        self._enable_operations(False)
    
    def _enable_operations(self, enabled: bool):
        """启用/禁用操作按钮"""
        self.edit_btn.setEnabled(enabled)
        self.export_btn.setEnabled(enabled)
        self.duplicate_btn.setEnabled(enabled)
        self.delete_btn.setEnabled(enabled)
    
    def _create_new_dataset(self):
        """创建新数据集"""
        dialog = CreateDatasetDialog(self)
        if dialog.exec() == QDialog.Accepted:
            name, description, classes = dialog.get_data()
            try:
                dataset = self.dataset_manager.create_dataset(
                    name=name,
                    description=description,
                    classes=classes if classes else None
                )
                self._refresh_dataset_list()
                QMessageBox.information(self, "成功", f"数据集 '{name}' 创建成功！")
                
                # 选中新创建的数据集
                for i in range(self.dataset_list.count()):
                    item = self.dataset_list.item(i)
                    if item.data(Qt.UserRole) == dataset.id:
                        self.dataset_list.setCurrentItem(item)
                        self._on_dataset_selected()
                        break
                        
            except Exception as e:
                QMessageBox.critical(self, "错误", f"创建数据集失败: {str(e)}")
    
    def _import_dataset(self):
        """导入数据集"""
        dialog = ImportDatasetDialog(self)
        if dialog.exec() == QDialog.Accepted:
            name, source_path, format_type, auto_classes = dialog.get_data()
            try:
                # 创建新数据集
                dataset = self.dataset_manager.create_dataset(
                    name=name,
                    description=f"从 {source_path} 导入",
                    classes=[]
                )
                
                # 复制图像文件
                dataset_path = Path(dataset.path)
                images_dir = dataset_path / "images"
                labels_dir = dataset_path / "labels"
                
                source_path = Path(source_path)
                source_images = source_path / "images"
                source_labels = source_path / "labels"
                
                image_count = 0
                if source_images.exists():
                    # 复制图像
                    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.webp']
                    for ext in image_extensions:
                        for img_file in source_images.glob(ext):
                            shutil.copy2(img_file, images_dir / img_file.name)
                            image_count += 1
                    
                    # 复制标签
                    if source_labels.exists():
                        for label_file in source_labels.glob("*.txt"):
                            shutil.copy2(label_file, labels_dir / label_file.name)
                    
                    # 自动识别类别
                    classes = []
                    if auto_classes and source_labels.exists():
                        class_ids = set()
                        for label_file in source_labels.glob("*.txt"):
                            try:
                                with open(label_file, 'r', encoding='utf-8') as f:
                                    for line in f:
                                        parts = line.strip().split()
                                        if parts:
                                            class_ids.add(int(parts[0]))
                            except:
                                pass
                        classes = [f"class_{i}" for i in sorted(class_ids)]
                    
                    # 更新数据集信息
                    dataset.num_images = image_count
                    dataset.classes = classes
                    dataset.num_classes = len(classes)
                    self.dataset_manager._save_dataset_info(dataset)
                
                self._refresh_dataset_list()
                QMessageBox.information(self, "成功", f"数据集 '{name}' 导入成功！\n共导入 {image_count} 张图像")
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导入数据集失败: {str(e)}")
    
    def _edit_dataset(self):
        """编辑数据集"""
        item = self.dataset_list.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            dialog = EditDatasetDialog(dataset, self)
            if dialog.exec() == QDialog.Accepted:
                name, description, classes = dialog.get_data()
                dataset.name = name
                dataset.description = description
                dataset.classes = classes
                dataset.num_classes = len(classes)
                dataset.updated_at = datetime.now().isoformat()
                self.dataset_manager._save_dataset_info(dataset)
                self._refresh_dataset_list()
                QMessageBox.information(self, "成功", "数据集信息已更新")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"编辑数据集失败: {str(e)}")
    
    def _export_dataset(self):
        """导出数据集"""
        item = self.dataset_list.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        target_path = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not target_path:
            return
        
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            source_path = Path(dataset.path)
            target_path = Path(target_path) / dataset.name
            
            # 复制数据集
            if target_path.exists():
                shutil.rmtree(target_path)
            shutil.copytree(source_path, target_path)
            
            QMessageBox.information(self, "成功", f"数据集已导出到: {target_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
    
    def _duplicate_dataset(self):
        """复制数据集"""
        item = self.dataset_list.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            new_name = f"{dataset.name}_副本"
            
            # 创建新数据集
            new_dataset = self.dataset_manager.create_dataset(
                name=new_name,
                description=dataset.description,
                classes=dataset.classes
            )
            
            # 复制文件
            source_path = Path(dataset.path)
            target_path = Path(new_dataset.path)
            
            # 复制图像和标签
            for subdir in ["images", "labels"]:
                src = source_path / subdir
                dst = target_path / subdir
                if src.exists():
                    for f in src.iterdir():
                        if f.is_file():
                            shutil.copy2(f, dst / f.name)
            
            # 更新新数据集信息
            new_dataset.num_images = dataset.num_images
            new_dataset.num_classes = dataset.num_classes
            self.dataset_manager._save_dataset_info(new_dataset)
            
            self._refresh_dataset_list()
            QMessageBox.information(self, "成功", f"数据集已复制为 '{new_name}'")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"复制失败: {str(e)}")
    
    def _delete_dataset(self):
        """删除数据集"""
        item = self.dataset_list.currentItem()
        if not item:
            return
        
        dataset_id = item.data(Qt.UserRole)
        dataset_name = item.text()
        
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除数据集 '{dataset_name}' 吗？\n\n"
            "此操作将删除数据集及其所有相关文件。\n"
            "删除后可以在回收站中恢复。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                self.dataset_manager.delete_dataset(dataset_id, permanent=False)
                self._refresh_dataset_list()
                QMessageBox.information(self, "成功", f"数据集 '{dataset_name}' 已删除")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除失败: {str(e)}")
    
    def _show_context_menu(self, position):
        """显示右键菜单"""
        item = self.dataset_list.itemAt(position)
        if not item:
            return
        
        menu = QMenu(self)
        
        edit_action = QAction("✏️ 编辑", self)
        edit_action.triggered.connect(self._edit_dataset)
        menu.addAction(edit_action)
        
        export_action = QAction("📤 导出", self)
        export_action.triggered.connect(self._export_dataset)
        menu.addAction(export_action)
        
        duplicate_action = QAction("📋 复制", self)
        duplicate_action.triggered.connect(self._duplicate_dataset)
        menu.addAction(duplicate_action)
        
        menu.addSeparator()
        
        delete_action = QAction("🗑️ 删除", self)
        delete_action.triggered.connect(self._delete_dataset)
        menu.addAction(delete_action)
        
        menu.exec(self.dataset_list.mapToGlobal(position))


class CreateDatasetDialog(QDialog):
    """创建数据集对话框 - 与 DatasetManagerDialog 保持一致"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("创建新数据集")
        self.setMinimumWidth(500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(self)

        self._setup_ui()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title = QLabel("➕ 创建新数据集")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)
        
        # 表单
        form_layout = QFormLayout()
        form_layout.setSpacing(10)
        
        # 名称
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("输入数据集名称...")
        form_layout.addRow("名称 *:", self.name_edit)
        
        # 描述
        self.desc_edit = QTextEdit()
        self.desc_edit.setPlaceholderText("输入数据集描述（可选）...")
        self.desc_edit.setMaximumHeight(80)
        form_layout.addRow("描述:", self.desc_edit)
        
        # 类别
        self.classes_edit = QTextEdit()
        self.classes_edit.setPlaceholderText("每行输入一个类别名称，类别ID将按行号自动分配（从0开始）\n\n例如：\nperson\ncar\nbicycle")
        self.classes_edit.setMaximumHeight(150)
        form_layout.addRow("类别:", self.classes_edit)
        
        # 空类别提示
        empty_hint = QLabel("💡 提示：可以不填写类别，在后续标注流程中动态添加")
        empty_hint.setStyleSheet("color: #888888; font-size: 11px;")
        form_layout.addRow("", empty_hint)
        
        layout.addLayout(form_layout)
        
        layout.addStretch()
        
        # 按钮
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        
        # 自定义按钮文本
        ok_btn = button_box.button(QDialogButtonBox.Ok)
        ok_btn.setText("创建")
        cancel_btn = button_box.button(QDialogButtonBox.Cancel)
        cancel_btn.setText("取消")
        
        layout.addWidget(button_box)
    
    def _on_accept(self):
        """确认创建"""
        name = self.name_edit.text().strip()
        
        if not name:
            QMessageBox.warning(self, "提示", "请输入数据集名称")
            return
        
        self.accept()
    
    def get_data(self) -> tuple:
        """获取对话框数据"""
        name = self.name_edit.text().strip()
        description = self.desc_edit.toPlainText().strip()
        
        # 解析类别
        classes_text = self.classes_edit.toPlainText().strip()
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
        
        return name, description, classes


class EditDatasetDialog(QDialog):
    """编辑数据集对话框 - 与 DatasetManagerDialog 保持一致"""

    def __init__(self, dataset: DatasetInfo, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        self.setWindowTitle(f"编辑数据集 - {dataset.name}")
        self.setMinimumWidth(500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(self)

        self._setup_ui()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title = QLabel("✏️ 编辑数据集")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)
        
        # 表单
        form_layout = QFormLayout()
        form_layout.setSpacing(10)
        
        # 名称
        self.name_edit = QLineEdit()
        self.name_edit.setText(self.dataset.name)
        form_layout.addRow("名称 *:", self.name_edit)
        
        # 描述
        self.desc_edit = QTextEdit()
        self.desc_edit.setText(self.dataset.description or "")
        self.desc_edit.setMaximumHeight(80)
        form_layout.addRow("描述:", self.desc_edit)
        
        # 类别
        self.classes_edit = QTextEdit()
        self.classes_edit.setPlainText('\n'.join(self.dataset.classes))
        self.classes_edit.setPlaceholderText("每行输入一个类别名称...")
        self.classes_edit.setMaximumHeight(150)
        form_layout.addRow("类别:", self.classes_edit)
        
        layout.addLayout(form_layout)
        
        layout.addStretch()
        
        # 按钮
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        
        ok_btn = button_box.button(QDialogButtonBox.Ok)
        ok_btn.setText("保存")
        cancel_btn = button_box.button(QDialogButtonBox.Cancel)
        cancel_btn.setText("取消")
        
        layout.addWidget(button_box)
    
    def _on_accept(self):
        """确认保存"""
        name = self.name_edit.text().strip()
        
        if not name:
            QMessageBox.warning(self, "提示", "请输入数据集名称")
            return
        
        self.accept()
    
    def get_data(self) -> tuple:
        """获取对话框数据"""
        name = self.name_edit.text().strip()
        description = self.desc_edit.toPlainText().strip()
        
        # 解析类别
        classes_text = self.classes_edit.toPlainText().strip()
        classes = [c.strip() for c in classes_text.split('\n') if c.strip()]
        
        return name, description, classes


class ImportDatasetDialog(QDialog):
    """导入数据集对话框 - 与 DatasetManagerDialog 保持一致"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导入数据集")
        self.setMinimumWidth(500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(self)

        self._setup_ui()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title = QLabel("📥 导入数据集")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)
        
        # 说明
        hint = QLabel("从现有文件夹导入数据集，支持YOLO格式")
        hint.setStyleSheet("color: #888888;")
        layout.addWidget(hint)
        
        layout.addSpacing(20)
        
        # 表单
        form_layout = QFormLayout()
        form_layout.setSpacing(10)
        
        # 名称
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("输入数据集名称...")
        form_layout.addRow("名称 *:", self.name_edit)
        
        # 源路径
        path_layout = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("选择数据集文件夹...")
        self.path_edit.setReadOnly(True)
        path_layout.addWidget(self.path_edit)
        
        self.browse_btn = QPushButton("浏览...")
        self.browse_btn.clicked.connect(self._browse_folder)
        path_layout.addWidget(self.browse_btn)
        
        form_layout.addRow("源路径 *:", path_layout)
        
        # 格式
        self.format_combo = QComboBox()
        self.format_combo.addItems(["YOLO", "COCO", "VOC"])
        form_layout.addRow("格式:", self.format_combo)
        
        # 自动识别类别
        self.auto_classes_cb = QCheckBox("自动从标签文件识别类别")
        self.auto_classes_cb.setChecked(True)
        form_layout.addRow("", self.auto_classes_cb)
        
        layout.addLayout(form_layout)
        
        layout.addStretch()
        
        # 按钮
        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        
        ok_btn = button_box.button(QDialogButtonBox.Ok)
        ok_btn.setText("导入")
        cancel_btn = button_box.button(QDialogButtonBox.Cancel)
        cancel_btn.setText("取消")
        
        layout.addWidget(button_box)
    
    def _browse_folder(self):
        """浏览文件夹"""
        folder = QFileDialog.getExistingDirectory(self, "选择数据集文件夹")
        if folder:
            self.path_edit.setText(folder)
            # 自动填充名称
            if not self.name_edit.text():
                self.name_edit.setText(Path(folder).name)
    
    def _on_accept(self):
        """确认导入"""
        name = self.name_edit.text().strip()
        path = self.path_edit.text().strip()
        
        if not name:
            QMessageBox.warning(self, "提示", "请输入数据集名称")
            return
        
        if not path:
            QMessageBox.warning(self, "提示", "请选择数据集文件夹")
            return
        
        if not Path(path).exists():
            QMessageBox.warning(self, "提示", "所选文件夹不存在")
            return
        
        self.accept()
    
    def get_data(self) -> tuple:
        """获取对话框数据"""
        name = self.name_edit.text().strip()
        path = self.path_edit.text().strip()
        format_type = self.format_combo.currentText()
        auto_classes = self.auto_classes_cb.isChecked()
        
        return name, path, format_type, auto_classes
