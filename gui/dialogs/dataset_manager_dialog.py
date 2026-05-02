# -*- coding: utf-8 -*-
"""
数据集管理对话框
提供数据集的创建、加载、删除、历史记录展示等功能
"""

import os
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QLineEdit, QTextEdit,
    QMessageBox, QFileDialog, QGroupBox, QFormLayout,
    QSplitter, QTableWidget, QTableWidgetItem, QHeaderView,
    QMenu, QWidget, QFrame, QGridLayout, QComboBox,
    QDialogButtonBox, QCheckBox, QProgressBar, QTabWidget,
    QScrollArea, QFileSystemModel, QTreeView
)
from PySide6.QtCore import Qt, Signal, QSize, QDir
from PySide6.QtGui import QFont, QIcon, QAction

from core.config import Config
from core.logger import Logger
from data.dataset_manager import DatasetManager, DatasetInfo
from ..resources import set_dialog_icon


class DatasetManagerDialog(QDialog):
    """数据集管理对话框"""
    
    dataset_loaded = Signal(str)  # 加载数据集信号，传递数据集ID
    
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.dataset_manager = DatasetManager()
        
        self.setWindowTitle("数据集管理")
        self.setMinimumSize(1000, 700)

        set_dialog_icon(self)
        self._setup_ui()
        self._refresh_dataset_list()
    
    def _setup_ui(self):
        """设置UI"""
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
        subtitle = QLabel("管理您的数据集：创建新数据集、加载已有数据集或删除不需要的数据集")
        subtitle.setStyleSheet("color: #888888; font-size: 12px;")
        layout.addWidget(subtitle)
        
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
        layout.addWidget(splitter)
        
        # 底部按钮
        button_layout = QHBoxLayout()
        
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.close_btn)
        
        button_layout.addStretch()
        
        self.load_btn = QPushButton("📂 加载选中数据集")
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                font-weight: bold;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #757575;
            }
        """)
        self.load_btn.clicked.connect(self._load_selected_dataset)
        self.load_btn.setEnabled(False)
        button_layout.addWidget(self.load_btn)
        
        layout.addLayout(button_layout)
    
    def _create_left_panel(self) -> QWidget:
        """创建左侧面板 - 响应式布局"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # 工具栏 - 使用更紧凑的布局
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

        # 刷新按钮 - 使用图标+文字或更大的点击区域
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
        list_label.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 12px;")
        layout.addWidget(list_label)

        self.dataset_list = QListWidget()
        self.dataset_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.dataset_list.customContextMenuRequested.connect(self._show_context_menu)
        self.dataset_list.itemClicked.connect(self._on_dataset_selected)
        self.dataset_list.itemDoubleClicked.connect(self._on_dataset_double_clicked)
        layout.addWidget(self.dataset_list, stretch=1)

        # 统计信息
        self.stats_label = QLabel("共 0 个数据集")
        self.stats_label.setStyleSheet("color: #888888; font-size: 11px;")
        self.stats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.stats_label)

        return panel
    
    def _create_right_panel(self) -> QWidget:
        """创建右侧面板 - 响应式布局"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # 详情标题
        detail_title = QLabel("📊 数据集详情")
        detail_title.setStyleSheet("font-weight: bold; font-size: 13px; color: #cccccc;")
        layout.addWidget(detail_title)

        # 详情内容区域 - 使用滚动区域以适应小窗口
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
        self.detail_name.setStyleSheet("font-weight: bold; color: #4caf50; font-size: 14px;")
        self.detail_name.setWordWrap(True)
        self.detail_layout.addRow("名称:", self.detail_name)

        self.detail_id = QLabel("-")
        self.detail_id.setStyleSheet("color: #888888; font-size: 10px;")
        self.detail_layout.addRow("ID:", self.detail_id)

        self.detail_desc = QLabel("-")
        self.detail_desc.setWordWrap(True)
        self.detail_desc.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("描述:", self.detail_desc)

        self.detail_format = QLabel("-")
        self.detail_format.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("格式:", self.detail_format)

        self.detail_images = QLabel("-")
        self.detail_images.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("图像数量:", self.detail_images)

        self.detail_classes = QLabel("-")
        self.detail_classes.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("类别数量:", self.detail_classes)

        self.detail_created = QLabel("-")
        self.detail_created.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("创建时间:", self.detail_created)

        self.detail_updated = QLabel("-")
        self.detail_updated.setStyleSheet("font-size: 11px;")
        self.detail_layout.addRow("更新时间:", self.detail_updated)

        self.detail_path = QLabel("-")
        self.detail_path.setWordWrap(True)
        self.detail_path.setStyleSheet("color: #888888; font-size: 9px;")
        self.detail_layout.addRow("路径:", self.detail_path)

        detail_scroll.setWidget(detail_widget)
        layout.addWidget(detail_scroll, stretch=0)

        # 类别列表
        classes_title = QLabel("🏷️ 类别列表")
        classes_title.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 12px;")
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
        ops_title.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 12px;")
        ops_layout.addWidget(ops_title)

        # 使用流式布局替代网格布局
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
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #d32f2f;
            }
            QPushButton:disabled {
                background-color: #757575;
            }
        """)
        self.delete_btn.clicked.connect(self._delete_dataset)
        self.delete_btn.setEnabled(False)
        btn_layout.addWidget(self.delete_btn)

        btn_layout.addStretch()
        ops_layout.addLayout(btn_layout)
        layout.addWidget(ops_widget)

        return panel
    
    def _refresh_dataset_list(self):
        """刷新数据集列表"""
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
        except Exception as e:
            self.logger.error(f"加载数据集详情失败: {e}")
            QMessageBox.warning(self, "错误", f"无法加载数据集详情: {str(e)}")
    
    def _on_dataset_double_clicked(self):
        """数据集被双击"""
        self._load_selected_dataset()
    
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
        self.load_btn.setEnabled(enabled)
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
                
                if source_images.exists():
                    # 复制图像
                    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.webp']
                    image_count = 0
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
    
    def _load_selected_dataset(self):
        """加载选中的数据集"""
        item = self.dataset_list.currentItem()
        if not item:
            QMessageBox.warning(self, "提示", "请先选择一个数据集")
            return
        
        dataset_id = item.data(Qt.UserRole)
        
        # 验证数据集完整性
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            if self._validate_dataset_integrity(dataset):
                self.dataset_loaded.emit(dataset_id)
                self.accept()
            else:
                QMessageBox.warning(self, "警告", "数据集完整性验证失败，请检查图像和标签文件")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载数据集失败: {str(e)}")
    
    def _validate_dataset_integrity(self, dataset: DatasetInfo) -> bool:
        """验证数据集完整性"""
        dataset_path = Path(dataset.path)
        
        # 检查必要目录是否存在
        images_dir = dataset_path / "images"
        labels_dir = dataset_path / "labels"
        
        if not images_dir.exists():
            return False
        
        # 检查图像文件
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")) + list(images_dir.glob("*.bmp"))
        
        # 更新数据集信息
        if len(image_files) != dataset.num_images:
            dataset.num_images = len(image_files)
            self.dataset_manager._save_dataset_info(dataset)
        
        return True
    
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
        
        load_action = QAction("📂 加载", self)
        load_action.triggered.connect(self._load_selected_dataset)
        menu.addAction(load_action)
        
        menu.addSeparator()
        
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
    """创建数据集对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("创建新数据集")
        self.setMinimumWidth(500)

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
    """编辑数据集对话框"""

    def __init__(self, dataset: DatasetInfo, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        self.setWindowTitle(f"编辑数据集 - {dataset.name}")
        self.setMinimumWidth(500)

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
    """导入数据集对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导入数据集")
        self.setMinimumWidth(500)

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


class ImagePreviewDialog(QDialog):
    """图像预览对话框 - 支持缩放和平移"""

    def __init__(self, image_path: str, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.setWindowTitle(f"图像预览 - {Path(image_path).name}")
        self.setMinimumSize(800, 600)

        set_dialog_icon(self)

        self._scale = 1.0
        self._offset = [0, 0]
        self._dragging = False
        self._last_pos = None
        
        self._setup_ui()
        self._load_image()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 工具栏
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(10, 10, 10, 10)
        
        self.zoom_in_btn = QPushButton("🔍+")
        self.zoom_in_btn.setToolTip("放大")
        self.zoom_in_btn.clicked.connect(self._zoom_in)
        toolbar.addWidget(self.zoom_in_btn)
        
        self.zoom_out_btn = QPushButton("🔍-")
        self.zoom_out_btn.setToolTip("缩小")
        self.zoom_out_btn.clicked.connect(self._zoom_out)
        toolbar.addWidget(self.zoom_out_btn)
        
        self.zoom_fit_btn = QPushButton("⟲ 适应")
        self.zoom_fit_btn.setToolTip("适应窗口")
        self.zoom_fit_btn.clicked.connect(self._zoom_fit)
        toolbar.addWidget(self.zoom_fit_btn)
        
        self.zoom_reset_btn = QPushButton("1:1")
        self.zoom_reset_btn.setToolTip("原始大小")
        self.zoom_reset_btn.clicked.connect(self._zoom_reset)
        toolbar.addWidget(self.zoom_reset_btn)
        
        toolbar.addStretch()
        
        self.info_label = QLabel("100%")
        toolbar.addWidget(self.info_label)
        
        toolbar.addSpacing(20)
        
        self.close_btn = QPushButton("✕ 关闭")
        self.close_btn.clicked.connect(self.reject)
        toolbar.addWidget(self.close_btn)
        
        layout.addLayout(toolbar)
        
        # 图像显示区域
        from PySide6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
        
        self.view = QGraphicsView()
        self.view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.view.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.view.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        
        self.scene = QGraphicsScene()
        self.view.setScene(self.scene)
        
        layout.addWidget(self.view)
        
        # 状态栏
        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(10, 5, 10, 5)
        
        self.status_label = QLabel("准备就绪")
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        
        self.size_label = QLabel("")
        status_layout.addWidget(self.size_label)
        
        layout.addLayout(status_layout)
    
    def _load_image(self):
        """加载图像"""
        from PySide6.QtGui import QPixmap, QImage
        
        try:
            self.pixmap = QPixmap(self.image_path)
            if self.pixmap.isNull():
                QMessageBox.warning(self, "错误", "无法加载图像")
                return
            
            self.scene.clear()
            self.pixmap_item = self.scene.addPixmap(self.pixmap)
            self.scene.setSceneRect(self.pixmap.rect())
            
            self._zoom_fit()
            
            # 更新状态栏
            self.size_label.setText(f"{self.pixmap.width()} x {self.pixmap.height()}")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载图像失败: {str(e)}")
    
    def _zoom_in(self):
        """放大"""
        self.view.scale(1.25, 1.25)
        self._update_zoom_info()
    
    def _zoom_out(self):
        """缩小"""
        self.view.scale(0.8, 0.8)
        self._update_zoom_info()
    
    def _zoom_fit(self):
        """适应窗口"""
        self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
        self._update_zoom_info()
    
    def _zoom_reset(self):
        """原始大小"""
        self.view.resetTransform()
        self._update_zoom_info()
    
    def _update_zoom_info(self):
        """更新缩放信息"""
        transform = self.view.transform()
        scale = transform.m11() * 100
        self.info_label.setText(f"{scale:.0f}%")
    
    def wheelEvent(self, event):
        """鼠标滚轮缩放"""
        delta = event.angleDelta().y()
        if delta > 0:
            self._zoom_in()
        else:
            self._zoom_out()


from PySide6.QtGui import QPainter
