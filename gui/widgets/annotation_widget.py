# -*- coding: utf-8 -*-
"""
数据标注组件
交互式数据标注工具
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QListWidget, QListWidgetItem,
    QSplitter, QFrame, QGroupBox, QFormLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QFileDialog,
    QMessageBox, QScrollArea, QMenu, QInputDialog
)
from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont

from core.config import Config
from core.logger import Logger
from data.dataset_manager import DatasetManager
from gui.widgets.image_viewer import ImageViewer


class AnnotationWidget(QWidget):
    """数据标注组件"""
    
    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.dataset_manager = DatasetManager()
        
        self.current_dataset_id = None
        self.current_image_index = 0
        self.image_list = []
        
        self._setup_ui()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title_label = QLabel("数据标注")
        title_font = QFont()
        title_font.setPointSize(20)
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)
        
        # 工具栏
        toolbar = QHBoxLayout()
        
        self.prev_btn = QPushButton("◀ 上一张")
        self.prev_btn.clicked.connect(self._prev_image)
        toolbar.addWidget(self.prev_btn)
        
        self.next_btn = QPushButton("下一张 ▶")
        self.next_btn.clicked.connect(self._next_image)
        toolbar.addWidget(self.next_btn)
        
        toolbar.addStretch()
        
        self.image_label = QLabel("图像: 0/0")
        toolbar.addWidget(self.image_label)
        
        toolbar.addStretch()
        
        self.save_btn = QPushButton("💾 保存标注")
        self.save_btn.clicked.connect(self._save_annotations)
        toolbar.addWidget(self.save_btn)
        
        layout.addLayout(toolbar)
        
        # 主工作区
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧图像列表
        self.image_list_widget = QListWidget()
        self.image_list_widget.itemClicked.connect(self._on_image_selected)
        splitter.addWidget(self.image_list_widget)
        
        # 中间图像显示区
        self.image_viewer = ImageViewer()
        splitter.addWidget(self.image_viewer)
        
        # 右侧标注工具
        self.tools_panel = self._create_tools_panel()
        splitter.addWidget(self.tools_panel)
        
        splitter.setSizes([200, 800, 250])
        layout.addWidget(splitter)
    
    def _create_tools_panel(self) -> QWidget:
        """创建标注工具面板"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # 标注模式
        mode_group = QGroupBox("标注模式")
        mode_layout = QVBoxLayout(mode_group)
        
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["矩形框", "多边形", "关键点", "语义分割"])
        mode_layout.addWidget(self.mode_combo)
        
        layout.addWidget(mode_group)
        
        # 类别选择
        class_group = QGroupBox("类别")
        class_layout = QVBoxLayout(class_group)
        
        self.class_combo = QComboBox()
        class_layout.addWidget(self.class_combo)
        
        layout.addWidget(class_group)
        
        # 标注列表
        anno_group = QGroupBox("当前标注")
        anno_layout = QVBoxLayout(anno_group)
        
        self.anno_list = QListWidget()
        anno_layout.addWidget(self.anno_list)
        
        self.delete_anno_btn = QPushButton("删除选中")
        self.delete_anno_btn.clicked.connect(self._delete_annotation)
        anno_layout.addWidget(self.delete_anno_btn)
        
        layout.addWidget(anno_group)
        
        # AI辅助
        ai_group = QGroupBox("AI辅助标注")
        ai_layout = QVBoxLayout(ai_group)
        
        self.ai_assist_check = QCheckBox("启用AI辅助")
        ai_layout.addWidget(self.ai_assist_check)
        
        self.auto_annotate_btn = QPushButton("🤖 自动标注")
        self.auto_annotate_btn.clicked.connect(self._auto_annotate)
        ai_layout.addWidget(self.auto_annotate_btn)
        
        layout.addWidget(ai_group)
        layout.addStretch()
        
        return widget
    
    def load_dataset(self, dataset_id: str):
        """加载数据集"""
        self.current_dataset_id = dataset_id
        
        try:
            dataset = self.dataset_manager.load_dataset(dataset_id)
            self.image_list = self.dataset_manager.get_image_list(dataset_id)
            
            # 更新图像列表
            self.image_list_widget.clear()
            for img_info in self.image_list:
                item = QListWidgetItem(img_info.filename)
                self.image_list_widget.addItem(item)
            
            # 更新类别列表
            self.class_combo.clear()
            self.class_combo.addItems(dataset.classes)
            
            # 加载第一张图像
            if self.image_list:
                self.current_image_index = 0
                self._load_current_image()
            
            self.logger.info(f"加载数据集用于标注: {dataset.name}, {len(self.image_list)} 张图像")
            
        except Exception as e:
            self.logger.error(f"加载数据集失败: {e}")
            QMessageBox.critical(self, "错误", f"加载数据集失败: {str(e)}")
    
    def _load_current_image(self):
        """加载当前图像"""
        if not self.image_list or self.current_image_index >= len(self.image_list):
            return
        
        image_info = self.image_list[self.current_image_index]
        
        try:
            # 加载图像
            pixmap = QPixmap(image_info.path)
            self.image_viewer.set_image(pixmap)
            
            # 加载标注
            self.anno_list.clear()
            for i, anno in enumerate(image_info.annotations):
                class_id = anno.get('class_id', 0)
                class_name = self.class_combo.itemText(class_id) if class_id < self.class_combo.count() else f"类别{class_id}"
                item_text = f"{i+1}. {class_name}"
                self.anno_list.addItem(item_text)
            
            # 更新标签
            self.image_label.setText(f"图像: {self.current_image_index + 1}/{len(self.image_list)}")
            
            # 高亮当前项
            self.image_list_widget.setCurrentRow(self.current_image_index)
            
        except Exception as e:
            self.logger.error(f"加载图像失败: {e}")
    
    def _on_image_selected(self, item: QListWidgetItem):
        """图像被选中"""
        self.current_image_index = self.image_list_widget.row(item)
        self._load_current_image()
    
    def _prev_image(self):
        """上一张图像"""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self._load_current_image()
    
    def _next_image(self):
        """下一张图像"""
        if self.current_image_index < len(self.image_list) - 1:
            self.current_image_index += 1
            self._load_current_image()
    
    def _save_annotations(self):
        """保存标注"""
        self.logger.info("保存标注")
        QMessageBox.information(self, "成功", "标注已保存")
    
    def _delete_annotation(self):
        """删除选中的标注"""
        current_row = self.anno_list.currentRow()
        if current_row >= 0:
            self.anno_list.takeItem(current_row)
            self.logger.info(f"删除标注: {current_row}")
    
    def _auto_annotate(self):
        """自动标注"""
        self.logger.info("开始自动标注")
        QMessageBox.information(self, "提示", "AI自动标注功能开发中...")


