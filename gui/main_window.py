# -*- coding: utf-8 -*-
"""
主窗口
YOLO 26 Platform的主界面
"""

import os
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QMenuBar, QToolBar, QStatusBar, QDockWidget,
    QTreeWidget, QTreeWidgetItem, QStackedWidget,
    QLabel, QPushButton, QLineEdit, QComboBox,
    QMessageBox, QFileDialog, QProgressBar,
    QSplitter, QFrame, QApplication, QSizePolicy
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot, QSize
from PySide6.QtGui import QAction, QIcon, QKeySequence, QFont

from core.config import Config
from core.logger import Logger
from core.exceptions import YOLO26Exception

# 导入各个功能模块的Widget
from .widgets.dataset_widget import DatasetWidget
from .widgets.annotation_widget import AnnotationWidget
from .widgets.training_widget import TrainingWidget
from .widgets.evaluation_widget import EvaluationWidget
from .widgets.export_widget import ExportWidget
from .widgets.inference_widget import InferenceWidget
from .widgets.dashboard_widget import DashboardWidget
from .widgets.dataset_workflow_widget import DatasetWorkflowWidget
from .widgets.collapsible_sidebar import CollapsibleSidebar


class MainWindow(QMainWindow):
    """主窗口类"""
    
    def __init__(self, config: Config, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self.config = config
        self.logger = Logger()
        
        # 设置窗口属性
        self.setWindowTitle("YOLO 26 - 一体化人工智能平台")
        self.setMinimumSize(1200, 800)
        # 启动时最大化窗口
        self.showMaximized()
        
        # 初始化UI
        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()
        
        # 显示欢迎页面
        self.show_dashboard()
        
        self.logger.info("主窗口初始化完成")
    
    def _setup_ui(self):
        """设置用户界面"""
        # 创建中央部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # 主布局
        main_layout = QHBoxLayout(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 创建可展开/收缩的侧边栏
        self.sidebar = CollapsibleSidebar()
        self.sidebar.nav_item_clicked.connect(self._on_sidebar_nav_clicked)
        main_layout.addWidget(self.sidebar)

        # 右侧内容区域
        self.content_stack = QStackedWidget()
        main_layout.addWidget(self.content_stack, 1)

        # 创建各个功能页面
        self._create_pages()
    
    def _create_pages(self):
        """创建各个功能页面"""
        # 仪表盘
        self.dashboard_widget = DashboardWidget(self.config)
        self.content_stack.addWidget(self.dashboard_widget)
        
        # 数据集工作流程（新增）
        self.workflow_widget = DatasetWorkflowWidget(self.config)
        self.workflow_widget.workflow_completed.connect(self._on_workflow_completed)
        self.content_stack.addWidget(self.workflow_widget)
        
        # 数据集管理
        self.dataset_widget = DatasetWidget(self.config)
        self.content_stack.addWidget(self.dataset_widget)
        
        # 数据标注
        self.annotation_widget = AnnotationWidget(self.config)
        self.content_stack.addWidget(self.annotation_widget)
        
        # 模型训练
        self.training_widget = TrainingWidget(self.config)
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
        
        # 页面映射
        self.page_map = {
            "dashboard": 0,
            "workflow": 1,
            "dataset": 2,
            "annotation": 3,
            "training": 4,
            "evaluation": 5,
            "export": 6,
            "inference": 7,
        }
    
    def _setup_menu(self):
        """设置菜单栏"""
        menubar = self.menuBar()
        
        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")
        
        new_dataset_action = QAction("新建数据集", self)
        new_dataset_action.setShortcut(QKeySequence.New)
        new_dataset_action.triggered.connect(self._new_dataset)
        file_menu.addAction(new_dataset_action)
        
        import_action = QAction("导入数据集", self)
        import_action.setShortcut(QKeySequence.Open)
        import_action.triggered.connect(self._import_dataset)
        file_menu.addAction(import_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("退出", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 编辑菜单
        edit_menu = menubar.addMenu("编辑(&E)")
        
        settings_action = QAction("设置", self)
        settings_action.triggered.connect(self._show_settings)
        edit_menu.addAction(settings_action)
        
        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")
        
        # 工具菜单
        tools_menu = menubar.addMenu("工具(&T)")
        
        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _setup_toolbar(self):
        """设置工具栏"""
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        
        # 添加工具按钮
        dashboard_action = QAction("仪表盘", self)
        dashboard_action.triggered.connect(self.show_dashboard)
        toolbar.addAction(dashboard_action)
        
        toolbar.addSeparator()
        
        dataset_action = QAction("数据集", self)
        dataset_action.triggered.connect(self.show_dataset)
        toolbar.addAction(dataset_action)
        
        training_action = QAction("训练", self)
        training_action.triggered.connect(self.show_training)
        toolbar.addAction(training_action)
        
        inference_action = QAction("推理", self)
        inference_action.triggered.connect(self.show_inference)
        toolbar.addAction(inference_action)
    
    def _setup_statusbar(self):
        """设置状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        
        # 状态标签
        self.status_label = QLabel("就绪")
        self.statusbar.addWidget(self.status_label)
        
        # 添加一个可伸缩的占位符
        spacer = QLabel()
        spacer.setMinimumWidth(20)
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.statusbar.addWidget(spacer, 1)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        self.statusbar.addWidget(self.progress_bar)
        
        # GPU状态
        self.gpu_label = QLabel("GPU: 检测中...")
        self.statusbar.addWidget(self.gpu_label)
        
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
    
    def _on_sidebar_nav_clicked(self, item_id: str):
        """侧边栏导航项点击处理"""
        if item_id in self.page_map:
            self.content_stack.setCurrentIndex(self.page_map[item_id])
            # 更新状态栏
            for nav_id, icon, text, _ in self.sidebar.nav_items:
                if nav_id == item_id:
                    self.status_label.setText(f"当前页面: {icon} {text}")
                    break
    
    def show_dashboard(self):
        """显示仪表盘"""
        self.content_stack.setCurrentIndex(self.page_map["dashboard"])
        self.sidebar.set_active_item("dashboard")

    def show_workflow(self):
        """显示数据集工作流程"""
        self.content_stack.setCurrentIndex(self.page_map["workflow"])
        self.sidebar.set_active_item("workflow")
        # 通知流程界面已被显示，触发自动加载
        self.workflow_widget.on_widget_shown()

    def show_dataset(self):
        """显示数据集管理"""
        self.content_stack.setCurrentIndex(self.page_map["dataset"])
        self.sidebar.set_active_item("dataset")

    def show_annotation(self):
        """显示数据标注"""
        self.content_stack.setCurrentIndex(self.page_map["annotation"])
        self.sidebar.set_active_item("annotation")

    def show_training(self):
        """显示模型训练"""
        self.content_stack.setCurrentIndex(self.page_map["training"])
        self.sidebar.set_active_item("training")

    def show_evaluation(self):
        """显示模型评估"""
        self.content_stack.setCurrentIndex(self.page_map["evaluation"])
        self.sidebar.set_active_item("evaluation")

    def show_export(self):
        """显示模型导出"""
        self.content_stack.setCurrentIndex(self.page_map["export"])
        self.sidebar.set_active_item("export")

    def show_inference(self):
        """显示推理部署"""
        self.content_stack.setCurrentIndex(self.page_map["inference"])
        self.sidebar.set_active_item("inference")
    
    def _on_workflow_completed(self, dataset_id: str):
        """工作流程完成回调"""
        self.logger.info(f"工作流程完成，数据集ID: {dataset_id}")
        # 刷新数据集列表
        self.dataset_widget._refresh_dataset_list()
    
    def _new_dataset(self):
        """新建数据集"""
        self.show_dataset()
        self.dataset_widget.create_new_dataset()
    
    def _import_dataset(self):
        """导入数据集"""
        self.show_dataset()
        self.dataset_widget.import_dataset()
    
    def _show_settings(self):
        """显示设置对话框"""
        from .dialogs.settings_dialog import SettingsDialog
        dialog = SettingsDialog(self.config, self)
        dialog.exec()
    
    def _show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self,
            "关于 YOLO 26 Platform",
            """
            <h2>YOLO 26 Platform</h2>
            <p>版本: 1.0.0</p>
            <p>一体化人工智能平台，集成计算机视觉模型开发的完整工作流程</p>
            <p>支持数据集管理、数据标注、模型训练、评估、导出和部署</p>
            <p>© 2024 YOLO 26 Team</p>
            """
        )
    
    def closeEvent(self, event):
        """关闭事件 - 支持跳过确认"""
        # 检查是否应该跳过确认（例如重启时）
        skip_confirm = getattr(self, '_skip_close_confirm', False)

        if skip_confirm:
            self.logger.info("应用程序关闭（跳过确认）")
            event.accept()
            return

        reply = QMessageBox.question(
            self,
            "确认退出",
            "确定要退出程序吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.logger.info("应用程序关闭")
            event.accept()
        else:
            event.ignore()
