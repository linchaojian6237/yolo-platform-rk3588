# -*- coding: utf-8 -*-
"""
模型导出组件 - 重构版
支持主题切换功能
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QFileDialog, QCheckBox,
    QGroupBox, QFormLayout, QLineEdit, QMessageBox,
    QProgressBar, QListWidget, QListWidgetItem, QScrollArea,
    QFrame, QGridLayout
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager


class ExportThread(QThread):
    """导出线程 - 增强版，支持依赖检测和详细日志"""
    progress_updated = Signal(int)
    log_message = Signal(str)
    export_finished = Signal(bool, str, list, list, list)  # success, message, success_list, failed_list, suggestions

    # 格式与依赖库的映射关系
    FORMAT_DEPENDENCIES = {
        "PyTorch (.pt)": [],  # PyTorch 是基础依赖
        "ONNX (.onnx)": ["onnx"],
        "TensorRT (.engine)": ["tensorrt"],
        "OpenVINO": ["openvino"],
        "CoreML (.mlmodel)": ["coremltools"],
        "TensorFlow SavedModel": ["tensorflow"],
        "TensorFlow Lite (.tflite)": ["tensorflow"],
        "TensorFlow.js": ["tensorflowjs"],
        "PaddlePaddle": ["paddle"],
    }

    # 依赖库安装建议
    DEPENDENCY_INSTALL_GUIDE = {
        "onnx": "pip install onnx onnxruntime",
        "tensorrt": "pip install tensorrt 或参考 NVIDIA 官方文档安装",
        "openvino": "pip install openvino",
        "coremltools": "pip install coremltools",
        "tensorflow": "pip install tensorflow",
        "tensorflowjs": "pip install tensorflowjs",
        "paddle": "pip install paddlepaddle",
    }

    def __init__(self, model_path, target_path, formats, options):
        super().__init__()
        self.model_path = model_path
        self.target_path = target_path
        self.formats = formats
        self.options = options
        self.success_formats = []
        self.failed_formats = []
        self.suggestions = []

    def _check_dependencies(self, fmt):
        """检查指定格式所需的依赖库"""
        dependencies = self.FORMAT_DEPENDENCIES.get(fmt, [])
        missing_deps = []

        for dep in dependencies:
            try:
                __import__(dep)
            except ImportError:
                missing_deps.append(dep)

        return missing_deps

    def _get_install_suggestion(self, dep):
        """获取依赖库的安装建议"""
        return self.DEPENDENCY_INSTALL_GUIDE.get(dep, f"pip install {dep}")

    def run(self):
        """运行导出"""
        try:
            self.log_message.emit("� 开始导出前检查...")

            # 检查 ultralytics 是否可用
            try:
                from ultralytics import YOLO
                self.log_message.emit("✅ ultralytics 库已安装")
            except ImportError:
                self.log_message.emit("❌ 错误: ultralytics 库未安装")
                self.suggestions.append("请安装 ultralytics: pip install ultralytics")
                self.export_finished.emit(False, "ultralytics 库未安装", [], [], self.suggestions)
                return

            # 检查各格式依赖
            for fmt in self.formats:
                missing_deps = self._check_dependencies(fmt)
                if missing_deps:
                    self.log_message.emit(f"⚠️ {fmt} 缺少依赖: {', '.join(missing_deps)}")
                    for dep in missing_deps:
                        suggestion = self._get_install_suggestion(dep)
                        self.suggestions.append(f"{fmt} - {dep}: {suggestion}")
                else:
                    self.log_message.emit(f"✅ {fmt} 依赖检查通过")

            # 如果有依赖缺失，询问是否继续
            if self.suggestions:
                self.log_message.emit("⚠️ 检测到缺少依赖库，建议安装后再导出")
                self.log_message.emit("💡 提示: 您可以选择安装依赖后继续，或跳过这些格式")

            # 加载模型
            self.log_message.emit(f"📂 正在加载模型: {self.model_path}")
            try:
                model = YOLO(self.model_path)
                self.log_message.emit("✅ 模型加载成功")
            except Exception as e:
                self.log_message.emit(f"❌ 加载模型失败: {str(e)}")
                self.suggestions.append(f"模型加载失败，请检查模型文件是否完整")
                self.export_finished.emit(False, f"加载模型失败: {str(e)}", [], [], self.suggestions)
                return

            # 导出每种格式
            total_formats = len(self.formats)
            self.log_message.emit(f"🚀 开始导出 {total_formats} 种格式...")

            for idx, fmt in enumerate(self.formats):
                progress = int(((idx + 1) / total_formats) * 100)
                self.progress_updated.emit(progress)

                # 检查依赖
                missing_deps = self._check_dependencies(fmt)
                if missing_deps:
                    self.log_message.emit(f"⏭️ 跳过 {fmt} - 缺少依赖: {', '.join(missing_deps)}")
                    self.failed_formats.append(fmt)
                    continue

                self.log_message.emit(f"📦 [{idx + 1}/{total_formats}] 正在导出 {fmt} 格式...")

                try:
                    # 根据格式设置导出参数
                    export_args = self._get_export_args(fmt)
                    export_args.update(self.options)

                    # 执行导出
                    export_result = model.export(**export_args)

                    if export_result:
                        self.log_message.emit(f"✅ {fmt} 导出成功")
                        self.success_formats.append(fmt)
                    else:
                        self.log_message.emit(f"⚠️ {fmt} 导出返回空结果")
                        self.failed_formats.append(fmt)

                except Exception as e:
                    error_msg = str(e)
                    self.log_message.emit(f"❌ {fmt} 导出失败: {error_msg}")
                    self.failed_formats.append(fmt)

                    # 根据错误类型给出建议
                    if "CUDA" in error_msg or "cuda" in error_msg:
                        self.suggestions.append(f"{fmt}: CUDA 相关错误，尝试使用 CPU 导出或检查 CUDA 环境")
                    elif "memory" in error_msg.lower():
                        self.suggestions.append(f"{fmt}: 内存不足，尝试关闭其他程序或使用更小的图像尺寸")
                    elif "onnx" in error_msg.lower():
                        self.suggestions.append(f"{fmt}: ONNX 导出错误，尝试取消勾选'简化模型'选项")
                    elif "tensorrt" in error_msg.lower():
                        self.suggestions.append(f"{fmt}: TensorRT 导出错误，请确保 NVIDIA 驱动和 CUDA 版本兼容")

            # 生成导出报告
            self.progress_updated.emit(100)
            self._generate_report()

        except Exception as e:
            self.log_message.emit(f"❌ 导出过程出错: {str(e)}")
            self.export_finished.emit(False, str(e), self.success_formats, self.failed_formats, self.suggestions)

    def _generate_report(self):
        """生成导出报告"""
        total = len(self.formats)
        success_count = len(self.success_formats)
        failed_count = len(self.failed_formats)
        skipped_count = total - success_count - failed_count

        report_lines = ["\n" + "=" * 50]
        report_lines.append("📊 导出完成报告")
        report_lines.append("=" * 50)
        report_lines.append(f"总计: {total} 种格式")
        report_lines.append(f"✅ 成功: {success_count} 种")

        if self.success_formats:
            report_lines.append("   成功格式:")
            for fmt in self.success_formats:
                report_lines.append(f"     • {fmt}")

        if failed_count > 0:
            report_lines.append(f"❌ 失败: {failed_count} 种")
            report_lines.append("   失败格式:")
            for fmt in self.failed_formats:
                report_lines.append(f"     • {fmt}")

        if skipped_count > 0:
            report_lines.append(f"⏭️ 跳过: {skipped_count} 种 (缺少依赖)")

        if self.suggestions:
            report_lines.append("\n💡 建议:")
            for suggestion in self.suggestions:
                report_lines.append(f"   • {suggestion}")

        report_lines.append("=" * 50)

        report_text = "\n".join(report_lines)
        self.log_message.emit(report_text)

        # 判断整体是否成功
        if success_count == total:
            self.export_finished.emit(True, "所有格式导出成功", self.success_formats, self.failed_formats, self.suggestions)
        elif success_count > 0:
            self.export_finished.emit(True, f"部分导出成功 ({success_count}/{total})", self.success_formats, self.failed_formats, self.suggestions)
        else:
            self.export_finished.emit(False, "所有格式导出失败", self.success_formats, self.failed_formats, self.suggestions)

    def _get_export_args(self, fmt):
        """获取导出参数"""
        format_map = {
            "PyTorch (.pt)": {"format": "torchscript"},
            "ONNX (.onnx)": {"format": "onnx"},
            "TensorRT (.engine)": {"format": "engine"},
            "OpenVINO": {"format": "openvino"},
            "CoreML (.mlmodel)": {"format": "coreml"},
            "TensorFlow SavedModel": {"format": "saved_model"},
            "TensorFlow Lite (.tflite)": {"format": "tflite"},
            "TensorFlow.js": {"format": "tfjs"},
            "PaddlePaddle": {"format": "paddle"},
        }
        return format_map.get(fmt, {"format": "onnx"})


class ExportWidget(QWidget):
    """模型导出组件 - 支持主题切换"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)

        self._setup_ui()
        self._apply_theme()

    def _setup_ui(self):
        """设置UI - 左右分布式布局"""
        # 主布局 - 水平布局
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ==================== 左侧面板 ====================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)

        # 标题
        title_label = QLabel("📦 模型导出")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        left_layout.addWidget(title_label)

        # 描述文本
        desc_label = QLabel("将训练好的模型导出为不同格式，以便在各种平台和设备上部署")
        desc_label.setWordWrap(True)
        left_layout.addWidget(desc_label)

        # 模型配置组（整合源模型和导出目标）
        model_config_group = QGroupBox("🎯 模型配置")
        model_config_layout = QFormLayout(model_config_group)
        model_config_layout.setSpacing(12)

        # 源模型路径
        model_path_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("选择模型文件路径 (.pt)")
        model_path_layout.addWidget(self.model_path_edit)

        browse_model_btn = QPushButton("📂 浏览")
        browse_model_btn.setMinimumWidth(80)
        browse_model_btn.clicked.connect(self._browse_model)
        model_path_layout.addWidget(browse_model_btn)
        model_config_layout.addRow("源模型:", model_path_layout)

        # 导出目标路径
        target_path_layout = QHBoxLayout()
        self.target_path_edit = QLineEdit()
        self.target_path_edit.setPlaceholderText("选择导出目录")
        target_path_layout.addWidget(self.target_path_edit)

        browse_target_btn = QPushButton("📂 浏览")
        browse_target_btn.setMinimumWidth(80)
        browse_target_btn.clicked.connect(self._browse_target)
        target_path_layout.addWidget(browse_target_btn)
        model_config_layout.addRow("导出目录:", target_path_layout)

        left_layout.addWidget(model_config_group)

        # 导出格式组
        format_group = QGroupBox("📝 导出格式")
        format_layout = QVBoxLayout(format_group)
        format_layout.setSpacing(10)

        # 格式说明
        format_info = QLabel("选择要导出的格式（可多选）:")
        format_layout.addWidget(format_info)

        # 格式网格 - 3列布局
        format_grid = QGridLayout()
        format_grid.setSpacing(8)

        self.format_checks = {}
        formats = [
            ("PyTorch (.pt)", "PyTorch 格式"),
            ("ONNX (.onnx)", "通用跨平台"),
            ("TensorRT (.engine)", "NVIDIA GPU"),
            ("OpenVINO", "Intel 加速"),
            ("CoreML (.mlmodel)", "Apple 设备"),
            ("TensorFlow SavedModel", "TF 标准"),
            ("TensorFlow Lite (.tflite)", "移动端"),
            ("TensorFlow.js", "浏览器"),
            ("PaddlePaddle", "百度框架"),
        ]

        for idx, (fmt, desc) in enumerate(formats):
            row = idx // 3
            col = idx % 3

            check_widget = QWidget()
            check_layout = QVBoxLayout(check_widget)
            check_layout.setContentsMargins(5, 5, 5, 5)
            check_layout.setSpacing(2)

            checkbox = QCheckBox(fmt)
            self.format_checks[fmt] = checkbox
            check_layout.addWidget(checkbox)

            desc_label = QLabel(f"<span style='color: gray; font-size: 10px;'>{desc}</span>")
            desc_label.setWordWrap(True)
            check_layout.addWidget(desc_label)

            format_grid.addWidget(check_widget, row, col)

        format_layout.addLayout(format_grid)
        left_layout.addWidget(format_group)

        # 导出选项组
        options_group = QGroupBox("⚙️ 导出选项")
        options_layout = QGridLayout(options_group)
        options_layout.setSpacing(10)

        # 选项行1
        self.half_check = QCheckBox("半精度 FP16")
        self.half_check.setToolTip("使用 FP16 半精度浮点数，减小模型大小并加速推理")
        options_layout.addWidget(self.half_check, 0, 0)

        self.int8_check = QCheckBox("INT8 量化")
        self.int8_check.setToolTip("使用 INT8 量化，进一步减小模型大小")
        options_layout.addWidget(self.int8_check, 0, 1)

        self.simplify_check = QCheckBox("简化模型")
        self.simplify_check.setChecked(True)
        self.simplify_check.setToolTip("简化 ONNX 模型结构")
        options_layout.addWidget(self.simplify_check, 0, 2)

        # 选项行2
        self.dynamic_check = QCheckBox("动态尺寸")
        self.dynamic_check.setToolTip("支持动态输入尺寸（仅 ONNX）")
        options_layout.addWidget(self.dynamic_check, 1, 0)

        self.workspace_check = QCheckBox("优化工作空间")
        self.workspace_check.setChecked(True)
        self.workspace_check.setToolTip("为 TensorRT 分配更多工作空间")
        options_layout.addWidget(self.workspace_check, 1, 1)

        # 图像尺寸
        imgsz_layout = QHBoxLayout()
        imgsz_layout.addWidget(QLabel("尺寸:"))
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["320", "416", "512", "640", "768", "1024", "1280"])
        self.imgsz_combo.setCurrentText("640")
        self.imgsz_combo.setToolTip("模型输入图像尺寸")
        imgsz_layout.addWidget(self.imgsz_combo)
        options_layout.addLayout(imgsz_layout, 1, 2)

        left_layout.addWidget(options_group)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("导出进度: %p%")
        left_layout.addWidget(self.progress_bar)

        # 导出按钮
        self.export_btn = QPushButton("� 开始导出")
        self.export_btn.setMinimumHeight(45)
        self.export_btn.clicked.connect(self._start_export)
        left_layout.addWidget(self.export_btn)

        left_layout.addStretch()

        # 设置左侧面板宽度
        left_panel.setMaximumWidth(550)
        left_panel.setMinimumWidth(450)
        main_layout.addWidget(left_panel)

        # ==================== 右侧面板 - 导出日志 ====================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        # 日志标题栏
        log_header_layout = QHBoxLayout()
        log_title = QLabel("📋 导出日志")
        log_title_font = QFont()
        log_title_font.setPointSize(14)
        log_title_font.setBold(True)
        log_title.setFont(log_title_font)
        log_header_layout.addWidget(log_title)
        log_header_layout.addStretch()

        # 导出日志按钮
        self.export_log_btn = QPushButton("💾 导出日志")
        self.export_log_btn.setMinimumWidth(100)
        self.export_log_btn.setEnabled(False)
        self.export_log_btn.clicked.connect(self._export_log)
        log_header_layout.addWidget(self.export_log_btn)

        # 清空日志按钮
        self.clear_log_btn = QPushButton("�️ 清空")
        self.clear_log_btn.setMinimumWidth(80)
        self.clear_log_btn.clicked.connect(self._clear_log)
        log_header_layout.addWidget(self.clear_log_btn)

        right_layout.addLayout(log_header_layout)

        # 日志文本区域 - 使用 QTextEdit 替代 QLineEdit 以支持多行
        from PySide6.QtWidgets import QTextEdit
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("导出日志将显示在这里...\n\n日志将记录:\n• 依赖检查\n• 模型加载\n• 导出进度\n• 成功/失败状态\n• 错误建议")
        self.log_text.setLineWrapMode(QTextEdit.WidgetWidth)
        right_layout.addWidget(self.log_text)

        main_layout.addWidget(right_panel, 1)

        # 初始化导出线程
        self.export_thread = None
        self.log_history = []  # 存储日志历史

    def _apply_theme(self):
        """应用主题样式"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 应用主样式
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {colors['background']};
                color: {colors['text_primary']};
            }}
            QGroupBox {{
                background-color: {colors['surface']};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
                font-weight: bold;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: {colors['text_primary']};
            }}
            QPushButton {{
                background-color: {colors['primary']};
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 6px;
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
                color: {colors['text_secondary']};
            }}
            QLineEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                padding: 8px;
            }}
            QLineEdit:focus {{
                border: 2px solid {colors['primary']};
            }}
            QComboBox {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                padding: 8px;
                min-width: 80px;
            }}
            QComboBox:focus {{
                border: 2px solid {colors['primary']};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 30px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                selection-background-color: {colors['primary']};
                border: 1px solid {colors['border']};
            }}
            QCheckBox {{
                color: {colors['text_primary']};
                spacing: 8px;
            }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid {colors['border']};
                background-color: {colors['surface']};
            }}
            QCheckBox::indicator:checked {{
                background-color: {colors['primary']};
                border-color: {colors['primary']};
            }}
            QProgressBar {{
                background-color: {colors['surface']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                text-align: center;
                color: {colors['text_primary']};
            }}
            QProgressBar::chunk {{
                background-color: {colors['primary']};
                border-radius: 6px;
            }}
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
            QLabel {{
                color: {colors['text_primary']};
            }}
            QTextEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                padding: 10px;
                font-family: "Consolas", "Monaco", "Courier New", monospace;
                font-size: 12px;
            }}
            QTextEdit QScrollBar:vertical {{
                background-color: {colors['background']};
                width: 12px;
                border-radius: 6px;
            }}
            QTextEdit QScrollBar::handle:vertical {{
                background-color: {colors['border']};
                border-radius: 6px;
                min-height: 30px;
            }}
            QTextEdit QScrollBar::handle:vertical:hover {{
                background-color: {colors['primary_light']};
            }}
        """)

        # 特殊按钮样式 - 使用 success 颜色作为强调色
        self.export_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {colors['success']};
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 8px;
                padding: 12px 24px;
            }}
            QPushButton:hover {{
                background-color: {colors['primary_light']};
            }}
            QPushButton:pressed {{
                background-color: {colors['primary_dark']};
            }}
            QPushButton:disabled {{
                background-color: {colors['border']};
                color: {colors['text_secondary']};
            }}
        """)

    def update_theme(self):
        """更新主题 - 供外部调用"""
        self._apply_theme()

    def _browse_model(self):
        """浏览模型文件"""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "PyTorch Models (*.pt);;All Files (*)"
        )
        if path:
            self.model_path_edit.setText(path)

    def _browse_target(self):
        """浏览目标目录"""
        path = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if path:
            self.target_path_edit.setText(path)

    def _start_export(self):
        """开始导出"""
        model_path = self.model_path_edit.text()
        if not model_path:
            QMessageBox.warning(self, "警告", "请选择模型文件")
            return

        target_path = self.target_path_edit.text()
        if not target_path:
            QMessageBox.warning(self, "警告", "请选择导出目录")
            return

        # 获取选中的格式
        selected_formats = []
        for fmt, checkbox in self.format_checks.items():
            if checkbox.isChecked():
                selected_formats.append(fmt)

        if not selected_formats:
            QMessageBox.warning(self, "警告", "请至少选择一种导出格式")
            return

        # 获取导出选项
        options = {
            "half": self.half_check.isChecked(),
            "int8": self.int8_check.isChecked(),
            "simplify": self.simplify_check.isChecked(),
            "dynamic": self.dynamic_check.isChecked(),
            "workspace": self.workspace_check.isChecked(),
            "imgsz": int(self.imgsz_combo.currentText()),
        }

        self.logger.info(f"开始导出模型到格式: {selected_formats}")

        # 禁用导出按钮
        self.export_btn.setEnabled(False)
        self.export_btn.setText("⏳ 导出中...")

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.log_text.clear()

        # 创建并启动导出线程
        self.export_thread = ExportThread(
            model_path, target_path, selected_formats, options
        )
        self.export_thread.progress_updated.connect(self._update_progress)
        self.export_thread.log_message.connect(self._update_log)
        self.export_thread.export_finished.connect(self._export_finished)
        self.export_thread.start()

    def _update_progress(self, value):
        """更新进度"""
        self.progress_bar.setValue(value)

    def _update_log(self, message):
        """更新日志 - 追加模式"""
        from PySide6.QtCore import QDateTime
        timestamp = QDateTime.currentDateTime().toString("hh:mm:ss")
        log_entry = f"[{timestamp}] {message}"

        # 添加到历史记录
        self.log_history.append(log_entry)

        # 更新显示
        current_text = self.log_text.toPlainText()
        if current_text:
            new_text = current_text + "\n" + log_entry
        else:
            new_text = log_entry
        self.log_text.setText(new_text)

        # 滚动到底部
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

        # 启用导出日志按钮
        if self.log_history:
            self.export_log_btn.setEnabled(True)

        self.logger.info(message)

    def _export_log(self):
        """导出日志到文件"""
        if not self.log_history:
            QMessageBox.information(self, "提示", "没有可导出的日志")
            return

        from PySide6.QtCore import QDateTime
        default_name = f"export_log_{QDateTime.currentDateTime().toString('yyyyMMdd_hhmmss')}.txt"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出日志",
            default_name,
            "Text Files (*.txt);;All Files (*)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 60 + "\n")
                    f.write("模型导出日志\n")
                    f.write(f"导出时间: {QDateTime.currentDateTime().toString('yyyy-MM-dd hh:mm:ss')}\n")
                    f.write("=" * 60 + "\n\n")
                    for entry in self.log_history:
                        f.write(entry + "\n")

                QMessageBox.information(self, "成功", f"日志已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"导出日志失败:\n{str(e)}")

    def _clear_log(self):
        """清空日志"""
        self.log_text.clear()
        self.log_history.clear()
        self.export_log_btn.setEnabled(False)

    def _export_finished(self, success, message, success_formats, failed_formats, suggestions):
        """导出完成处理"""
        self.export_btn.setEnabled(True)
        self.export_btn.setText("🚀 开始导出")
        self.progress_bar.setVisible(False)

        # 构建详细的消息
        detail_msg = f"{message}\n\n"

        if success_formats:
            detail_msg += "✅ 导出成功的格式:\n"
            for fmt in success_formats:
                detail_msg += f"  • {fmt}\n"
            detail_msg += "\n"

        if failed_formats:
            detail_msg += "❌ 导出失败的格式:\n"
            for fmt in failed_formats:
                detail_msg += f"  • {fmt}\n"
            detail_msg += "\n"

        if suggestions:
            detail_msg += "💡 建议:\n"
            for suggestion in suggestions:
                detail_msg += f"  • {suggestion}\n"

        if success and not failed_formats:
            QMessageBox.information(self, "导出成功", detail_msg)
        elif success and failed_formats:
            QMessageBox.warning(self, "部分导出成功", detail_msg)
        else:
            QMessageBox.critical(self, "导出失败", detail_msg)
