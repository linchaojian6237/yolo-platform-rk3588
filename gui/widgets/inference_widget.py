# -*- coding: utf-8 -*-
"""
推理部署组件 - 重构版
支持模型选择、多模态推理、结果展示、主题切换
"""

import os
import sys
import tempfile, time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

# 延迟导入大型依赖库（支持最小化打包模式）
cv2 = None
np = None

def _ensure_deps():
    """确保依赖库已加载"""
    global cv2, np
    if cv2 is None:
        import cv2 as _cv2
        cv2 = _cv2
    if np is None:
        import numpy as _np
        np = _np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QFileDialog, QLineEdit,
    QGroupBox, QFormLayout, QTabWidget, QCheckBox,
    QSpinBox, QDoubleSpinBox, QMessageBox, QTextEdit,
    QProgressBar, QListWidget, QListWidgetItem, QSplitter,
    QTableWidget, QTableWidgetItem, QHeaderView, QFrame,
    QScrollArea, QGridLayout, QStackedWidget, QSizePolicy, QMenu, QDialog, QRadioButton
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QSize, QDateTime, QPoint
from PySide6.QtGui import QFont, QPixmap, QImage, QColor, QPainter

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager


class InferenceThread(QThread):
    """推理线程"""
    result_ready = Signal(dict)
    progress_updated = Signal(int)
    error_occurred = Signal(str)
    frame_ready = Signal(dict)  # 新增：实时帧结果信号

    def __init__(self, model_path: str, source_path: str, params: dict, is_video: bool = False):
        super().__init__()
        self.model_path = model_path
        self.source_path = source_path
        self.params = params
        self.running = True
        self.is_video = is_video  # 是否为视频/摄像头/屏幕捕获

    def run(self):
        """执行推理"""
        import time
        start_time = time.time()

        try:
            from ultralytics import YOLO

            # 加载模型
            model = YOLO(self.model_path)

            # 构建推理参数字典
            infer_params = {
                'conf': self.params.get('conf', 0.25),
                'iou': self.params.get('iou', 0.45),
                'imgsz': self.params.get('imgsz', 640),
                'show': False,  # 强制禁用，防止弹出额外窗口
                'save': self.params.get('save', False),
                'max_det': self.params.get('max_det', 300),
                'vid_stride': self.params.get('vid_stride', 1),
                'line_width': self.params.get('line_width', 2),
                'half': self.params.get('half', False),
                'dnn': self.params.get('dnn', False),
                'augment': self.params.get('augment', False),
                'agnostic_nms': self.params.get('agnostic_nms', False),
                'retina_masks': self.params.get('retina_masks', False),
                'visualize': self.params.get('visualize', False),
                'show_labels': self.params.get('show_labels', True),
                'show_conf': self.params.get('show_conf', True),
                'show_boxes': self.params.get('show_boxes', True),
                'save_txt': self.params.get('save_txt', False),
                'save_conf': self.params.get('save_conf', False),
                'save_crop': self.params.get('save_crop', False),
                'save_frames': self.params.get('save_frames', False),
            }

            # 添加类别过滤（如果有）
            classes = self.params.get('classes')
            if classes:
                try:
                    # 解析类别列表
                    if isinstance(classes, str):
                        if ',' in classes:
                            classes = [int(c.strip()) for c in classes.split(',')]
                        else:
                            classes = [int(classes)]
                    infer_params['classes'] = classes
                except ValueError:
                    pass  # 如果解析失败，忽略类别过滤

            # 对于视频/摄像头/屏幕捕获，使用流式处理
            if self.is_video:
                self._process_video_stream(model, infer_params, start_time)
            else:
                # 执行推理（图像/图像文件夹）
                results = model(self.source_path, **infer_params)

                # 解析结果 - 支持批量图像，为每个图像返回单独结果
                all_results = []
                for result in results:
                    boxes = result.boxes
                    detections = []
                    if boxes is not None:
                        for box in boxes:
                            detection = {
                                'class': int(box.cls),
                                'class_name': result.names[int(box.cls)],
                                'confidence': float(box.conf),
                                'bbox': box.xyxy.tolist()[0]
                            }
                            detections.append(detection)

                    # 获取当前图像的路径（确保是绝对路径）
                    img_path = result.path if hasattr(result, 'path') else self.source_path
                    if img_path and not os.path.isabs(img_path):
                        img_path = os.path.abspath(img_path)

                    all_results.append({
                        'detections': detections,
                        'total': len(detections),
                        'source': img_path,
                        'inference_time': 0  # 单个图像的耗时暂不计算
                    })

                # 计算总推理耗时
                end_time = time.time()
                total_inference_time = end_time - start_time

                # 如果是批量图像，发送多个结果；否则发送单个结果
                if len(all_results) == 1:
                    all_results[0]['inference_time'] = total_inference_time
                    self.result_ready.emit(all_results[0])
                else:
                    # 批量图像：逐个发送结果，最后一个包含总耗时
                    for i, res in enumerate(all_results):
                        if i == len(all_results) - 1:
                            res['inference_time'] = total_inference_time
                        self.result_ready.emit(res)

        except Exception as e:
            # 即使出错也计算耗时
            end_time = time.time()
            inference_time = end_time - start_time
            self.error_occurred.emit(f"{str(e)}\n耗时: {inference_time:.2f}秒")

    def _process_video_stream(self, model, infer_params, start_time):
        """处理视频流（视频文件/摄像头/屏幕捕获）"""
        import time
        _ensure_deps()  # 确保依赖库已加载

        # 判断是否为屏幕捕获
        is_screen_capture = (self.source_path == "screen")
        
        # 屏幕捕获使用YOLO原生流式处理
        if is_screen_capture:
            self._process_screen_capture(model, infer_params, start_time)
            return
        
        # 打开视频源（视频文件或摄像头）
        cap = cv2.VideoCapture(self.source_path)
        if not cap.isOpened():
            self.error_occurred.emit(f"无法打开视频源: {self.source_path}")
            return

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        
        # 用于存储所有帧的结果
        all_frame_results = []
        
        # 创建视频写入器（缓存检测视频）
        cache_video_path = os.path.join(tempfile.gettempdir(), f"inference_video_{int(time.time())}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(cache_video_path, fourcc, fps, (width, height))
        
        if not video_writer.isOpened():
            print(f"警告: 无法创建视频缓存文件")
            cache_video_path = None
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            
            # 应用vid_stride跳帧
            vid_stride = infer_params.get('vid_stride', 1)
            if frame_count % vid_stride != 0:
                # 不处理的帧直接写入视频
                if video_writer and video_writer.isOpened():
                    video_writer.write(frame)
                continue

            # 对单帧进行推理
            try:
                results = model(frame, **infer_params)
                
                for result in results:
                    # 使用YOLO的plot方法绘制检测框
                    plotted_frame = result.plot(
                        line_width=infer_params.get('line_width', 2),
                        labels=infer_params.get('show_labels', True),
                        conf=infer_params.get('show_conf', True),
                        boxes=infer_params.get('show_boxes', True)
                    )
                    
                    # 写入缓存视频
                    if video_writer and video_writer.isOpened():
                        video_writer.write(plotted_frame)
                    
                    # 保存临时帧图像用于显示
                    temp_path = os.path.join(tempfile.gettempdir(), f"video_frame_{frame_count}.jpg")
                    cv2.imwrite(temp_path, plotted_frame)
                    
                    boxes = result.boxes
                    detections = []
                    if boxes is not None:
                        for box in boxes:
                            detection = {
                                'class': int(box.cls),
                                'class_name': result.names[int(box.cls)],
                                'confidence': float(box.conf),
                                'bbox': box.xyxy.tolist()[0]
                            }
                            detections.append(detection)

                    frame_result = {
                        'detections': detections,
                        'total': len(detections),
                        'source': temp_path,
                        'frame_number': frame_count,
                        'is_video_frame': True
                    }
                    
                    all_frame_results.append(frame_result)
                    
                    # 发送实时帧结果
                    self.frame_ready.emit(frame_result)
                    
                    # 发送进度更新
                    if total_frames > 0:
                        progress = int((frame_count / total_frames) * 100)
                        self.progress_updated.emit(progress)

            except Exception as e:
                print(f"帧 {frame_count} 处理失败: {e}")
                continue

        cap.release()
        if video_writer:
            video_writer.release()

        # 计算总推理耗时
        end_time = time.time()
        total_inference_time = end_time - start_time

        # 发送最终结果
        if all_frame_results:
            # 汇总所有帧的检测结果
            total_detections = sum(r['total'] for r in all_frame_results)
            self.result_ready.emit({
                'detections': all_frame_results[-1]['detections'] if all_frame_results else [],
                'total': total_detections,
                'source': self.source_path,
                'inference_time': total_inference_time,
                'frame_count': frame_count,
                'is_video': True,
                'cached_video_path': cache_video_path if os.path.exists(cache_video_path) else None,
                'all_frame_results': all_frame_results
            })

    def _process_screen_capture(self, model, infer_params, start_time):
        """处理屏幕捕获（使用YOLO原生流式处理，支持视频缓存）"""
        import time
        from PIL import ImageGrab
        _ensure_deps()  # 确保依赖库已加载
        
        frame_count = 0
        all_frame_results = []
        
        # 获取屏幕分辨率
        try:
            screenshot = ImageGrab.grab()
            screen_width, screen_height = screenshot.size
        except Exception as e:
            print(f"获取屏幕分辨率失败: {e}")
            screen_width, screen_height = 1920, 1080  # 默认分辨率
        
        # 创建视频写入器（缓存检测视频）- 使用固定帧率30fps
        fps = 30.0
        cache_video_path = os.path.join(tempfile.gettempdir(), f"screen_capture_{int(time.time())}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(cache_video_path, fourcc, fps, (screen_width, screen_height))
        
        if not video_writer.isOpened():
            print(f"警告: 无法创建屏幕捕获视频缓存文件")
            cache_video_path = None
        
        try:
            # 使用YOLO的流式处理屏幕捕获
            # 设置stream=True启用流式处理
            results = model("screen", stream=True, **infer_params)
            
            for result in results:
                if not self.running:
                    break
                
                frame_count += 1
                
                # 应用vid_stride跳帧
                vid_stride = infer_params.get('vid_stride', 1)
                if frame_count % vid_stride != 0:
                    continue
                
                # 使用YOLO的plot方法绘制检测框
                plotted_frame = result.plot(
                    line_width=infer_params.get('line_width', 2),
                    labels=infer_params.get('show_labels', True),
                    conf=infer_params.get('show_conf', True),
                    boxes=infer_params.get('show_boxes', True)
                )
                
                # 写入缓存视频
                if video_writer and video_writer.isOpened():
                    video_writer.write(plotted_frame)
                
                # 保存临时帧图像用于显示（缩略图以节省空间）
                temp_path = os.path.join(tempfile.gettempdir(), f"screen_frame_{frame_count}.jpg")
                # 缩放图像用于显示
                display_frame = cv2.resize(plotted_frame, (640, 360))
                cv2.imwrite(temp_path, display_frame)
                
                boxes = result.boxes
                detections = []
                if boxes is not None:
                    for box in boxes:
                        detection = {
                            'class': int(box.cls),
                            'class_name': result.names[int(box.cls)],
                            'confidence': float(box.conf),
                            'bbox': box.xyxy.tolist()[0]
                        }
                        detections.append(detection)

                frame_result = {
                    'detections': detections,
                    'total': len(detections),
                    'source': temp_path,
                    'frame_number': frame_count,
                    'is_video_frame': True
                }
                
                all_frame_results.append(frame_result)
                
                # 发送实时帧结果
                self.frame_ready.emit(frame_result)
                
                # 屏幕捕获不显示进度百分比（因为没有总帧数）
                self.progress_updated.emit(0)  # 使用0表示正在进行

        except Exception as e:
            print(f"屏幕捕获处理失败: {e}")
            self.error_occurred.emit(f"屏幕捕获失败: {str(e)}")
            if video_writer:
                video_writer.release()
            return

        # 释放视频写入器
        if video_writer:
            video_writer.release()

        # 计算总推理耗时
        end_time = time.time()
        total_inference_time = end_time - start_time

        # 发送最终结果
        if all_frame_results:
            # 汇总所有帧的检测结果
            total_detections = sum(r['total'] for r in all_frame_results)
            self.result_ready.emit({
                'detections': all_frame_results[-1]['detections'] if all_frame_results else [],
                'total': total_detections,
                'source': "screen",
                'inference_time': total_inference_time,
                'frame_count': frame_count,
                'is_video': True,
                'cached_video_path': cache_video_path if cache_video_path and os.path.exists(cache_video_path) else None,
                'all_frame_results': all_frame_results
            })

    def stop(self):
        """停止推理"""
        self.running = False


class ModelScanner:
    """模型扫描器"""

    @staticmethod
    def scan_models(base_path: str = None) -> List[Dict]:
        """扫描可用模型"""
        models = []

        if base_path is None:
            base_path = str(Path.home() / "YOLO")

        # 常见模型路径
        search_paths = [
            base_path,
            str(Path.cwd() / "models"),
            str(Path.cwd() / "runs" / "detect"),
            str(Path.cwd().parent / "models"),
        ]

        for path in search_paths:
            if not os.path.exists(path):
                continue

            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith(('.pt', '.onnx', '.engine', '.tflite')):
                        model_path = os.path.join(root, file)
                        model_info = {
                            'name': file,
                            'path': model_path,
                            'type': file.split('.')[-1],
                            'size': os.path.getsize(model_path) / (1024 * 1024),  # MB
                            'modified': datetime.fromtimestamp(os.path.getmtime(model_path))
                        }
                        models.append(model_info)

        return sorted(models, key=lambda x: x['modified'], reverse=True)


class ImageViewer(QLabel):
    """可缩放和拖拽的图像查看器"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(300)
        self.setStyleSheet("background-color: #2d2d2d; border-radius: 8px;")

        # 图像数据
        self.original_pixmap = None
        self.current_pixmap = None
        self.scale_factor = 1.0
        self.min_scale = 0.1
        self.max_scale = 5.0

        # 拖拽相关
        self.dragging = False
        self.last_mouse_pos = None
        self.offset_x = 0
        self.offset_y = 0

        # 设置鼠标追踪
        self.setMouseTracking(True)

    def set_image(self, pixmap: QPixmap):
        """设置图像 - 自动适应窗口大小"""
        self.original_pixmap = pixmap
        self.current_pixmap = pixmap
        self.offset_x = 0
        self.offset_y = 0

        # 计算初始缩放因子，使图像适应窗口
        if pixmap and not pixmap.isNull():
            widget_width = self.width()
            widget_height = self.height()
            pixmap_width = pixmap.width()
            pixmap_height = pixmap.height()

            if pixmap_width > 0 and pixmap_height > 0:
                # 计算适应窗口的缩放比例
                scale_x = widget_width / pixmap_width
                scale_y = widget_height / pixmap_height
                # 取较小值确保完整显示
                self.scale_factor = min(scale_x, scale_y) * 0.95  # 留5%边距
                # 限制最小和最大缩放
                self.scale_factor = max(self.min_scale, min(self.scale_factor, self.max_scale))

        self._update_display()

    def _update_display(self):
        """更新显示"""
        if self.original_pixmap is None:
            self.setText("推理结果将显示在这里")
            return

        # 缩放图像
        scaled_width = int(self.original_pixmap.width() * self.scale_factor)
        scaled_height = int(self.original_pixmap.height() * self.scale_factor)

        if scaled_width > 0 and scaled_height > 0:
            self.current_pixmap = self.original_pixmap.scaled(
                scaled_width,
                scaled_height,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )

        # 创建显示用的pixmap（带偏移）
        display_pixmap = QPixmap(self.size())
        display_pixmap.fill(Qt.transparent)

        painter = QPainter(display_pixmap)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        # 计算居中位置并应用偏移
        x = (self.width() - self.current_pixmap.width()) // 2 + self.offset_x
        y = (self.height() - self.current_pixmap.height()) // 2 + self.offset_y

        painter.drawPixmap(x, y, self.current_pixmap)
        painter.end()

        self.setPixmap(display_pixmap)

    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放"""
        if self.original_pixmap is None:
            return

        # 获取滚轮方向
        delta = event.angleDelta().y()

        # 计算缩放因子
        if delta > 0:
            new_scale = min(self.scale_factor * 1.15, self.max_scale)
        else:
            new_scale = max(self.scale_factor / 1.15, self.min_scale)

        self.scale_factor = new_scale
        self._update_display()

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton and self.original_pixmap is not None:
            self.dragging = True
            self.last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.dragging and self.last_mouse_pos is not None:
            delta = event.pos() - self.last_mouse_pos
            self.offset_x += delta.x()
            self.offset_y += delta.y()
            self.last_mouse_pos = event.pos()
            self._update_display()

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.dragging = False
            self.last_mouse_pos = None
            self.setCursor(Qt.ArrowCursor)

    def resizeEvent(self, event):
        """大小改变事件"""
        super().resizeEvent(event)
        self._update_display()

    def reset_view(self):
        """重置视图"""
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self._update_display()


class InferenceWidget(QWidget):
    """推理部署组件 - 重构版"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)

        # 当前选中的模型
        self.current_model = None

        # 推理线程
        self.inference_thread = None

        # 摄像头捕获
        self.camera_capture = None
        self.camera_timer = None

        # 批量图像处理
        self.image_files = []
        self.current_image_index = 0
        self.total_images = 0
        self.image_results = {}  # 存储每张图像的推理结果 {image_path: result_dict}
        self.batch_inference_time = 0  # 批量推理总耗时
        self.single_inference_times = {}  # 单张图像推理耗时

        # 视频缓存
        self.cached_video_path = None  # 缓存的检测视频路径
        self.video_frame_results = []  # 视频帧结果列表

        # 摄像头配置
        self.camera_config = {
            'type': 'usb',  # 'usb' 或 'network'
            'usb_index': 0,
            'network_url': '',
            'protocol': 'rtsp',  # 'rtsp', 'onvif', 'http'
            'username': '',
            'password': '',
            'ip': '',
            'port': 554,
            'stream_path': ''
        }

        self._setup_ui()
        self._apply_theme()
        self._scan_models()

    def _setup_ui(self):
        """设置UI - 分布式布局"""
        # 主布局 - 水平分割
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ==================== 左侧面板 ====================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)

        # 标题
        title_label = QLabel("🎯 模型推理")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        left_layout.addWidget(title_label)

        # 描述
        desc_label = QLabel("选择模型和输入源，执行目标检测推理")
        desc_label.setWordWrap(True)
        left_layout.addWidget(desc_label)

        # 模型选择组
        model_group = QGroupBox("📦 模型选择")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(10)

        # 模型下拉选择框
        model_select_layout = QHBoxLayout()
        model_select_layout.addWidget(QLabel("选择模型:"))

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(250)
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        model_select_layout.addWidget(self.model_combo, 1)

        # 刷新按钮
        refresh_btn = QPushButton("🔄")
        refresh_btn.setMaximumWidth(40)
        refresh_btn.setToolTip("刷新模型列表")
        refresh_btn.clicked.connect(self._scan_models)
        model_select_layout.addWidget(refresh_btn)

        model_layout.addLayout(model_select_layout)

        # 浏览本地模型按钮
        browse_layout = QHBoxLayout()
        browse_layout.addStretch()
        browse_model_btn = QPushButton("📂 浏览本地模型")
        browse_model_btn.setMaximumWidth(150)
        browse_model_btn.clicked.connect(self._browse_model)
        browse_layout.addWidget(browse_model_btn)
        model_layout.addLayout(browse_layout)

        left_layout.addWidget(model_group)

        # 输入源选择组
        source_group = QGroupBox("📁 输入源")
        source_layout = QVBoxLayout(source_group)
        source_layout.setSpacing(10)

        # 输入源类型选择
        source_type_layout = QHBoxLayout()
        source_type_layout.addWidget(QLabel("类型:"))
        self.source_type_combo = QComboBox()
        self.source_type_combo.addItems([
            "📷 图像文件",
            "📁 图像文件夹",
            "🎬 视频文件",
            "📹 实时摄像头",
            "🖥️ 屏幕捕获"
        ])
        self.source_type_combo.currentIndexChanged.connect(self._on_source_type_changed)
        source_type_layout.addWidget(self.source_type_combo)
        source_layout.addLayout(source_type_layout)

        # 输入源路径/选择
        self.source_stack = QStackedWidget()

        # 图像/视频文件选择
        file_widget = QWidget()
        file_layout = QHBoxLayout(file_widget)
        file_layout.setContentsMargins(0, 0, 0, 0)
        self.source_path_edit = QLineEdit()
        self.source_path_edit.setPlaceholderText("选择图像或视频文件...")
        file_layout.addWidget(self.source_path_edit)
        browse_btn = QPushButton("📂 浏览")
        browse_btn.setMaximumWidth(80)
        browse_btn.clicked.connect(self._browse_source)
        file_layout.addWidget(browse_btn)
        self.source_stack.addWidget(file_widget)

        # 摄像头选择
        camera_widget = QWidget()
        camera_layout = QHBoxLayout(camera_widget)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.addWidget(QLabel("摄像头:"))
        self.camera_combo = QComboBox()
        self._scan_cameras()
        camera_layout.addWidget(self.camera_combo)

        # 摄像头测试按钮
        test_camera_btn = QPushButton("📹 测试")
        test_camera_btn.setMinimumWidth(90)
        test_camera_btn.setMinimumHeight(32)
        test_camera_btn.clicked.connect(self._test_camera)
        camera_layout.addWidget(test_camera_btn)

        # 摄像头设置按钮
        camera_settings_btn = QPushButton("⚙️ 设置")
        camera_settings_btn.setMinimumWidth(90)
        camera_settings_btn.setMinimumHeight(32)
        camera_settings_btn.clicked.connect(self._show_camera_settings)
        camera_layout.addWidget(camera_settings_btn)

        self.source_stack.addWidget(camera_widget)

        source_layout.addWidget(self.source_stack)

        left_layout.addWidget(source_group)

        # 推理参数组 - 使用选项卡组织
        params_group = QGroupBox("⚙️ 推理参数")
        params_layout = QVBoxLayout(params_group)
        params_layout.setSpacing(8)

        # 创建参数选项卡
        params_tabs = QTabWidget()
        params_tabs.setMaximumHeight(260)

        # ===== 基本参数 =====
        basic_tab = QWidget()
        basic_layout = QGridLayout(basic_tab)
        basic_layout.setSpacing(6)
        basic_layout.setColumnStretch(1, 1)
        basic_layout.setColumnStretch(3, 1)

        # 置信度
        conf_label = QLabel("置信度:")
        conf_label.setToolTip("conf - 检测的对象置信度阈值")
        basic_layout.addWidget(conf_label, 0, 0)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setSingleStep(0.05)
        basic_layout.addWidget(self.conf_spin, 0, 1)

        # IoU
        iou_label = QLabel("IoU:")
        iou_label.setToolTip("iou - NMS 的交并比阈值")
        basic_layout.addWidget(iou_label, 0, 2)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.1, 1.0)
        self.iou_spin.setValue(0.45)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setSingleStep(0.05)
        basic_layout.addWidget(self.iou_spin, 0, 3)

        # 图像尺寸
        imgsz_label = QLabel("尺寸:")
        imgsz_label.setToolTip("imgsz - 图像尺寸")
        basic_layout.addWidget(imgsz_label, 1, 0)
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["320", "416", "512", "640", "768", "1024", "1280"])
        self.imgsz_combo.setCurrentText("640")
        basic_layout.addWidget(self.imgsz_combo, 1, 1)

        # 最大检测数
        maxdet_label = QLabel("最大检测:")
        maxdet_label.setToolTip("max_det - 每张图片的最大检测数量")
        basic_layout.addWidget(maxdet_label, 1, 2)
        self.max_det_spin = QSpinBox()
        self.max_det_spin.setRange(1, 1000)
        self.max_det_spin.setValue(300)
        basic_layout.addWidget(self.max_det_spin, 1, 3)

        # 视频帧率步长
        stride_label = QLabel("帧步长:")
        stride_label.setToolTip("vid_stride - 视频帧率步长")
        basic_layout.addWidget(stride_label, 2, 0)
        self.vid_stride_spin = QSpinBox()
        self.vid_stride_spin.setRange(1, 30)
        self.vid_stride_spin.setValue(1)
        basic_layout.addWidget(self.vid_stride_spin, 2, 1)

        # 线宽
        linewidth_label = QLabel("线宽:")
        linewidth_label.setToolTip("line_width - 边框的线宽")
        basic_layout.addWidget(linewidth_label, 2, 2)
        self.line_width_spin = QSpinBox()
        self.line_width_spin.setRange(1, 20)
        self.line_width_spin.setValue(8)
        basic_layout.addWidget(self.line_width_spin, 2, 3)

        params_tabs.addTab(basic_tab, "📊 基本")

        # ===== 高级选项 =====
        advanced_tab = QWidget()
        advanced_layout = QGridLayout(advanced_tab)
        advanced_layout.setSpacing(6)

        # 第一行选项
        self.half_check = QCheckBox("FP16半精度")
        self.half_check.setToolTip("half - 使用半精度推理")
        advanced_layout.addWidget(self.half_check, 0, 0)

        self.dnn_check = QCheckBox("OpenCV DNN")
        self.dnn_check.setToolTip("dnn - 使用OpenCV DNN进行ONNX推理")
        advanced_layout.addWidget(self.dnn_check, 0, 1)

        self.augment_check = QCheckBox("图像增强")
        self.augment_check.setToolTip("augment - 对预测源应用图像增强")
        advanced_layout.addWidget(self.augment_check, 0, 2)

        # 第二行选项
        self.agnostic_nms_check = QCheckBox("类不可知NMS")
        self.agnostic_nms_check.setToolTip("agnostic_nms - 类不可知非极大值抑制")
        advanced_layout.addWidget(self.agnostic_nms_check, 1, 0)

        self.retina_masks_check = QCheckBox("高分辨率掩码")
        self.retina_masks_check.setToolTip("retina_masks - 使用高分辨率分割掩码")
        advanced_layout.addWidget(self.retina_masks_check, 1, 1)

        self.visualize_check = QCheckBox("可视化特征")
        self.visualize_check.setToolTip("visualize - 可视化模型特征")
        advanced_layout.addWidget(self.visualize_check, 1, 2)

        # 类别过滤
        classes_label = QLabel("类别过滤:")
        classes_label.setToolTip("classes - 通过类过滤结果")
        advanced_layout.addWidget(classes_label, 2, 0)
        self.classes_edit = QLineEdit()
        self.classes_edit.setPlaceholderText("如: 0,2,3")
        advanced_layout.addWidget(self.classes_edit, 2, 1, 1, 2)

        params_tabs.addTab(advanced_tab, "🔧 高级")

        # ===== 输出选项 =====
        output_tab = QWidget()
        output_layout = QGridLayout(output_tab)
        output_layout.setSpacing(6)

        # 第一行 - 显示选项
        self.show_check = QCheckBox("显示结果")
        self.show_check.setChecked(True)
        self.show_check.setToolTip("show - 显示预测的图像和视频")
        output_layout.addWidget(self.show_check, 0, 0)

        self.show_labels_check = QCheckBox("显示标签")
        self.show_labels_check.setChecked(True)
        self.show_labels_check.setToolTip("show_labels - 显示预测标签")
        output_layout.addWidget(self.show_labels_check, 0, 1)

        self.show_conf_check = QCheckBox("显示置信度")
        self.show_conf_check.setChecked(True)
        self.show_conf_check.setToolTip("show_conf - 显示预测置信度")
        output_layout.addWidget(self.show_conf_check, 0, 2)

        # 第二行
        self.show_boxes_check = QCheckBox("显示检测框")
        self.show_boxes_check.setChecked(True)
        self.show_boxes_check.setToolTip("show_boxes - 显示预测框")
        output_layout.addWidget(self.show_boxes_check, 1, 0)

        self.save_check = QCheckBox("保存结果")
        self.save_check.setToolTip("save - 保存推理结果")
        output_layout.addWidget(self.save_check, 1, 1)

        self.save_txt_check = QCheckBox("保存TXT")
        self.save_txt_check.setToolTip("save_txt - 保存为.txt文件")
        output_layout.addWidget(self.save_txt_check, 1, 2)

        # 第三行
        self.save_conf_check = QCheckBox("保存置信度")
        self.save_conf_check.setToolTip("save_conf - 保存置信度分数")
        output_layout.addWidget(self.save_conf_check, 2, 0)

        self.save_crop_check = QCheckBox("保存裁剪")
        self.save_crop_check.setToolTip("save_crop - 保存裁剪图像")
        output_layout.addWidget(self.save_crop_check, 2, 1)

        self.save_frames_check = QCheckBox("保存帧")
        self.save_frames_check.setToolTip("save_frames - 保存视频帧")
        output_layout.addWidget(self.save_frames_check, 2, 2)

        params_tabs.addTab(output_tab, "💾 输出")

        params_layout.addWidget(params_tabs)

        left_layout.addWidget(params_group)

        # 开始推理按钮
        self.infer_btn = QPushButton("🔍 开始推理")
        self.infer_btn.setMinimumHeight(45)
        self.infer_btn.clicked.connect(self._start_inference)
        left_layout.addWidget(self.infer_btn)

        left_layout.addStretch()

        # 设置左侧面板宽度
        left_panel.setMaximumWidth(450)
        left_panel.setMinimumWidth(400)
        main_layout.addWidget(left_panel)

        # ==================== 右侧面板 - 推理结果 ====================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        # 结果标题栏
        result_header_layout = QHBoxLayout()
        result_title = QLabel("📊 推理结果")
        result_title_font = QFont()
        result_title_font.setPointSize(14)
        result_title_font.setBold(True)
        result_title.setFont(result_title_font)
        result_header_layout.addWidget(result_title)
        result_header_layout.addStretch()

        # 导出结果按钮
        self.export_result_btn = QPushButton("💾 导出结果")
        self.export_result_btn.setEnabled(False)
        self.export_result_btn.clicked.connect(self._export_results)
        result_header_layout.addWidget(self.export_result_btn)

        # 清空结果按钮
        clear_result_btn = QPushButton("🗑️ 清空")
        clear_result_btn.clicked.connect(self._clear_results)
        result_header_layout.addWidget(clear_result_btn)

        right_layout.addLayout(result_header_layout)

        # 结果展示分割器
        result_splitter = QSplitter(Qt.Vertical)

        # 图像显示区域 - 使用自定义的可缩放拖拽查看器
        self.image_display = ImageViewer()
        result_splitter.addWidget(self.image_display)

        # 进度条（位于图像和表格之间）
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumHeight(20)
        result_splitter.addWidget(self.progress_bar)

        # 检测结果表格
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels(["类别", "置信度", "X1", "Y1", "X2", "Y2"])
        self.results_table.setAlternatingRowColors(False)  # 禁用交替行颜色

        # 设置列宽模式 - 类别和置信度自适应，坐标固定宽度
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)  # 类别
        header.setSectionResizeMode(1, QHeaderView.Stretch)  # 置信度
        header.setSectionResizeMode(2, QHeaderView.Fixed)    # X1
        header.setSectionResizeMode(3, QHeaderView.Fixed)    # Y1
        header.setSectionResizeMode(4, QHeaderView.Fixed)    # X2
        header.setSectionResizeMode(5, QHeaderView.Fixed)    # Y2

        # 设置固定列宽
        self.results_table.setColumnWidth(2, 80)
        self.results_table.setColumnWidth(3, 80)
        self.results_table.setColumnWidth(4, 80)
        self.results_table.setColumnWidth(5, 80)

        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setMaximumHeight(200)
        result_splitter.addWidget(self.results_table)

        # 设置分割器比例
        result_splitter.setSizes([400, 30, 200])

        right_layout.addWidget(result_splitter)

        # 导航/控制面板（用于批量图像或视频控制）
        self.nav_widget = QWidget()
        nav_layout = QHBoxLayout(self.nav_widget)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(10)

        # 图像导航按钮（用于图像文件夹）
        self.prev_btn = QPushButton("◀ 上一张")
        self.prev_btn.setEnabled(False)
        self.prev_btn.clicked.connect(self._prev_image)
        nav_layout.addWidget(self.prev_btn)

        self.image_counter_label = QLabel("0 / 0")
        self.image_counter_label.setAlignment(Qt.AlignCenter)
        self.image_counter_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        nav_layout.addWidget(self.image_counter_label)

        self.next_btn = QPushButton("下一张 ▶")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._next_image)
        nav_layout.addWidget(self.next_btn)

        # 视频控制按钮（用于视频推理）
        self.video_play_btn = QPushButton("▶ 播放")
        self.video_play_btn.setEnabled(False)
        self.video_play_btn.clicked.connect(self._toggle_video_playback)
        nav_layout.addWidget(self.video_play_btn)
        self.video_play_btn.setVisible(False)  # 默认隐藏

        self.video_pause_btn = QPushButton("⏸ 暂停")
        self.video_pause_btn.setEnabled(False)
        self.video_pause_btn.clicked.connect(self._toggle_video_playback)
        nav_layout.addWidget(self.video_pause_btn)
        self.video_pause_btn.setVisible(False)  # 默认隐藏

        # 屏幕捕获控制按钮（只保留开始和结束）
        self.screen_start_btn = QPushButton("▶ 开始捕获")
        self.screen_start_btn.clicked.connect(self._start_screen_capture)
        nav_layout.addWidget(self.screen_start_btn)
        self.screen_start_btn.setVisible(False)

        self.screen_stop_btn = QPushButton("⏹ 结束")
        self.screen_stop_btn.clicked.connect(self._stop_screen_capture)
        nav_layout.addWidget(self.screen_stop_btn)
        self.screen_stop_btn.setVisible(False)

        # 屏幕捕获状态标签
        self.screen_status_label = QLabel("点击开始捕获按钮进行屏幕推理")
        self.screen_status_label.setAlignment(Qt.AlignCenter)
        self.screen_status_label.setStyleSheet("font-size: 12px; color: gray;")
        self.screen_status_label.setVisible(False)
        nav_layout.addWidget(self.screen_status_label)

        # 摄像头控制按钮（移动到检测结果列表下方）
        self.camera_control_widget = QWidget()
        camera_control_layout = QHBoxLayout(self.camera_control_widget)
        camera_control_layout.setContentsMargins(0, 0, 0, 0)
        camera_control_layout.setSpacing(10)

        self.camera_start_btn = QPushButton("▶ 开始采集")
        self.camera_start_btn.clicked.connect(self._start_camera_capture)
        camera_control_layout.addWidget(self.camera_start_btn)

        self.camera_stop_btn = QPushButton("⏹ 停止")
        self.camera_stop_btn.clicked.connect(self._stop_camera_capture)
        camera_control_layout.addWidget(self.camera_stop_btn)

        self.camera_single_btn = QPushButton("📷 单帧采集")
        self.camera_single_btn.clicked.connect(self._single_camera_capture)
        camera_control_layout.addWidget(self.camera_single_btn)

        # 摄像头状态标签
        self.camera_status_label = QLabel("点击开始采集按钮进行摄像头推理")
        self.camera_status_label.setAlignment(Qt.AlignCenter)
        self.camera_status_label.setStyleSheet("font-size: 12px; color: gray;")
        camera_control_layout.addWidget(self.camera_status_label)

        self.camera_control_widget.setVisible(False)
        nav_layout.addWidget(self.camera_control_widget)

        right_layout.addWidget(self.nav_widget)

        # 统计信息
        self.stats_label = QLabel("检测目标数: 0")
        self.stats_label.setStyleSheet("font-size: 12px; color: gray;")
        right_layout.addWidget(self.stats_label)

        main_layout.addWidget(right_panel, 1)

    def _apply_theme(self):
        """应用主题样式"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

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
            }}
            QComboBox:focus {{
                border: 2px solid {colors['primary']};
            }}
            QListWidget {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                padding: 5px;
            }}
            QListWidget::item {{
                padding: 8px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QTableWidget {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                gridline-color: {colors['border']};
            }}
            QTableWidget::item {{
                padding: 5px;
            }}
            QTableWidget::item:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QHeaderView::section {{
                background-color: {colors['primary']};
                color: white;
                padding: 8px;
                border: none;
            }}
            QProgressBar {{
                background-color: {colors['surface']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background-color: {colors['primary']};
                border-radius: 6px;
            }}
            QLabel {{
                color: {colors['text_primary']};
            }}
            QDoubleSpinBox, QSpinBox {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                padding: 5px;
            }}
        """)

        # 特殊按钮样式
        self.infer_btn.setStyleSheet(f"""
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

    def _scan_models(self):
        """扫描可用模型"""
        self.model_combo.clear()
        self.model_combo.addItem("-- 请选择模型 --", None)

        models = ModelScanner.scan_models()

        for model in models:
            display_text = f"{model['name']} ({model['size']:.1f} MB)"
            self.model_combo.addItem(display_text, model)

        # 设置悬停提示
        self._update_combo_tooltips()

    def _update_combo_tooltips(self):
        """更新下拉框的悬停提示"""
        for i in range(1, self.model_combo.count()):
            model = self.model_combo.itemData(i)
            if model:
                tooltip = (
                    f"名称: {model['name']}\n"
                    f"类型: {model['type'].upper()}\n"
                    f"大小: {model['size']:.2f} MB\n"
                    f"路径: {model['path']}\n"
                    f"修改时间: {model['modified']}"
                )
                self.model_combo.setItemData(i, tooltip, Qt.ToolTipRole)

    def _on_model_combo_changed(self, index: int):
        """模型下拉框选择改变"""
        if index <= 0:
            self.current_model = None
            return

        model = self.model_combo.itemData(index)
        if model:
            self.current_model = model
            # 自动匹配推理尺寸
            self._auto_match_imgsz(model['name'])

    def _browse_model(self):
        """浏览选择模型文件"""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "Model Files (*.pt *.onnx *.engine *.tflite);;All Files (*)"
        )

        if path:
            # 创建模型信息
            import os
            from datetime import datetime
            model_info = {
                'name': os.path.basename(path),
                'path': path,
                'type': path.split('.')[-1],
                'size': os.path.getsize(path) / (1024 * 1024),
                'modified': datetime.fromtimestamp(os.path.getmtime(path))
            }
            self.current_model = model_info

            # 添加到下拉框并选中
            display_text = f"{model_info['name']} ({model_info['size']:.1f} MB)"
            self.model_combo.addItem(display_text, model_info)
            self.model_combo.setCurrentIndex(self.model_combo.count() - 1)

            # 自动匹配推理尺寸
            self._auto_match_imgsz(model_info['name'])

            # 设置提示
            tooltip = (
                f"名称: {model_info['name']}\n"
                f"类型: {model_info['type'].upper()}\n"
                f"大小: {model_info['size']:.2f} MB\n"
                f"路径: {model_info['path']}\n"
                f"修改时间: {model_info['modified']}"
            )
            self.model_combo.setItemData(
                self.model_combo.count() - 1,
                tooltip,
                Qt.ToolTipRole
            )

    def _auto_match_imgsz(self, model_name: str):
        """根据模型名称自动匹配最佳推理尺寸"""
        # 常见的YOLO模型尺寸映射
        size_mapping = {
            'n': '640',   # nano
            's': '640',   # small
            'm': '640',   # medium
            'l': '640',   # large
            'x': '640',   # xlarge
            'n6': '1280',  # nano-p6
            's6': '1280',  # small-p6
            'm6': '1280',  # medium-p6
            'l6': '1280',  # large-p6
            'x6': '1280',  # xlarge-p6
            'n-seg': '640',
            's-seg': '640',
            'm-seg': '640',
            'l-seg': '640',
            'x-seg': '640',
            'n-pose': '640',
            's-pose': '640',
            'm-pose': '640',
            'l-pose': '640',
            'x-pose': '640',
            'n-obb': '640',
            's-obb': '640',
            'm-obb': '640',
            'l-obb': '640',
            'x-obb': '640',
        }

        # 从模型名称中提取模型类型
        model_lower = model_name.lower()
        matched_size = None

        # 优先检查p6模型（高分辨率）
        for key in ['n6', 's6', 'm6', 'l6', 'x6']:
            if key in model_lower:
                matched_size = size_mapping[key]
                break

        # 如果没有匹配到p6模型，检查标准模型
        if not matched_size:
            for key in ['n-seg', 's-seg', 'm-seg', 'l-seg', 'x-seg',
                       'n-pose', 's-pose', 'm-pose', 'l-pose', 'x-pose',
                       'n-obb', 's-obb', 'm-obb', 'l-obb', 'x-obb']:
                if key in model_lower:
                    matched_size = size_mapping[key]
                    break

        # 如果没有匹配到特殊模型，检查基础模型类型
        if not matched_size:
            for key in ['n', 's', 'm', 'l', 'x']:
                # 确保是独立的模型标识（后面跟着数字或点或下划线或结尾）
                import re
                if re.search(rf'yolo.*{key}(?![a-z])', model_lower) or \
                   re.search(rf'{key}(?![a-z])', model_lower):
                    matched_size = size_mapping[key]
                    break

        # 如果匹配到尺寸，自动设置
        if matched_size:
            index = self.imgsz_combo.findText(matched_size)
            if index >= 0:
                self.imgsz_combo.setCurrentIndex(index)
                self.logger.info(f"模型 {model_name} 自动匹配推理尺寸: {matched_size}")

    def _scan_cameras(self):
        """扫描可用摄像头"""
        self.camera_combo.clear()

        try:
            _ensure_deps()  # 确保依赖库已加载

            # 添加USB摄像头
            for i in range(5):  # 扫描前5个摄像头索引
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    self.camera_combo.addItem(f"USB摄像头 {i}", f"usb:{i}")
                    cap.release()
        except Exception as e:
            self.logger.warning(f"扫描摄像头失败: {e}")
        
        # 如果配置了网络摄像头，添加网络摄像头选项
        if self.camera_config['type'] == 'network' and self.camera_config['network_url']:
            self.camera_combo.addItem("网络摄像头", f"network:{self.camera_config['network_url']}")

    def _show_camera_settings(self):
        """显示摄像头设置对话框"""
        dialog = QDialog(self)
        dialog.setWindowTitle("摄像头设置")
        dialog.setMinimumWidth(400)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        layout = QVBoxLayout(dialog)
        
        # 摄像头类型选择
        type_group = QGroupBox("摄像头类型")
        type_layout = QVBoxLayout(type_group)
        
        usb_radio = QRadioButton("USB摄像头")
        network_radio = QRadioButton("网络摄像头 (RTSP/ONVIF)")
        
        if self.camera_config['type'] == 'usb':
            usb_radio.setChecked(True)
        else:
            network_radio.setChecked(True)
        
        type_layout.addWidget(usb_radio)
        type_layout.addWidget(network_radio)
        layout.addWidget(type_group)
        
        # USB摄像头设置
        usb_widget = QWidget()
        usb_layout = QFormLayout(usb_widget)
        usb_index_spin = QSpinBox()
        usb_index_spin.setRange(0, 10)
        usb_index_spin.setValue(self.camera_config['usb_index'])
        usb_layout.addRow("摄像头索引:", usb_index_spin)
        layout.addWidget(usb_widget)
        
        # 网络摄像头设置
        network_widget = QWidget()
        network_layout = QFormLayout(network_widget)
        
        # 协议选择
        protocol_combo = QComboBox()
        protocol_combo.addItems(["RTSP", "ONVIF", "HTTP"])
        protocol_combo.setCurrentText(self.camera_config['protocol'].upper())
        network_layout.addRow("协议:", protocol_combo)
        
        # IP地址
        ip_edit = QLineEdit(self.camera_config['ip'])
        ip_edit.setPlaceholderText("192.168.1.100")
        network_layout.addRow("IP地址:", ip_edit)
        
        # 端口
        port_spin = QSpinBox()
        port_spin.setRange(1, 65535)
        port_spin.setValue(self.camera_config['port'])
        network_layout.addRow("端口:", port_spin)
        
        # 用户名
        username_edit = QLineEdit(self.camera_config['username'])
        username_edit.setPlaceholderText("admin")
        network_layout.addRow("用户名:", username_edit)
        
        # 密码
        password_edit = QLineEdit(self.camera_config['password'])
        password_edit.setEchoMode(QLineEdit.Password)
        password_edit.setPlaceholderText("password")
        network_layout.addRow("密码:", password_edit)
        
        # 流路径（RTSP）
        stream_edit = QLineEdit(self.camera_config['stream_path'])
        stream_edit.setPlaceholderText("/stream1 或 /live/ch00_0")
        network_layout.addRow("流路径:", stream_edit)
        
        # 完整URL预览
        url_preview = QLabel()
        url_preview.setStyleSheet("color: gray; font-size: 11px;")
        url_preview.setWordWrap(True)
        network_layout.addRow("URL预览:", url_preview)
        
        def update_url_preview():
            protocol = protocol_combo.currentText().lower()
            ip = ip_edit.text()
            port = port_spin.value()
            username = username_edit.text()
            password = password_edit.text()
            stream = stream_edit.text()
            
            if protocol == 'rtsp':
                if username and password:
                    url = f"rtsp://{username}:{password}@{ip}:{port}{stream}"
                else:
                    url = f"rtsp://{ip}:{port}{stream}"
            elif protocol == 'onvif':
                url = f"onvif://{ip}:{port}"
            else:  # http
                url = f"http://{ip}:{port}{stream}"
            
            url_preview.setText(url)
        
        # 连接信号更新URL预览
        protocol_combo.currentTextChanged.connect(update_url_preview)
        ip_edit.textChanged.connect(update_url_preview)
        port_spin.valueChanged.connect(update_url_preview)
        username_edit.textChanged.connect(update_url_preview)
        password_edit.textChanged.connect(update_url_preview)
        stream_edit.textChanged.connect(update_url_preview)
        update_url_preview()
        
        layout.addWidget(network_widget)
        
        # 根据选择显示/隐藏设置面板
        def on_type_changed():
            usb_widget.setVisible(usb_radio.isChecked())
            network_widget.setVisible(network_radio.isChecked())
        
        usb_radio.toggled.connect(on_type_changed)
        network_radio.toggled.connect(on_type_changed)
        on_type_changed()
        
        # 按钮
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        cancel_btn = QPushButton("取消")
        test_btn = QPushButton("测试连接")
        
        btn_layout.addWidget(test_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        # 测试连接
        def test_connection():
            try:
                _ensure_deps()  # 确保依赖库已加载
            except Exception as e:
                QMessageBox.warning(dialog, "错误", f"依赖库未安装: {e}")
                return

            if usb_radio.isChecked():
                index = usb_index_spin.value()
                cap = cv2.VideoCapture(index)
                if cap.isOpened():
                    cap.release()
                    QMessageBox.information(dialog, "成功", f"USB摄像头 {index} 连接成功！")
                else:
                    QMessageBox.warning(dialog, "失败", f"无法打开USB摄像头 {index}")
            else:
                # 测试网络摄像头
                protocol = protocol_combo.currentText().lower()
                ip = ip_edit.text()
                if not ip:
                    QMessageBox.warning(dialog, "错误", "请输入IP地址")
                    return
                
                port = port_spin.value()
                username = username_edit.text()
                password = password_edit.text()
                stream = stream_edit.text()
                
                if protocol == 'rtsp':
                    if username and password:
                        url = f"rtsp://{username}:{password}@{ip}:{port}{stream}"
                    else:
                        url = f"rtsp://{ip}:{port}{stream}"
                elif protocol == 'http':
                    url = f"http://{ip}:{port}{stream}"
                else:
                    QMessageBox.information(dialog, "提示", "ONVIF协议测试需要额外库支持，请保存后尝试采集")
                    return
                
                # 测试连接
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        QMessageBox.information(dialog, "成功", f"网络摄像头连接成功！\nURL: {url}")
                    else:
                        QMessageBox.warning(dialog, "失败", f"可以连接但无法读取视频流\nURL: {url}")
                else:
                    QMessageBox.warning(dialog, "失败", f"无法连接到网络摄像头\nURL: {url}")
        
        test_btn.clicked.connect(test_connection)
        
        # 确定和取消
        ok_btn.clicked.connect(dialog.accept)
        cancel_btn.clicked.connect(dialog.reject)
        
        if dialog.exec() == QDialog.Accepted:
            # 保存配置
            self.camera_config['type'] = 'usb' if usb_radio.isChecked() else 'network'
            self.camera_config['usb_index'] = usb_index_spin.value()
            self.camera_config['protocol'] = protocol_combo.currentText().lower()
            self.camera_config['ip'] = ip_edit.text()
            self.camera_config['port'] = port_spin.value()
            self.camera_config['username'] = username_edit.text()
            self.camera_config['password'] = password_edit.text()
            self.camera_config['stream_path'] = stream_edit.text()
            
            # 构建完整URL
            if self.camera_config['type'] == 'network':
                protocol = self.camera_config['protocol']
                ip = self.camera_config['ip']
                port = self.camera_config['port']
                username = self.camera_config['username']
                password = self.camera_config['password']
                stream = self.camera_config['stream_path']
                
                if protocol == 'rtsp':
                    if username and password:
                        self.camera_config['network_url'] = f"rtsp://{username}:{password}@{ip}:{port}{stream}"
                    else:
                        self.camera_config['network_url'] = f"rtsp://{ip}:{port}{stream}"
                elif protocol == 'http':
                    self.camera_config['network_url'] = f"http://{ip}:{port}{stream}"
                else:
                    self.camera_config['network_url'] = f"onvif://{ip}:{port}"
            
            # 重新扫描摄像头
            self._scan_cameras()
            
            self.logger.info(f"摄像头配置已保存: {self.camera_config}")

    def _on_source_type_changed(self, index: int):
        """输入源类型改变"""
        # 0: 图像文件, 1: 图像文件夹, 2: 视频文件, 3: 摄像头, 4: 屏幕捕获
        if index in [0, 1, 2, 4]:  # 图像、文件夹、视频、屏幕捕获
            self.source_stack.setCurrentIndex(0)
            if index == 4:  # 屏幕捕获
                self.source_path_edit.setText("screen")
        elif index == 3:  # 摄像头
            self.source_stack.setCurrentIndex(1)
            self._scan_cameras()

        # 根据输入源类型切换导航面板显示
        self._update_nav_panel(index)

    def _update_nav_panel(self, source_type: int):
        """根据输入源类型更新导航面板显示"""
        # 0: 图像文件, 1: 图像文件夹, 2: 视频文件, 3: 摄像头, 4: 屏幕捕获
        if source_type == 1:  # 图像文件夹 - 显示上一张/下一张
            self.prev_btn.setVisible(True)
            self.image_counter_label.setVisible(True)
            self.next_btn.setVisible(True)
            self.video_play_btn.setVisible(False)
            self.video_pause_btn.setVisible(False)
            self.screen_start_btn.setVisible(False)
            self.screen_stop_btn.setVisible(False)
            self.screen_status_label.setVisible(False)
            self.camera_control_widget.setVisible(False)
        elif source_type == 2:  # 视频文件 - 显示播放/暂停
            self.prev_btn.setVisible(False)
            self.image_counter_label.setVisible(True)
            self.image_counter_label.setText("准备就绪")  # 视频模式显示状态而非 0/0
            self.next_btn.setVisible(False)
            self.video_play_btn.setVisible(True)
            self.video_pause_btn.setVisible(False)
            self.screen_start_btn.setVisible(False)
            self.screen_stop_btn.setVisible(False)
            self.screen_status_label.setVisible(False)
            self.camera_control_widget.setVisible(False)
        elif source_type == 3:  # 摄像头 - 显示采集控制按钮
            self.prev_btn.setVisible(False)
            self.image_counter_label.setVisible(False)
            self.next_btn.setVisible(False)
            self.video_play_btn.setVisible(False)
            self.video_pause_btn.setVisible(False)
            self.screen_start_btn.setVisible(False)
            self.screen_stop_btn.setVisible(False)
            self.screen_status_label.setVisible(False)
            self.camera_control_widget.setVisible(True)
            # 重置摄像头按钮状态
            self.camera_start_btn.setVisible(True)
            self.camera_stop_btn.setVisible(False)
            self.camera_status_label.setText("点击开始采集按钮进行摄像头推理")
        elif source_type == 4:  # 屏幕捕获 - 显示开始/结束按钮
            self.prev_btn.setVisible(False)
            self.image_counter_label.setVisible(False)
            self.next_btn.setVisible(False)
            self.video_play_btn.setVisible(False)
            self.video_pause_btn.setVisible(False)
            self.screen_start_btn.setVisible(True)
            self.screen_stop_btn.setVisible(False)
            self.screen_status_label.setVisible(True)
            self.screen_status_label.setText("点击开始捕获按钮进行屏幕推理")
            self.camera_control_widget.setVisible(False)
        else:  # 单张图像 - 隐藏所有导航
            self.prev_btn.setVisible(False)
            self.image_counter_label.setVisible(False)
            self.next_btn.setVisible(False)
            self.video_play_btn.setVisible(False)
            self.video_pause_btn.setVisible(False)
            self.screen_start_btn.setVisible(False)
            self.screen_stop_btn.setVisible(False)
            self.screen_status_label.setVisible(False)
            self.camera_control_widget.setVisible(False)

    def _toggle_video_playback(self):
        """播放缓存的检测视频"""
        if self.cached_video_path and os.path.exists(self.cached_video_path):
            # 使用系统默认的视频播放器打开
            import subprocess
            import platform
            
            try:
                if platform.system() == 'Windows':
                    os.startfile(self.cached_video_path)
                elif platform.system() == 'Darwin':  # macOS
                    subprocess.call(['open', self.cached_video_path])
                else:  # Linux
                    subprocess.call(['xdg-open', self.cached_video_path])
            except Exception as e:
                QMessageBox.warning(self, "错误", f"无法播放视频:\n{str(e)}")
        else:
            QMessageBox.information(self, "提示", "没有可播放的缓存视频")

    def _show_video_frame_result(self, frame_result: dict):
        """显示视频帧的推理结果"""
        # 显示结果图像
        image_path = frame_result['source']
        detections = frame_result['detections']
        
        if os.path.exists(image_path):
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                self.image_display.set_image(pixmap)

        # 更新表格
        self.results_table.setRowCount(0)
        for detection in detections:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            for col, text in enumerate([
                detection['class_name'],
                f"{detection['confidence']:.3f}",
                f"{detection['bbox'][0]:.1f}",
                f"{detection['bbox'][1]:.1f}",
                f"{detection['bbox'][2]:.1f}",
                f"{detection['bbox'][3]:.1f}"
            ]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.results_table.setItem(row, col, item)

    def _start_screen_capture(self):
        """开始屏幕捕获"""
        if not self.current_model:
            QMessageBox.warning(self, "警告", "请先选择一个模型")
            return

        # 更新按钮状态（只保留开始和结束）
        self.screen_start_btn.setVisible(False)
        self.screen_stop_btn.setVisible(True)
        self.screen_stop_btn.setEnabled(True)
        self.screen_status_label.setText("正在捕获屏幕...")

        # 获取参数
        params = {
            'conf': self.conf_spin.value(),
            'iou': self.iou_spin.value(),
            'imgsz': int(self.imgsz_combo.currentText()),
            'max_det': self.max_det_spin.value(),
            'vid_stride': self.vid_stride_spin.value(),
            'line_width': self.line_width_spin.value(),
            'show_labels': self.show_labels_check.isChecked(),
            'show_conf': self.show_conf_check.isChecked(),
            'show_boxes': self.show_boxes_check.isChecked(),
        }

        # 创建并启动屏幕捕获线程
        self.infer_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 无限进度

        self.inference_thread = InferenceThread(
            self.current_model['path'],
            "screen",
            params,
            is_video=True
        )
        self.inference_thread.result_ready.connect(self._on_screen_capture_result)
        self.inference_thread.error_occurred.connect(self._on_inference_error)
        self.inference_thread.frame_ready.connect(self._on_video_frame)
        self.inference_thread.start()

    def _stop_screen_capture(self):
        """停止屏幕捕获"""
        if self.inference_thread and self.inference_thread.isRunning():
            self.inference_thread.stop()
            self.inference_thread.wait(1000)  # 等待1秒

        # 恢复按钮状态
        self.screen_start_btn.setVisible(True)
        self.screen_start_btn.setEnabled(True)
        self.screen_stop_btn.setVisible(False)
        self.screen_status_label.setText("点击开始捕获按钮进行屏幕推理")
        self.infer_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def _on_screen_capture_result(self, result: dict):
        """屏幕捕获结果处理"""
        # 保存缓存视频路径
        self.cached_video_path = result.get('cached_video_path')
        self.video_frame_results = result.get('all_frame_results', [])

        # 恢复按钮状态
        self.screen_start_btn.setVisible(True)
        self.screen_start_btn.setEnabled(True)
        self.screen_stop_btn.setVisible(False)
        self.screen_status_label.setText(f"捕获完成！共 {result.get('frame_count', 0)} 帧")

        # 启用播放按钮（如果有缓存视频）
        if self.cached_video_path and os.path.exists(self.cached_video_path):
            self.video_play_btn.setVisible(True)
            self.video_play_btn.setEnabled(True)

        # 显示最后一帧的结果
        if self.video_frame_results:
            last_frame = self.video_frame_results[-1]
            self._show_video_frame_result(last_frame)

        # 更新统计信息
        inference_time = result.get('inference_time', 0)
        total_detections = result.get('total', 0)
        self.stats_label.setText(
            f"屏幕捕获完成 | 总帧数: {result.get('frame_count', 0)} | "
            f"总目标数: {total_detections} | 耗时: {inference_time:.2f}秒"
        )

        self.infer_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def _start_camera_capture(self):
        """开始摄像头采集"""
        if not self.current_model:
            QMessageBox.warning(self, "警告", "请先选择一个模型")
            return

        camera_data = self.camera_combo.currentData()
        if camera_data is None:
            QMessageBox.warning(self, "警告", "未找到可用摄像头")
            return

        # 解析摄像头数据源
        if camera_data.startswith("usb:"):
            camera_source = int(camera_data.split(":")[1])
            camera_type = "USB"
        elif camera_data.startswith("network:"):
            camera_source = camera_data.split(":", 1)[1]
            camera_type = "网络"
        else:
            # 兼容旧格式
            camera_source = int(camera_data)
            camera_type = "USB"

        # 更新按钮状态
        self.camera_start_btn.setVisible(False)
        self.camera_stop_btn.setVisible(True)
        self.camera_stop_btn.setEnabled(True)
        self.camera_status_label.setText(f"正在采集{camera_type}摄像头...")

        # 获取参数
        params = {
            'conf': self.conf_spin.value(),
            'iou': self.iou_spin.value(),
            'imgsz': int(self.imgsz_combo.currentText()),
            'max_det': self.max_det_spin.value(),
            'vid_stride': self.vid_stride_spin.value(),
            'line_width': self.line_width_spin.value(),
            'show_labels': self.show_labels_check.isChecked(),
            'show_conf': self.show_conf_check.isChecked(),
            'show_boxes': self.show_boxes_check.isChecked(),
        }

        # 创建并启动摄像头采集线程
        self.infer_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 无限进度

        self.inference_thread = InferenceThread(
            self.current_model['path'],
            camera_source,
            params,
            is_video=True
        )
        self.inference_thread.result_ready.connect(self._on_camera_capture_result)
        self.inference_thread.error_occurred.connect(self._on_inference_error)
        self.inference_thread.frame_ready.connect(self._on_video_frame)
        self.inference_thread.start()

    def _stop_camera_capture(self):
        """停止摄像头采集"""
        if self.inference_thread and self.inference_thread.isRunning():
            self.inference_thread.stop()
            self.inference_thread.wait(1000)  # 等待1秒

        # 恢复按钮状态
        self.camera_start_btn.setVisible(True)
        self.camera_start_btn.setEnabled(True)
        self.camera_stop_btn.setVisible(False)
        self.camera_status_label.setText("点击开始采集按钮进行摄像头推理")
        self.infer_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def _single_camera_capture(self):
        """单帧采集 - 捕获一帧并检测"""
        if not self.current_model:
            QMessageBox.warning(self, "警告", "请先选择一个模型")
            return

        try:
            _ensure_deps()  # 确保依赖库已加载
        except Exception as e:
            QMessageBox.warning(self, "错误", f"依赖库未安装: {e}")
            return

        camera_data = self.camera_combo.currentData()
        if camera_data is None:
            QMessageBox.warning(self, "警告", "未找到可用摄像头")
            return

        # 解析摄像头数据源
        if camera_data.startswith("usb:"):
            camera_source = int(camera_data.split(":")[1])
            camera_type = "USB"
        elif camera_data.startswith("network:"):
            camera_source = camera_data.split(":", 1)[1]
            camera_type = "网络"
        else:
            # 兼容旧格式
            camera_source = int(camera_data)
            camera_type = "USB"

        # 打开摄像头
        cap = cv2.VideoCapture(camera_source)
        if not cap.isOpened():
            QMessageBox.warning(self, "警告", f"无法打开{camera_type}摄像头")
            return

        # 读取一帧
        ret, frame = cap.read()
        cap.release()

        if not ret:
            QMessageBox.warning(self, "警告", f"无法读取{camera_type}摄像头画面")
            return

        # 保存临时图像
        temp_path = os.path.join(tempfile.gettempdir(), f"camera_single_{int(time.time())}.jpg")
        cv2.imwrite(temp_path, frame)

        # 执行推理
        try:
            from ultralytics import YOLO
            model = YOLO(self.current_model['path'])

            params = {
                'conf': self.conf_spin.value(),
                'iou': self.iou_spin.value(),
                'imgsz': int(self.imgsz_combo.currentText()),
                'show': False,
                'save': False,
            }

            results = model(temp_path, **params)

            # 解析结果
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        detection = {
                            'class': int(box.cls),
                            'class_name': result.names[int(box.cls)],
                            'confidence': float(box.conf),
                            'bbox': box.xyxy.tolist()[0]
                        }
                        detections.append(detection)

            # 显示结果
            self._show_video_frame_result({
                'source': temp_path,
                'detections': detections
            })

            # 更新统计
            self.stats_label.setText(f"单帧采集完成 | 目标数: {len(detections)}")
            self.camera_status_label.setText(f"单帧采集完成，检测到 {len(detections)} 个目标")

        except Exception as e:
            QMessageBox.warning(self, "错误", f"单帧采集失败:\n{str(e)}")

    def _on_camera_capture_result(self, result: dict):
        """摄像头采集结果处理"""
        # 保存缓存视频路径
        self.cached_video_path = result.get('cached_video_path')
        self.video_frame_results = result.get('all_frame_results', [])

        # 恢复按钮状态
        self.camera_start_btn.setVisible(True)
        self.camera_start_btn.setEnabled(True)
        self.camera_stop_btn.setVisible(False)
        self.camera_status_label.setText(f"采集完成！共 {result.get('frame_count', 0)} 帧")

        # 启用播放按钮（如果有缓存视频）
        if self.cached_video_path and os.path.exists(self.cached_video_path):
            self.video_play_btn.setVisible(True)
            self.video_play_btn.setEnabled(True)

        # 显示最后一帧的结果
        if self.video_frame_results:
            last_frame = self.video_frame_results[-1]
            self._show_video_frame_result(last_frame)

        # 更新统计信息
        inference_time = result.get('inference_time', 0)
        total_detections = result.get('total', 0)
        self.stats_label.setText(
            f"摄像头采集完成 | 总帧数: {result.get('frame_count', 0)} | "
            f"总目标数: {total_detections} | 耗时: {inference_time:.2f}秒"
        )

        self.infer_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

    def _browse_source(self):
        """浏览输入源"""
        source_type = self.source_type_combo.currentIndex()

        if source_type == 0:  # 图像
            path, _ = QFileDialog.getOpenFileName(
                self, "选择图像", "",
                "Images (*.jpg *.jpeg *.png *.bmp *.tiff)"
            )
            if path:
                self.source_path_edit.setText(path)
                self._load_image_list([path])  # 单张图像
        elif source_type == 1:  # 图像文件夹
            folder_path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
            if folder_path:
                self.source_path_edit.setText(folder_path)
                # 扫描文件夹中的图像
                image_files = self._scan_image_folder(folder_path)
                if image_files:
                    self._load_image_list(image_files)
                else:
                    QMessageBox.warning(self, "警告", "文件夹中没有找到图像文件")
        elif source_type == 2:  # 视频
            path, _ = QFileDialog.getOpenFileName(
                self, "选择视频", "",
                "Videos (*.mp4 *.avi *.mov *.mkv)"
            )
            if path:
                self.source_path_edit.setText(path)

    def _scan_image_folder(self, folder_path: str) -> list:
        """扫描文件夹中的图像文件"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        image_files = []
        try:
            for file in sorted(os.listdir(folder_path)):
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    image_files.append(os.path.join(folder_path, file))
        except Exception as e:
            self.logger.error(f"扫描文件夹失败: {e}")
        return image_files

    def _load_image_list(self, image_files: list):
        """加载图像列表并启用导航"""
        # 确保所有路径都是绝对路径
        self.image_files = [os.path.abspath(f) for f in image_files]
        self.current_image_index = 0
        self.total_images = len(self.image_files)
        self.image_results = {}  # 清空之前的结果
        self.single_inference_times = {}

        # 启用导航按钮
        self.prev_btn.setEnabled(self.total_images > 1)
        self.next_btn.setEnabled(self.total_images > 1)
        self.image_counter_label.setText(f"1 / {self.total_images}")

        # 显示第一张图像
        if self.image_files:
            self._display_current_image()

    def _display_current_image(self):
        """显示当前索引的图像及其推理结果"""
        if not self.image_files or self.current_image_index >= len(self.image_files):
            return

        image_path = self.image_files[self.current_image_index]
        self.image_counter_label.setText(f"{self.current_image_index + 1} / {self.total_images}")

        # 更新导航按钮状态
        self.prev_btn.setEnabled(self.current_image_index > 0)
        self.next_btn.setEnabled(self.current_image_index < self.total_images - 1)

        # 如果该图像有推理结果，则显示
        if image_path in self.image_results:
            result = self.image_results[image_path]
            self._show_image_result(image_path, result)
        else:
            # 清除显示，等待推理
            self.image_display.setText(f"图像 {self.current_image_index + 1}\n等待推理...")
            self.results_table.setRowCount(0)
            self.stats_label.setText(f"图像 {self.current_image_index + 1} / {self.total_images} | 等待推理")

    def _show_image_result(self, image_path: str, result: dict):
        """显示单张图像的推理结果"""
        # 更新图像计数器标签
        self.image_counter_label.setText(f"{self.current_image_index + 1} / {self.total_images}")

        # 更新导航按钮状态
        self.prev_btn.setEnabled(self.current_image_index > 0)
        self.next_btn.setEnabled(self.current_image_index < self.total_images - 1)

        # 显示结果图像
        if os.path.exists(image_path):
            pixmap = self._draw_detections_on_image(image_path, result['detections'])
            if pixmap and not pixmap.isNull():
                self.image_display.set_image(pixmap)

        # 更新表格
        self.results_table.setRowCount(0)
        for detection in result['detections']:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            for col, text in enumerate([
                detection['class_name'],
                f"{detection['confidence']:.3f}",
                f"{detection['bbox'][0]:.1f}",
                f"{detection['bbox'][1]:.1f}",
                f"{detection['bbox'][2]:.1f}",
                f"{detection['bbox'][3]:.1f}"
            ]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.results_table.setItem(row, col, item)

        # 更新统计信息 - 显示平均耗时和总耗时
        avg_time = self.batch_inference_time / self.total_images if self.total_images > 0 else 0
        total_time = self.batch_inference_time

        if self.total_images > 1:
            self.stats_label.setText(
                f"图像 {self.current_image_index + 1} / {self.total_images} | "
                f"平均耗时: {avg_time:.2f}s | "
                f"总耗时: {total_time:.2f}s | "
                f"目标数: {result['total']}"
            )
        else:
            self.stats_label.setText(
                f"耗时: {total_time:.2f}s | 目标数: {result['total']}"
            )

        # 启用导出按钮
        self.export_result_btn.setEnabled(True)

    def _prev_image(self):
        """显示上一张图像"""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self._display_current_image()

    def _next_image(self):
        """显示下一张图像"""
        if self.current_image_index < self.total_images - 1:
            self.current_image_index += 1
            self._display_current_image()

    def _test_camera(self):
        """测试摄像头"""
        try:
            _ensure_deps()  # 确保依赖库已加载
        except Exception as e:
            QMessageBox.warning(self, "错误", f"依赖库未安装: {e}")
            return

        camera_index = self.camera_combo.currentData()
        if camera_index is None:
            QMessageBox.warning(self, "警告", "未找到可用摄像头")
            return

        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                QMessageBox.information(self, "成功", f"摄像头 {camera_index} 测试成功！")
            else:
                QMessageBox.warning(self, "警告", "无法读取摄像头画面")
            cap.release()
        else:
            QMessageBox.warning(self, "警告", "无法打开摄像头")

    def _toggle_realtime_detection(self):
        """切换实时检测状态"""
        try:
            _ensure_deps()  # 确保依赖库已加载
        except Exception as e:
            QMessageBox.warning(self, "错误", f"依赖库未安装: {e}")
            return

        if not hasattr(self, 'realtime_timer') or self.realtime_timer is None:
            # 开始实时检测
            if not self.current_model:
                QMessageBox.warning(self, "警告", "请先选择一个模型")
                return

            camera_index = self.camera_combo.currentData()
            if camera_index is None:
                QMessageBox.warning(self, "警告", "未找到可用摄像头")
                return

            # 打开摄像头
            self.realtime_capture = cv2.VideoCapture(int(camera_index))
            if not self.realtime_capture.isOpened():
                QMessageBox.warning(self, "警告", "无法打开摄像头")
                return

            # 创建定时器进行实时检测
            self.realtime_timer = QTimer(self)
            self.realtime_timer.timeout.connect(self._realtime_detect_frame)
            self.realtime_timer.start(100)  # 每100ms检测一次

            self.realtime_detect_btn.setText("⏹️ 停止检测")
            self.realtime_detect_btn.setStyleSheet("background-color: #ff4444; color: white;")
            self.logger.info(f"开始摄像头 {camera_index} 实时检测")
        else:
            # 停止实时检测
            self._stop_realtime_detection()

    def _stop_realtime_detection(self):
        """停止实时检测"""
        if hasattr(self, 'realtime_timer') and self.realtime_timer:
            self.realtime_timer.stop()
            self.realtime_timer = None

        if hasattr(self, 'realtime_capture') and self.realtime_capture:
            self.realtime_capture.release()
            self.realtime_capture = None

        self.realtime_detect_btn.setText("🔴 实时检测")
        self.realtime_detect_btn.setStyleSheet("")
        self.logger.info("停止实时检测")

    def _realtime_detect_frame(self):
        """实时检测单帧"""
        if not hasattr(self, 'realtime_capture') or not self.realtime_capture:
            return

        ret, frame = self.realtime_capture.read()
        if not ret:
            return

        # 保存临时图像
        temp_path = os.path.join(tempfile.gettempdir(), "realtime_capture.jpg")
        cv2.imwrite(temp_path, frame)

        # 执行推理
        try:
            from ultralytics import YOLO
            model = YOLO(self.current_model['path'])

            results = model(temp_path, show=False, verbose=False)

            # 解析结果
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        detection = {
                            'class': int(box.cls),
                            'class_name': result.names[int(box.cls)],
                            'confidence': float(box.conf),
                            'bbox': box.xyxy.tolist()[0]
                        }
                        detections.append(detection)

            # 显示结果
            self._show_realtime_result(temp_path, detections)

        except Exception as e:
            self.logger.error(f"实时检测失败: {e}")

    def _show_realtime_result(self, image_path: str, detections: list):
        """显示实时检测结果"""
        pixmap = self._draw_detections_on_image(image_path, detections)
        if pixmap and not pixmap.isNull():
            self.image_display.set_image(pixmap)

        # 更新统计
        self.stats_label.setText(f"实时检测目标数: {len(detections)}")

        # 更新表格
        self.results_table.setRowCount(0)
        for detection in detections:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            for col, text in enumerate([
                detection['class_name'],
                f"{detection['confidence']:.3f}",
                f"{detection['bbox'][0]:.1f}",
                f"{detection['bbox'][1]:.1f}",
                f"{detection['bbox'][2]:.1f}",
                f"{detection['bbox'][3]:.1f}"
            ]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.results_table.setItem(row, col, item)

    def _single_capture_detect(self):
        """单采检测 - 捕获一帧并检测"""
        if not self.current_model:
            QMessageBox.warning(self, "警告", "请先选择一个模型")
            return

        try:
            _ensure_deps()  # 确保依赖库已加载
        except Exception as e:
            QMessageBox.warning(self, "错误", f"依赖库未安装: {e}")
            return

        camera_index = self.camera_combo.currentData()
        if camera_index is None:
            QMessageBox.warning(self, "警告", "未找到可用摄像头")
            return

        # 打开摄像头
        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            QMessageBox.warning(self, "警告", "无法打开摄像头")
            return

        # 读取一帧
        ret, frame = cap.read()
        cap.release()

        if not ret:
            QMessageBox.warning(self, "警告", "无法读取摄像头画面")
            return

        # 保存临时图像
        temp_path = os.path.join(tempfile.gettempdir(), "single_capture.jpg")
        cv2.imwrite(temp_path, frame)

        # 执行推理
        self.logger.info(f"执行单采检测，摄像头: {camera_index}")

        # 使用推理线程
        params = {
            'conf': self.conf_spin.value(),
            'iou': self.iou_spin.value(),
            'imgsz': int(self.imgsz_combo.currentText()),
            'show': False,
            'save': False,
            'max_det': self.max_det_spin.value(),
            'vid_stride': self.vid_stride_spin.value(),
            'line_width': self.line_width_spin.value(),
            'half': self.half_check.isChecked(),
            'dnn': self.dnn_check.isChecked(),
            'augment': self.augment_check.isChecked(),
            'agnostic_nms': self.agnostic_nms_check.isChecked(),
            'retina_masks': self.retina_masks_check.isChecked(),
            'visualize': self.visualize_check.isChecked(),
            'show_labels': self.show_labels_check.isChecked(),
            'show_conf': self.show_conf_check.isChecked(),
            'show_boxes': self.show_boxes_check.isChecked(),
            'save_txt': self.save_txt_check.isChecked(),
            'save_conf': self.save_conf_check.isChecked(),
            'save_crop': self.save_crop_check.isChecked(),
            'save_frames': self.save_frames_check.isChecked(),
            'classes': self.classes_edit.text() if self.classes_edit.text() else None,
        }

        self.infer_btn.setEnabled(False)
        self.infer_btn.setText("⏳ 推理中...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        self.inference_thread = InferenceThread(
            self.current_model['path'],
            temp_path,
            params
        )
        self.inference_thread.result_ready.connect(self._on_inference_result)
        self.inference_thread.error_occurred.connect(self._on_inference_error)
        self.inference_thread.start()

    def _start_inference(self):
        """开始推理"""
        if not self.current_model:
            QMessageBox.warning(self, "警告", "请先选择一个模型")
            return

        source_type = self.source_type_combo.currentIndex()

        # 0: 图像文件, 1: 图像文件夹, 2: 视频文件, 3: 摄像头, 4: 屏幕捕获
        if source_type in [0, 1, 2]:  # 图像、文件夹、视频
            source_path = self.source_path_edit.text()
            if not source_path or not os.path.exists(source_path):
                QMessageBox.warning(self, "警告", "请选择有效的输入文件或文件夹")
                return
        elif source_type == 3:  # 摄像头
            source_path = self.camera_combo.currentData()
            if source_path is None:
                QMessageBox.warning(self, "警告", "请选择摄像头")
                return
            source_path = int(source_path)
        else:  # 屏幕捕获
            # 屏幕捕获特殊处理：显示提示并开始捕获
            self._start_screen_capture()
            return

        # 获取所有参数
        params = {
            'conf': self.conf_spin.value(),
            'iou': self.iou_spin.value(),
            'imgsz': int(self.imgsz_combo.currentText()),
            'show': self.show_check.isChecked(),
            'save': self.save_check.isChecked(),
            'max_det': self.max_det_spin.value(),
            'vid_stride': self.vid_stride_spin.value(),
            'line_width': self.line_width_spin.value(),
            'half': self.half_check.isChecked(),
            'dnn': self.dnn_check.isChecked(),
            'augment': self.augment_check.isChecked(),
            'agnostic_nms': self.agnostic_nms_check.isChecked(),
            'retina_masks': self.retina_masks_check.isChecked(),
            'visualize': self.visualize_check.isChecked(),
            'show_labels': self.show_labels_check.isChecked(),
            'show_conf': self.show_conf_check.isChecked(),
            'show_boxes': self.show_boxes_check.isChecked(),
            'save_txt': self.save_txt_check.isChecked(),
            'save_conf': self.save_conf_check.isChecked(),
            'save_crop': self.save_crop_check.isChecked(),
            'save_frames': self.save_frames_check.isChecked(),
            'classes': self.classes_edit.text() if self.classes_edit.text() else None,
        }

        # 判断是否为视频源（视频文件、摄像头、屏幕捕获）
        is_video = source_type in [2, 3, 4]  # 视频文件、摄像头、屏幕捕获

        # 创建并启动推理线程
        self.infer_btn.setEnabled(False)
        self.infer_btn.setText("⏳ 推理中...")
        self.progress_bar.setVisible(True)
        if is_video:
            self.progress_bar.setRange(0, 100)  # 视频显示进度百分比
        else:
            self.progress_bar.setRange(0, 0)  # 图像显示无限进度

        self.inference_thread = InferenceThread(
            self.current_model['path'],
            source_path,
            params,
            is_video=is_video
        )
        self.inference_thread.result_ready.connect(self._on_inference_result)
        self.inference_thread.error_occurred.connect(self._on_inference_error)
        if is_video:
            self.inference_thread.frame_ready.connect(self._on_video_frame)
            self.inference_thread.progress_updated.connect(self.progress_bar.setValue)
        self.inference_thread.start()

    def _on_inference_result(self, result: dict):
        """推理结果处理"""
        self.infer_btn.setEnabled(True)
        self.infer_btn.setText("🔍 开始推理")
        self.progress_bar.setVisible(False)

        # 获取结果信息
        source_path = result['source']
        inference_time = result.get('inference_time', 0)

        # 存储结果和耗时
        if self.total_images > 1:  # 批量处理模式
            self.image_results[source_path] = result
            # 计算单张耗时（总耗时除以图像数量，或使用传入的耗时）
            single_time = inference_time / self.total_images if inference_time > 0 and self.total_images > 0 else 0
            self.single_inference_times[source_path] = single_time
            # 更新总耗时
            if inference_time > 0:
                self.batch_inference_time = inference_time

            # 存储结果后，实时显示当前返回的图像结果
            if self.image_files:
                # 找到当前结果对应的图像索引
                current_idx = -1
                for idx, img_path in enumerate(self.image_files):
                    if img_path == source_path:
                        current_idx = idx
                        break
                
                if current_idx >= 0:
                    # 更新当前索引并显示结果
                    self.current_image_index = current_idx
                    self._show_image_result(source_path, result)
                else:
                    # 路径不匹配，尝试显示第一张有结果的图像
                    for idx, img_path in enumerate(self.image_files):
                        if img_path in self.image_results:
                            self.current_image_index = idx
                            self._show_image_result(img_path, self.image_results[img_path])
                            break
        elif result.get('is_video'):  # 视频处理模式
            # 保存缓存视频路径
            self.cached_video_path = result.get('cached_video_path')
            self.video_frame_results = result.get('all_frame_results', [])
            
            # 启用播放按钮
            self.video_play_btn.setEnabled(True)
            self.image_counter_label.setText(f"共 {result.get('frame_count', 0)} 帧 | 点击播放查看")
            
            # 显示最后一帧的结果
            if self.video_frame_results:
                last_frame = self.video_frame_results[-1]
                self._show_video_frame_result(last_frame)
        else:  # 单张处理模式
            self.batch_inference_time = inference_time
            self.single_inference_times[source_path] = inference_time

            # 更新统计 - 包含检测目标数和耗时
            self.stats_label.setText(f"检测目标数: {result['total']}  |  推理耗时: {inference_time:.2f}秒")

            # 更新表格
            self.results_table.setRowCount(0)
            for detection in result['detections']:
                row = self.results_table.rowCount()
                self.results_table.insertRow(row)

                # 创建表格项
                for col, text in enumerate([
                    detection['class_name'],
                    f"{detection['confidence']:.3f}",
                    f"{detection['bbox'][0]:.1f}",
                    f"{detection['bbox'][1]:.1f}",
                    f"{detection['bbox'][2]:.1f}",
                    f"{detection['bbox'][3]:.1f}"
                ]):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    item.setToolTip(f"类别：{detection['class_name']}, 置信度：{detection['confidence']:.3f}")
                    self.results_table.setItem(row, col, item)

            # 启用导出按钮
            self.export_result_btn.setEnabled(True)

            # 显示结果图像（如果有）
            if os.path.exists(str(source_path)):
                # 在图像上绘制检测框
                pixmap = self._draw_detections_on_image(str(source_path), result['detections'])
                if pixmap and not pixmap.isNull():
                    self.image_display.set_image(pixmap)

    def _draw_detections_on_image(self, image_path: str, detections: list) -> QPixmap:
        """在图像上绘制检测框和标签"""
        try:
            _ensure_deps()  # 确保依赖库已加载

            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                return QPixmap(image_path)

            # 转换BGR到RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]

            # 预定义颜色映射 - 每个类别固定一种颜色
            color_map = {
                0: (255, 0, 0),      # 红色
                1: (0, 255, 0),      # 绿色
                2: (0, 0, 255),      # 蓝色
                3: (255, 255, 0),    # 青色
                4: (255, 0, 255),    # 紫色
                5: (0, 255, 255),    # 黄色
                6: (128, 0, 128),    # 深紫
                7: (255, 165, 0),    # 橙色
                8: (255, 192, 203),  # 粉色
                9: (0, 128, 128),    # 深青
                10: (128, 128, 0),   # 橄榄
                11: (128, 0, 0),     # 深红
                12: (0, 128, 0),     # 深绿
                13: (0, 0, 128),     # 深蓝
                14: (192, 192, 192), # 灰色
                15: (128, 128, 128), # 深灰
            }

            # 获取用户设置的参数
            show_labels = self.show_labels_check.isChecked()
            show_conf = self.show_conf_check.isChecked()
            show_boxes = self.show_boxes_check.isChecked()
            user_line_width = self.line_width_spin.value()

            # 根据图像分辨率自动计算字体大小和线宽
            base_font_scale = max(0.5, min(h, w) / 1000.0)  # 根据图像大小自动调整
            base_thickness = max(1, int(base_font_scale * 2))

            # 绘制每个检测框
            for det in detections:
                bbox = det['bbox']
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                conf = det['confidence']
                class_name = det['class_name']
                class_id = det['class']

                # 根据类别ID选择颜色
                color = color_map.get(class_id % len(color_map), (255, 255, 255))

                # 绘制矩形框
                if show_boxes:
                    if user_line_width > 0:
                        line_width = user_line_width
                    else:
                        line_width = max(2, int(min(h, w) / 300))
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, line_width)

                # 准备标签文本
                label_parts = []
                if show_labels:
                    label_parts.append(class_name)
                if show_conf:
                    label_parts.append(f"{conf:.2f}")

                if label_parts and (show_labels or show_conf):
                    label = " ".join(label_parts)

                    # 计算文本大小 - 根据图像分辨率自动调整
                    font_scale = base_font_scale
                    thickness = base_thickness
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

                    # 绘制标签背景
                    label_y = max(y1 - 5, text_h + 5)
                    cv2.rectangle(image, (x1, label_y - text_h - 5), (x1 + text_w + 10, label_y + 5), color, -1)

                    # 根据背景色亮度选择文字颜色（黑或白）
                    # 使用相对亮度公式: L = 0.299*R + 0.587*G + 0.114*B
                    luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
                    text_color = (0, 0, 0) if luminance > 128 else (255, 255, 255)

                    # 绘制标签文字
                    cv2.putText(image, label, (x1 + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)

            # 转换为QPixmap
            height, width, channel = image.shape
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            return QPixmap.fromImage(q_image)

        except Exception as e:
            self.logger.error(f"绘制检测框失败: {e}")
            return QPixmap(image_path)

    def _on_inference_error(self, error_msg: str):
        """推理错误处理"""
        self.infer_btn.setEnabled(True)
        self.infer_btn.setText("🔍 开始推理")
        self.progress_bar.setVisible(False)

        QMessageBox.critical(self, "错误", f"推理失败:\n{error_msg}")

    def _on_video_frame(self, frame_result: dict):
        """处理视频实时帧结果"""
        # 实时显示当前帧的检测结果
        image_path = frame_result['source']
        detections = frame_result['detections']
        frame_number = frame_result.get('frame_number', 0)

        # 显示结果图像
        if os.path.exists(image_path):
            pixmap = self._draw_detections_on_image(image_path, detections)
            if pixmap and not pixmap.isNull():
                self.image_display.set_image(pixmap)

        # 更新表格
        self.results_table.setRowCount(0)
        for detection in detections:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            for col, text in enumerate([
                detection['class_name'],
                f"{detection['confidence']:.3f}",
                f"{detection['bbox'][0]:.1f}",
                f"{detection['bbox'][1]:.1f}",
                f"{detection['bbox'][2]:.1f}",
                f"{detection['bbox'][3]:.1f}"
            ]):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.results_table.setItem(row, col, item)

        # 更新统计信息
        self.stats_label.setText(
            f"视频帧: {frame_number} | "
            f"当前目标数: {len(detections)}"
        )

        # 启用导出按钮
        self.export_result_btn.setEnabled(True)

    def _export_results(self):
        """导出推理结果 - 支持CSV、图像、文件夹、视频"""
        # 检查是否有可导出的结果（表格有数据或视频源）
        source_type = self.source_type_combo.currentIndex()
        has_results = self.results_table.rowCount() > 0 or source_type in [2, 3, 4]

        if not has_results:
            QMessageBox.information(self, "提示", "没有可导出的结果")
            return

        # 创建导出选项菜单
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #2d2d2d;
                color: white;
                border: 1px solid #555;
                padding: 5px;
            }
            QMenu::item {
                padding: 8px 20px;
            }
            QMenu::item:selected {
                background-color: #0078d4;
            }
        """)

        export_csv_action = menu.addAction("📊 导出CSV数据")
        export_image_action = menu.addAction("🖼️ 导出结果图像")
        export_folder_action = menu.addAction("📁 导出图像文件夹")
        export_video_action = menu.addAction("🎬 导出视频")

        # 显示菜单
        action = menu.exec_(self.export_result_btn.mapToGlobal(
            QPoint(0, self.export_result_btn.height())))

        if action == export_csv_action:
            self._export_csv()
        elif action == export_image_action:
            self._export_image()
        elif action == export_folder_action:
            self._export_folder()
        elif action == export_video_action:
            self._export_video()

    def _export_csv(self):
        """导出CSV数据"""
        timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
        default_name = f"inference_results_{timestamp}.csv"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出推理结果",
            default_name,
            "CSV Files (*.csv);;Text Files (*.txt)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    headers = ["类别", "置信度", "X1", "Y1", "X2", "Y2"]
                    f.write(",".join(headers) + "\n")

                    for row in range(self.results_table.rowCount()):
                        row_data = []
                        for col in range(self.results_table.columnCount()):
                            item = self.results_table.item(row, col)
                            row_data.append(item.text() if item else "")
                        f.write(",".join(row_data) + "\n")

                QMessageBox.information(self, "成功", f"CSV已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"导出失败:\n{str(e)}")

    def _export_image(self):
        """导出结果图像"""
        pixmap = self.image_display.original_pixmap
        if not pixmap or pixmap.isNull():
            QMessageBox.warning(self, "警告", "没有可导出的结果图像")
            return

        timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
        default_name = f"inference_result_{timestamp}.png"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出结果图像",
            default_name,
            "PNG Images (*.png);;JPEG Images (*.jpg);;All Images (*.png *.jpg *.bmp)"
        )

        if file_path:
            try:
                if pixmap.save(file_path):
                    QMessageBox.information(self, "成功", f"图像已导出到:\n{file_path}")
                else:
                    QMessageBox.warning(self, "错误", "图像保存失败")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"导出失败:\n{str(e)}")

    def _export_folder(self):
        """导出图像文件夹（批量保存检测结果图像和CSV）"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择导出文件夹")
        if not folder_path:
            return

        if not self.image_files or len(self.image_files) == 0:
            QMessageBox.warning(self, "警告", "没有可导出的图像列表")
            return

        try:
            timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
            export_folder = os.path.join(folder_path, f"inference_results_{timestamp}")
            os.makedirs(export_folder, exist_ok=True)

            # 创建images子文件夹存放检测结果图像
            images_folder = os.path.join(export_folder, "images")
            os.makedirs(images_folder, exist_ok=True)

            # 创建labels子文件夹存放CSV结果
            labels_folder = os.path.join(export_folder, "labels")
            os.makedirs(labels_folder, exist_ok=True)

            exported_count = 0
            for i, img_path in enumerate(self.image_files):
                if not os.path.exists(img_path):
                    continue

                base_name = f"{i+1:04d}_{os.path.splitext(os.path.basename(img_path))[0]}"

                # 如果有推理结果，导出检测结果图像
                if img_path in self.image_results:
                    result = self.image_results[img_path]

                    # 1. 导出检测结果图像
                    pixmap = self._draw_detections_on_image(img_path, result['detections'])
                    if pixmap and not pixmap.isNull():
                        image_dest = os.path.join(images_folder, f"{base_name}.jpg")
                        pixmap.save(image_dest, "JPEG", 95)

                    # 2. 导出CSV结果文件
                    csv_dest = os.path.join(labels_folder, f"{base_name}.csv")
                    with open(csv_dest, 'w', encoding='utf-8') as f:
                        headers = ["类别", "置信度", "X1", "Y1", "X2", "Y2"]
                        f.write(",".join(headers) + "\n")

                        for detection in result['detections']:
                            row_data = [
                                detection['class_name'],
                                f"{detection['confidence']:.3f}",
                                f"{detection['bbox'][0]:.1f}",
                                f"{detection['bbox'][1]:.1f}",
                                f"{detection['bbox'][2]:.1f}",
                                f"{detection['bbox'][3]:.1f}"
                            ]
                            f.write(",".join(row_data) + "\n")

                    exported_count += 1

            # 导出汇总CSV文件
            summary_csv = os.path.join(export_folder, "summary.csv")
            with open(summary_csv, 'w', encoding='utf-8') as f:
                f.write("图像序号,图像文件名,检测目标数\n")
                for i, img_path in enumerate(self.image_files):
                    if img_path in self.image_results:
                        result = self.image_results[img_path]
                        f.write(f"{i+1},{os.path.basename(img_path)},{result['total']}\n")

            QMessageBox.information(
                self, "成功",
                f"文件夹已导出到:\n{export_folder}\n"
                f"共导出 {exported_count} 张结果图像\n"
                f"images/: 检测结果图像\n"
                f"labels/: 每张图像的CSV结果\n"
                f"summary.csv: 汇总统计"
            )
        except Exception as e:
            QMessageBox.warning(self, "错误", f"导出失败:\n{str(e)}")

    def _export_video(self):
        """导出检测结果视频"""
        # 检查是否有视频源
        source_type = self.source_type_combo.currentIndex()
        if source_type not in [2, 3, 4]:  # 不是视频源
            QMessageBox.warning(self, "警告", "当前不是视频源，无法导出视频")
            return

        # 选择保存路径
        timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
        default_name = f"inference_video_{timestamp}.mp4"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出检测结果视频",
            default_name,
            "MP4 Videos (*.mp4);;AVI Videos (*.avi);;All Videos (*.mp4 *.avi *.mov)"
        )

        if not file_path:
            return

        # 如果有缓存的视频，直接复制
        if self.cached_video_path and os.path.exists(self.cached_video_path):
            try:
                import shutil
                shutil.copy2(self.cached_video_path, file_path)
                QMessageBox.information(
                    self, "成功",
                    f"视频已导出到:\n{file_path}\n"
                    f"使用了缓存的检测视频"
                )
                return
            except Exception as e:
                QMessageBox.warning(self, "警告", f"复制缓存视频失败，将重新处理:\n{str(e)}")

        # 没有缓存或复制失败，重新处理视频
        # 获取源视频路径
        if source_type == 2:  # 视频文件
            source_path = self.source_path_edit.text()
        elif source_type == 3:  # 摄像头
            QMessageBox.warning(self, "警告", "摄像头实时视频不支持导出，请使用视频文件")
            return
        else:  # 屏幕捕获
            QMessageBox.warning(self, "警告", "屏幕捕获不支持导出视频")
            return

        if not os.path.exists(source_path):
            QMessageBox.warning(self, "警告", "源视频文件不存在")
            return

        try:
            _ensure_deps()  # 确保依赖库已加载
            from ultralytics import YOLO

            # 打开源视频
            cap = cv2.VideoCapture(source_path)
            if not cap.isOpened():
                QMessageBox.warning(self, "警告", "无法打开源视频")
                return

            # 获取视频属性
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))

            if not out.isOpened():
                QMessageBox.warning(self, "警告", "无法创建输出视频文件")
                cap.release()
                return

            # 加载模型
            model = YOLO(self.current_model['path'])

            # 获取参数
            params = {
                'conf': self.conf_spin.value(),
                'iou': self.iou_spin.value(),
                'imgsz': int(self.imgsz_combo.currentText()),
                'max_det': self.max_det_spin.value(),
                'vid_stride': self.vid_stride_spin.value(),
                'show_labels': self.show_labels_check.isChecked(),
                'show_conf': self.show_conf_check.isChecked(),
                'show_boxes': self.show_boxes_check.isChecked(),
            }

            # 处理视频
            frame_count = 0
            processed_count = 0

            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # 应用vid_stride
                if frame_count % params['vid_stride'] != 0:
                    # 不处理的帧直接写入
                    out.write(frame)
                    continue

                # 对帧进行推理
                results = model(frame, **params)

                # 获取带检测框的帧
                for result in results:
                    # 使用YOLO的plot方法绘制结果
                    plotted_frame = result.plot(
                        line_width=self.line_width_spin.value(),
                        labels=params['show_labels'],
                        conf=params['show_conf'],
                        boxes=params['show_boxes']
                    )
                    out.write(plotted_frame)
                    processed_count += 1

                # 更新进度
                if total_frames > 0:
                    progress = int((frame_count / total_frames) * 100)
                    self.progress_bar.setValue(progress)

            # 释放资源
            cap.release()
            out.release()

            self.progress_bar.setVisible(False)

            QMessageBox.information(
                self, "成功",
                f"视频已导出到:\n{file_path}\n"
                f"总帧数: {frame_count}\n"
                f"处理帧数: {processed_count}"
            )

        except Exception as e:
            self.progress_bar.setVisible(False)
            QMessageBox.warning(self, "错误", f"视频导出失败:\n{str(e)}")

    def _clear_results(self):
        """清空结果"""
        self.results_table.setRowCount(0)
        self.image_display.reset_view()
        self.image_display.original_pixmap = None
        self.image_display.setText("推理结果将显示在这里")
        self.stats_label.setText("检测目标数: 0")
        self.export_result_btn.setEnabled(False)

    def closeEvent(self, event):
        """关闭事件"""
        if self.inference_thread and self.inference_thread.isRunning():
            self.inference_thread.stop()
            self.inference_thread.wait(1000)
        event.accept()
