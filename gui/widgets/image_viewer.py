# -*- coding: utf-8 -*-
"""
图像查看器组件
支持图像显示、缩放和标注绘制
"""

from typing import List, Dict, Optional, Tuple
from PySide6.QtWidgets import QFrame, QMenu, QInputDialog, QLabel, QGraphicsOpacityEffect
from PySide6.QtCore import Qt, Signal, QPointF, QRectF, QPoint, QTimer, QPropertyAnimation
from PySide6.QtGui import QPainter, QPixmap, QColor, QPen, QFont, QBrush, QPalette


class ToastNotifier(QLabel):
    """无边框半透明提示框 - 用于显示操作反馈"""
    
    # 预定义颜色方案
    COLORS = {
        'success': ('rgba(76, 175, 80, 200)', 'rgba(76, 175, 80, 240)'),  # 绿色 - 成功
        'warning': ('rgba(255, 152, 0, 200)', 'rgba(255, 152, 0, 240)'),  # 橙色 - 警告
        'error': ('rgba(244, 67, 54, 200)', 'rgba(244, 67, 54, 240)'),     # 红色 - 错误
        'info': ('rgba(33, 150, 243, 200)', 'rgba(33, 150, 243, 240)'),    # 蓝色 - 信息
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        # 设置窗口标志，确保无边框 - 作为子窗口显示在父窗口内
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        # 启用透明背景，但使用QColor而不是样式表的rgba
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        # 确保提示框在父窗口内显示
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        
        # 透明效果用于淡入淡出动画
        self.opacity_effect = QGraphicsOpacityEffect(self)
        self.opacity_effect.setOpacity(0.0)
        self.setGraphicsEffect(self.opacity_effect)
        
        # 动画
        self.fade_in_animation = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.fade_in_animation.setDuration(200)
        self.fade_in_animation.setStartValue(0.0)
        self.fade_in_animation.setEndValue(1.0)
        
        self.fade_out_animation = QPropertyAnimation(self.opacity_effect, b"opacity")
        self.fade_out_animation.setDuration(300)
        self.fade_out_animation.setStartValue(1.0)
        self.fade_out_animation.setEndValue(0.0)
        
        # 定时器
        self.hide_timer = QTimer(self)
        self.hide_timer.timeout.connect(self._hide_toast)
        
        self.hide()
    
    def _set_style(self, msg_type: str = 'info'):
        """设置提示框样式 - 使用样式表设置半透明背景
        
        Args:
            msg_type: 消息类型 - 'success', 'warning', 'error', 'info'
        """
        # 定义颜色值 (R, G, B, Alpha)
        color_map = {
            'success': ((76, 175, 80, 200), (76, 175, 80, 255)),  # 绿色
            'warning': ((255, 152, 0, 200), (255, 152, 0, 255)),  # 橙色
            'error': ((244, 67, 54, 200), (244, 67, 54, 255)),     # 红色
            'info': ((33, 150, 243, 200), (33, 150, 243, 255)),    # 蓝色
        }
        
        bg_rgba, border_rgba = color_map.get(msg_type, color_map['info'])
        
        # 使用样式表设置所有样式（包括背景）
        self.setStyleSheet(f"""
            QLabel {{
                color: white;
                border-radius: 8px;
                border: 2px solid rgba({border_rgba[0]}, {border_rgba[1]}, {border_rgba[2]}, {border_rgba[3]});
                padding: 12px 24px;
                font-size: 14px;
                font-weight: bold;
                background-color: rgba({bg_rgba[0]}, {bg_rgba[1]}, {bg_rgba[2]}, {bg_rgba[3]});
            }}
        """)
    
    def show_message(self, message: str, duration: int = 1500, msg_type: str = 'info'):
        """显示提示消息 - 在右上角显示
        
        Args:
            message: 提示消息文本
            duration: 显示时长（毫秒）
            msg_type: 消息类型 - 'success', 'warning', 'error', 'info'
        """
        # 设置样式
        self._set_style(msg_type)
        
        self.setText(message)
        self.adjustSize()
        
        # 在父窗口右上角显示
        if self.parent():
            parent_rect = self.parent().rect()
            margin = 20  # 边距
            x = parent_rect.width() - self.width() - margin
            y = margin
            self.move(x, y)
        
        self.show()
        self.raise_()
        
        # 淡入
        self.fade_in_animation.stop()
        self.fade_in_animation.start()
        
        # 定时隐藏
        self.hide_timer.stop()
        self.hide_timer.start(duration)
    
    def _hide_toast(self):
        """隐藏提示框 - 带淡出动画"""
        self.fade_out_animation.stop()
        self.fade_out_animation.start()
        self.fade_out_animation.finished.connect(self.hide)


class ImageViewer(QFrame):
    """
    图像查看器 - 支持标注绘制和编辑
    
    特性：
    - 图像缩放和居中显示
    - 鼠标滚轮缩放
    - 鼠标绘制矩形标注
    - 类别差异化颜色显示
    - 标注信息实时显示
    - 标注框编辑（移动、删除、复制）
    - 操作模式切换（绘制/移动）
    - 撤销/重做功能
    """
    
    annotation_created = Signal(dict)  # 标注创建信号
    annotation_selected = Signal(int)  # 标注选中信号
    annotation_updated = Signal(int, dict)  # 标注更新信号
    annotation_deleted = Signal(int)  # 标注删除信号
    annotation_class_change_requested = Signal(int)  # 类别修改请求信号
    annotations_cleared = Signal()  # 所有标注被清除信号
    save_requested = Signal()  # 手动保存请求信号
    scale_changed = Signal(float)  # 缩放比例改变信号
    image_changed = Signal(int)  # 图像切换信号 (delta: -1=上一张, 1=下一张)
    class_changed = Signal(int)  # 类别切换信号 (delta: -1=上一个, 1=下一个)
    mode_changed = Signal(str)  # 模式切换信号
    mouse_position_changed = Signal(int, int)  # 鼠标位置改变信号 (x, y)

    # 多选相关信号
    annotations_selection_changed = Signal(list)  # 多选状态改变信号，传递选中索引列表

    # 撤销/重做信号
    undo_redo_state_changed = Signal()  # 撤销/重做状态改变信号，用于通知外部更新UI
    annotations_moved = Signal(list, float, float)  # 多选移动信号，传递(索引列表, delta_x, delta_y)
    annotations_resized = Signal(list, float)  # 多选缩放信号，传递(索引列表, scale_factor)

    # 复制粘贴信号
    annotations_copied = Signal(int)  # 标注复制信号，传递复制的标注数量
    annotations_pasted = Signal(int)  # 标注粘贴信号，传递粘贴的标注数量
    copy_paste_message = Signal(str, str)  # 复制粘贴消息信号，传递(消息内容, 消息类型)
    
    # 预定义的颜色方案（用于不同类别）- 扩展至80种颜色
    CATEGORY_COLORS = [
        # 基础鲜艳色 (0-11)
        (255, 0, 0),      # 红色
        (0, 255, 0),      # 绿色
        (0, 0, 255),      # 蓝色
        (255, 255, 0),    # 黄色
        (255, 0, 255),    # 品红
        (0, 255, 255),    # 青色
        (255, 128, 0),    # 橙色
        (128, 0, 255),    # 紫色
        (255, 192, 203),  # 粉色
        (128, 128, 0),    # 橄榄色
        (0, 128, 128),    # 深青色
        (128, 0, 0),      # 深红色
        # 深色系 (12-23)
        (0, 128, 0),      # 深绿色
        (0, 0, 128),      # 深蓝色
        (128, 128, 128),  # 灰色
        (64, 64, 64),     # 深灰
        (139, 69, 19),    #  saddle brown
        (160, 82, 45),    # sienna
        (210, 105, 30),   # chocolate
        (205, 92, 92),    # indian red
        (220, 20, 60),    # crimson
        (255, 140, 0),    # dark orange
        (255, 215, 0),    # gold
        (184, 134, 11),   # dark goldenrod
        # 蓝色系 (24-35)
        (70, 130, 180),   # steel blue
        (100, 149, 237),  # cornflower blue
        (30, 144, 255),   # dodger blue
        (0, 191, 255),    # deep sky blue
        (135, 206, 235),  # sky blue
        (0, 206, 209),    # dark turquoise
        (72, 61, 139),    # dark slate blue
        (106, 90, 205),   # slate blue
        (123, 104, 238),  # medium slate blue
        (147, 112, 219),  # medium purple
        (138, 43, 226),   # blue violet
        (75, 0, 130),     # indigo
        # 绿色系 (36-47)
        (34, 139, 34),    # forest green
        (50, 205, 50),    # lime green
        (144, 238, 144),  # light green
        (152, 251, 152),  # pale green
        (143, 188, 143),  # dark sea green
        (60, 179, 113),   # medium sea green
        (46, 139, 87),    # sea green
        (128, 128, 0),    # olive
        (107, 142, 35),   # olive drab
        (154, 205, 50),   # yellow green
        (85, 107, 47),    # dark olive green
        (102, 205, 170),  # medium aquamarine
        # 暖色系 (48-59)
        (255, 99, 71),    # tomato
        (255, 127, 80),   # coral
        (255, 160, 122),  # light salmon
        (255, 69, 0),     # orange red
        (255, 20, 147),   # deep pink
        (255, 105, 180),  # hot pink
        (219, 112, 147),  # pale violet red
        (176, 48, 96),    # maroon
        (199, 21, 133),   # medium violet red
        (218, 112, 214),  # orchid
        (186, 85, 211),   # medium orchid
        (221, 160, 221),  # plum
        # 中性色 (60-71)
        (112, 128, 144),  # slate gray
        (119, 136, 153),  # light slate gray
        (176, 196, 222),  # light steel blue
        (95, 158, 160),   # cadet blue
        (70, 130, 180),   # steel blue
        (176, 224, 230),  # powder blue
        (175, 238, 238),  # pale turquoise
        (64, 224, 208),   # turquoise
        (32, 178, 170),   # light sea green
        (47, 79, 79),     # dark slate gray
        (105, 105, 105),  # dim gray
        (169, 169, 169),  # dark gray
        # 柔和色 (72-79)
        (255, 182, 193),  # light pink
        (255, 160, 122),  # light salmon
        (255, 218, 185),  # peach puff
        (255, 228, 181),  # moccasin
        (255, 250, 205),  # lemon chiffon
        (240, 230, 140),  # khaki
        (230, 230, 250),  # lavender
        (255, 240, 245),  # lavender blush
    ]

    @classmethod
    def generate_color_for_class(cls, class_id: int) -> QColor:
        """为类别生成颜色 - 使用预定义颜色或动态生成

        当类别数量超过预定义颜色数量时，使用HSL色彩空间动态生成颜色，
        确保颜色之间有足够的区分度。
        """
        if class_id < len(cls.CATEGORY_COLORS):
            r, g, b = cls.CATEGORY_COLORS[class_id]
            return QColor(r, g, b)

        # 动态生成颜色 - 使用黄金角算法确保颜色分布均匀
        import math
        golden_ratio_conjugate = 0.618033988749895
        hue = (class_id * golden_ratio_conjugate) % 1.0

        # 使用较高的饱和度和亮度以确保颜色鲜艳可见
        saturation = 0.7 + 0.2 * ((class_id * 3) % 2)  # 0.7 或 0.9
        lightness = 0.5 + 0.1 * ((class_id * 5) % 2)   # 0.5 或 0.6

        # HSL转RGB
        c = (1 - abs(2 * lightness - 1)) * saturation
        x = c * (1 - abs((hue * 6) % 2 - 1))
        m = lightness - c / 2

        hue_sector = int(hue * 6)
        if hue_sector == 0:
            r, g, b = c, x, 0
        elif hue_sector == 1:
            r, g, b = x, c, 0
        elif hue_sector == 2:
            r, g, b = 0, c, x
        elif hue_sector == 3:
            r, g, b = 0, x, c
        elif hue_sector == 4:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x

        return QColor(int((r + m) * 255), int((g + m) * 255), int((b + m) * 255))
    
    # 操作模式
    MODE_DRAW = "draw"      # 绘制模式
    MODE_MOVE = "move"      # 移动模式
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.NoFrame)  # 移除边框样式，避免绘制白色背景
        self.setMinimumSize(600, 500)
        self.setMouseTracking(True)

        # 背景色（可动态设置）
        self.background_color = QColor(40, 40, 40)

        # 图像相关
        self.pixmap: Optional[QPixmap] = None
        self.base_scale = 1.0
        self.user_scale = 1.0
        self.offset = QPointF(0, 0)
        self.scaled_pixmap: Optional[QPixmap] = None
        
        # 标注相关
        self.drawing = False
        self.start_point: Optional[QPointF] = None
        self.current_rect: Optional[QRectF] = None
        self.annotations: List[Dict] = []
        self.selected_annotation_idx = -1
        
        # 多选相关
        self.selected_annotation_indices: set = set()  # 多选索引集合
        self.last_selected_idx = -1  # 上次选中的索引（用于Shift范围选择）
        self.multi_move_data: Dict[int, QRectF] = {}  # 多选移动时的初始位置数据
        self.multi_resize_data: Dict[int, QRectF] = {}  # 多选缩放时的初始尺寸数据
        
        # 移动相关 - 修复移动算法
        self.moving_annotation = False
        self.move_start_pos = QPointF(0, 0)  # 鼠标按下时的图像坐标
        self.annotation_start_rect = None  # 标注框移动前的原始位置
        self.is_multi_moving = False  # 是否正在多选移动
        self.multi_move_data: Dict[int, QRectF] = {}  # 多选移动时的初始位置数据

        # 调整大小相关
        self.resizing_annotation = False
        self.is_multi_resizing = False  # 是否正在多选缩放
        self.resize_handle = None  # 当前调整的手柄位置
        self.resize_start_pos = QPointF(0, 0)
        self.annotation_start_rect_for_resize = None
        self.multi_resize_data: Dict[int, QRectF] = {}  # 多选缩放时的初始尺寸数据

        # 调整大小手柄定义
        self.HANDLE_NONE = 0
        self.HANDLE_TOP_LEFT = 1
        self.HANDLE_TOP = 2
        self.HANDLE_TOP_RIGHT = 3
        self.HANDLE_RIGHT = 4
        self.HANDLE_BOTTOM_RIGHT = 5
        self.HANDLE_BOTTOM = 6
        self.HANDLE_BOTTOM_LEFT = 7
        self.HANDLE_LEFT = 8
        self.HANDLE_SIZE = 10  # 手柄检测区域大小（像素）

        # 绘制状态 - 新的两次点击绘制流程
        self.draw_first_click = False  # 是否已完成第一次点击
        self.draw_start_point = None   # 绘制的起始点

        # 悬停状态
        self.hovered_annotation_idx = -1  # 当前悬停的标注索引

        # 辅助十字线
        self.show_crosshair = True  # 是否显示辅助十字线（默认开启）
        self.crosshair_pos = QPointF(0, 0)  # 十字线位置

        # 撤销/重做栈
        self.undo_stack: List[List[Dict]] = []
        self.redo_stack: List[List[Dict]] = []
        self.max_undo_steps = 50
        
        # 当前类别ID
        self.current_class_id = 0
        
        # 类别名称映射
        self.class_names: List[str] = []
        
        # 操作模式
        self.current_mode = self.MODE_DRAW

        # 鼠标位置信息
        self.mouse_pos = QPointF(0, 0)

        # 启用上下文菜单
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        
        # 设置焦点策略
        self.setFocusPolicy(Qt.StrongFocus)
        
        # 创建提示框
        self.toast_notifier = ToastNotifier(self)
    
    def set_mode(self, mode: str):
        """设置操作模式 - 仅支持绘制模式"""
        # 模式切换已移除，统一使用集成交互模式
        self.current_mode = self.MODE_DRAW
        self.update()

    def get_mode(self) -> str:
        """获取当前操作模式"""
        return self.current_mode

    def start_draw_mode(self):
        """开始绘制模式 - 按R键触发"""
        # 取消任何当前操作
        self.draw_first_click = False
        self.draw_start_point = None
        self.current_rect = None
        self.drawing = False
        self.selected_annotation_idx = -1
        self.hovered_annotation_idx = -1
        self.update()
    
    def set_image(self, pixmap: QPixmap):
        """设置图像"""
        self.pixmap = pixmap
        self.annotations.clear()
        self.selected_annotation_idx = -1
        self.user_scale = 1.0
        self.offset = QPointF(0, 0)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._update_scaled_pixmap()
        self.update()
    
    def set_class_names(self, class_names: List[str]):
        """设置类别名称"""
        self.class_names = class_names
    
    def set_current_class_id(self, class_id: int):
        """设置当前类别ID"""
        self.current_class_id = class_id
    
    # ========== 多选相关方法 ==========
    
    def toggle_annotation_selection(self, index: int, ctrl_pressed: bool = False, shift_pressed: bool = False):
        """切换标注选中状态 - 支持Ctrl点选和Shift范围选择
        
        Args:
            index: 要切换的标注索引
            ctrl_pressed: 是否按住Ctrl键
            shift_pressed: 是否按住Shift键
        """
        if index < 0 or index >= len(self.annotations):
            return
        
        if shift_pressed and self.last_selected_idx >= 0:
            # Shift范围选择：选中从last_selected_idx到index之间的所有标注
            start = min(self.last_selected_idx, index)
            end = max(self.last_selected_idx, index)
            
            # 清除之前的多选（但保留单选）
            if not ctrl_pressed:
                self.selected_annotation_indices.clear()
            
            # 添加范围内的所有标注
            for i in range(start, end + 1):
                if i != self.selected_annotation_idx:
                    self.selected_annotation_indices.add(i)
            
            self.last_selected_idx = index
            
        elif ctrl_pressed:
            # Ctrl点选：切换单个标注的选中状态
            if index == self.selected_annotation_idx:
                # 如果点击的是当前单选标注，将其移到多选集合中
                self.selected_annotation_indices.add(index)
                self.selected_annotation_idx = -1
            elif index in self.selected_annotation_indices:
                # 如果已在多选集合中，移除它
                self.selected_annotation_indices.discard(index)
            else:
                # 添加到多选集合
                self.selected_annotation_indices.add(index)
            
            self.last_selected_idx = index
            
        else:
            # 普通点击：单选模式
            self.selected_annotation_indices.clear()
            self.selected_annotation_idx = index
            self.last_selected_idx = index
        
        # 发射选择改变信号
        selected_list = self.get_selected_indices()
        self.annotations_selection_changed.emit(selected_list)
        self.annotation_selected.emit(index)
        self.update()
    
    def get_selected_indices(self) -> List[int]:
        """获取所有选中的标注索引列表"""
        indices = list(self.selected_annotation_indices)
        if self.selected_annotation_idx >= 0:
            indices.append(self.selected_annotation_idx)
        return sorted(indices)
    
    def clear_selection(self):
        """清除所有选择"""
        self.selected_annotation_idx = -1
        self.selected_annotation_indices.clear()
        self.annotations_selection_changed.emit([])
        self.update()
    
    def select_all_annotations(self):
        """选中所有标注"""
        self.selected_annotation_indices = set(range(len(self.annotations)))
        self.selected_annotation_idx = -1
        self.annotations_selection_changed.emit(list(self.selected_annotation_indices))
        self.update()

    def _select_prev_annotation(self):
        """选中上一个标注"""
        if not self.annotations:
            return
        
        current_selected = self.get_selected_indices()
        if current_selected:
            # 获取当前选中的第一个标注的索引
            current_idx = current_selected[0]
            # 选择上一个
            prev_idx = (current_idx - 1) % len(self.annotations)
        else:
            # 如果没有选中任何标注，选择最后一个
            prev_idx = len(self.annotations) - 1
        
        # 单选模式
        self.clear_selection()
        self.selected_annotation_idx = prev_idx
        self.annotation_selected.emit(prev_idx)
        self.annotations_selection_changed.emit([prev_idx])
        self.update()

    def _select_next_annotation(self):
        """选中下一个标注"""
        if not self.annotations:
            return
        
        current_selected = self.get_selected_indices()
        if current_selected:
            # 获取当前选中的第一个标注的索引
            current_idx = current_selected[0]
            # 选择下一个
            next_idx = (current_idx + 1) % len(self.annotations)
        else:
            # 如果没有选中任何标注，选择第一个
            next_idx = 0
        
        # 单选模式
        self.clear_selection()
        self.selected_annotation_idx = next_idx
        self.annotation_selected.emit(next_idx)
        self.annotations_selection_changed.emit([next_idx])
        self.update()

    def delete_selected_annotations(self):
        """删除所有选中的标注"""
        indices = self.get_selected_indices()
        if not indices:
            return
        
        self._save_undo_state()
        
        # 按降序删除，避免索引变化问题
        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(self.annotations):
                self.annotations.pop(idx)
                self.annotation_deleted.emit(idx)
        
        # 清除选择
        self.clear_selection()
        self.update()
    
    def copy_selected_annotations(self) -> List[Dict]:
        """复制选中的标注到剪贴板数据
        
        Returns:
            选中的标注列表副本
        """
        indices = self.get_selected_indices()
        copied = []
        for idx in indices:
            if 0 <= idx < len(self.annotations):
                anno_copy = self.annotations[idx].copy()
                # 深拷贝rect对象
                if 'rect' in anno_copy and anno_copy['rect']:
                    anno_copy['rect'] = QRectF(anno_copy['rect'])
                copied.append(anno_copy)
        return copied
    
    def paste_annotations(self, annotations: List[Dict], offset: int = 20, same_image: bool = True):
        """粘贴标注
        
        Args:
            annotations: 要粘贴的标注列表
            offset: 同一图像内的偏移量（像素）
            same_image: 是否在同一图像内粘贴
        """
        if not annotations:
            return
        
        self._save_undo_state()
        
        # 清除之前的选择
        self.clear_selection()
        
        new_indices = []
        for anno in annotations:
            new_anno = anno.copy()
            
            # 深拷贝rect
            if 'rect' in anno and anno['rect']:
                new_anno['rect'] = QRectF(anno['rect'])
                
                # 同一图像内粘贴时添加偏移
                if same_image:
                    new_anno['rect'].translate(offset, offset)
                    # 确保不超出图像边界
                    new_anno['rect'] = self._clamp_rect_to_image(new_anno['rect'])
                
                # 更新归一化坐标
                new_anno['normalized'] = self._normalize_rect(new_anno['rect'])
            
            self.annotations.append(new_anno)
            new_idx = len(self.annotations) - 1
            new_indices.append(new_idx)
            self.annotation_created.emit(new_anno)
        
        # 选中新粘贴的标注
        if new_indices:
            self.selected_annotation_indices = set(new_indices)
            self.annotations_selection_changed.emit(new_indices)
        
        self.update()
    
    def move_selected_annotations(self, delta_x: float, delta_y: float):
        """移动所有选中的标注
        
        Args:
            delta_x: X方向移动距离（图像坐标）
            delta_y: Y方向移动距离（图像坐标）
        """
        indices = self.get_selected_indices()
        if not indices:
            return
        
        for idx in indices:
            if 0 <= idx < len(self.annotations):
                anno = self.annotations[idx]
                rect = anno.get('rect')
                if rect:
                    new_rect = QRectF(
                        rect.x() + delta_x,
                        rect.y() + delta_y,
                        rect.width(),
                        rect.height()
                    )
                    new_rect = self._clamp_rect_to_image(new_rect)
                    anno['rect'] = new_rect
                    anno['normalized'] = self._normalize_rect(new_rect)
                    self.annotation_updated.emit(idx, anno)
        
        self.update()
    
    def resize_selected_annotations(self, scale_factor: float, anchor_center: bool = True):
        """缩放所有选中的标注
        
        Args:
            scale_factor: 缩放因子
            anchor_center: 是否以中心点为锚点进行缩放
        """
        indices = self.get_selected_indices()
        if not indices:
            return
        
        for idx in indices:
            if 0 <= idx < len(self.annotations):
                anno = self.annotations[idx]
                rect = anno.get('rect')
                if rect:
                    if anchor_center:
                        # 以中心点为锚点缩放
                        center = rect.center()
                        new_width = rect.width() * scale_factor
                        new_height = rect.height() * scale_factor
                        new_rect = QRectF(
                            center.x() - new_width / 2,
                            center.y() - new_height / 2,
                            new_width,
                            new_height
                        )
                    else:
                        # 以左上角为锚点缩放
                        new_rect = QRectF(
                            rect.x(),
                            rect.y(),
                            rect.width() * scale_factor,
                            rect.height() * scale_factor
                        )
                    
                    new_rect = self._clamp_rect_to_image(new_rect)
                    anno['rect'] = new_rect
                    anno['normalized'] = self._normalize_rect(new_rect)
                    self.annotation_updated.emit(idx, anno)
        
        self.update()
    
    def reset_zoom(self):
        """重置缩放到初始状态"""
        self.user_scale = 1.0
        self.offset = QPointF(0, 0)
        self._update_scaled_pixmap()
        self.update()
        self.scale_changed.emit(self.get_total_scale())

    def clear_cache(self):
        """清理图像缓存 - 释放内存资源"""
        # 清理当前显示的图像
        if hasattr(self, 'pixmap') and self.pixmap:
            self.pixmap = None
        if hasattr(self, 'scaled_pixmap') and self.scaled_pixmap:
            self.scaled_pixmap = None
        if hasattr(self, 'current_image'):
            self.current_image = None

        # 清理标注数据
        if hasattr(self, 'annotations'):
            self.annotations.clear()
        if hasattr(self, 'selected_annotation_idx'):
            self.selected_annotation_idx = -1
        if hasattr(self, 'selected_annotation_indices'):
            self.selected_annotation_indices.clear()

        # 重置多选相关数据
        if hasattr(self, 'multi_move_data'):
            self.multi_move_data.clear()
        if hasattr(self, 'multi_resize_data'):
            self.multi_resize_data.clear()

        # 重置缩放和偏移
        self.user_scale = 1.0
        self.base_scale = 1.0
        self.offset = QPointF(0, 0)

        # 触发重绘
        self.update()

    def zoom_in(self):
        """放大 - 以视图中心为缩放中心"""
        if not self.scaled_pixmap:
            return
        # 获取视图中心在图像上的位置
        view_center = QPointF(self.width() / 2, self.height() / 2)
        image_center_pos = self._widget_to_image_pos(view_center)

        self.user_scale *= 1.2
        self._update_scaled_pixmap()

        # 调整偏移使图像中心保持在视图中心
        new_display_pos = self._image_to_widget_pos(image_center_pos)
        self.offset += view_center - new_display_pos

        self.update()
        self.scale_changed.emit(self.get_total_scale())

    def zoom_out(self):
        """缩小 - 以视图中心为缩放中心"""
        if not self.scaled_pixmap:
            return
        # 获取视图中心在图像上的位置
        view_center = QPointF(self.width() / 2, self.height() / 2)
        image_center_pos = self._widget_to_image_pos(view_center)

        self.user_scale /= 1.2
        if self.user_scale < 0.1:
            self.user_scale = 0.1
        self._update_scaled_pixmap()

        # 调整偏移使图像中心保持在视图中心
        new_display_pos = self._image_to_widget_pos(image_center_pos)
        self.offset += view_center - new_display_pos

        self.update()
        self.scale_changed.emit(self.get_total_scale())
    
    def get_total_scale(self) -> float:
        """获取总缩放比例"""
        return self.base_scale * self.user_scale
    
    def _update_scaled_pixmap(self):
        """更新缩放后的图像"""
        if not self.pixmap:
            self.scaled_pixmap = None
            return
        
        widget_rect = self.rect()
        pixmap_rect = self.pixmap.rect()
        
        scale_x = widget_rect.width() / pixmap_rect.width()
        scale_y = widget_rect.height() / pixmap_rect.height()
        self.base_scale = min(scale_x, scale_y)
        
        total_scale = self.get_total_scale()
        
        new_width = int(pixmap_rect.width() * total_scale)
        new_height = int(pixmap_rect.height() * total_scale)
        
        self.scaled_pixmap = self.pixmap.scaled(
            new_width,
            new_height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        if self.offset.x() == 0 and self.offset.y() == 0:
            x = (widget_rect.width() - self.scaled_pixmap.width()) // 2
            y = (widget_rect.height() - self.scaled_pixmap.height()) // 2
            self.offset = QPointF(x, y)
    
    def resizeEvent(self, event):
        """窗口大小改变事件"""
        super().resizeEvent(event)
        old_center = self._get_image_center()
        self._update_scaled_pixmap()
        if old_center:
            self._set_image_center(old_center)
    
    def _get_image_center(self) -> Optional[QPointF]:
        """获取当前图像显示区域的中心点"""
        if not self.scaled_pixmap:
            return None
        widget_center = QPointF(self.width() / 2, self.height() / 2)
        return self._widget_to_image_pos(widget_center)
    
    def _set_image_center(self, image_pos: QPointF):
        """设置图像显示区域的中心点"""
        if not self.scaled_pixmap:
            return
        widget_center = QPointF(self.width() / 2, self.height() / 2)
        display_pos = self._image_to_widget_pos(image_pos)
        self.offset += widget_center - display_pos
    
    def _widget_to_image_pos(self, widget_pos: QPointF) -> QPointF:
        """将窗口坐标转换为图像坐标"""
        total_scale = self.get_total_scale()
        return QPointF(
            (widget_pos.x() - self.offset.x()) / total_scale,
            (widget_pos.y() - self.offset.y()) / total_scale
        )
    
    def _image_to_widget_pos(self, image_pos: QPointF) -> QPointF:
        """将图像坐标转换为窗口坐标"""
        total_scale = self.get_total_scale()
        return QPointF(
            image_pos.x() * total_scale + self.offset.x(),
            image_pos.y() * total_scale + self.offset.y()
        )
    
    def paintEvent(self, event):
        """绘制事件 - 统一选中状态绘制"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 填充背景
        painter.fillRect(self.rect(), self.background_color)
        
        if self.scaled_pixmap:
            painter.drawPixmap(int(self.offset.x()), int(self.offset.y()), self.scaled_pixmap)

            # 获取所有选中的索引（包括单选和多选）
            selected_indices = self.get_selected_indices()

            # 首先绘制所有未选中的标注框（确保它们在底层）
            for idx, anno in enumerate(self.annotations):
                if idx not in selected_indices:
                    self._draw_annotation(painter, anno, False)

            # 然后绘制所有选中的标注框（统一样式）
            for idx in selected_indices:
                if 0 <= idx < len(self.annotations):
                    self._draw_annotation(painter, self.annotations[idx], True)

            if self.current_rect:
                self._draw_current_rect(painter)
            
            # 绘制模式指示器（左上角）
            self._draw_mode_indicator(painter)

            # 绘制辅助十字线
            if self.show_crosshair:
                self._draw_crosshair(painter)

        painter.end()
    
    def _draw_mode_indicator(self, painter: QPainter):
        """绘制当前状态指示器"""
        # 统一交互模式，显示绘制状态、悬停提示和操作说明
        if self.draw_first_click:
            status_text = "🖱️ 点击确定对角点"
            bg_color = QColor(0, 150, 0, 180)
        elif self.hovered_annotation_idx >= 0:
            status_text = "✋ 拖拽移动 | 拖拽手柄调整大小 | Shift+点击重叠标注"
            bg_color = QColor(0, 100, 200, 180)
        else:
            status_text = "🖱️ 点击开始绘制 | Shift+点击重叠标注"
            bg_color = QColor(100, 100, 100, 180)

        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)

        text_rect = painter.boundingRect(self.rect(), Qt.AlignLeft, status_text)
        padding = 6
        bg_rect = QRectF(
            10, 10,
            text_rect.width() + padding * 2,
            text_rect.height() + padding * 2
        )

        painter.fillRect(bg_rect, bg_color)
        painter.setPen(Qt.white)
        painter.drawText(bg_rect, Qt.AlignCenter, status_text)

    def _draw_crosshair(self, painter: QPainter):
        """绘制辅助十字线 - 贯穿整个面板，使用当前类别颜色"""
        # 获取当前类别颜色
        color = self._get_color_for_class(self.current_class_id)

        # 设置虚线样式 - 使用类别颜色，半透明
        pen = QPen(QColor(color.red(), color.green(), color.blue(), 180))
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        # 获取整个面板的矩形区域
        widget_rect = self.rect()

        # 绘制贯穿整个面板的十字线
        # 水平线
        painter.drawLine(
            int(widget_rect.left()), int(self.mouse_pos.y()),
            int(widget_rect.right()), int(self.mouse_pos.y())
        )
        # 垂直线
        painter.drawLine(
            int(self.mouse_pos.x()), int(widget_rect.top()),
            int(self.mouse_pos.x()), int(widget_rect.bottom())
        )
    
    def _get_color_for_class(self, class_id: int) -> QColor:
        """获取类别对应的颜色 - 使用预定义颜色或动态生成"""
        return self.generate_color_for_class(class_id)
    
    def _draw_annotation(self, painter: QPainter, anno: Dict, is_selected: bool = False):
        """绘制单个标注 - 统一选中状态样式"""
        rect = anno.get('rect')
        class_id = anno.get('class_id', 0)
        
        if not rect:
            return
        
        # 保存 painter 状态
        painter.save()
        
        color = self._get_color_for_class(class_id)

        # 选中状态使用统一的样式
        if is_selected:
            # 选中状态：使用更宽的边框和更亮的填充
            pen = QPen(color)
            pen.setWidth(4)  # 更宽的边框
            painter.setPen(pen)
            # 更亮的填充
            fill_color = QColor(color.red(), color.green(), color.blue(), 80)
            painter.fillRect(self._image_rect_to_widget(rect), fill_color)
        else:
            # 未选中状态
            pen = QPen(color)
            pen.setWidth(2)
            painter.setPen(pen)
        
        # 设置画刷为无，避免影响后续绘制
        painter.setBrush(Qt.NoBrush)

        display_rect = self._image_rect_to_widget(rect)
        painter.drawRect(display_rect)

        # 未选中时添加半透明填充
        if not is_selected:
            alpha = 40
            fill_color = QColor(color.red(), color.green(), color.blue(), alpha)
            painter.fillRect(display_rect, fill_color)
        
        class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Class {class_id}"
        label_text = f"{class_name}"
        
        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        
        text_rect = painter.boundingRect(display_rect.toRect(), Qt.AlignLeft, label_text)
        label_rect = QRectF(
            display_rect.x(),
            max(0, display_rect.y() - text_rect.height() - 4),
            text_rect.width() + 10,
            text_rect.height() + 4
        )
        
        painter.fillRect(label_rect, color)
        # 根据背景亮度计算文字颜色（与右侧面板一致）
        brightness = color.red() * 0.299 + color.green() * 0.587 + color.blue() * 0.114
        text_color = Qt.white if brightness < 128 else Qt.black
        painter.setPen(QPen(text_color))
        painter.drawText(label_rect, Qt.AlignCenter, label_text)
        
        # 选中时绘制控制点（支持单选和多选）
        if is_selected:
            self._draw_control_points(painter, display_rect)
        
        # 恢复 painter 状态
        painter.restore()
    
    def _draw_control_points(self, painter: QPainter, rect: QRectF):
        """绘制控制点和边框高亮"""
        # 保存 painter 状态
        painter.save()
        
        handle_size = 8
        painter.setBrush(QBrush(Qt.white))
        painter.setPen(QPen(Qt.black, 1))

        # 绘制四个角的手柄
        corners = [
            (rect.topLeft(), self.HANDLE_TOP_LEFT),
            (rect.topRight(), self.HANDLE_TOP_RIGHT),
            (rect.bottomLeft(), self.HANDLE_BOTTOM_LEFT),
            (rect.bottomRight(), self.HANDLE_BOTTOM_RIGHT)
        ]

        for corner, handle_type in corners:
            # 高亮当前悬停的手柄
            if self.resize_handle == handle_type:
                painter.setBrush(QBrush(QColor(255, 255, 0)))  # 黄色高亮
                painter.drawEllipse(corner, handle_size/2 + 2, handle_size/2 + 2)
                painter.setBrush(QBrush(Qt.white))
            else:
                painter.drawEllipse(corner, handle_size/2, handle_size/2)

        # 绘制四条边的中点手柄
        edge_centers = [
            (QPointF((rect.left() + rect.right()) / 2, rect.top()), self.HANDLE_TOP),
            (QPointF((rect.left() + rect.right()) / 2, rect.bottom()), self.HANDLE_BOTTOM),
            (QPointF(rect.left(), (rect.top() + rect.bottom()) / 2), self.HANDLE_LEFT),
            (QPointF(rect.right(), (rect.top() + rect.bottom()) / 2), self.HANDLE_RIGHT)
        ]

        for center, handle_type in edge_centers:
            if self.resize_handle == handle_type:
                painter.setBrush(QBrush(QColor(255, 255, 0)))  # 黄色高亮
                painter.drawRect(center.x() - handle_size/2 - 2, center.y() - handle_size/2 - 2,
                                handle_size + 4, handle_size + 4)
                painter.setBrush(QBrush(Qt.white))
            else:
                painter.drawRect(center.x() - handle_size/2, center.y() - handle_size/2,
                                handle_size, handle_size)
        
        # 恢复 painter 状态
        painter.restore()

    def _get_resize_handle_at_pos(self, pos: QPointF, rect: QRectF) -> int:
        """
        检测鼠标位置是否在调整大小的手柄上

        返回: 手柄类型 (HANDLE_NONE, HANDLE_TOP_LEFT, etc.)
        """
        handle_size = self.HANDLE_SIZE

        # 转换为窗口坐标
        display_rect = self._image_rect_to_widget(rect)

        # 检查四个角
        corners = [
            (display_rect.topLeft(), self.HANDLE_TOP_LEFT),
            (display_rect.topRight(), self.HANDLE_TOP_RIGHT),
            (display_rect.bottomLeft(), self.HANDLE_BOTTOM_LEFT),
            (display_rect.bottomRight(), self.HANDLE_BOTTOM_RIGHT)
        ]

        for corner, handle_type in corners:
            if abs(pos.x() - corner.x()) <= handle_size and abs(pos.y() - corner.y()) <= handle_size:
                return handle_type

        # 检查四条边
        # 上边
        if abs(pos.y() - display_rect.top()) <= handle_size and display_rect.left() <= pos.x() <= display_rect.right():
            return self.HANDLE_TOP
        # 下边
        if abs(pos.y() - display_rect.bottom()) <= handle_size and display_rect.left() <= pos.x() <= display_rect.right():
            return self.HANDLE_BOTTOM
        # 左边
        if abs(pos.x() - display_rect.left()) <= handle_size and display_rect.top() <= pos.y() <= display_rect.bottom():
            return self.HANDLE_LEFT
        # 右边
        if abs(pos.x() - display_rect.right()) <= handle_size and display_rect.top() <= pos.y() <= display_rect.bottom():
            return self.HANDLE_RIGHT

        return self.HANDLE_NONE

    def _get_cursor_for_handle(self, handle: int) -> Qt.CursorShape:
        """根据手柄类型返回对应的光标形状"""
        cursors = {
            self.HANDLE_NONE: Qt.ArrowCursor,
            self.HANDLE_TOP_LEFT: Qt.SizeFDiagCursor,
            self.HANDLE_TOP: Qt.SizeVerCursor,
            self.HANDLE_TOP_RIGHT: Qt.SizeBDiagCursor,
            self.HANDLE_RIGHT: Qt.SizeHorCursor,
            self.HANDLE_BOTTOM_RIGHT: Qt.SizeFDiagCursor,
            self.HANDLE_BOTTOM: Qt.SizeVerCursor,
            self.HANDLE_BOTTOM_LEFT: Qt.SizeBDiagCursor,
            self.HANDLE_LEFT: Qt.SizeHorCursor
        }
        return cursors.get(handle, Qt.ArrowCursor)

    def _resize_rect(self, rect: QRectF, handle: int, delta: QPointF) -> QRectF:
        """
        根据手柄和鼠标移动调整矩形大小

        Args:
            rect: 原始矩形（图像坐标）
            handle: 调整的手柄类型
            delta: 鼠标移动的增量（图像坐标）

        Returns:
            调整后的矩形
        """
        new_rect = QRectF(rect)

        if handle == self.HANDLE_TOP_LEFT:
            new_rect.setLeft(min(rect.left() + delta.x(), rect.right() - 5))
            new_rect.setTop(min(rect.top() + delta.y(), rect.bottom() - 5))
        elif handle == self.HANDLE_TOP:
            new_rect.setTop(min(rect.top() + delta.y(), rect.bottom() - 5))
        elif handle == self.HANDLE_TOP_RIGHT:
            new_rect.setRight(max(rect.right() + delta.x(), rect.left() + 5))
            new_rect.setTop(min(rect.top() + delta.y(), rect.bottom() - 5))
        elif handle == self.HANDLE_RIGHT:
            new_rect.setRight(max(rect.right() + delta.x(), rect.left() + 5))
        elif handle == self.HANDLE_BOTTOM_RIGHT:
            new_rect.setRight(max(rect.right() + delta.x(), rect.left() + 5))
            new_rect.setBottom(max(rect.bottom() + delta.y(), rect.top() + 5))
        elif handle == self.HANDLE_BOTTOM:
            new_rect.setBottom(max(rect.bottom() + delta.y(), rect.top() + 5))
        elif handle == self.HANDLE_BOTTOM_LEFT:
            new_rect.setLeft(min(rect.left() + delta.x(), rect.right() - 5))
            new_rect.setBottom(max(rect.bottom() + delta.y(), rect.top() + 5))
        elif handle == self.HANDLE_LEFT:
            new_rect.setLeft(min(rect.left() + delta.x(), rect.right() - 5))

        return new_rect
    
    def _apply_scale_to_rect(self, rect: QRectF, handle: int, scale_x: float, scale_y: float) -> QRectF:
        """
        根据缩放因子调整矩形大小（用于多选批量缩放）

        Args:
            rect: 原始矩形（图像坐标）
            handle: 调整的手柄类型
            scale_x: X方向缩放因子
            scale_y: Y方向缩放因子

        Returns:
            调整后的矩形
        """
        new_rect = QRectF(rect)
        center = rect.center()

        if handle == self.HANDLE_TOP_LEFT:
            # 以右下角为锚点缩放
            new_width = rect.width() * scale_x
            new_height = rect.height() * scale_y
            new_rect.setLeft(rect.right() - new_width)
            new_rect.setTop(rect.bottom() - new_height)
        elif handle == self.HANDLE_TOP:
            # 以底边为锚点缩放
            new_height = rect.height() * scale_y
            new_rect.setTop(rect.bottom() - new_height)
        elif handle == self.HANDLE_TOP_RIGHT:
            # 以左下角为锚点缩放
            new_width = rect.width() * scale_x
            new_height = rect.height() * scale_y
            new_rect.setRight(rect.left() + new_width)
            new_rect.setTop(rect.bottom() - new_height)
        elif handle == self.HANDLE_RIGHT:
            # 以左边为锚点缩放
            new_width = rect.width() * scale_x
            new_rect.setRight(rect.left() + new_width)
        elif handle == self.HANDLE_BOTTOM_RIGHT:
            # 以左上角为锚点缩放
            new_width = rect.width() * scale_x
            new_height = rect.height() * scale_y
            new_rect.setRight(rect.left() + new_width)
            new_rect.setBottom(rect.top() + new_height)
        elif handle == self.HANDLE_BOTTOM:
            # 以顶边为锚点缩放
            new_height = rect.height() * scale_y
            new_rect.setBottom(rect.top() + new_height)
        elif handle == self.HANDLE_BOTTOM_LEFT:
            # 以右上角为锚点缩放
            new_width = rect.width() * scale_x
            new_height = rect.height() * scale_y
            new_rect.setLeft(rect.right() - new_width)
            new_rect.setBottom(rect.top() + new_height)
        elif handle == self.HANDLE_LEFT:
            # 以右边为锚点缩放
            new_width = rect.width() * scale_x
            new_rect.setLeft(rect.right() - new_width)

        return new_rect
    
    def _draw_current_rect(self, painter: QPainter):
        """绘制当前正在绘制的矩形 - 使用半透明填充"""
        if not self.current_rect:
            return
        
        # 获取当前类别颜色
        color = self._get_color_for_class(self.current_class_id)
        
        # 保存当前 painter 状态
        painter.save()
        
        # 明确设置画笔和画刷，避免状态累积
        pen = QPen(color)
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        # 设置画刷为无，避免使用之前的画刷状态
        painter.setBrush(Qt.NoBrush)
        
        display_rect = self._image_rect_to_widget(self.current_rect)
        painter.drawRect(display_rect)
        
        # 添加半透明填充 - 使用类别颜色
        fill_color = QColor(color.red(), color.green(), color.blue(), 50)
        painter.fillRect(display_rect, fill_color)
        
        # 恢复 painter 状态
        painter.restore()
    
    def _image_rect_to_widget(self, rect: QRectF) -> QRectF:
        """将图像坐标系的矩形转换为窗口坐标系"""
        top_left = self._image_to_widget_pos(rect.topLeft())
        bottom_right = self._image_to_widget_pos(rect.bottomRight())
        return QRectF(top_left, bottom_right)
    
    def _get_annotation_at_pos(self, pos: QPointF) -> int:
        """获取指定位置的标注索引"""
        image_pos = self._widget_to_image_pos(pos)
        
        for idx in range(len(self.annotations) - 1, -1, -1):
            anno = self.annotations[idx]
            rect = anno.get('rect')
            if rect and rect.contains(image_pos):
                return idx
        
        return -1
    
    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放"""
        if not self.scaled_pixmap:
            return
        
        mouse_image_pos = self._widget_to_image_pos(event.position())
        
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        
        new_scale = self.user_scale * zoom_factor
        new_scale = max(0.1, min(new_scale, 10.0))
        
        if new_scale != self.user_scale:
            self.user_scale = new_scale
            self._update_scaled_pixmap()
            
            new_display_pos = self._image_to_widget_pos(mouse_image_pos)
            self.offset += event.position() - new_display_pos
            
            self.update()
            self.scale_changed.emit(self.get_total_scale())
    
    def mousePressEvent(self, event):
        """鼠标按下事件 - 支持多选功能"""
        if not self.scaled_pixmap:
            return

        image_rect = QRectF(
            self.offset.x(),
            self.offset.y(),
            self.scaled_pixmap.width(),
            self.scaled_pixmap.height()
        )

        if not image_rect.contains(event.pos()):
            return

        if event.button() == Qt.LeftButton:
            # 统一交互模式：绘制 + 编辑集成
            image_pos = self._widget_to_image_pos(event.pos())
            # 检查修饰键状态
            ctrl_pressed = event.modifiers() & Qt.ControlModifier
            shift_pressed = event.modifiers() & Qt.ShiftModifier

            # 首先检查是否点击了选中标注的调整手柄
            selected_indices = self.get_selected_indices()
            if not ctrl_pressed and not shift_pressed and selected_indices:
                # 获取当前选中的标注（单选或多选中的第一个）
                target_idx = selected_indices[0] if len(selected_indices) > 1 else self.selected_annotation_idx
                if target_idx >= 0 and target_idx < len(self.annotations):
                    anno = self.annotations[target_idx]
                    rect = anno.get('rect')
                    if rect:
                        handle = self._get_resize_handle_at_pos(event.pos(), rect)
                        if handle != self.HANDLE_NONE:
                            # 开始调整大小
                            if len(selected_indices) > 1:
                                # 多选状态：批量缩放
                                self.is_multi_resizing = True
                                self.resize_handle = handle
                                self.resize_start_pos = image_pos
                                # 保存所有选中标注的初始尺寸
                                self.multi_resize_data = {}
                                for idx in selected_indices:
                                    if 0 <= idx < len(self.annotations):
                                        self.multi_resize_data[idx] = QRectF(self.annotations[idx]['rect'])
                            else:
                                # 单选状态：单选调整大小
                                self.resizing_annotation = True
                                self.resize_handle = handle
                                self.resize_start_pos = image_pos
                                self.annotation_start_rect_for_resize = QRectF(rect)
                            self._save_undo_state()
                            self.setCursor(self._get_cursor_for_handle(handle))
                            self.update()
                            return

            # 检查是否点击了某个标注框（从最上层开始检测）
            clicked_annotation = self._get_annotation_at_pos(event.pos())

            # 优先处理绘制流程：如果已经在绘制过程中（第一次点击已完成），则完成绘制
            if self.draw_first_click:
                # 第二次点击：确定对角点，完成绘制
                if self.current_rect and self.current_rect.width() > 5 and self.current_rect.height() > 5:
                    self._save_undo_state()

                    annotation = {
                        'rect': QRectF(self.current_rect),
                        'class_id': self.current_class_id,
                        'normalized': self._normalize_rect(self.current_rect)
                    }
                    self.annotations.append(annotation)
                    # 新绘制的标注单选
                    self.clear_selection()
                    self.selected_annotation_idx = len(self.annotations) - 1

                    self.annotation_created.emit(annotation)

                # 重置绘制状态
                self.draw_first_click = False
                self.draw_start_point = None
                self.current_rect = None
                self.update()
                return

            # 未在绘制过程中，处理点击标注框或开始新绘制
            if clicked_annotation >= 0:
                # 点击了标注框
                if ctrl_pressed:
                    # Ctrl点击：多选模式（添加/移除单个）
                    self.toggle_annotation_selection(clicked_annotation, True, False)
                elif shift_pressed:
                    # Shift点击：重叠绘制模式（在标注上开始新绘制）
                    # 不清除选择状态，开始新的绘制流程
                    self.draw_first_click = True
                    self.draw_start_point = image_pos
                    self.current_rect = QRectF(self.draw_start_point, self.draw_start_point)
                    self.setCursor(Qt.CrossCursor)
                else:
                    # 普通点击：检查是否点击了已选中的标注
                    selected_indices = self.get_selected_indices()
                    
                    if clicked_annotation in selected_indices:
                        # 点击了已选中的标注，准备移动
                        if len(selected_indices) > 1:
                            # 多选状态：多选移动
                            self.is_multi_moving = True
                            self.move_start_pos = image_pos
                            # 保存所有选中标注的初始位置
                            self.multi_move_data = {}
                            for idx in selected_indices:
                                if 0 <= idx < len(self.annotations):
                                    self.multi_move_data[idx] = QRectF(self.annotations[idx]['rect'])
                        else:
                            # 单选状态：单选移动
                            self.moving_annotation = True
                            self.move_start_pos = image_pos
                            self.annotation_start_rect = QRectF(self.annotations[clicked_annotation]['rect'])
                        self.setCursor(Qt.ClosedHandCursor)
                    else:
                        # 点击了未选中的标注，单选它
                        self.toggle_annotation_selection(clicked_annotation, False, False)
                        self.moving_annotation = True
                        self.move_start_pos = image_pos
                        self.annotation_start_rect = QRectF(self.annotations[clicked_annotation]['rect'])
                        self.setCursor(Qt.ClosedHandCursor)
                self.update()
            else:
                # 点击空白处，开始新的绘制流程
                # 第一次点击：确定起始点
                self.draw_first_click = True
                self.draw_start_point = image_pos
                self.current_rect = QRectF(self.draw_start_point, self.draw_start_point)
                # 清除选择状态
                self.clear_selection()
                self.setCursor(Qt.CrossCursor)
                self.update()
    
    def mouseMoveEvent(self, event):
        """鼠标移动事件 - 统一交互模式"""
        self.mouse_pos = event.pos()
        image_pos = self._widget_to_image_pos(event.pos())

        # 发射鼠标位置信号（转换为整数坐标）
        self.mouse_position_changed.emit(int(image_pos.x()), int(image_pos.y()))

        if self.is_multi_resizing and self.multi_resize_data:
            # 多选缩放模式
            delta = image_pos - self.resize_start_pos
            # 获取第一个选中标注的新尺寸作为缩放基准
            first_idx = list(self.multi_resize_data.keys())[0]
            first_start_rect = self.multi_resize_data[first_idx]
            first_new_rect = self._resize_rect(first_start_rect, self.resize_handle, delta)
            
            # 计算缩放因子
            if first_start_rect.width() > 0 and first_start_rect.height() > 0:
                scale_x = first_new_rect.width() / first_start_rect.width()
                scale_y = first_new_rect.height() / first_start_rect.height()
                
                # 对所有选中的标注应用相同的缩放
                for idx, start_rect in self.multi_resize_data.items():
                    if 0 <= idx < len(self.annotations):
                        new_rect = self._apply_scale_to_rect(start_rect, self.resize_handle, scale_x, scale_y)
                        new_rect = self._clamp_rect_to_image(new_rect)
                        
                        if new_rect.width() >= 5 and new_rect.height() >= 5:
                            self.annotations[idx]['rect'] = new_rect
                            self.annotations[idx]['normalized'] = self._normalize_rect(new_rect)
                self.update()

        elif self.resizing_annotation and self.selected_annotation_idx >= 0 and self.annotation_start_rect_for_resize:
            # 单选调整大小模式
            delta = image_pos - self.resize_start_pos
            new_rect = self._resize_rect(self.annotation_start_rect_for_resize, self.resize_handle, delta)
            new_rect = self._clamp_rect_to_image(new_rect)

            if new_rect.width() >= 5 and new_rect.height() >= 5:
                self.annotations[self.selected_annotation_idx]['rect'] = new_rect
                self.annotations[self.selected_annotation_idx]['normalized'] = self._normalize_rect(new_rect)
                self.update()

        elif self.is_multi_moving and self.multi_move_data:
            # 多选移动模式
            delta = image_pos - self.move_start_pos
            for idx, start_rect in self.multi_move_data.items():
                if 0 <= idx < len(self.annotations):
                    new_rect = QRectF(
                        start_rect.x() + delta.x(),
                        start_rect.y() + delta.y(),
                        start_rect.width(),
                        start_rect.height()
                    )
                    new_rect = self._clamp_rect_to_image(new_rect)
                    self.annotations[idx]['rect'] = new_rect
                    self.annotations[idx]['normalized'] = self._normalize_rect(new_rect)
            self.update()

        elif self.moving_annotation and self.selected_annotation_idx >= 0 and self.annotation_start_rect:
            # 单选移动模式
            delta = image_pos - self.move_start_pos
            new_rect = QRectF(
                self.annotation_start_rect.x() + delta.x(),
                self.annotation_start_rect.y() + delta.y(),
                self.annotation_start_rect.width(),
                self.annotation_start_rect.height()
            )
            new_rect = self._clamp_rect_to_image(new_rect)

            self.annotations[self.selected_annotation_idx]['rect'] = new_rect
            self.annotations[self.selected_annotation_idx]['normalized'] = self._normalize_rect(new_rect)
            self.update()

        elif self.draw_first_click and self.draw_start_point:
            # 绘制模式 - 实时预览矩形框
            current_point = QPointF(
                max(0, min(image_pos.x(), self.pixmap.width())),
                max(0, min(image_pos.y(), self.pixmap.height()))
            )
            self.current_rect = QRectF(self.draw_start_point, current_point).normalized()
            self.update()

        else:
            # 空闲状态 - 检测悬停
            self._update_hover_and_cursor(event.pos())

        # 如果启用了十字辅助线，需要重绘以更新十字线位置
        if self.show_crosshair:
            self.update()
    
    def _update_hover_and_cursor(self, pos: QPointF):
        """更新悬停状态和光标 - 统一交互模式"""
        # 绘制预览状态
        if self.draw_first_click:
            self.setCursor(Qt.CrossCursor)
            self.hovered_annotation_idx = -1
            self.resize_handle = self.HANDLE_NONE
            return

        # 检查是否悬停在选中标注的手柄上
        if self.selected_annotation_idx >= 0 and self.selected_annotation_idx < len(self.annotations):
            anno = self.annotations[self.selected_annotation_idx]
            rect = anno.get('rect')
            if rect:
                handle = self._get_resize_handle_at_pos(pos, rect)
                if handle != self.HANDLE_NONE:
                    self.resize_handle = handle
                    self.setCursor(self._get_cursor_for_handle(handle))
                    self.update()
                    return

        # 检查是否悬停在某个标注框上（从最上层开始）
        self.resize_handle = self.HANDLE_NONE
        hovered = self._get_annotation_at_pos(pos)

        if hovered != self.hovered_annotation_idx:
            self.hovered_annotation_idx = hovered
            self.update()

        if hovered >= 0:
            # 悬停在标注框上，显示移动光标
            self.setCursor(Qt.OpenHandCursor)
        else:
            # 空白处，显示绘制光标
            self.setCursor(Qt.CrossCursor)

    def _clamp_rect_to_image(self, rect: QRectF) -> QRectF:
        """将矩形限制在图像范围内"""
        if not self.pixmap:
            return rect

        new_rect = QRectF(rect)

        # 限制左边界
        if new_rect.left() < 0:
            new_rect.moveLeft(0)
        # 限制右边界
        if new_rect.right() > self.pixmap.width():
            new_rect.moveRight(self.pixmap.width())
        # 限制上边界
        if new_rect.top() < 0:
            new_rect.moveTop(0)
        # 限制下边界
        if new_rect.bottom() > self.pixmap.height():
            new_rect.moveBottom(self.pixmap.height())

        return new_rect
    
    def mouseReleaseEvent(self, event):
        """鼠标释放事件 - 支持多选操作"""
        if event.button() == Qt.LeftButton:
            if self.is_multi_resizing:
                # 完成多选缩放
                self.is_multi_resizing = False
                # 发射所有选中标注的更新信号
                for idx in self.multi_resize_data.keys():
                    if 0 <= idx < len(self.annotations):
                        self.annotation_updated.emit(idx, self.annotations[idx])
                self.multi_resize_data.clear()
                self._update_hover_and_cursor(event.pos())

            elif self.resizing_annotation:
                # 完成单选调整大小
                self.resizing_annotation = False
                self.annotation_start_rect_for_resize = None
                if self.selected_annotation_idx >= 0:
                    anno = self.annotations[self.selected_annotation_idx]
                    self.annotation_updated.emit(self.selected_annotation_idx, anno)
                self._update_hover_and_cursor(event.pos())

            elif self.is_multi_moving:
                # 完成多选移动
                self.is_multi_moving = False
                # 发射所有选中标注的更新信号
                for idx in self.multi_move_data.keys():
                    if 0 <= idx < len(self.annotations):
                        self.annotation_updated.emit(idx, self.annotations[idx])
                self.multi_move_data.clear()
                self._update_hover_and_cursor(event.pos())

            elif self.moving_annotation:
                # 完成单选移动
                self.moving_annotation = False
                self.annotation_start_rect = None
                if self.selected_annotation_idx >= 0:
                    anno = self.annotations[self.selected_annotation_idx]
                    self.annotation_updated.emit(self.selected_annotation_idx, anno)
                self._update_hover_and_cursor(event.pos())
            # 注意：绘制模式在第二次点击时完成，不在释放时处理
    
    def _normalize_rect(self, rect: QRectF) -> Tuple[float, float, float, float]:
        """将矩形转换为归一化坐标"""
        if not self.pixmap:
            return (0, 0, 0, 0)
        
        img_width = self.pixmap.width()
        img_height = self.pixmap.height()
        
        x_center = (rect.x() + rect.width() / 2) / img_width
        y_center = (rect.y() + rect.height() / 2) / img_height
        width = rect.width() / img_width
        height = rect.height() / img_height
        
        return (x_center, y_center, width, height)
    
    def _save_undo_state(self):
        """保存当前状态到撤销栈"""
        import copy
        self.undo_stack.append(copy.deepcopy(self.annotations))
        if len(self.undo_stack) > self.max_undo_steps:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
    
    def undo(self):
        """撤销操作"""
        if self.undo_stack:
            self.redo_stack.append(self.annotations.copy())
            self.annotations = self.undo_stack.pop()
            self.selected_annotation_idx = -1
            self.selected_annotation_indices.clear()  # 清除多选状态
            self.update()
            # 发射信号通知外部更新UI
            self.undo_redo_state_changed.emit()
            self.annotations_selection_changed.emit([])
    
    def redo(self):
        """重做操作"""
        if self.redo_stack:
            self.undo_stack.append(self.annotations.copy())
            self.annotations = self.redo_stack.pop()
            self.selected_annotation_idx = -1
            self.selected_annotation_indices.clear()  # 清除多选状态
            self.update()
            # 发射信号通知外部更新UI
            self.undo_redo_state_changed.emit()
            self.annotations_selection_changed.emit([])
    
    def can_undo(self) -> bool:
        """是否可以撤销"""
        return len(self.undo_stack) > 0
    
    def can_redo(self) -> bool:
        """是否可以重做"""
        return len(self.redo_stack) > 0
    
    def _show_context_menu(self, pos):
        """显示上下文菜单"""
        menu = QMenu(self)
        
        clicked_annotation = self._get_annotation_at_pos(pos)

        if clicked_annotation >= 0:
            self.selected_annotation_idx = clicked_annotation
            self.update()

            # 图层管理菜单
            layer_menu = menu.addMenu("📚 图层管理")

            bring_to_front = layer_menu.addAction("⬆️ 置于顶层")
            bring_to_front.triggered.connect(lambda: self._bring_annotation_to_front(clicked_annotation))

            bring_to_back = layer_menu.addAction("⬇️ 置于底层")
            bring_to_back.triggered.connect(lambda: self._bring_annotation_to_back(clicked_annotation))

            layer_menu.addSeparator()

            move_up = layer_menu.addAction("🔼 上移一层")
            move_up.triggered.connect(lambda: self._move_annotation_up(clicked_annotation))

            move_down = layer_menu.addAction("🔽 下移一层")
            move_down.triggered.connect(lambda: self._move_annotation_down(clicked_annotation))

            menu.addSeparator()

            delete_action = menu.addAction("🗑️ 删除标注")
            delete_action.triggered.connect(lambda: self.delete_annotation(clicked_annotation))

            copy_action = menu.addAction("📋 复制标注")
            copy_action.triggered.connect(lambda: self.copy_annotation(clicked_annotation))

            change_class_action = menu.addAction("🏷️ 修改类别")
            change_class_action.triggered.connect(lambda: self.change_annotation_class(clicked_annotation))

            menu.addSeparator()

        clear_action = menu.addAction("🧹 清除所有标注")
        clear_action.triggered.connect(self.clear_annotations)

        menu.exec(self.mapToGlobal(pos))
    
    def delete_annotation(self, idx: int):
        """删除指定索引的标注"""
        if 0 <= idx < len(self.annotations):
            self._save_undo_state()
            self.annotations.pop(idx)
            if self.selected_annotation_idx == idx:
                self.selected_annotation_idx = -1
            elif self.selected_annotation_idx > idx:
                self.selected_annotation_idx -= 1
            
            self.annotation_deleted.emit(idx)
            self.update()
    
    def copy_annotation(self, idx: int):
        """复制指定索引的标注"""
        if 0 <= idx < len(self.annotations):
            self._save_undo_state()
            anno = self.annotations[idx].copy()
            rect = anno.get('rect')
            if rect:
                new_rect = QRectF(
                    rect.x() + 20,
                    rect.y() + 20,
                    rect.width(),
                    rect.height()
                )
                anno['rect'] = new_rect
                anno['normalized'] = self._normalize_rect(new_rect)
                
                self.annotations.append(anno)
                self.selected_annotation_idx = len(self.annotations) - 1
                
                self.annotation_created.emit(anno)
                self.update()
    
    def change_annotation_class(self, idx: int):
        """修改标注的类别 - 发射信号让父组件显示对话框"""
        if 0 <= idx < len(self.annotations) and self.class_names:
            # 发射信号，让父组件显示统一的类别选择对话框
            self.annotation_class_change_requested.emit(idx)

    def _bring_annotation_to_front(self, idx: int):
        """将标注置于顶层（最后绘制）"""
        if 0 <= idx < len(self.annotations) - 1:
            self._save_undo_state()
            anno = self.annotations.pop(idx)
            self.annotations.append(anno)
            self.selected_annotation_idx = len(self.annotations) - 1
            self.update()

    def _bring_annotation_to_back(self, idx: int):
        """将标注置于底层（最先绘制）"""
        if 0 < idx < len(self.annotations):
            self._save_undo_state()
            anno = self.annotations.pop(idx)
            self.annotations.insert(0, anno)
            self.selected_annotation_idx = 0
            self.update()

    def _move_annotation_up(self, idx: int):
        """将标注上移一层（索引+1）"""
        if 0 <= idx < len(self.annotations) - 1:
            self._save_undo_state()
            self.annotations[idx], self.annotations[idx + 1] = self.annotations[idx + 1], self.annotations[idx]
            self.selected_annotation_idx = idx + 1
            self.update()

    def _move_annotation_down(self, idx: int):
        """将标注下移一层（索引-1）"""
        if 0 < idx < len(self.annotations):
            self._save_undo_state()
            self.annotations[idx], self.annotations[idx - 1] = self.annotations[idx - 1], self.annotations[idx]
            self.selected_annotation_idx = idx - 1
            self.update()
    
    def clear_annotations(self):
        """清除所有标注"""
        if self.annotations:
            self._save_undo_state()
            self.annotations.clear()
            self.selected_annotation_idx = -1
            self.annotations_cleared.emit()
            self.update()
    
    def delete_selected_annotation(self):
        """删除选中的标注"""
        if self.selected_annotation_idx >= 0:
            self.delete_annotation(self.selected_annotation_idx)
    
    def set_annotation_class(self, annotation_idx: int, class_id: int):
        """设置标注的类别"""
        if 0 <= annotation_idx < len(self.annotations):
            self._save_undo_state()
            self.annotations[annotation_idx]['class_id'] = class_id
            self.annotation_updated.emit(annotation_idx, self.annotations[annotation_idx])
            self.update()
    
    def get_annotations(self) -> List[Dict]:
        """获取所有标注"""
        return self.annotations.copy()

    def set_show_crosshair(self, show: bool):
        """设置是否显示辅助十字线"""
        self.show_crosshair = show
        self.update()

    def set_background_color(self, color: QColor):
        """设置背景色 - 用于主题切换"""
        self.background_color = color
        self.update()

    def keyPressEvent(self, event):
        """键盘事件 - 支持多选和复制粘贴"""
        key = event.key()
        modifiers = event.modifiers()

        # Ctrl+C - 复制选中标注
        if key == Qt.Key_C and modifiers & Qt.ControlModifier:
            copied = self.copy_selected_annotations()
            if copied:
                # 存储到类变量，模拟剪贴板
                ImageViewer._clipboard = copied
                ImageViewer._clipboard_source_image = id(self)
                # 发送复制信号，让父组件在右侧面板显示信息
                self.annotations_copied.emit(len(copied))
                self.copy_paste_message.emit(f"✓ 已复制 {len(copied)} 个标注框", 'success')
            else:
                # 没有选中任何标注
                self.copy_paste_message.emit("⚠ 请先选择要复制的标注框", 'warning')
            event.accept()
            return

        # Ctrl+V - 粘贴标注
        if key == Qt.Key_V and modifiers & Qt.ControlModifier:
            if hasattr(ImageViewer, '_clipboard') and ImageViewer._clipboard:
                # 判断是否在同一图像内粘贴
                same_image = (id(self) == ImageViewer._clipboard_source_image)
                original_count = len(self.annotations)
                self.paste_annotations(ImageViewer._clipboard, same_image=same_image)
                pasted_count = len(self.annotations) - original_count
                # 发送粘贴信号，让父组件在右侧面板显示信息
                self.annotations_pasted.emit(pasted_count)
                self.copy_paste_message.emit(f"✓ 已粘贴 {pasted_count} 个标注框", 'success')
            else:
                # 剪贴板为空
                self.copy_paste_message.emit("⚠ 剪贴板为空，请先复制标注框", 'warning')
            event.accept()
            return

        # Ctrl+A - 全选
        if key == Qt.Key_A and modifiers & Qt.ControlModifier:
            self.select_all_annotations()
            event.accept()
            return

        # A - 上一张图像（仅在非Ctrl时）
        if key == Qt.Key_A:
            self.image_changed.emit(-1)
        # D - 下一张图像
        elif key == Qt.Key_D:
            self.image_changed.emit(1)
        # R - 开始绘制模式（取消当前操作，准备绘制新矩形）
        elif key == Qt.Key_R:
            self.start_draw_mode()
        # Z - 撤销
        elif key == Qt.Key_Z:
            self.undo()
        # X - 重做
        elif key == Qt.Key_X:
            self.redo()
        # N - 上一个标注（选中上一个）
        elif key == Qt.Key_N:
            self._select_prev_annotation()
        # M - 下一个标注（选中下一个）
        elif key == Qt.Key_M:
            self._select_next_annotation()
        # 1 - 上一个类别
        elif key == Qt.Key_1:
            self.class_changed.emit(-1)
        # 2 - 下一个类别
        elif key == Qt.Key_2:
            self.class_changed.emit(1)
        # Delete - 删除所有选中标注
        elif key == Qt.Key_Delete:
            self.delete_selected_annotations()
        # Esc - 智能取消：绘制状态取消绘制，选择状态取消选择
        elif key == Qt.Key_Escape:
            if self.draw_first_click:
                # 正在绘制中，取消绘制
                self.draw_first_click = False
                self.draw_start_point = None
                self.current_rect = None
                self.setCursor(Qt.ArrowCursor)
                self.update()
            else:
                # 未在绘制，清除所有选择
                self.clear_selection()
        # +/- 缩放
        elif key == Qt.Key_Plus or key == Qt.Key_Equal:
            self.zoom_in()
        elif key == Qt.Key_Minus:
            self.zoom_out()
        # 0 - 重置缩放
        elif key == Qt.Key_0:
            self.reset_zoom()
        # S - 手动保存
        elif key == Qt.Key_S:
            self.save_requested.emit()
        else:
            super().keyPressEvent(event)
