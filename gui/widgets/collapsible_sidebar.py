# -*- coding: utf-8 -*-
"""
可展开/收缩的侧边栏组件
支持平滑动画过渡效果
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QSizePolicy
)
from PySide6.QtCore import (
    Qt, QPropertyAnimation, QEasingCurve, QParallelAnimationGroup,
    QSize, Signal, Property
)
from PySide6.QtGui import QFont, QPainter, QColor, QLinearGradient, QFontMetrics


class YOLO26Logo(QWidget):
    """YOLO26 Logo 组件 - 支持展开/收缩状态切换"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(35, 35)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(45)
        
        # 收缩状态属性
        self._collapsed = False
        self._collapsed_progress = 0.0  # 0.0 = 展开, 1.0 = 收缩
        
        # 创建过渡动画
        self._animation = QPropertyAnimation(self, b"collapsed_progress")
        self._animation.setDuration(200)
        self._animation.setEasingCurve(QEasingCurve.InOutCubic)
        
    def get_collapsed_progress(self):
        return self._collapsed_progress
        
    def set_collapsed_progress(self, value):
        self._collapsed_progress = value
        self.update()  # 触发重绘
        
    collapsed_progress = Property(float, get_collapsed_progress, set_collapsed_progress)
        
    def set_collapsed(self, collapsed: bool):
        """设置收缩状态"""
        if self._collapsed == collapsed:
            return
        self._collapsed = collapsed
        
        # 启动过渡动画
        self._animation.setStartValue(self._collapsed_progress)
        self._animation.setEndValue(1.0 if collapsed else 0.0)
        self._animation.start()
        
    def paintEvent(self, event):
        """绘制Logo - 支持平滑过渡"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 计算插值因子
        progress = self._collapsed_progress
        
        # 绘制渐变背景圆角矩形
        rect = self.rect().adjusted(3, 3, -3, -3)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0, QColor(0, 150, 255))
        gradient.setColorAt(1, QColor(0, 100, 200))
        
        painter.setBrush(gradient)
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(rect, 6, 6)
        
        # 根据进度计算文字显示
        # progress = 0: 显示 "YOLO26"
        # progress = 1: 显示 "AI"
        # 中间状态: 混合效果（YOLO26淡出，AI淡入）
        
        available_width = self.width() - 10
        
        if progress < 0.5:
            # 显示 YOLO26，随进度淡出
            alpha = int(255 * (1 - progress * 2))
            font = QFont("Arial", 14, QFont.Bold)
            font_metrics = QFontMetrics(font)
            text = "YOLO26"
            text_width = font_metrics.horizontalAdvance(text)
            
            # 自适应字体大小
            if text_width > available_width:
                scale_factor = available_width / text_width
                new_size = max(8, int(14 * scale_factor))
                font.setPointSize(new_size)
            
            painter.setFont(font)
            painter.setPen(QColor(255, 255, 255, alpha))
            painter.drawText(rect, Qt.AlignCenter, text)
        else:
            # 显示 AI，随进度淡入
            alpha = int(255 * ((progress - 0.5) * 2))
            font = QFont("Arial", 18, QFont.Bold)
            
            # AI 字样使用更大的字体确保清晰
            font_metrics = QFontMetrics(font)
            text = "AI"
            text_width = font_metrics.horizontalAdvance(text)
            
            # 自适应字体大小，但保持较大以确保清晰
            if text_width > available_width:
                scale_factor = available_width / text_width
                new_size = max(12, int(18 * scale_factor))
                font.setPointSize(new_size)
            
            painter.setFont(font)
            painter.setPen(QColor(255, 255, 255, alpha))
            painter.drawText(rect, Qt.AlignCenter, text)
        
        painter.end()


class CollapsibleSidebar(QFrame):
    """
    可展开/收缩的侧边栏组件
    
    特性：
    - 点击按钮平滑展开/收缩
    - 展开状态显示完整菜单和文字
    - 收缩状态仅显示图标
    - 支持动画过渡效果
    - 自适应布局调整
    """
    
    # 信号
    collapsed_changed = Signal(bool)  # 收缩状态改变信号
    nav_item_clicked = Signal(str)    # 导航项点击信号
    
    # 尺寸常量 - 根据文本内容优化
    EXPANDED_WIDTH = 180   # 展开宽度（优化后）
    COLLAPSED_WIDTH = 55   # 收缩宽度
    ANIMATION_DURATION = 250  # 动画持续时间(ms)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._is_collapsed = False
        self._animation_group = None
        
        # 设置框架样式
        self.setFrameStyle(QFrame.StyledPanel)
        self.setObjectName("collapsible_sidebar")
        
        # 设置固定宽度策略
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.setMaximumWidth(self.EXPANDED_WIDTH)
        self.setMinimumWidth(self.EXPANDED_WIDTH)
        
        # 初始化UI
        self._setup_ui()
        self._setup_animations()
        
    def _setup_ui(self):
        """设置UI"""
        # 主布局
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)
        
        # Logo区域
        self._setup_logo()
        
        # 分隔线
        self._add_separator()
        
        # 导航区域
        self._setup_navigation()
        
        # 底部展开/收缩按钮区域
        self._setup_toggle_button()
        
    def _setup_logo(self):
        """设置Logo区域"""
        logo_container = QWidget()
        logo_layout = QHBoxLayout(logo_container)
        logo_layout.setContentsMargins(8, 12, 8, 8)
        logo_layout.setSpacing(0)
        
        # 自定义Logo组件
        self.logo_widget = YOLO26Logo()
        logo_layout.addWidget(self.logo_widget)
        
        self.main_layout.addWidget(logo_container)
        
    def _add_separator(self):
        """添加分隔线"""
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setObjectName("separator")
        self.main_layout.addWidget(line)
        
    def _setup_navigation(self):
        """设置导航区域"""
        # 导航容器
        self.nav_container = QWidget()
        nav_layout = QVBoxLayout(self.nav_container)
        nav_layout.setContentsMargins(5, 10, 5, 10)
        nav_layout.setSpacing(3)
        
        # 导航项数据
        self.nav_items = [
            ("dashboard", "📊", "仪表盘", "查看系统概览"),
            ("workflow", "🔄", "流程", "数据集工作流程"),
            ("dataset", "📁", "数据集", "管理数据集"),
            ("annotation", "✏️", "数据标注", "图像标注工具"),
            ("training", "🚀", "模型训练", "训练YOLO模型"),
            ("evaluation", "📈", "模型评估", "评估模型性能"),
            ("export", "📦", "模型导出", "导出模型"),
            ("inference", "🔍", "模型推理", "模型推理部署"),
        ]
        
        # 创建导航按钮
        self.nav_buttons = {}
        for item_id, icon, text, tooltip in self.nav_items:
            btn = self._create_nav_button(item_id, icon, text, tooltip)
            nav_layout.addWidget(btn)
            self.nav_buttons[item_id] = btn
            
        nav_layout.addStretch()
        self.main_layout.addWidget(self.nav_container, 1)
        
    def _create_nav_button(self, item_id: str, icon: str, text: str, tooltip: str) -> QPushButton:
        """创建导航按钮"""
        btn = QPushButton()
        btn.setObjectName(f"nav_btn_{item_id}")
        btn.setCheckable(True)
        btn.setToolTip(tooltip)
        btn.setProperty("item_id", item_id)
        btn.setProperty("icon", icon)
        btn.setProperty("text", text)
        
        # 设置固定高度
        btn.setFixedHeight(40)

        # 设置按钮布局
        btn_layout = QHBoxLayout(btn)
        btn_layout.setContentsMargins(6, 4, 6, 4)
        btn_layout.setSpacing(6)

        # 图标标签
        icon_label = QLabel(icon)
        icon_label.setObjectName("icon_label")
        icon_font = QFont()
        icon_font.setPointSize(16)
        icon_label.setFont(icon_font)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setFixedWidth(32)
        btn_layout.addWidget(icon_label)

        # 文字标签
        text_label = QLabel(text)
        text_label.setObjectName("text_label")
        text_font = QFont()
        text_font.setPointSize(11)
        text_label.setFont(text_font)
        btn_layout.addWidget(text_label, 1)

        # 清空按钮本身的文字，避免重复显示
        btn.setText("")

        # 连接点击事件
        btn.clicked.connect(lambda checked, id=item_id: self._on_nav_clicked(id))

        return btn
        
    def _setup_toggle_button(self):
        """设置底部展开/收缩按钮"""
        # 底部容器
        toggle_container = QWidget()
        toggle_layout = QHBoxLayout(toggle_container)
        toggle_layout.setContentsMargins(5, 8, 5, 8)
        toggle_layout.setSpacing(0)
        
        # 展开/收缩按钮 - 使用更清晰的图标
        self.toggle_btn = QPushButton("«")
        self.toggle_btn.setFixedSize(38, 38)
        self.toggle_btn.setToolTip("收起侧边栏")
        self.toggle_btn.setStatusTip("点击收起侧边栏")
        self.toggle_btn.setObjectName("toggle_btn")
        
        # 设置按钮字体
        toggle_font = QFont("Arial", 14, QFont.Bold)
        self.toggle_btn.setFont(toggle_font)
        
        self.toggle_btn.clicked.connect(self.toggle)
        toggle_layout.addWidget(self.toggle_btn, 0, Qt.AlignCenter)
        
        # 版本标签（展开时显示）
        self.version_label = QLabel("v1.0")
        self.version_label.setAlignment(Qt.AlignCenter)
        self.version_label.setStyleSheet("color: gray; font-size: 9px;")
        toggle_layout.addWidget(self.version_label)
        
        self.main_layout.addWidget(toggle_container)
        
    def _setup_animations(self):
        """设置动画效果"""
        # 宽度动画
        self.width_animation = QPropertyAnimation(self, b"minimumWidth")
        self.width_animation.setDuration(self.ANIMATION_DURATION)
        self.width_animation.setEasingCurve(QEasingCurve.InOutCubic)
        
        self.max_width_animation = QPropertyAnimation(self, b"maximumWidth")
        self.max_width_animation.setDuration(self.ANIMATION_DURATION)
        self.max_width_animation.setEasingCurve(QEasingCurve.InOutCubic)
        
        # 动画组
        self._animation_group = QParallelAnimationGroup()
        self._animation_group.addAnimation(self.width_animation)
        self._animation_group.addAnimation(self.max_width_animation)
        
        # 动画完成回调
        self._animation_group.finished.connect(self._on_animation_finished)
        
    def toggle(self):
        """切换展开/收缩状态"""
        if self._is_collapsed:
            self.expand()
        else:
            self.collapse()
            
    def collapse(self):
        """收缩侧边栏"""
        if self._is_collapsed:
            return

        self._is_collapsed = True
        # 使用清晰的图标表示展开状态（点击后展开）
        self.toggle_btn.setText("»")
        self.toggle_btn.setToolTip("展开侧边栏")
        self.toggle_btn.setStatusTip("点击展开侧边栏")
        
        # 开始宽度动画
        self.width_animation.setStartValue(self.width())
        self.width_animation.setEndValue(self.COLLAPSED_WIDTH)
        
        self.max_width_animation.setStartValue(self.maximumWidth())
        self.max_width_animation.setEndValue(self.COLLAPSED_WIDTH)
        
        self._animation_group.start()
        
        # 隐藏文字标签
        self._toggle_text_labels(False)
        self.version_label.setVisible(False)
        
        # LOGO切换到收缩状态（带动画）
        self.logo_widget.set_collapsed(True)
        
        self.collapsed_changed.emit(True)
        
    def expand(self):
        """展开侧边栏"""
        if not self._is_collapsed:
            return

        self._is_collapsed = False
        # 使用清晰的图标表示收缩状态（点击后收缩）
        self.toggle_btn.setText("«")
        self.toggle_btn.setToolTip("收起侧边栏")
        self.toggle_btn.setStatusTip("点击收起侧边栏")
        
        # 先显示文字标签
        self._toggle_text_labels(True)
        self.version_label.setVisible(True)
        
        # 开始宽度动画
        self.width_animation.setStartValue(self.width())
        self.width_animation.setEndValue(self.EXPANDED_WIDTH)
        
        self.max_width_animation.setStartValue(self.maximumWidth())
        self.max_width_animation.setEndValue(self.EXPANDED_WIDTH)
        
        self._animation_group.start()
        
        # LOGO切换到展开状态（带动画）
        self.logo_widget.set_collapsed(False)
        
        self.collapsed_changed.emit(False)
        
    def _toggle_text_labels(self, visible: bool):
        """切换文字标签的显示状态"""
        for btn in self.nav_buttons.values():
            text_label = btn.findChild(QLabel, "text_label")
            if text_label:
                text_label.setVisible(visible)
                
        # 调整按钮布局
        for btn in self.nav_buttons.values():
            layout = btn.layout()
            if layout:
                if visible:
                    layout.setContentsMargins(6, 4, 6, 4)
                    layout.setSpacing(6)
                else:
                    layout.setContentsMargins(4, 4, 4, 4)
                    layout.setSpacing(0)
                    
    def _on_animation_finished(self):
        """动画完成回调"""
        # 动画完成后更新布局
        self.updateGeometry()
        if self.parent():
            self.parent().updateGeometry()
            
    def _on_nav_clicked(self, item_id: str):
        """导航项点击处理"""
        # 更新按钮选中状态
        for btn_id, btn in self.nav_buttons.items():
            btn.setChecked(btn_id == item_id)
            
        self.nav_item_clicked.emit(item_id)
        
    def set_active_item(self, item_id: str):
        """设置当前活动项"""
        for btn_id, btn in self.nav_buttons.items():
            btn.setChecked(btn_id == item_id)
            
    def is_collapsed(self) -> bool:
        """获取当前是否收缩状态"""
        return self._is_collapsed
        
    def save_state(self) -> dict:
        """保存状态"""
        return {
            "collapsed": self._is_collapsed,
            "active_item": self.get_active_item()
        }
        
    def load_state(self, state: dict):
        """加载状态"""
        if state.get("collapsed"):
            self.collapse()
        else:
            self.expand()
            
        active_item = state.get("active_item")
        if active_item:
            self.set_active_item(active_item)
            
    def get_active_item(self) -> str:
        """获取当前活动项ID"""
        for btn_id, btn in self.nav_buttons.items():
            if btn.isChecked():
                return btn_id
        return ""
