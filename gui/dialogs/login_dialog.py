# -*- coding: utf-8 -*-
"""
现代化登录对话框 - 全新设计
采用左图右文布局，支持动态主题切换，渐变背景，流畅动画
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QCheckBox, QMessageBox, QFrame, QGraphicsDropShadowEffect,
    QWidget, QSpacerItem, QSizePolicy
)
from PySide6.QtCore import Qt, QTimer, Signal, QPropertyAnimation, QEasingCurve, QPoint, QPropertyAnimation, QAbstractAnimation, QRect
from PySide6.QtGui import QFont, QColor, QCursor, QPainter, QLinearGradient, QBrush, QPalette, QPixmap
import os

from ..resources import set_dialog_icon, get_theme_image_path


class ImageBackground(QWidget):
    """图片背景组件 - 支持主题图片自适应显示，带圆角和裁剪"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_pixmap = None
        self.theme_image_path = None
        self.corner_radius = 16  # 圆角半径（增大使效果更明显）
        self.crop_ratio = 0.12  # 裁剪比例（相对于面板尺寸的12%，增大使效果更明显）
        
    def set_theme_image(self, theme_id: str):
        """根据主题ID设置背景图片"""
        theme_image_map = {
            "dark": "深色主题.png",
            "light": "浅色主题.png",
            "blue": "海洋蓝.png",
            "orange": "活力橙.png",
            "purple": "优雅紫.png",
            "green": "自然绿.png",
        }

        image_name = theme_image_map.get(theme_id, "深色主题.png")
        # 使用资源路径函数，支持打包后的环境
        image_path = get_theme_image_path(image_name)

        # 如果找不到，使用默认主题
        if not os.path.exists(image_path):
            image_path = get_theme_image_path("深色主题.png")

        self.theme_image_path = image_path

        if os.path.exists(image_path):
            self.current_pixmap = QPixmap(image_path)
            self.update()
        
    def paintEvent(self, event):
        from PySide6.QtGui import QPainterPath, QPainter
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        widget_rect = self.rect()
        
        if self.current_pixmap and not self.current_pixmap.isNull():
            # 计算响应式裁剪边距（基于图片尺寸）
            pixmap_rect = self.current_pixmap.rect()
            crop_margin = int(min(pixmap_rect.width(), pixmap_rect.height()) * self.crop_ratio)
            crop_margin = max(crop_margin, 30)
            
            # 从原图中裁剪中间区域
            cropped_rect = QRect(
                crop_margin, crop_margin,
                pixmap_rect.width() - 2 * crop_margin,
                pixmap_rect.height() - 2 * crop_margin
            )
            cropped_pixmap = self.current_pixmap.copy(cropped_rect)
            
            # 缩放裁剪后的图片以填充整个面板
            scaled_pixmap = cropped_pixmap.scaled(
                widget_rect.width(),
                widget_rect.height(),
                Qt.IgnoreAspectRatio,
                Qt.SmoothTransformation
            )
            
            # 创建圆角路径 - 左侧圆角，右侧直角
            r = self.corner_radius
            path = QPainterPath()
            
            # 从顶部线段开始 (左上角圆弧的起始点)
            path.moveTo(widget_rect.left() + r, widget_rect.top())
            # 画到右上角 (直角)
            path.lineTo(widget_rect.right(), widget_rect.top())
            # 画到右下角 (直角)
            path.lineTo(widget_rect.right(), widget_rect.bottom())
            # 画到右下角左一个半径处
            path.lineTo(widget_rect.left() + r, widget_rect.bottom())
            
            # 使用 quadTo 画左下圆角（更可靠）
            # 控制点、终点
            path.quadTo(widget_rect.left(), widget_rect.bottom(), 
                        widget_rect.left(), widget_rect.bottom() - r)
            
            # 画到左上角下方一个半径处
            path.lineTo(widget_rect.left(), widget_rect.top() + r)
            
            # 使用 quadTo 画左上圆角
            path.quadTo(widget_rect.left(), widget_rect.top(), 
                        widget_rect.left() + r, widget_rect.top())
            
            path.closeSubpath()
            
            # 应用路径并绘制图片
            painter.setClipPath(path)
            painter.drawPixmap(widget_rect, scaled_pixmap)
        else:
            # 渐变后备背景
            gradient = QLinearGradient(0, 0, self.width(), self.height())
            gradient.setColorAt(0, QColor("#667eea"))
            gradient.setColorAt(1, QColor("#764ba2"))
            painter.fillRect(widget_rect, gradient)


class ModernLoginDialog(QDialog):
    """现代化登录对话框 - 左图右文布局"""
    
    closed = Signal()
    
    def __init__(self, auth_manager, parent=None):
        super().__init__(parent)
        self.auth_manager = auth_manager
        self.current_user = None
        self.session_token = None
        
        from core.theme_manager import ThemeManager
        self.theme_manager = ThemeManager()
        
        self.setWindowTitle("登录")
        self.setFixedSize(900, 600)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        # 设置对话框图标
        set_dialog_icon(self)
        
        self._init_ui()
        self._apply_theme()
        
        self.theme_manager.theme_changed.connect(self._on_theme_changed)

        # 启动动画 - 使用标志防止重复触发
        self._animation_timer = QTimer(self)
        self._animation_timer.setSingleShot(True)
        self._animation_timer.timeout.connect(self._start_enter_animation)
        self._animation_timer.start(100)
    
    def _init_ui(self):
        """初始化界面 - 左图右文布局"""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # 主容器卡片
        self.main_card = QFrame()
        self.main_card.setObjectName("mainCard")
        
        # 阴影效果
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(50)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 20)
        self.main_card.setGraphicsEffect(shadow)
        
        card_layout = QHBoxLayout(self.main_card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)
        
        # === 左侧：主题图片背景（纯图片，无文字） ===
        self.left_panel = ImageBackground()
        self.left_panel.setFixedWidth(400)
        
        card_layout.addWidget(self.left_panel)
        
        # === 右侧：登录表单区域（包含品牌信息和表单） ===
        self.right_panel = QWidget()
        self.right_panel.setObjectName("rightPanel")
        
        right_layout = QVBoxLayout(self.right_panel)
        right_layout.setContentsMargins(48, 36, 48, 48)
        right_layout.setSpacing(16)
        
        # 顶部关闭按钮
        top_bar = QHBoxLayout()
        top_bar.addStretch()
        
        self.close_btn = QPushButton("❌")
        self.close_btn.setObjectName("closeBtn")
        self.close_btn.setFixedSize(60, 60)
        self.close_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.close_btn.clicked.connect(self._on_close)
        top_bar.addWidget(self.close_btn)
        
        right_layout.addLayout(top_bar)
        
        # === 品牌信息区域（从左侧移到右侧顶部） ===
        brand_layout = QHBoxLayout()
        brand_layout.setSpacing(16)
        brand_layout.setAlignment(Qt.AlignLeft)
        
        # Logo
        self.logo = QLabel("🚀")
        self.logo.setObjectName("logo")
        brand_layout.addWidget(self.logo)
        
        # 品牌文字区域
        brand_text_layout = QVBoxLayout()
        brand_text_layout.setSpacing(4)
        brand_text_layout.setAlignment(Qt.AlignVCenter)
        
        # 标题
        self.title = QLabel("YOLO Platform")
        self.title.setObjectName("title")
        brand_text_layout.addWidget(self.title)
        
        # 副标题
        self.subtitle = QLabel("一体化人工智能开发平台")
        self.subtitle.setObjectName("subtitle")
        brand_text_layout.addWidget(self.subtitle)
        
        brand_layout.addLayout(brand_text_layout)
        brand_layout.addStretch()
        
        right_layout.addLayout(brand_layout)
        
        right_layout.addSpacing(20)
        
        # 欢迎文本
        self.welcome_label = QLabel("欢迎回来")
        self.welcome_label.setObjectName("welcomeLabel")
        right_layout.addWidget(self.welcome_label)
        
        self.welcome_sub = QLabel("请登录您的账户继续")
        self.welcome_sub.setObjectName("welcomeSub")
        right_layout.addWidget(self.welcome_sub)
        
        right_layout.addSpacing(24)
        
        # 表单区域
        form = QVBoxLayout()
        form.setSpacing(20)
        
        # 用户名输入（带图标）
        user_layout = QHBoxLayout()
        user_layout.setSpacing(12)
        
        user_icon = QLabel("👤")
        user_icon.setObjectName("inputIcon")
        user_layout.addWidget(user_icon)
        
        self.username_input = QLineEdit()
        self.username_input.setObjectName("fieldInput")
        self.username_input.setPlaceholderText("请输入用户名")
        self.username_input.setFixedHeight(56)
        user_layout.addWidget(self.username_input)
        
        form.addLayout(user_layout)
        
        # 密码输入（带图标）
        pwd_layout = QHBoxLayout()
        pwd_layout.setSpacing(12)
        
        pwd_icon = QLabel("🔒")
        pwd_icon.setObjectName("inputIcon")
        pwd_layout.addWidget(pwd_icon)
        
        self.password_input = QLineEdit()
        self.password_input.setObjectName("fieldInput")
        self.password_input.setPlaceholderText("请输入密码")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setFixedHeight(56)
        pwd_layout.addWidget(self.password_input)
        
        # 显示/隐藏密码按钮
        self.show_pwd_btn = QPushButton("👁")
        self.show_pwd_btn.setObjectName("showPwdBtn")
        self.show_pwd_btn.setFixedSize(60, 60)
        self.show_pwd_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.show_pwd_btn.clicked.connect(self._toggle_pwd)
        pwd_layout.addWidget(self.show_pwd_btn)
        
        form.addLayout(pwd_layout)
        
        # 选项行
        options = QHBoxLayout()
        
        self.remember = QCheckBox("记住我")
        self.remember.setObjectName("rememberBox")
        self.remember.setCursor(QCursor(Qt.PointingHandCursor))
        options.addWidget(self.remember)
        
        options.addStretch()
        
        self.forgot_btn = QPushButton("忘记密码？")
        self.forgot_btn.setObjectName("forgotBtn")
        self.forgot_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.forgot_btn.clicked.connect(self._show_forgot)
        options.addWidget(self.forgot_btn)
        
        form.addLayout(options)
        
        # 登录按钮
        self.login_btn = QPushButton("登 录")
        self.login_btn.setObjectName("loginBtn")
        self.login_btn.setFixedHeight(56)
        self.login_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.login_btn.clicked.connect(self._do_login)
        form.addWidget(self.login_btn)
        
        # 错误信息
        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setAlignment(Qt.AlignCenter)
        form.addWidget(self.error_label)
        
        right_layout.addLayout(form)
        
        right_layout.addStretch()
        
        # 口号/装饰文字（放在版本号上方）
        self.decoration = QLabel("✨ 智能科技，引领未来 ✨")
        self.decoration.setObjectName("decoration")
        self.decoration.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.decoration)
        
        right_layout.addSpacing(8)
        
        # 底部版本信息
        self.version_label = QLabel("Version 1.0.0")
        self.version_label.setObjectName("versionLabel")
        self.version_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.version_label)
        
        card_layout.addWidget(self.right_panel)
        
        main_layout.addWidget(self.main_card)
        
        # 信号连接
        self.username_input.returnPressed.connect(self.password_input.setFocus)
        self.password_input.returnPressed.connect(self._do_login)
        
        self._load_saved()
    
    def _apply_theme(self):
        """应用主题"""
        data = self.theme_manager.get_current_theme_data()
        colors = data.get('colors', {})
        is_dark = self.theme_manager.get_current_theme() == "dark"
        
        # 颜色定义
        bg_surface = colors.get('surface', '#ffffff' if not is_dark else '#1a1a2e')
        bg_card = colors.get('card', '#ffffff' if not is_dark else '#2d2d2d')
        primary = colors.get('primary', '#4361ee' if not is_dark else '#4cc9f0')
        primary_light = colors.get('primary_light', '#3a0ca3' if not is_dark else '#4895ef')
        primary_dark = colors.get('primary_dark', '#2a0683' if not is_dark else '#3a8fd9')
        text1 = colors.get('text_primary', '#1a1a2e' if not is_dark else '#ffffff')
        text2 = colors.get('text_secondary', '#4a4a68' if not is_dark else '#a0a0b0')
        text3 = colors.get('text_disabled', '#8a8aa0' if not is_dark else '#606080')
        border = colors.get('border', '#e0e0e8' if not is_dark else '#2a2a40')
        error = colors.get('error', '#f72585' if not is_dark else '#ff6b9d')
        
        # 设置左侧主题图片背景
        current_theme = self.theme_manager.get_current_theme()
        self.left_panel.set_theme_image(current_theme)
        
        # 字体设置（品牌信息移到右侧，调整大小）
        # Logo字体大小由样式表 #logo 中的 font-size 控制
        # 标题字体大小由样式表 #title 中的 font-size 控制
        self.subtitle.setFont(QFont("Microsoft YaHei", 13))  # 副标题
        self.decoration.setFont(QFont("Microsoft YaHei", 11))  # 装饰文字
        
        self.welcome_label.setFont(QFont("Microsoft YaHei", 28, QFont.Bold))
        self.welcome_sub.setFont(QFont("Microsoft YaHei", 14))
        self.close_btn.setFont(QFont("Segoe UI Emoji", 16))
        
        self.username_input.setFont(QFont("Microsoft YaHei", 16))
        self.password_input.setFont(QFont("Microsoft YaHei", 16))
        self.show_pwd_btn.setFont(QFont("Segoe UI Emoji", 18))
        
        for icon in self.findChildren(QLabel, "inputIcon"):
            icon.setFont(QFont("Segoe UI Emoji", 24))
        
        self.remember.setFont(QFont("Microsoft YaHei", 14))
        self.forgot_btn.setFont(QFont("Microsoft YaHei", 14))
        self.login_btn.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        self.error_label.setFont(QFont("Microsoft YaHei", 13))
        self.version_label.setFont(QFont("Microsoft YaHei", 11))
        
        # 样式表
        self.setStyleSheet(f"""
            QDialog {{ background: transparent; }}
            
            #mainCard {{
                background: {bg_surface};
                border-radius: 24px;
                border: 1px solid {border};
            }}
            
            #rightPanel {{
                background: {bg_surface};
                border-top-right-radius: 24px;
                border-bottom-right-radius: 24px;
            }}
            
            /* 品牌信息样式（在右侧显示） */
            #logo {{
                color: {primary};
                background: transparent;
                border: none;
                font-size: 36pt !important;
            }}
            
            #title {{
                color: {text1};
                background: transparent;
                border: none;
                font-weight: bold;
                font-size: 24pt !important;
            }}
            
            #subtitle {{
                color: {text2};
                background: transparent;
                border: none;
            }}
            
            #decoration {{
                color: {primary};
                background: transparent;
                border: none;
            }}
            
            /* 右侧面板样式 */
            #welcomeLabel {{
                color: {text1};
                background: transparent;
                border: none;
            }}
            
            #welcomeSub {{
                color: {text2};
                background: transparent;
                border: none;
            }}
            
            #closeBtn {{
                background: transparent;
                border: none;
                border-radius: 20px;
                color: {text3};
            }}
            #closeBtn:hover {{
                background: {error};
                color: white;
            }}
            
            #inputIcon {{
                color: {text2};
                background: transparent;
                border: none;
            }}
            
            #fieldInput {{
                background: {bg_card};
                border: 2px solid {border};
                border-radius: 14px;
                padding: 0 20px;
                color: {text1};
                selection-background-color: {primary};
            }}
            #fieldInput:focus {{
                border-color: {primary};
            }}
            #fieldInput:hover {{
                border-color: {primary_light};
            }}
            #fieldInput::placeholder {{
                color: {text3};
            }}
            
            #showPwdBtn {{
                background: transparent;
                border: none;
                border-radius: 12px;
                color: {text2};
            }}
            #showPwdBtn:hover {{
                background: {border};
                color: {primary};
            }}
            
            #rememberBox {{
                color: {text2};
                background: transparent;
                spacing: 10px;
            }}
            #rememberBox::indicator {{
                width: 22px;
                height: 22px;
                border-radius: 6px;
                border: 2px solid {border};
                background: transparent;
            }}
            #rememberBox::indicator:checked {{
                background: {primary};
                border-color: {primary};
            }}
            #rememberBox::indicator:hover {{
                border-color: {primary};
            }}
            
            #forgotBtn {{
                background: transparent;
                border: none;
                color: {primary};
            }}
            #forgotBtn:hover {{
                color: {primary_light};
            }}
            
            #loginBtn {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {primary}, stop:1 {primary_dark});
                border: none;
                border-radius: 14px;
                color: white;
            }}
            #loginBtn:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {primary_light}, stop:1 {primary});
            }}
            #loginBtn:pressed {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {primary_dark}, stop:1 {primary_light});
            }}
            #loginBtn:disabled {{
                background: {border};
                color: {text3};
            }}
            
            #errorLabel {{
                color: {error};
            }}
            
            #versionLabel {{
                color: {text3};
            }}
        """)
    
    def _start_enter_animation(self):
        """启动入场动画 - 添加保护机制防止重复触发"""
        # 防止动画重复触发
        if hasattr(self, '_animation_started') and self._animation_started:
            return
        self._animation_started = True

        # 保存原始位置（只保存一次）
        if not hasattr(self, '_original_left_pos'):
            self._original_left_pos = self.left_panel.pos()
        if not hasattr(self, '_original_right_pos'):
            self._original_right_pos = self.right_panel.pos()

        # 主卡片淡入
        self.main_card.setWindowOpacity(0)
        fade_anim = QPropertyAnimation(self.main_card, b"windowOpacity")
        fade_anim.setDuration(600)
        fade_anim.setStartValue(0)
        fade_anim.setEndValue(1)
        fade_anim.setEasingCurve(QEasingCurve.OutCubic)
        fade_anim.start()

        # 左侧面板从左滑入
        self.left_panel.move(self._original_left_pos.x() - 50, self._original_left_pos.y())
        left_anim = QPropertyAnimation(self.left_panel, b"pos")
        left_anim.setDuration(700)
        left_anim.setStartValue(QPoint(self._original_left_pos.x() - 50, self._original_left_pos.y()))
        left_anim.setEndValue(self._original_left_pos)
        left_anim.setEasingCurve(QEasingCurve.OutCubic)
        left_anim.start()

        # 右侧面板从右滑入
        self.right_panel.move(self._original_right_pos.x() + 50, self._original_right_pos.y())
        right_anim = QPropertyAnimation(self.right_panel, b"pos")
        right_anim.setDuration(700)
        right_anim.setStartValue(QPoint(self._original_right_pos.x() + 50, self._original_right_pos.y()))
        right_anim.setEndValue(self._original_right_pos)
        right_anim.setEasingCurve(QEasingCurve.OutCubic)
        right_anim.start()
    
    def _on_theme_changed(self):
        self._apply_theme()
    
    def _on_close(self):
        self.closed.emit()
        self.reject()
    
    def _toggle_pwd(self):
        if self.password_input.echoMode() == QLineEdit.Password:
            self.password_input.setEchoMode(QLineEdit.Normal)
            self.show_pwd_btn.setText("🙈")
        else:
            self.password_input.setEchoMode(QLineEdit.Password)
            self.show_pwd_btn.setText("👁")
    
    def _do_login(self):
        """执行登录 - 添加防止重复提交的保护"""
        # 防止重复提交
        if hasattr(self, '_login_in_progress') and self._login_in_progress:
            return
        self._login_in_progress = True

        username = self.username_input.text().strip()
        password = self.password_input.text()

        if not username:
            self._show_error("请输入用户名")
            self.username_input.setFocus()
            self._login_in_progress = False
            return

        if not password:
            self._show_error("请输入密码")
            self.password_input.setFocus()
            self._login_in_progress = False
            return

        self.login_btn.setEnabled(False)
        self.login_btn.setText("登录中...")

        # 强制刷新UI，确保按钮状态更新
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()

        try:
            success, message, user, token = self.auth_manager.login(username, password)

            if success:
                self.current_user = user
                self.session_token = token

                if self.remember.isChecked():
                    self._save_credentials(username)
                else:
                    self._clear_credentials()

                # 登录成功，接受对话框
                self.accept()
            else:
                self._show_error(message)
                self.login_btn.setEnabled(True)
                self.login_btn.setText("登 录")

                if "密码" in message:
                    self.password_input.clear()
                    self.password_input.setFocus()
        except Exception as e:
            self._show_error(f"登录异常: {str(e)}")
            self.login_btn.setEnabled(True)
            self.login_btn.setText("登 录")
        finally:
            self._login_in_progress = False
    
    def _show_error(self, msg):
        self.error_label.setText(f"⚠ {msg}")
        QTimer.singleShot(4000, lambda: self.error_label.setText(""))
    
    def _show_forgot(self):
        QMessageBox.information(
            self, "忘记密码",
            "请联系系统管理员重置密码。\n\n默认账户: admin / admin123"
        )
    
    def _save_credentials(self, username):
        try:
            from core.config import Config
            config = Config()
            config.set("auth.last_user", username)
            config.set("auth.remember", True)
            config.save()
        except:
            pass
    
    def _load_saved(self):
        try:
            from core.config import Config
            config = Config()
            
            if config.get("auth.remember"):
                username = config.get("auth.last_user", "")
                if username:
                    self.username_input.setText(username)
                    self.remember.setChecked(True)
                    self.password_input.setFocus()
        except:
            pass
    
    def _clear_credentials(self):
        try:
            from core.config import Config
            config = Config()
            config.set("auth.last_user", "")
            config.set("auth.remember", False)
            config.save()
        except:
            pass
    
    def get_session_info(self):
        return self.current_user, self.session_token
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
    
    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.LeftButton and hasattr(self, 'drag_pos'):
            self.move(event.globalPosition().toPoint() - self.drag_pos)
    
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._on_close()
        else:
            super().keyPressEvent(event)


# 别名，保持兼容
LoginDialog = ModernLoginDialog


class LogoutConfirmDialog(QDialog):
    """注销确认对话框 - 现代化设计"""

    def __init__(self, username, parent=None):
        super().__init__(parent)
        self.setFixedSize(400, 240)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        set_dialog_icon(self)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background: white;
                border-radius: 20px;
                border: 1px solid #e0e0e0;
            }
        """)
        
        # 阴影
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 60))
        shadow.setOffset(0, 10)
        card.setGraphicsEffect(shadow)
        
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(32, 28, 32, 28)
        card_layout.setSpacing(20)
        
        # 图标
        icon = QLabel("🚪")
        icon.setFont(QFont("Segoe UI Emoji", 48))
        icon.setAlignment(Qt.AlignCenter)
        card_layout.addWidget(icon)
        
        # 消息
        msg = QLabel(f"确定要注销用户 <b>{username}</b> 吗？")
        msg.setAlignment(Qt.AlignCenter)
        msg.setStyleSheet("font-size: 15px; color: #333;")
        card_layout.addWidget(msg)
        
        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(16)
        
        cancel = QPushButton("取消")
        cancel.setFixedHeight(44)
        cancel.setStyleSheet("""
            QPushButton {
                background: #f5f5f5;
                border: none;
                border-radius: 12px;
                font-size: 15px;
                color: #333;
            }
            QPushButton:hover {
                background: #e8e8e8;
            }
        """)
        cancel.setCursor(QCursor(Qt.PointingHandCursor))
        cancel.clicked.connect(self.reject)
        btn_layout.addWidget(cancel)
        
        confirm = QPushButton("确定注销")
        confirm.setFixedHeight(44)
        confirm.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f44336, stop:1 #d32f2f);
                color: white;
                border: none;
                border-radius: 12px;
                font-size: 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #e53935, stop:1 #c62828);
            }
        """)
        confirm.setCursor(QCursor(Qt.PointingHandCursor))
        confirm.clicked.connect(self.accept)
        btn_layout.addWidget(confirm)
        
        card_layout.addLayout(btn_layout)
        layout.addWidget(card)
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
    
    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.LeftButton and hasattr(self, 'drag_pos'):
            self.move(event.globalPosition().toPoint() - self.drag_pos)
