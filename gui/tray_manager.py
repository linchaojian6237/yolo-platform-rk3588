# -*- coding: utf-8 -*-
"""
系统托盘管理模块
提供任务栏图标和系统托盘功能
"""

import sys
import os
from pathlib import Path
from typing import Optional, Callable

from PySide6.QtWidgets import QSystemTrayIcon, QMenu, QApplication
from PySide6.QtGui import QIcon, QAction
from PySide6.QtCore import Signal, QObject

from .resources import get_app_icon
from core.logger import Logger


class TrayManager(QObject):
    """系统托盘管理器"""
    
    # 信号定义
    show_window_requested = Signal()  # 请求显示主窗口
    restart_requested = Signal()      # 请求重启应用
    quit_requested = Signal()         # 请求退出应用
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = Logger()
        self.tray_icon: Optional[QSystemTrayIcon] = None
        self.tray_menu: Optional[QMenu] = None
        self._is_initialized = False
        
    def initialize(self) -> bool:
        """
        初始化系统托盘
        
        Returns:
            bool: 初始化是否成功
        """
        try:
            # 检查系统是否支持系统托盘
            if not QSystemTrayIcon.isSystemTrayAvailable():
                self.logger.warning("系统不支持系统托盘功能")
                return False
            
            # 创建托盘图标
            self.tray_icon = QSystemTrayIcon(self)
            
            # 设置图标
            icon = get_app_icon()
            if not icon.isNull():
                self.tray_icon.setIcon(icon)
                self.logger.info("系统托盘图标已设置")
            else:
                self.logger.warning("无法加载应用程序图标")
            
            # 设置提示文本
            self.tray_icon.setToolTip("YOLO Platform")
            
            # 创建托盘菜单
            self._create_tray_menu()
            
            # 连接信号
            self.tray_icon.activated.connect(self._on_tray_activated)
            
            # 显示托盘图标
            self.tray_icon.show()
            
            self._is_initialized = True
            self.logger.info("系统托盘初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"系统托盘初始化失败: {e}")
            return False
    
    def _create_tray_menu(self):
        """创建托盘右键菜单"""
        self.tray_menu = QMenu()
        
        # 显示主窗口动作
        self.show_action = QAction("显示主窗口", self)
        self.show_action.triggered.connect(self._on_show_window)
        self.tray_menu.addAction(self.show_action)
        
        self.tray_menu.addSeparator()
        
        # 重启动作
        self.restart_action = QAction("🔄 重启", self)
        self.restart_action.triggered.connect(self._on_restart)
        self.tray_menu.addAction(self.restart_action)
        
        self.tray_menu.addSeparator()
        
        # 关闭动作
        self.quit_action = QAction("❌ 关闭", self)
        self.quit_action.triggered.connect(self._on_quit)
        self.tray_menu.addAction(self.quit_action)
        
        # 设置菜单到托盘图标
        self.tray_icon.setContextMenu(self.tray_menu)
    
    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason):
        """
        处理托盘图标激活事件
        
        Args:
            reason: 激活原因
        """
        if reason == QSystemTrayIcon.DoubleClick:
            # 双击打开主窗口
            self.logger.debug("托盘图标被双击，请求显示主窗口")
            self.show_window_requested.emit()
        elif reason == QSystemTrayIcon.Trigger:
            # 单击也可以显示窗口（可选）
            pass
    
    def _on_show_window(self):
        """处理显示主窗口请求"""
        self.logger.debug("菜单项：显示主窗口")
        self.show_window_requested.emit()
    
    def _on_restart(self):
        """处理重启请求"""
        self.logger.info("菜单项：重启应用程序")
        self.restart_requested.emit()
    
    def _on_quit(self):
        """处理退出请求"""
        self.logger.info("菜单项：退出应用程序")
        self.quit_requested.emit()
    
    def show_message(self, title: str, message: str, 
                     icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.Information,
                     duration: int = 3000):
        """
        显示托盘气泡消息
        
        Args:
            title: 消息标题
            message: 消息内容
            icon: 消息图标类型
            duration: 显示时长（毫秒）
        """
        if self.tray_icon and self.tray_icon.supportsMessages():
            self.tray_icon.showMessage(title, message, icon, duration)
    
    def set_visible(self, visible: bool):
        """
        设置托盘图标可见性
        
        Args:
            visible: 是否可见
        """
        if self.tray_icon:
            self.tray_icon.setVisible(visible)
    
    def is_initialized(self) -> bool:
        """
        检查是否已初始化
        
        Returns:
            bool: 是否已初始化
        """
        return self._is_initialized
    
    def cleanup(self):
        """清理资源"""
        if self.tray_icon:
            self.tray_icon.hide()
            self.tray_icon.deleteLater()
            self.tray_icon = None
        self._is_initialized = False
        self.logger.info("系统托盘已清理")


def restart_application():
    """
    重启应用程序

    使用当前Python解释器重新启动应用程序
    """
    logger = Logger()
    logger.info("正在重启应用程序...")

    # 获取当前Python解释器路径
    python = sys.executable

    # 获取当前脚本路径
    if getattr(sys, 'frozen', False):
        # 如果是打包后的可执行文件
        script = sys.argv[0]
    else:
        # 如果是Python脚本
        script = sys.argv[0]

    # 构建重启命令
    args = [python] + sys.argv

    logger.info(f"重启命令: {' '.join(args)}")

    # 启动新进程（隐藏控制台窗口）
    import subprocess
    startupinfo = None
    creationflags = 0
    if sys.platform == 'win32':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        creationflags = subprocess.CREATE_NO_WINDOW

    subprocess.Popen(args,
                     startupinfo=startupinfo,
                     creationflags=creationflags)

    # 退出当前进程（使用sys.exit确保进程终止）
    import sys
    sys.exit(0)


# 全局托盘管理器实例
_tray_manager: Optional[TrayManager] = None


def get_tray_manager(parent=None) -> TrayManager:
    """
    获取全局托盘管理器实例（单例模式）
    
    Args:
        parent: 父对象
        
    Returns:
        TrayManager: 托盘管理器实例
    """
    global _tray_manager
    if _tray_manager is None:
        _tray_manager = TrayManager(parent)
    return _tray_manager


def destroy_tray_manager():
    """销毁全局托盘管理器实例"""
    global _tray_manager
    if _tray_manager is not None:
        _tray_manager.cleanup()
        _tray_manager = None
