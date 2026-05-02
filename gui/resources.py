# -*- coding: utf-8 -*-
"""
YOLO Platform - 资源管理模块
统一管理图标、图片等资源
"""

import os
import sys
from pathlib import Path
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtCore import QSize


def get_resource_path(relative_path: str) -> str:
    """
    获取资源文件的绝对路径
    支持开发环境和 PyInstaller 打包后的环境
    
    Args:
        relative_path: 相对于项目根目录的资源路径
        
    Returns:
        资源文件的绝对路径
    """
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包后的环境
        # 资源文件在 _MEIPASS 临时目录中
        base_path = Path(sys._MEIPASS) if hasattr(sys, '_MEIPASS') else Path(sys.executable).parent
    else:
        # 开发环境
        base_path = Path(__file__).parent.parent
    
    return str(base_path / relative_path)


def get_theme_image_path(image_name: str) -> str:
    """
    获取主题图片的路径
    
    Args:
        image_name: 图片文件名
        
    Returns:
        图片文件的绝对路径
    """
    return get_resource_path(f"Theme/{image_name}")


def get_icon_path() -> str:
    """获取图标路径"""
    # 使用资源路径函数，支持打包后的环境
    ico_path = get_resource_path("Logo.ico")
    png_path = get_resource_path("Logo.PNG")

    if os.path.exists(ico_path):
        return ico_path
    elif os.path.exists(png_path):
        return png_path
    return None


def get_app_icon() -> QIcon:
    """获取应用程序图标"""
    icon_path = get_icon_path()
    if icon_path:
        return QIcon(icon_path)
    return QIcon()


def set_window_icon(window):
    """设置窗口图标"""
    icon = get_app_icon()
    if not icon.isNull():
        window.setWindowIcon(icon)


def set_dialog_icon(dialog):
    """设置对话框图标"""
    set_window_icon(dialog)
