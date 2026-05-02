#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO - 一体化人工智能平台
主入口文件

功能：计算机视觉模型开发的完整工作流程集成平台
作者：FongSeungyen
版本：1.0.0
"""

import sys
import os
from pathlib import Path

# 单实例检查 - 防止程序重复运行
def check_single_instance():
    """检查是否已有实例在运行（仅打包环境）"""
    if getattr(sys, 'frozen', False):
        # 打包环境：使用互斥量（Windows）或文件锁（Unix）
        import tempfile
        
        if sys.platform == 'win32':
            # Windows：使用命名互斥量（更可靠）
            try:
                import ctypes
                from ctypes import wintypes
                
                kernel32 = ctypes.windll.kernel32
                mutex_name = "Global\\YOLO26_Platform_SingleInstance"
                
                # 尝试创建命名互斥量
                mutex = kernel32.CreateMutexW(None, False, mutex_name)
                last_error = kernel32.GetLastError()
                
                if last_error == 183:  # ERROR_ALREADY_EXISTS
                    # 互斥量已存在，说明程序已在运行
                    kernel32.CloseHandle(mutex)
                    return False, None
                
                # 互斥量创建成功，保存句柄以便后续释放
                return True, mutex
            except Exception:
                # 如果互斥量方法失败，回退到文件锁
                pass
        
        # 使用文件锁（Unix/Linux/Mac 或 Windows 回退）
        lock_file = Path(tempfile.gettempdir()) / 'YOLO26_Platform.lock'
        try:
            # 尝试创建锁文件
            import fcntl
            # Unix/Linux/Mac
            fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True, fd
        except ImportError:
            # Windows 回退：使用 msvcrt 文件锁
            try:
                import msvcrt
                # 以读写模式打开或创建锁文件
                fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR)
                # 尝试获取文件锁
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                # 锁定成功，保持文件打开以维持锁
                return True, fd
            except Exception:
                return False, None
        except Exception:
            return False, None
    return True, None

# 检查单实例
instance_ok, lock_handle = check_single_instance()
if not instance_ok:
    print("错误：应用程序已在运行中")
    sys.exit(1)

# 添加项目根目录到Python路径
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# 添加 _internal 目录到Python路径（如果存在）
# 这是为了确保打包后的应用程序能够找到安装的依赖库
INTERNAL_DIR = PROJECT_ROOT / '_internal'
if INTERNAL_DIR.exists():
    # 插入到最前面，确保优先使用_internal中的依赖
    sys.path.insert(0, str(INTERNAL_DIR))
    # 设置环境变量，确保子进程也能找到依赖
    os.environ['PYTHONPATH'] = str(INTERNAL_DIR) + os.pathsep + os.environ.get('PYTHONPATH', '')
    # 添加site.addsitedir以处理.pth文件
    try:
        import site
        site.addsitedir(str(INTERNAL_DIR))
    except Exception:
        pass
    # 尝试导入sitecustomize（某些包需要）
    try:
        import importlib
        importlib.import_module('sitecustomize')
    except ImportError:
        pass

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QTranslator, QLocale
from PySide6.QtGui import QFont, QIcon

from gui.main_window_modern import MainWindowModern
from gui.dialogs.login_dialog import LoginDialog, LogoutConfirmDialog
from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager
from auth.manager import AuthManager


def setup_application():
    """配置应用程序"""
    # 启用高DPI支持
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # 设置Windows应用程序ID，确保任务栏显示正确的图标
    if sys.platform == 'win32':
        import ctypes
        # 设置应用程序用户模型ID，这样Windows任务栏会正确分组和显示图标
        app_id = "YOLO26.Platform.v1.0"
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)

    app = QApplication(sys.argv)
    app.setApplicationName("YOLO Platform")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("FongSeungyen")

    # 设置应用程序图标（影响任务栏和窗口图标）
    from gui.resources import get_app_icon
    app_icon = get_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    
    # 加载配置
    config = Config()
    
    # 初始化并应用主题
    theme_manager = get_theme_manager(config)
    theme_manager._apply_theme()
    
    # 设置全局字体
    font_family = config.get("ui.font_family", "Microsoft YaHei")
    font_size = config.get("ui.font_size", 10)
    app.setFont(QFont(font_family, font_size))
    
    # 加载翻译文件
    translator = QTranslator()
    locale = QLocale.system().name()
    translator.load(f"translations/{locale}", str(PROJECT_ROOT))
    app.installTranslator(translator)
    
    return app, config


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
    logger.info("退出当前进程")
    sys.exit(0)


def load_dark_theme():
    """加载深色主题样式表"""
    return """
    QMainWindow {
        background-color: #1e1e1e;
        color: #ffffff;
    }
    QWidget {
        background-color: #2d2d2d;
        color: #ffffff;
    }
    QMenuBar {
        background-color: #2d2d2d;
        color: #ffffff;
    }
    QMenuBar::item:selected {
        background-color: #404040;
    }
    QMenu {
        background-color: #2d2d2d;
        color: #ffffff;
        border: 1px solid #404040;
    }
    QMenu::item:selected {
        background-color: #404040;
    }
    QPushButton {
        background-color: #0d47a1;
        color: white;
        border: none;
        padding: 8px 16px;
        border-radius: 4px;
    }
    QPushButton:hover {
        background-color: #1565c0;
    }
    QPushButton:pressed {
        background-color: #0a3d8f;
    }
    QLineEdit, QTextEdit, QPlainTextEdit {
        background-color: #1e1e1e;
        color: #ffffff;
        border: 1px solid #404040;
        border-radius: 4px;
        padding: 4px;
    }
    QComboBox {
        background-color: #1e1e1e;
        color: #ffffff;
        border: 1px solid #404040;
        border-radius: 4px;
        padding: 4px;
    }
    QComboBox::drop-down {
        border: none;
    }
    QComboBox QAbstractItemView {
        background-color: #2d2d2d;
        color: #ffffff;
        selection-background-color: #404040;
    }
    QTableWidget {
        background-color: #1e1e1e;
        color: #ffffff;
        gridline-color: #404040;
    }
    QTableWidget::item:selected {
        background-color: #0d47a1;
    }
    QHeaderView::section {
        background-color: #2d2d2d;
        color: #ffffff;
        padding: 5px;
        border: 1px solid #404040;
    }
    QTabWidget::pane {
        border: 1px solid #404040;
        background-color: #2d2d2d;
    }
    QTabBar::tab {
        background-color: #2d2d2d;
        color: #ffffff;
        padding: 8px 16px;
        border: 1px solid #404040;
    }
    QTabBar::tab:selected {
        background-color: #0d47a1;
    }
    QProgressBar {
        border: 1px solid #404040;
        border-radius: 4px;
        text-align: center;
        color: #ffffff;
    }
    QProgressBar::chunk {
        background-color: #0d47a1;
        border-radius: 4px;
    }
    QScrollBar:vertical {
        background-color: #1e1e1e;
        width: 12px;
        border-radius: 6px;
    }
    QScrollBar::handle:vertical {
        background-color: #404040;
        border-radius: 6px;
        min-height: 20px;
    }
    QScrollBar::handle:vertical:hover {
        background-color: #505050;
    }
    QScrollBar:horizontal {
        background-color: #1e1e1e;
        height: 12px;
        border-radius: 6px;
    }
    QScrollBar::handle:horizontal {
        background-color: #404040;
        border-radius: 6px;
        min-width: 20px;
    }
    QScrollBar::handle:horizontal:hover {
        background-color: #505050;
    }
    QGroupBox {
        border: 1px solid #404040;
        border-radius: 4px;
        margin-top: 8px;
        padding-top: 8px;
        color: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 5px;
    }
    QToolTip {
        background-color: #2d2d2d;
        color: #ffffff;
        border: 1px solid #404040;
        padding: 4px;
    }
    """


def show_login_dialog(app, auth_manager, logger=None):
    """显示登录对话框
    
    Args:
        app: QApplication 实例
        auth_manager: 认证管理器
        logger: 日志记录器
        
    Returns:
        Tuple[User, str]: 用户对象和会话令牌，如果取消则返回 (None, None)
    """
    # 防止重复创建登录对话框
    if hasattr(show_login_dialog, '_dialog_open') and show_login_dialog._dialog_open:
        if logger:
            logger.warning("登录对话框已在显示中，防止重复创建")
        return None, None
    
    show_login_dialog._dialog_open = True
    
    if logger:
        logger.info("=" * 40)
        logger.info("开始显示登录对话框")
        logger.info(f"当前进程ID: {os.getpid()}")
        logger.info(f"父进程ID: {os.getppid() if hasattr(os, 'getppid') else 'N/A'}")
        logger.info("=" * 40)
    
    try:
        if logger:
            logger.info("创建登录对话框实例...")
        
        login_dialog = LoginDialog(auth_manager)
        
        if logger:
            logger.info("执行登录对话框（模态）...")
        
        result = login_dialog.exec()
        
        if logger:
            logger.info(f"登录对话框结果: {'Accepted' if result == LoginDialog.Accepted else 'Rejected'}")
        
        if result == LoginDialog.Accepted:
            user, token = login_dialog.get_session_info()
            if logger:
                if user:
                    logger.info(f"用户 {user.username} 登录成功，获取到会话令牌")
                else:
                    logger.warning("登录对话框接受但用户信息为空")
            return user, token
        else:
            if logger:
                logger.info("用户取消登录")
            return None, None
    except Exception as e:
        if logger:
            logger.error(f"登录对话框异常: {e}")
        import traceback
        traceback.print_exc()
        return None, None
    finally:
        show_login_dialog._dialog_open = False
        if logger:
            logger.info("登录对话框已关闭，标志已重置")


def main():
    """主函数"""
    try:
        # 初始化日志
        logger = Logger()
        logger.info("=" * 60)
        logger.info("YOLO 26 Platform 启动中...")
        logger.info(f"运行环境: {'打包环境' if getattr(sys, 'frozen', False) else '开发环境'}")
        logger.info(f"Python解释器: {sys.executable}")
        logger.info(f"命令行参数: {sys.argv}")
        logger.info("=" * 60)
        
        # 设置应用程序
        app, config = setup_application()
        
        # 检查并安装依赖（首次运行）
        # need_restart = False
        # try:
        #     from dependency_manager import check_and_install_dependencies
        #
        #     logger.info("检查依赖...")
        #     can_continue, need_restart = check_and_install_dependencies()
        #
        #     if not can_continue:
        #         # 用户取消安装或安装失败
        #         logger.warning("依赖安装未完成或被取消，退出程序")
        #         from PySide6.QtWidgets import QMessageBox
        #         QMessageBox.critical(
        #             None, "依赖未安装",
        #             "必要依赖未安装，软件无法正常运行。\n\n"
        #             "请重新启动程序并安装依赖。"
        #         )
        #         sys.exit(0)
        #     elif need_restart:
        #         # 依赖安装完成，需要重启
        #         logger.info("依赖安装完成，准备重启应用程序")
        #         from PySide6.QtWidgets import QMessageBox
        #         QMessageBox.information(
        #             None, "重启应用程序",
        #             "依赖安装成功！\n\n"
        #             "应用程序将自动重启以完成安装。"
        #         )
        #         # 重启应用程序
        #         restart_application()
        #         sys.exit(0)
        #     else:
        #         logger.info("所有依赖已安装")
        # except Exception as e:
        #     logger.warning(f"依赖检查失败: {e}")
        
        # 初始化认证管理器
        auth_manager = AuthManager()
        
        # 显示登录对话框
        logger.info("准备显示登录对话框...")
        user, session_token = show_login_dialog(app, auth_manager, logger)

        if user is None:
            logger.info("用户取消登录或登录对话框异常，退出程序")
            sys.exit(0)

        # 验证用户和会话令牌
        if not session_token:
            logger.error("登录成功但会话令牌为空，可能存在认证问题")
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(
                None, "登录错误",
                "登录过程中发生错误，请重新启动程序并重试。"
            )
            sys.exit(1)

        logger.info(f"用户 {user.username} 登录成功，会话令牌已获取")
        
        # 创建现代化主窗口，传入用户信息和认证管理器
        window = MainWindowModern(config, auth_manager=auth_manager, current_user=user, session_token=session_token)
        window.show()
        
        logger.info("应用程序启动成功")
        
        # 运行应用程序
        sys.exit(app.exec())
        
    except Exception as e:
        print(f"应用程序启动失败: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
