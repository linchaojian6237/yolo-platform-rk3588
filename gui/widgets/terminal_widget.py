# -*- coding: utf-8 -*-
"""
终端组件 - Python交互式终端
支持Python命令执行、pip包管理、主题切换适配、环境管理
"""

import sys
import os
import subprocess
import traceback
import json
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QLineEdit, QFileDialog,
    QMessageBox, QApplication, QFrame, QSplitter,
    QGroupBox, QFormLayout, QComboBox, QDialog,
    QDialogButtonBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QListWidget, QListWidgetItem
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QDateTime
from PySide6.QtGui import QFont, QTextCursor, QColor, QKeyEvent

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager


class PythonInterpreterThread(QThread):
    """Python解释器执行线程"""
    output_ready = Signal(str)
    error_ready = Signal(str)
    command_finished = Signal()

    def __init__(self):
        super().__init__()
        self.command = None
        self.running = False

    def execute_command(self, command: str):
        """设置要执行的命令"""
        self.command = command
        if not self.isRunning():
            self.start()

    def run(self):
        """执行Python命令"""
        if not self.command:
            return

        try:
            # 创建输出捕获
            stdout_capture = StringIO()
            stderr_capture = StringIO()

            # 执行命令
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                try:
                    # 使用 exec 执行命令
                    exec(self.command, {"__name__": "__main__"})
                except Exception as e:
                    stderr_capture.write(f"{type(e).__name__}: {str(e)}\n")
                    stderr_capture.write(traceback.format_exc())

            # 获取输出
            stdout_output = stdout_capture.getvalue()
            stderr_output = stderr_capture.getvalue()

            if stdout_output:
                self.output_ready.emit(stdout_output)
            if stderr_output:
                self.error_ready.emit(stderr_output)

        except Exception as e:
            self.error_ready.emit(f"执行错误: {str(e)}\n{traceback.format_exc()}")

        self.command_finished.emit()


class PipInstallThread(QThread):
    """pip安装线程"""
    output_ready = Signal(str)
    error_ready = Signal(str)
    finished_signal = Signal(bool, str)

    def __init__(self):
        super().__init__()
        self.command = None

    def set_command(self, command: str):
        """设置pip命令"""
        self.command = command

    def run(self):
        """执行pip命令"""
        if not self.command:
            return

        try:
            # 执行pip命令
            process = subprocess.Popen(
                self.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=True,
                encoding='utf-8'
            )

            # 实时读取输出
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    self.output_ready.emit(output.strip())

            # 获取错误输出
            stderr_output = process.stderr.read()
            if stderr_output:
                self.error_ready.emit(stderr_output)

            # 检查返回码
            return_code = process.poll()
            if return_code == 0:
                self.finished_signal.emit(True, "命令执行成功")
            else:
                self.finished_signal.emit(False, f"命令执行失败 (返回码: {return_code})")

        except Exception as e:
            self.error_ready.emit(f"执行错误: {str(e)}")
            self.finished_signal.emit(False, str(e))


class EnvironmentManager:
    """环境管理器 - 管理Python虚拟环境"""

    def __init__(self):
        self.current_env = {
            'name': 'base',
            'path': sys.prefix,
            'python': sys.executable,
            'type': self._detect_env_type()
        }
        self.available_envs = self._scan_environments()

    def _detect_env_type(self) -> str:
        """检测当前环境类型"""
        if 'CONDA_DEFAULT_ENV' in os.environ:
            return 'conda'
        elif hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
            return 'venv'
        else:
            return 'system'

    def _scan_environments(self) -> list:
        """扫描可用的Python环境"""
        envs = [self.current_env.copy()]

        # 扫描conda环境
        conda_envs = self._scan_conda_envs()
        envs.extend(conda_envs)

        # 扫描venv环境
        venv_envs = self._scan_venv_envs()
        envs.extend(venv_envs)

        return envs

    def _scan_conda_envs(self) -> list:
        """扫描conda环境"""
        envs = []
        try:
            result = subprocess.run(
                ['conda', 'env', 'list', '--json'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                data = json.loads(result.stdout)
                for env in data.get('envs', []):
                    if env != sys.prefix:
                        env_name = Path(env).name
                        envs.append({
                            'name': env_name,
                            'path': env,
                            'python': os.path.join(env, 'python.exe' if os.name == 'nt' else 'bin/python'),
                            'type': 'conda'
                        })
        except Exception:
            pass
        return envs

    def _scan_venv_envs(self) -> list:
        """扫描venv虚拟环境"""
        envs = []
        # 常见venv位置
        common_paths = [
            Path.home() / '.virtualenvs',
            Path.home() / 'envs',
            Path.cwd().parent / 'env',
            Path.cwd().parent / 'venv',
        ]

        for base_path in common_paths:
            if base_path.exists():
                for env_path in base_path.iterdir():
                    if env_path.is_dir():
                        python_exe = env_path / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
                        if python_exe.exists():
                            envs.append({
                                'name': env_path.name,
                                'path': str(env_path),
                                'python': str(python_exe),
                                'type': 'venv'
                            })
        return envs

    def get_env_info(self) -> dict:
        """获取当前环境详细信息"""
        info = {
            'python_version': sys.version,
            'python_path': sys.executable,
            'prefix': sys.prefix,
            'env_type': self.current_env['type'],
            'env_name': self.current_env['name'],
            'platform': sys.platform,
        }

        # 获取已安装包数量
        try:
            result = subprocess.run(
                [sys.executable, '-m', 'pip', 'list'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                info['package_count'] = len(lines) - 2  # 减去表头
        except Exception:
            info['package_count'] = -1

        return info


class TerminalWidget(QWidget):
    """终端组件 - Python交互式终端"""

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)

        # 环境管理器
        self.env_manager = EnvironmentManager()

        # 命令历史
        self.command_history = []
        self.history_index = -1

        # 终端会话记录
        self.session_log = []

        # 初始化解释器线程
        self.python_thread = PythonInterpreterThread()
        self.python_thread.output_ready.connect(self._append_output)
        self.python_thread.error_ready.connect(self._append_error)
        self.python_thread.command_finished.connect(self._command_finished)

        # pip线程
        self.pip_thread = PipInstallThread()
        self.pip_thread.output_ready.connect(self._append_output)
        self.pip_thread.error_ready.connect(self._append_error)
        self.pip_thread.finished_signal.connect(self._pip_finished)

        self._setup_ui()
        self._apply_theme()
        self._update_env_display()
        self._show_welcome_message()

    def _setup_ui(self):
        """设置UI"""
        # 主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(10)

        # 标题栏
        title_layout = QHBoxLayout()

        title_label = QLabel("🖥️ Python终端")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_layout.addWidget(title_label)

        title_layout.addStretch()

        # 环境配置按钮
        env_config_btn = QPushButton("⚙️ 环境配置")
        env_config_btn.setMinimumWidth(110)
        env_config_btn.clicked.connect(self._show_env_config)
        title_layout.addWidget(env_config_btn)

        # 导出终端信息按钮
        export_btn = QPushButton("💾 导出终端信息")
        export_btn.setMinimumWidth(130)
        export_btn.clicked.connect(self._export_terminal_log)
        title_layout.addWidget(export_btn)

        # 清屏按钮
        clear_btn = QPushButton("🗑️ 清屏")
        clear_btn.setMinimumWidth(80)
        clear_btn.clicked.connect(self._clear_screen)
        title_layout.addWidget(clear_btn)

        main_layout.addLayout(title_layout)

        # 环境信息面板
        env_group = QGroupBox("📋 当前环境信息")
        env_layout = QHBoxLayout(env_group)
        env_layout.setSpacing(15)

        # 环境名称和类型
        self.env_name_label = QLabel("环境: 检测中...")
        self.env_name_label.setFont(QFont("Consolas", 10))
        env_layout.addWidget(self.env_name_label)

        # Python路径
        self.python_path_label = QLabel("Python: 检测中...")
        self.python_path_label.setFont(QFont("Consolas", 9))
        self.python_path_label.setStyleSheet("color: gray;")
        env_layout.addWidget(self.python_path_label, 1)

        # 包数量
        self.package_count_label = QLabel("包数量: 检测中...")
        self.package_count_label.setFont(QFont("Consolas", 10))
        env_layout.addWidget(self.package_count_label)

        # 环境切换下拉框
        env_layout.addWidget(QLabel("切换环境:"))
        self.env_combo = QComboBox()
        self.env_combo.setMinimumWidth(150)
        self.env_combo.currentIndexChanged.connect(self._on_env_changed)
        env_layout.addWidget(self.env_combo)

        # 刷新环境按钮
        refresh_env_btn = QPushButton("🔄")
        refresh_env_btn.setMaximumWidth(40)
        refresh_env_btn.setToolTip("刷新环境列表")
        refresh_env_btn.clicked.connect(self._refresh_environments)
        env_layout.addWidget(refresh_env_btn)

        main_layout.addWidget(env_group)

        # 描述文本
        desc_label = QLabel("支持Python命令执行、pip包管理、代码调试。使用pip install/install --upgrade/uninstall 管理包。")
        desc_label.setWordWrap(True)
        main_layout.addWidget(desc_label)

        # 终端输出区域
        self.output_area = QTextEdit()
        self.output_area.setReadOnly(True)
        self.output_area.setFont(QFont("Consolas", 11))
        self.output_area.setLineWrapMode(QTextEdit.WidgetWidth)
        main_layout.addWidget(self.output_area, 1)

        # 快捷按钮栏
        shortcut_layout = QHBoxLayout()

        # 常用pip命令快捷按钮
        pip_label = QLabel("快速pip:")
        shortcut_layout.addWidget(pip_label)

        pip_install_btn = QPushButton("pip install")
        pip_install_btn.clicked.connect(lambda: self._insert_command("pip install "))
        shortcut_layout.addWidget(pip_install_btn)

        pip_upgrade_btn = QPushButton("pip install --upgrade")
        pip_upgrade_btn.clicked.connect(lambda: self._insert_command("pip install --upgrade "))
        shortcut_layout.addWidget(pip_upgrade_btn)

        pip_uninstall_btn = QPushButton("pip uninstall")
        pip_uninstall_btn.clicked.connect(lambda: self._insert_command("pip uninstall "))
        shortcut_layout.addWidget(pip_uninstall_btn)

        pip_list_btn = QPushButton("pip list")
        pip_list_btn.clicked.connect(lambda: self._insert_command("pip list"))
        shortcut_layout.addWidget(pip_list_btn)

        shortcut_layout.addStretch()

        # 复制/粘贴按钮
        copy_btn = QPushButton("📋 复制")
        copy_btn.clicked.connect(self._copy_selected)
        shortcut_layout.addWidget(copy_btn)

        paste_btn = QPushButton("📄 粘贴")
        paste_btn.clicked.connect(self._paste_clipboard)
        shortcut_layout.addWidget(paste_btn)

        main_layout.addLayout(shortcut_layout)

        # 命令输入区域
        input_layout = QHBoxLayout()

        # 提示符
        self.prompt_label = QLabel(">>> ")
        self.prompt_label.setFont(QFont("Consolas", 12))
        input_layout.addWidget(self.prompt_label)

        # 命令输入框
        self.command_input = QLineEdit()
        self.command_input.setFont(QFont("Consolas", 12))
        self.command_input.setPlaceholderText("输入Python命令或pip命令...")
        self.command_input.returnPressed.connect(self._execute_command)
        input_layout.addWidget(self.command_input, 1)

        # 执行按钮
        execute_btn = QPushButton("▶ 执行")
        execute_btn.setMinimumWidth(80)
        execute_btn.clicked.connect(self._execute_command)
        input_layout.addWidget(execute_btn)

        main_layout.addLayout(input_layout)

        # 状态栏
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("color: gray;")
        main_layout.addWidget(self.status_label)

    def _apply_theme(self):
        """应用主题样式"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]

        # 判断当前主题类型
        is_light_theme = colors['background'].lower() in ['#f5f5f5', '#e1f5fe', '#ffffff']

        # 终端颜色配置
        if is_light_theme:
            terminal_bg = "#1e1e1e"  # 深色终端背景
            terminal_text = "#d4d4d4"  # 浅色文字
            terminal_prompt = "#4ec9b0"  # 青色提示符
            terminal_error = "#f48771"  # 红色错误
            terminal_success = "#89d185"  # 绿色成功
        else:
            terminal_bg = "#0d0d0d"  # 更深的背景
            terminal_text = "#cccccc"  # 文字
            terminal_prompt = "#4ec9b0"  # 青色提示符
            terminal_error = "#f48771"  # 红色错误
            terminal_success = "#89d185"  # 绿色成功

        # 应用主样式
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {colors['background']};
                color: {colors['text_primary']};
            }}
            QTextEdit {{
                background-color: {terminal_bg};
                color: {terminal_text};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                padding: 10px;
                font-family: "Consolas", "Monaco", "Courier New", monospace;
                font-size: 12px;
                selection-background-color: {colors['primary']};
            }}
            QLineEdit {{
                background-color: {terminal_bg};
                color: {terminal_text};
                border: 1px solid {colors['border']};
                border-radius: 6px;
                padding: 8px;
                font-family: "Consolas", "Monaco", "Courier New", monospace;
                font-size: 12px;
            }}
            QLineEdit:focus {{
                border: 2px solid {colors['primary']};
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
            QLabel {{
                color: {colors['text_primary']};
            }}
        """)

        # 保存终端颜色配置
        self.terminal_colors = {
            'bg': terminal_bg,
            'text': terminal_text,
            'prompt': terminal_prompt,
            'error': terminal_error,
            'success': terminal_success
        }

        # 更新输出区域样式
        self.output_area.setStyleSheet(f"""
            QTextEdit {{
                background-color: {terminal_bg};
                color: {terminal_text};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                padding: 10px;
            }}
        """)

    def update_theme(self):
        """更新主题 - 供外部调用"""
        self._apply_theme()

    def _show_welcome_message(self):
        """显示欢迎信息"""
        welcome_msg = f"""Python {sys.version}
{'=' * 60}
欢迎使用 Python 交互式终端！

支持功能：
• 标准Python语法执行
• pip包管理 (install/upgrade/uninstall/list)
• 代码调试和错误提示
• 命令历史 (↑↓键切换)

快捷键：
• ↑/↓ - 浏览命令历史
• Ctrl+C - 复制选中内容
• Ctrl+V - 粘贴
• Enter - 执行命令

{'=' * 60}
"""
        self._append_colored_text(welcome_msg, self.terminal_colors['text'])
        self._log_session("WELCOME", welcome_msg)

    def _append_output(self, text: str):
        """追加标准输出"""
        self._append_colored_text(text, self.terminal_colors['text'])
        self._log_session("OUTPUT", text)

    def _append_error(self, text: str):
        """追加错误输出"""
        self._append_colored_text(text, self.terminal_colors['error'])
        self._log_session("ERROR", text)

    def _append_colored_text(self, text: str, color: str):
        """追加带颜色的文本"""
        cursor = self.output_area.textCursor()
        cursor.movePosition(QTextCursor.End)

        # 设置文本颜色
        format = cursor.charFormat()
        format.setForeground(QColor(color))
        cursor.setCharFormat(format)

        cursor.insertText(text)
        self.output_area.setTextCursor(cursor)
        self.output_area.ensureCursorVisible()

    def _log_session(self, log_type: str, content: str):
        """记录会话日志"""
        timestamp = QDateTime.currentDateTime().toString("yyyy-MM-dd hh:mm:ss")
        self.session_log.append({
            'timestamp': timestamp,
            'type': log_type,
            'content': content
        })

    def _insert_command(self, command: str):
        """插入命令到输入框"""
        self.command_input.setText(command)
        self.command_input.setFocus()
        # 将光标移到末尾
        self.command_input.setCursorPosition(len(command))

    def _execute_command(self):
        """执行命令"""
        command = self.command_input.text().strip()
        if not command:
            return

        # 添加到历史
        if command not in self.command_history:
            self.command_history.append(command)
        self.history_index = len(self.command_history)

        # 显示命令
        self._append_colored_text(f">>> {command}\n", self.terminal_colors['prompt'])
        self._log_session("COMMAND", command)

        # 清空输入框
        self.command_input.clear()

        # 更新状态
        self.status_label.setText("执行中...")

        # 判断命令类型
        if command.startswith('pip '):
            # pip命令
            self.pip_thread.set_command(command)
            if not self.pip_thread.isRunning():
                self.pip_thread.start()
        else:
            # Python命令
            self.python_thread.execute_command(command)

    def _command_finished(self):
        """Python命令执行完成"""
        self.status_label.setText("就绪")

    def _pip_finished(self, success: bool, message: str):
        """pip命令执行完成"""
        if success:
            self._append_colored_text(f"✓ {message}\n", self.terminal_colors['success'])
        else:
            self._append_colored_text(f"✗ {message}\n", self.terminal_colors['error'])
        self.status_label.setText("就绪")

    def _clear_screen(self):
        """清屏"""
        self.output_area.clear()
        self._append_colored_text("屏幕已清空\n", self.terminal_colors['text'])
        self._log_session("SYSTEM", "屏幕已清空")

    def _copy_selected(self):
        """复制选中内容"""
        self.output_area.copy()

    def _paste_clipboard(self):
        """粘贴剪贴板内容"""
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        if text:
            current_text = self.command_input.text()
            self.command_input.setText(current_text + text)

    def _update_env_display(self):
        """更新环境信息显示"""
        env_info = self.env_manager.get_env_info()

        # 更新环境名称标签
        env_type_icon = {
            'conda': '🐍',
            'venv': '📦',
            'system': '🖥️'
        }.get(env_info['env_type'], '🐍')

        self.env_name_label.setText(
            f"{env_type_icon} {env_info['env_name']} ({env_info['env_type']})"
        )

        # 更新Python路径
        python_path = env_info['python_path']
        if len(python_path) > 50:
            python_path = "..." + python_path[-47:]
        self.python_path_label.setText(f"Python: {python_path}")

        # 更新包数量
        if env_info['package_count'] >= 0:
            self.package_count_label.setText(f"📦 包数量: {env_info['package_count']}")
        else:
            self.package_count_label.setText("📦 包数量: 未知")

        # 更新环境下拉框
        self._update_env_combo()

    def _update_env_combo(self):
        """更新环境选择下拉框"""
        current_text = self.env_combo.currentText()
        self.env_combo.clear()

        for env in self.env_manager.available_envs:
            icon = {'conda': '🐍', 'venv': '📦', 'system': '🖥️'}.get(env['type'], '🐍')
            display_text = f"{icon} {env['name']}"
            self.env_combo.addItem(display_text, env['path'])

        # 恢复之前的选择
        if current_text:
            index = self.env_combo.findText(current_text)
            if index >= 0:
                self.env_combo.setCurrentIndex(index)

    def _refresh_environments(self):
        """刷新环境列表"""
        self.env_manager.available_envs = self.env_manager._scan_environments()
        self._update_env_combo()
        self._update_env_display()
        self._append_colored_text("✅ 环境列表已刷新\n", self.terminal_colors['success'])

    def _on_env_changed(self, index):
        """环境切换处理"""
        if index < 0:
            return

        env_path = self.env_combo.currentData()
        if not env_path or env_path == sys.prefix:
            return

        # 显示切换提示
        env_name = self.env_combo.currentText()
        self._append_colored_text(
            f"\n🔄 切换到环境: {env_name}\n"
            f"路径: {env_path}\n"
            f"注意: 需要重启应用程序才能完全切换环境\n\n",
            self.terminal_colors['prompt']
        )

        # 显示环境切换对话框
        reply = QMessageBox.question(
            self,
            "切换环境",
            f"切换到环境 {env_name} 需要重启应用程序。\n\n"
            f"环境路径: {env_path}\n\n"
            f"是否立即重启?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 保存当前环境配置
            self.config.set("terminal.last_env", env_path)
            # 重启应用程序
            import os
            os.execl(sys.executable, sys.executable, *sys.argv)

    def _show_env_config(self):
        """显示环境配置对话框"""
        dialog = EnvConfigDialog(self.env_manager, self)
        dialog.exec()

    def _export_terminal_log(self):
        """导出终端日志"""
        if not self.session_log:
            QMessageBox.information(self, "提示", "没有可导出的终端信息")
            return

        # 生成默认文件名
        timestamp = QDateTime.currentDateTime().toString("yyyyMMdd_hhmmss")
        default_name = f"terminal_log_{timestamp}.txt"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出终端信息",
            default_name,
            "Text Files (*.txt);;All Files (*)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 70 + "\n")
                    f.write("Python终端会话记录\n")
                    f.write(f"导出时间: {QDateTime.currentDateTime().toString('yyyy-MM-dd hh:mm:ss')}\n")
                    f.write(f"Python版本: {sys.version}\n")
                    f.write("=" * 70 + "\n\n")

                    for entry in self.session_log:
                        f.write(f"[{entry['timestamp']}] [{entry['type']}]\n")
                        f.write(f"{entry['content']}\n")
                        f.write("-" * 70 + "\n")

                QMessageBox.information(self, "成功", f"终端信息已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"导出失败:\n{str(e)}")

    def keyPressEvent(self, event: QKeyEvent):
        """键盘事件处理"""
        # 上下键浏览历史
        if event.key() == Qt.Key_Up:
            if self.command_history and self.history_index > 0:
                self.history_index -= 1
                self.command_input.setText(self.command_history[self.history_index])
        elif event.key() == Qt.Key_Down:
            if self.command_history and self.history_index < len(self.command_history) - 1:
                self.history_index += 1
                self.command_input.setText(self.command_history[self.history_index])
            elif self.history_index == len(self.command_history) - 1:
                self.history_index = len(self.command_history)
                self.command_input.clear()
        else:
            super().keyPressEvent(event)


class EnvConfigDialog(QDialog):
    """环境配置对话框"""

    def __init__(self, env_manager: EnvironmentManager, parent=None):
        super().__init__(parent)
        self.env_manager = env_manager
        self.setWindowTitle("⚙️ 环境配置")
        self.setMinimumSize(700, 450)
        self.resize(750, 500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(self)

        self._setup_ui()
        self._load_env_info()

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)

        # 创建标签页
        tab_widget = QTabWidget()

        # 当前环境信息页
        current_env_widget = QWidget()
        current_env_layout = QFormLayout(current_env_widget)

        env_info = self.env_manager.get_env_info()

        self.env_name_value = QLabel(env_info['env_name'])
        current_env_layout.addRow("环境名称:", self.env_name_value)

        self.env_type_value = QLabel(env_info['env_type'])
        current_env_layout.addRow("环境类型:", self.env_type_value)

        self.python_version_value = QLabel(env_info['python_version'].split()[0])
        current_env_layout.addRow("Python版本:", self.python_version_value)

        self.python_path_value = QLabel(env_info['python_path'])
        self.python_path_value.setWordWrap(True)
        self.python_path_value.setStyleSheet("font-family: Consolas; font-size: 10px;")
        current_env_layout.addRow("Python路径:", self.python_path_value)

        self.prefix_value = QLabel(env_info['prefix'])
        self.prefix_value.setWordWrap(True)
        self.prefix_value.setStyleSheet("font-family: Consolas; font-size: 10px;")
        current_env_layout.addRow("环境前缀:", self.prefix_value)

        self.platform_value = QLabel(env_info['platform'])
        current_env_layout.addRow("操作系统:", self.platform_value)

        self.package_count_value = QLabel(str(env_info.get('package_count', '未知')))
        current_env_layout.addRow("已安装包数量:", self.package_count_value)

        tab_widget.addTab(current_env_widget, "📋 当前环境")

        # 可用环境列表页
        env_list_widget = QWidget()
        env_list_layout = QVBoxLayout(env_list_widget)
        env_list_layout.setSpacing(10)

        # 说明标签
        info_label = QLabel('💡 点击"使用"按钮切换到对应环境（需要重启应用程序）')
        info_label.setStyleSheet("color: gray; font-size: 11px;")
        env_list_layout.addWidget(info_label)

        # 环境列表 - 使用 QListWidget 替代 QTableWidget，更易读
        self.env_list_widget = QListWidget()
        self.env_list_widget.setSpacing(5)
        self._load_env_list()
        env_list_layout.addWidget(self.env_list_widget)

        # 刷新按钮
        refresh_btn = QPushButton("🔄 刷新环境列表")
        refresh_btn.setMinimumHeight(35)
        refresh_btn.clicked.connect(self._refresh_env_list)
        env_list_layout.addWidget(refresh_btn)

        tab_widget.addTab(env_list_widget, "🌐 可用环境")

        layout.addWidget(tab_widget)

        # 按钮框
        button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        button_box.accepted.connect(self.accept)
        layout.addWidget(button_box)

    def _load_env_info(self):
        """加载环境信息"""
        env_info = self.env_manager.get_env_info()

        self.env_name_value.setText(env_info['env_name'])
        self.env_type_value.setText(env_info['env_type'])
        self.python_version_value.setText(env_info['python_version'].split()[0])
        self.python_path_value.setText(env_info['python_path'])
        self.prefix_value.setText(env_info['prefix'])
        self.platform_value.setText(env_info['platform'])
        self.package_count_value.setText(str(env_info.get('package_count', '未知')))

    def _load_env_list(self):
        """加载环境列表"""
        self.env_list_widget.clear()

        for env in self.env_manager.available_envs:
            # 创建列表项
            item_widget = QWidget()
            item_layout = QHBoxLayout(item_widget)
            item_layout.setContentsMargins(15, 12, 15, 12)
            item_layout.setSpacing(20)

            # 环境类型图标
            type_icon = {'conda': '🐍', 'venv': '📦', 'system': '🖥️'}.get(env['type'], '🐍')
            type_label = QLabel(type_icon)
            type_label.setStyleSheet("font-size: 24px;")
            type_label.setMinimumWidth(30)
            item_layout.addWidget(type_label)

            # 环境信息区域
            info_layout = QVBoxLayout()
            info_layout.setSpacing(5)
            info_layout.setContentsMargins(0, 0, 0, 0)

            # 环境名称
            name_label = QLabel(f"<b>{env['name']}</b>")
            name_label.setStyleSheet("font-size: 14px;")
            info_layout.addWidget(name_label)

            # 环境类型标签
            type_text_label = QLabel(f"<span style='color: gray; font-size: 11px;'>类型: {env['type']}</span>")
            info_layout.addWidget(type_text_label)

            # 路径（缩短显示）
            path = env['path']
            if len(path) > 60:
                path = "..." + path[-57:]
            path_label = QLabel(f"<span style='color: gray; font-size: 11px; font-family: Consolas;'>{path}</span>")
            path_label.setToolTip(env['path'])
            info_layout.addWidget(path_label)

            item_layout.addLayout(info_layout, 1)

            # 使用按钮
            use_btn = QPushButton("使用")
            use_btn.setMinimumWidth(80)
            use_btn.setMinimumHeight(35)
            use_btn.setProperty("env_path", env['path'])
            use_btn.setProperty("env_name", env['name'])

            # 如果是当前环境，禁用按钮
            if env['path'] == sys.prefix:
                use_btn.setText("当前")
                use_btn.setEnabled(False)
                use_btn.setStyleSheet("background-color: #4caf50; color: white; font-weight: bold;")

            use_btn.clicked.connect(self._use_env)
            item_layout.addWidget(use_btn)

            # 设置widget的最小高度
            item_widget.setMinimumHeight(80)

            # 创建列表项并设置固定高度
            list_item = QListWidgetItem()
            list_item.setSizeHint(item_widget.sizeHint())
            list_item.setData(Qt.UserRole, env['path'])
            self.env_list_widget.addItem(list_item)
            self.env_list_widget.setItemWidget(list_item, item_widget)

    def _refresh_env_list(self):
        """刷新环境列表"""
        self.env_manager.available_envs = self.env_manager._scan_environments()
        self._load_env_list()
        self._load_env_info()

    def _use_env(self):
        """使用选中的环境"""
        sender = self.sender()
        env_path = sender.property("env_path")
        env_name = sender.property("env_name")

        if not env_path:
            return

        if env_path == sys.prefix:
            QMessageBox.information(self, "提示", "当前已经在使用该环境")
            return

        reply = QMessageBox.question(
            self,
            "切换环境",
            f"切换到环境: <b>{env_name}</b><br><br>"
            f"路径: {env_path}<br><br>"
            f"<span style='color: orange;'>⚠️ 需要重启应用程序才能生效</span><br><br>"
            f"是否立即重启?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 保存配置并重启
            # 这里可以通过配置文件或其他方式传递环境信息
            import os
            os.execl(sys.executable, sys.executable, *sys.argv)
