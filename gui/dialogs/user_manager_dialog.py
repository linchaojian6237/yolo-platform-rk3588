# -*- coding: utf-8 -*-
"""
用户管理对话框
提供用户CRUD操作界面
"""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QComboBox,
    QMessageBox, QHeaderView, QMenu, QCheckBox, QFormLayout,
    QGroupBox, QSplitter, QWidget, QFrame, QDialogButtonBox,
    QAbstractItemView, QStyledItemDelegate
)
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QColor, QBrush, QIcon

from typing import Optional, List

from auth.manager import AuthManager
from auth.models import User, UserRole, Permission
from auth.password import PasswordHasher
from ..resources import set_dialog_icon


class UserTableItemDelegate(QStyledItemDelegate):
    """用户表格项委托"""
    
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        # 根据用户状态设置样式
        status = index.data(Qt.UserRole)
        if status == "locked":
            option.palette.setBrush(option.palette.Text, QBrush(QColor("#f44336")))
        elif status == "inactive":
            option.palette.setBrush(option.palette.Text, QBrush(QColor("#9e9e9e")))


class UserManagerDialog(QDialog):
    """用户管理对话框"""
    
    user_updated = Signal()  # 用户更新信号
    
    def __init__(self, auth_manager: AuthManager, current_user: User, parent=None):
        super().__init__(parent)
        self.auth_manager = auth_manager
        self.current_user = current_user
        
        self.setWindowTitle("用户管理")
        self.setMinimumSize(900, 600)
        
        # 设置对话框图标
        set_dialog_icon(self)
        
        self._setup_ui()
        self._load_users()
    
    def _setup_ui(self):
        """设置UI界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 标题
        title_label = QLabel("👥 用户管理")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)
        
        # 工具栏
        toolbar = QHBoxLayout()
        
        # 搜索框
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 搜索用户名、姓名或邮箱...")
        self.search_input.setMinimumWidth(250)
        self.search_input.textChanged.connect(self._filter_users)
        toolbar.addWidget(self.search_input)
        
        toolbar.addStretch()
        
        # 刷新按钮
        refresh_btn = QPushButton("🔄 刷新")
        refresh_btn.clicked.connect(self._load_users)
        toolbar.addWidget(refresh_btn)
        
        # 添加用户按钮（仅管理员可见）
        if self.current_user.has_permission(Permission.USER_CREATE):
            add_btn = QPushButton("➕ 添加用户")
            add_btn.setStyleSheet("""
                QPushButton {
                    background-color: #4caf50;
                    color: white;
                    border: none;
                    padding: 6px 16px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """)
            add_btn.clicked.connect(self._show_add_user_dialog)
            toolbar.addWidget(add_btn)
        
        layout.addLayout(toolbar)
        
        # 用户表格
        self.user_table = QTableWidget()
        self.user_table.setColumnCount(7)
        self.user_table.setHorizontalHeaderLabels([
            "用户名", "显示名称", "角色", "邮箱", "状态", "最后登录", "操作"
        ])
        self.user_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.user_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.user_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
        self.user_table.setColumnWidth(0, 120)
        self.user_table.setColumnWidth(6, 150)
        self.user_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.user_table.setAlternatingRowColors(True)
        self.user_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.user_table.customContextMenuRequested.connect(self._show_context_menu)
        self.user_table.setItemDelegate(UserTableItemDelegate())
        layout.addWidget(self.user_table)
        
        # 状态栏
        self.status_label = QLabel("共 0 个用户")
        layout.addWidget(self.status_label)
        
        # 关闭按钮
        btn_box = QDialogButtonBox(QDialogButtonBox.Close)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)
    
    def _load_users(self):
        """加载用户列表"""
        users = self.auth_manager.get_all_users()
        self.all_users = users  # 保存完整列表用于搜索
        self._display_users(users)
    
    def _display_users(self, users: List[User]):
        """显示用户列表"""
        self.user_table.setRowCount(len(users))
        
        for row, user in enumerate(users):
            # 用户名
            username_item = QTableWidgetItem(user.username)
            username_item.setFlags(username_item.flags() & ~Qt.ItemIsEditable)
            if user.is_locked:
                username_item.setData(Qt.UserRole, "locked")
            elif not user.is_active:
                username_item.setData(Qt.UserRole, "inactive")
            self.user_table.setItem(row, 0, username_item)
            
            # 显示名称
            display_name_item = QTableWidgetItem(user.display_name)
            display_name_item.setFlags(display_name_item.flags() & ~Qt.ItemIsEditable)
            self.user_table.setItem(row, 1, display_name_item)
            
            # 角色
            role_text = UserRole.get_display_name(user.role)
            role_item = QTableWidgetItem(role_text)
            role_item.setFlags(role_item.flags() & ~Qt.ItemIsEditable)
            self.user_table.setItem(row, 2, role_item)
            
            # 邮箱
            email_item = QTableWidgetItem(user.email or "-")
            email_item.setFlags(email_item.flags() & ~Qt.ItemIsEditable)
            self.user_table.setItem(row, 3, email_item)
            
            # 状态
            if user.is_locked:
                status_text = "🔒 已锁定"
            elif not user.is_active:
                status_text = "⭕ 已禁用"
            else:
                status_text = "✅ 正常"
            status_item = QTableWidgetItem(status_text)
            status_item.setFlags(status_item.flags() & ~Qt.ItemIsEditable)
            self.user_table.setItem(row, 4, status_item)
            
            # 最后登录
            if user.last_login_at:
                last_login = user.last_login_at.strftime("%Y-%m-%d %H:%M")
            else:
                last_login = "从未登录"
            last_login_item = QTableWidgetItem(last_login)
            last_login_item.setFlags(last_login_item.flags() & ~Qt.ItemIsEditable)
            self.user_table.setItem(row, 5, last_login_item)
            
            # 操作按钮容器
            action_widget = QWidget()
            action_layout = QHBoxLayout(action_widget)
            action_layout.setContentsMargins(5, 2, 5, 2)
            action_layout.setSpacing(5)
            
            # 编辑按钮
            edit_btn = QPushButton("✏️")
            edit_btn.setToolTip("编辑用户")
            edit_btn.setFixedSize(28, 28)
            edit_btn.clicked.connect(lambda checked, u=user: self._edit_user(u))
            if not self.current_user.has_permission(Permission.USER_UPDATE):
                edit_btn.setEnabled(False)
            action_layout.addWidget(edit_btn)
            
            # 重置密码按钮
            reset_pwd_btn = QPushButton("🔑")
            reset_pwd_btn.setToolTip("重置密码")
            reset_pwd_btn.setFixedSize(28, 28)
            reset_pwd_btn.clicked.connect(lambda checked, u=user: self._reset_password(u))
            if not self.current_user.has_permission(Permission.USER_UPDATE):
                reset_pwd_btn.setEnabled(False)
            action_layout.addWidget(reset_pwd_btn)
            
            # 删除按钮
            delete_btn = QPushButton("🗑️")
            delete_btn.setToolTip("删除用户")
            delete_btn.setFixedSize(28, 28)
            delete_btn.clicked.connect(lambda checked, u=user: self._delete_user(u))
            if not self.current_user.has_permission(Permission.USER_DELETE):
                delete_btn.setEnabled(False)
            if user.username.lower() == self.current_user.username.lower():
                delete_btn.setEnabled(False)  # 不能删除自己
            action_layout.addWidget(delete_btn)
            
            action_layout.addStretch()
            self.user_table.setCellWidget(row, 6, action_widget)
        
        self.status_label.setText(f"共 {len(users)} 个用户")
    
    def _filter_users(self):
        """过滤用户列表"""
        search_text = self.search_input.text().lower()
        if not search_text:
            self._display_users(self.all_users)
            return
        
        filtered = []
        for user in self.all_users:
            if (search_text in user.username.lower() or
                search_text in user.display_name.lower() or
                search_text in (user.email or "").lower()):
                filtered.append(user)
        
        self._display_users(filtered)
    
    def _show_context_menu(self, position):
        """显示右键菜单"""
        row = self.user_table.rowAt(position.y())
        if row < 0:
            return
        
        username = self.user_table.item(row, 0).text()
        user = self.auth_manager.get_user(username)
        if not user:
            return
        
        menu = QMenu(self)
        
        # 编辑用户
        if self.current_user.has_permission(Permission.USER_UPDATE):
            edit_action = menu.addAction("✏️ 编辑用户")
            edit_action.triggered.connect(lambda: self._edit_user(user))
        
        # 切换状态
        if self.current_user.has_permission(Permission.USER_UPDATE):
            if user.is_active:
                disable_action = menu.addAction("⭕ 禁用用户")
                disable_action.triggered.connect(lambda: self._toggle_user_status(user, False))
            else:
                enable_action = menu.addAction("✅ 启用用户")
                enable_action.triggered.connect(lambda: self._toggle_user_status(user, True))
            
            if user.is_locked:
                unlock_action = menu.addAction("🔓 解锁用户")
                unlock_action.triggered.connect(lambda: self._unlock_user(user))
        
        menu.addSeparator()
        
        # 重置密码
        if self.current_user.has_permission(Permission.USER_UPDATE):
            reset_pwd_action = menu.addAction("🔑 重置密码")
            reset_pwd_action.triggered.connect(lambda: self._reset_password(user))
        
        # 删除用户
        if self.current_user.has_permission(Permission.USER_DELETE):
            if user.username.lower() != self.current_user.username.lower():
                menu.addSeparator()
                delete_action = menu.addAction("🗑️ 删除用户")
                delete_action.triggered.connect(lambda: self._delete_user(user))
        
        menu.exec(self.user_table.viewport().mapToGlobal(position))
    
    def _show_add_user_dialog(self):
        """显示添加用户对话框"""
        dialog = UserEditDialog(self.auth_manager, self.current_user, parent=self)
        if dialog.exec() == QDialog.Accepted:
            self._load_users()
            self.user_updated.emit()
    
    def _edit_user(self, user: User):
        """编辑用户"""
        dialog = UserEditDialog(self.auth_manager, self.current_user, user, parent=self)
        if dialog.exec() == QDialog.Accepted:
            self._load_users()
            self.user_updated.emit()
    
    def _delete_user(self, user: User):
        """删除用户"""
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除用户 <b>{user.username}</b> 吗？\n\n"
            "此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            success, message = self.auth_manager.delete_user(
                user.username,
                deleted_by=self.current_user
            )
            
            if success:
                QMessageBox.information(self, "成功", message)
                self._load_users()
                self.user_updated.emit()
            else:
                QMessageBox.warning(self, "错误", message)
    
    def _reset_password(self, user: User):
        """重置密码"""
        from PySide6.QtWidgets import QInputDialog
        
        new_password, ok = QInputDialog.getText(
            self,
            "重置密码",
            f"请输入用户 <b>{user.username}</b> 的新密码：",
            QLineEdit.Password
        )
        
        if ok and new_password:
            # 验证密码强度
            is_valid, msg = PasswordHasher.check_strength(new_password)
            if not is_valid:
                QMessageBox.warning(self, "密码强度不足", msg)
                return
            
            success, message = self.auth_manager.reset_password(
                user.username,
                new_password,
                self.current_user
            )
            
            if success:
                QMessageBox.information(self, "成功", f"密码已重置为: {new_password}")
            else:
                QMessageBox.warning(self, "错误", message)
    
    def _toggle_user_status(self, user: User, enable: bool):
        """切换用户状态"""
        success, message = self.auth_manager.update_user(
            user.username,
            updated_by=self.current_user,
            is_active=enable
        )
        
        if success:
            self._load_users()
            self.user_updated.emit()
        else:
            QMessageBox.warning(self, "错误", message)
    
    def _unlock_user(self, user: User):
        """解锁用户"""
        success, message = self.auth_manager.update_user(
            user.username,
            updated_by=self.current_user,
            is_locked=False
        )
        
        if success:
            QMessageBox.information(self, "成功", f"用户 {user.username} 已解锁")
            self._load_users()
            self.user_updated.emit()
        else:
            QMessageBox.warning(self, "错误", message)


class UserEditDialog(QDialog):
    """用户编辑对话框"""

    def __init__(self, auth_manager: AuthManager, current_user: User,
                 edit_user: Optional[User] = None, parent=None):
        super().__init__(parent)
        self.auth_manager = auth_manager
        self.current_user = current_user
        self.edit_user = edit_user

        self.is_new = edit_user is None
        self.setWindowTitle("添加用户" if self.is_new else "编辑用户")
        self.setFixedSize(450, 400)

        set_dialog_icon(self)
        self._setup_ui()
        if edit_user:
            self._load_user_data(edit_user)
    
    def _setup_ui(self):
        """设置UI界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(30, 30, 30, 30)
        
        # 表单
        form_layout = QFormLayout()
        form_layout.setSpacing(12)
        
        # 用户名
        self.username_input = QLineEdit()
        self.username_input.setPlaceholderText("请输入用户名")
        if not self.is_new:
            self.username_input.setEnabled(False)
        form_layout.addRow("用户名 *", self.username_input)
        
        # 密码（仅新建用户时必填）
        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("请输入密码" if self.is_new else "留空表示不修改")
        self.password_input.setEchoMode(QLineEdit.Password)
        form_layout.addRow("密码" + (" *" if self.is_new else ""), self.password_input)
        
        # 确认密码
        self.confirm_password_input = QLineEdit()
        self.confirm_password_input.setPlaceholderText("请再次输入密码")
        self.confirm_password_input.setEchoMode(QLineEdit.Password)
        form_layout.addRow("确认密码" + (" *" if self.is_new else ""), self.confirm_password_input)
        
        # 显示名称
        self.display_name_input = QLineEdit()
        self.display_name_input.setPlaceholderText("请输入显示名称")
        form_layout.addRow("显示名称", self.display_name_input)
        
        # 角色
        self.role_combo = QComboBox()
        for role in UserRole:
            self.role_combo.addItem(
                UserRole.get_display_name(role) + " - " + UserRole.get_description(role),
                role.value
            )
        form_layout.addRow("角色", self.role_combo)
        
        # 邮箱
        self.email_input = QLineEdit()
        self.email_input.setPlaceholderText("请输入邮箱地址")
        form_layout.addRow("邮箱", self.email_input)
        
        # 电话
        self.phone_input = QLineEdit()
        self.phone_input.setPlaceholderText("请输入电话号码")
        form_layout.addRow("电话", self.phone_input)
        
        # 状态（仅编辑时显示）
        if not self.is_new:
            self.status_checkbox = QCheckBox("启用账户")
            self.status_checkbox.setChecked(True)
            form_layout.addRow("状态", self.status_checkbox)
        
        layout.addLayout(form_layout)
        layout.addStretch()
        
        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        save_btn = QPushButton("保存")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                border: none;
                padding: 6px 20px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """)
        save_btn.clicked.connect(self._save_user)
        btn_layout.addWidget(save_btn)
        
        layout.addLayout(btn_layout)
    
    def _load_user_data(self, user: User):
        """加载用户数据"""
        self.username_input.setText(user.username)
        self.display_name_input.setText(user.display_name)
        self.email_input.setText(user.email)
        self.phone_input.setText(user.phone)
        
        # 设置角色
        role_index = self.role_combo.findData(user.role.value)
        if role_index >= 0:
            self.role_combo.setCurrentIndex(role_index)
        
        # 设置状态
        if hasattr(self, 'status_checkbox'):
            self.status_checkbox.setChecked(user.is_active)
    
    def _save_user(self):
        """保存用户"""
        username = self.username_input.text().strip()
        password = self.password_input.text()
        confirm_password = self.confirm_password_input.text()
        display_name = self.display_name_input.text().strip()
        email = self.email_input.text().strip()
        phone = self.phone_input.text().strip()
        role = UserRole(self.role_combo.currentData())
        
        # 验证输入
        if not username:
            QMessageBox.warning(self, "验证失败", "请输入用户名")
            return
        
        if self.is_new:
            if not password:
                QMessageBox.warning(self, "验证失败", "请输入密码")
                return
            
            if password != confirm_password:
                QMessageBox.warning(self, "验证失败", "两次输入的密码不一致")
                return
            
            # 验证密码强度
            is_valid, msg = PasswordHasher.check_strength(password)
            if not is_valid:
                QMessageBox.warning(self, "密码强度不足", msg)
                return
            
            # 创建用户
            success, message, user = self.auth_manager.create_user(
                username=username,
                password=password,
                role=role,
                display_name=display_name or username,
                email=email,
                phone=phone,
                created_by=self.current_user
            )
            
            if success:
                QMessageBox.information(self, "成功", message)
                self.accept()
            else:
                QMessageBox.warning(self, "错误", message)
        
        else:
            # 更新用户
            success, message = self.auth_manager.update_user(
                username=username,
                updated_by=self.current_user,
                display_name=display_name,
                email=email,
                phone=phone,
                role=role.value,
                is_active=self.status_checkbox.isChecked() if hasattr(self, 'status_checkbox') else True
            )
            
            if not success:
                QMessageBox.warning(self, "错误", message)
                return
            
            # 修改密码（如果提供了新密码）
            if password:
                if password != confirm_password:
                    QMessageBox.warning(self, "验证失败", "两次输入的密码不一致")
                    return
                
                is_valid, msg = PasswordHasher.check_strength(password)
                if not is_valid:
                    QMessageBox.warning(self, "密码强度不足", msg)
                    return
                
                success, message = self.auth_manager.reset_password(
                    username, password, self.current_user
                )
                
                if not success:
                    QMessageBox.warning(self, "错误", message)
                    return
            
            QMessageBox.information(self, "成功", "用户信息更新成功")
            self.accept()


# 导入QFormLayout
from PySide6.QtWidgets import QFormLayout
