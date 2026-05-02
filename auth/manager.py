# -*- coding: utf-8 -*-
"""
认证管理器
提供用户认证的核心功能，包括用户管理、登录验证等
"""

import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Tuple
from pathlib import Path

from .models import User, UserRole, Permission, LoginAttempt
from .password import PasswordHasher, PasswordPolicy
from .session import SessionManager


class AuthManager:
    """认证管理器"""
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化认证管理器
        
        Args:
            data_dir: 数据存储目录
        """
        if data_dir is None:
            project_root = Path(__file__).parent.parent
            data_dir = project_root / "data"
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # 用户数据文件
        self.users_file = self.data_dir / "users.json"
        # 登录日志文件
        self.login_logs_file = self.data_dir / "login_logs.json"
        
        # 初始化组件
        self.password_hasher = PasswordHasher()
        self.password_policy = PasswordPolicy()
        self.session_manager = SessionManager()
        
        # 加载用户数据
        self.users: Dict[str, User] = {}  # username -> User
        self.users_by_id: Dict[str, User] = {}  # id -> User
        self._load_users()
        
        # 创建默认管理员账户
        self._create_default_admin()
    
    def _load_users(self):
        """从文件加载用户数据"""
        if not self.users_file.exists():
            return
        
        try:
            with open(self.users_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for user_data in data.get('users', []):
                user = User.from_dict(user_data)
                self.users[user.username.lower()] = user
                self.users_by_id[user.id] = user
        except Exception as e:
            print(f"加载用户数据失败: {e}")
    
    def _save_users(self):
        """保存用户数据到文件"""
        try:
            data = {
                'users': [
                    user.to_secure_dict() for user in self.users.values()
                ],
                'saved_at': datetime.now().isoformat()
            }
            
            with open(self.users_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存用户数据失败: {e}")
    
    def _create_default_admin(self):
        """创建默认管理员账户"""
        if 'admin' not in self.users:
            password_hash, salt = self.password_hasher.hash_password('admin123')
            admin = User(
                username='admin',
                password_hash=password_hash,
                salt=salt,
                display_name='系统管理员',
                role=UserRole.ADMIN,
                email='admin@yolo26.com',
                is_active=True
            )
            self.users['admin'] = admin
            self.users_by_id[admin.id] = admin
            self._save_users()
            print("已创建默认管理员账户: admin / admin123")
    
    # ==================== 用户管理 CRUD ====================
    
    def create_user(
        self,
        username: str,
        password: str,
        role: UserRole = UserRole.OPERATOR,
        display_name: str = "",
        email: str = "",
        phone: str = "",
        created_by: Optional[User] = None
    ) -> Tuple[bool, str, Optional[User]]:
        """
        创建新用户
        
        Args:
            username: 用户名
            password: 密码
            role: 用户角色
            display_name: 显示名称
            email: 邮箱
            phone: 电话
            created_by: 创建者
            
        Returns:
            Tuple[是否成功, 消息, User对象]
        """
        # 验证权限
        if created_by and not created_by.has_permission(Permission.USER_CREATE):
            return False, "没有创建用户的权限", None
        
        # 验证用户名
        if not username or len(username) < 3:
            return False, "用户名至少3个字符", None
        
        if not re.match(r'^[a-zA-Z0-9_]+$', username):
            return False, "用户名只能包含字母、数字和下划线", None
        
        # 检查用户名是否已存在
        if username.lower() in self.users:
            return False, "用户名已存在", None
        
        # 验证密码强度
        is_valid, message = self.password_policy.validate(password)
        if not is_valid:
            return False, message, None
        
        # 创建用户
        password_hash, salt = self.password_hasher.hash_password(password)
        
        user = User(
            username=username,
            password_hash=password_hash,
            salt=salt,
            display_name=display_name or username,
            role=role,
            email=email,
            phone=phone,
            is_active=True
        )
        
        # 保存用户
        self.users[username.lower()] = user
        self.users_by_id[user.id] = user
        self._save_users()
        
        return True, "用户创建成功", user
    
    def get_user(self, username: str) -> Optional[User]:
        """根据用户名获取用户"""
        return self.users.get(username.lower())
    
    def get_user_by_id(self, user_id: str) -> Optional[User]:
        """根据ID获取用户"""
        return self.users_by_id.get(user_id)
    
    def get_all_users(self) -> List[User]:
        """获取所有用户"""
        return list(self.users.values())
    
    def update_user(
        self,
        username: str,
        updated_by: Optional[User] = None,
        **kwargs
    ) -> Tuple[bool, str]:
        """
        更新用户信息
        
        Args:
            username: 用户名
            updated_by: 更新者
            **kwargs: 要更新的字段
            
        Returns:
            Tuple[是否成功, 消息]
        """
        user = self.get_user(username)
        if not user:
            return False, "用户不存在"
        
        # 验证权限
        if updated_by:
            # 用户可以更新自己的信息，但需要特定权限才能更新其他用户
            if updated_by.username.lower() != username.lower():
                if not updated_by.has_permission(Permission.USER_UPDATE):
                    return False, "没有更新其他用户的权限"
        
        # 更新字段
        allowed_fields = ['display_name', 'email', 'phone', 'avatar', 'preferences']
        
        for field, value in kwargs.items():
            if field in allowed_fields and hasattr(user, field):
                setattr(user, field, value)
        
        # 只有管理员可以更新角色和状态
        if updated_by and updated_by.has_permission(Permission.USER_UPDATE):
            if 'role' in kwargs:
                try:
                    user.role = UserRole(kwargs['role'])
                except ValueError:
                    return False, "无效的角色"
            
            if 'is_active' in kwargs:
                user.is_active = bool(kwargs['is_active'])
            
            if 'is_locked' in kwargs:
                if kwargs['is_locked']:
                    user.is_locked = True
                else:
                    user.unlock()
        
        user.updated_at = datetime.now()
        self._save_users()
        
        return True, "用户信息更新成功"
    
    def delete_user(self, username: str, deleted_by: Optional[User] = None) -> Tuple[bool, str]:
        """
        删除用户
        
        Args:
            username: 用户名
            deleted_by: 删除者
            
        Returns:
            Tuple[是否成功, 消息]
        """
        # 验证权限
        if deleted_by and not deleted_by.has_permission(Permission.USER_DELETE):
            return False, "没有删除用户的权限"
        
        user = self.get_user(username)
        if not user:
            return False, "用户不存在"
        
        # 不能删除自己
        if deleted_by and deleted_by.username.lower() == username.lower():
            return False, "不能删除自己的账户"
        
        # 使该用户的所有会话失效
        self.session_manager.invalidate_all_user_sessions(user.id)
        
        # 删除用户
        del self.users[username.lower()]
        del self.users_by_id[user.id]
        self._save_users()
        
        return True, "用户删除成功"
    
    def change_password(
        self,
        username: str,
        old_password: str,
        new_password: str,
        changed_by: Optional[User] = None
    ) -> Tuple[bool, str]:
        """
        修改密码
        
        Args:
            username: 用户名
            old_password: 旧密码
            new_password: 新密码
            changed_by: 修改者（如果是管理员修改他人密码）
            
        Returns:
            Tuple[是否成功, 消息]
        """
        user = self.get_user(username)
        if not user:
            return False, "用户不存在"
        
        # 验证权限
        if changed_by:
            # 管理员可以修改任何用户密码
            if changed_by.username.lower() != username.lower():
                if not changed_by.has_permission(Permission.USER_UPDATE):
                    return False, "没有修改其他用户密码的权限"
            else:
                # 修改自己的密码需要验证旧密码
                if not self.password_hasher.verify_password(old_password, user.password_hash, user.salt):
                    return False, "旧密码错误"
        else:
            # 没有修改者信息，需要验证旧密码
            if not self.password_hasher.verify_password(old_password, user.password_hash, user.salt):
                return False, "旧密码错误"
        
        # 验证新密码强度
        is_valid, message = self.password_policy.validate(new_password)
        if not is_valid:
            return False, message
        
        # 修改密码
        password_hash, salt = self.password_hasher.hash_password(new_password)
        user.change_password(password_hash, salt)
        self._save_users()
        
        # 使该用户的所有其他会话失效（强制重新登录）
        if changed_by and changed_by.username.lower() == username.lower():
            # 自己修改密码，保留当前会话
            pass
        else:
            # 管理员修改他人密码，使所有会话失效
            self.session_manager.invalidate_all_user_sessions(user.id)
        
        return True, "密码修改成功"
    
    def reset_password(self, username: str, new_password: str, reset_by: User) -> Tuple[bool, str]:
        """
        重置密码（管理员功能）
        
        Args:
            username: 用户名
            new_password: 新密码
            reset_by: 重置者（必须是管理员）
            
        Returns:
            Tuple[是否成功, 消息]
        """
        if not reset_by.has_permission(Permission.USER_UPDATE):
            return False, "没有重置密码的权限"
        
        return self.change_password(username, "", new_password, reset_by)
    
    # ==================== 登录认证 ====================
    
    def login(
        self,
        username: str,
        password: str,
        ip_address: str = "",
        user_agent: str = ""
    ) -> Tuple[bool, str, Optional[User], Optional[str]]:
        """
        用户登录
        
        Args:
            username: 用户名
            password: 密码
            ip_address: IP地址
            user_agent: 用户代理
            
        Returns:
            Tuple[是否成功, 消息, User对象, 会话Token]
        """
        user = self.get_user(username)
        
        # 记录登录尝试
        login_attempt = LoginAttempt(
            username=username,
            ip_address=ip_address,
            user_agent=user_agent
        )
        
        # 验证用户存在
        if not user:
            login_attempt.failure_reason = "用户不存在"
            self._record_login_attempt(login_attempt)
            return False, "用户名或密码错误", None, None
        
        # 验证账户状态
        if not user.is_active:
            login_attempt.failure_reason = "账户已禁用"
            self._record_login_attempt(login_attempt)
            return False, "账户已禁用，请联系管理员", None, None
        
        if user.is_locked:
            login_attempt.failure_reason = "账户已锁定"
            self._record_login_attempt(login_attempt)
            return False, "账户已锁定，请联系管理员解锁", None, None
        
        # 验证密码
        if not self.password_hasher.verify_password(password, user.password_hash, user.salt):
            user.record_login_failure()
            self._save_users()
            
            login_attempt.failure_reason = "密码错误"
            self._record_login_attempt(login_attempt)
            
            if user.is_locked:
                return False, "密码错误次数过多，账户已锁定", None, None
            
            remaining = 5 - user.login_fail_count
            return False, f"密码错误，还剩 {remaining} 次机会", None, None
        
        # 登录成功
        user.update_login_info(ip_address)
        self._save_users()
        
        # 创建会话
        session = self.session_manager.create_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent
        )
        
        login_attempt.success = True
        self._record_login_attempt(login_attempt)
        
        return True, "登录成功", user, session.token
    
    def logout(self, token: str) -> bool:
        """
        用户注销
        
        Args:
            token: 会话令牌
            
        Returns:
            是否成功
        """
        return self.session_manager.invalidate_session(token)
    
    def validate_session(self, token: str) -> Optional[User]:
        """
        验证会话并返回用户
        
        Args:
            token: 会话令牌
            
        Returns:
            有效则返回User对象，否则返回None
        """
        session = self.session_manager.validate_session(token)
        if not session:
            return None
        
        return self.get_user_by_id(session.user_id)
    
    def _record_login_attempt(self, attempt: LoginAttempt):
        """记录登录尝试"""
        try:
            logs = []
            if self.login_logs_file.exists():
                with open(self.login_logs_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    logs = data.get('attempts', [])
            
            # 只保留最近1000条记录
            logs = logs[-999:]
            
            logs.append({
                'id': attempt.id,
                'username': attempt.username,
                'ip_address': attempt.ip_address,
                'timestamp': attempt.timestamp.isoformat(),
                'success': attempt.success,
                'failure_reason': attempt.failure_reason,
                'user_agent': attempt.user_agent
            })
            
            with open(self.login_logs_file, 'w', encoding='utf-8') as f:
                json.dump({'attempts': logs}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"记录登录日志失败: {e}")
    
    # ==================== 权限检查 ====================
    
    def check_permission(self, user: User, permission: Permission) -> bool:
        """检查用户是否有指定权限"""
        return user.has_permission(permission)
    
    def get_user_permissions(self, user: User) -> List[Permission]:
        """获取用户所有权限"""
        return user.get_permissions()


# 导入正则表达式模块
import re
