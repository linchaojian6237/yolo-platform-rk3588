# -*- coding: utf-8 -*-
"""
用户认证数据模型
定义用户、角色、权限等核心数据结构
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Set
from datetime import datetime
import uuid
import json


class UserRole(Enum):
    """用户角色枚举"""
    ADMIN = "admin"           # 系统管理员
    MANAGER = "manager"       # 项目经理
    OPERATOR = "operator"     # 操作员
    VIEWER = "viewer"         # 只读用户
    
    @classmethod
    def get_display_name(cls, role: 'UserRole') -> str:
        """获取角色显示名称"""
        display_names = {
            cls.ADMIN: "系统管理员",
            cls.MANAGER: "项目经理", 
            cls.OPERATOR: "操作员",
            cls.VIEWER: "只读用户"
        }
        return display_names.get(role, "未知角色")
    
    @classmethod
    def get_description(cls, role: 'UserRole') -> str:
        """获取角色描述"""
        descriptions = {
            cls.ADMIN: "拥有系统所有权限，包括用户管理",
            cls.MANAGER: "可以管理项目和数据集，分配任务",
            cls.OPERATOR: "可以执行训练、推理等操作",
            cls.VIEWER: "只能查看数据和结果，不能修改"
        }
        return descriptions.get(role, "")


class Permission(Enum):
    """权限枚举"""
    # 用户管理权限
    USER_CREATE = "user:create"
    USER_READ = "user:read"
    USER_UPDATE = "user:update"
    USER_DELETE = "user:delete"
    
    # 数据集权限
    DATASET_CREATE = "dataset:create"
    DATASET_READ = "dataset:read"
    DATASET_UPDATE = "dataset:update"
    DATASET_DELETE = "dataset:delete"
    
    # 训练权限
    TRAINING_CREATE = "training:create"
    TRAINING_READ = "training:read"
    TRAINING_UPDATE = "training:update"
    TRAINING_DELETE = "training:delete"
    
    # 模型权限
    MODEL_CREATE = "model:create"
    MODEL_READ = "model:read"
    MODEL_UPDATE = "model:update"
    MODEL_DELETE = "model:delete"
    
    # 推理权限
    INFERENCE_CREATE = "inference:create"
    INFERENCE_READ = "inference:read"
    
    # 系统权限
    SYSTEM_CONFIG = "system:config"
    SYSTEM_LOGS = "system:logs"
    SYSTEM_BACKUP = "system:backup"


# 角色权限映射
ROLE_PERMISSIONS: Dict[UserRole, List[Permission]] = {
    UserRole.ADMIN: list(Permission),  # 管理员拥有所有权限
    
    UserRole.MANAGER: [
        Permission.USER_READ,
        Permission.DATASET_CREATE, Permission.DATASET_READ, 
        Permission.DATASET_UPDATE, Permission.DATASET_DELETE,
        Permission.TRAINING_CREATE, Permission.TRAINING_READ,
        Permission.TRAINING_UPDATE, Permission.TRAINING_DELETE,
        Permission.MODEL_CREATE, Permission.MODEL_READ,
        Permission.MODEL_UPDATE, Permission.MODEL_DELETE,
        Permission.INFERENCE_CREATE, Permission.INFERENCE_READ,
        Permission.SYSTEM_LOGS
    ],
    
    UserRole.OPERATOR: [
        Permission.DATASET_READ,
        Permission.TRAINING_CREATE, Permission.TRAINING_READ,
        Permission.MODEL_READ,
        Permission.INFERENCE_CREATE, Permission.INFERENCE_READ
    ],
    
    UserRole.VIEWER: [
        Permission.DATASET_READ,
        Permission.TRAINING_READ,
        Permission.MODEL_READ,
        Permission.INFERENCE_READ
    ]
}


@dataclass
class User:
    """用户数据类"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    username: str = ""
    password_hash: str = ""
    salt: str = ""
    email: str = ""
    phone: str = ""
    display_name: str = ""
    role: UserRole = UserRole.OPERATOR
    is_active: bool = True
    is_locked: bool = False
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    last_login_at: Optional[datetime] = None
    last_login_ip: str = ""
    login_fail_count: int = 0
    password_changed_at: datetime = field(default_factory=datetime.now)
    avatar: str = ""  # 头像路径
    preferences: Dict = field(default_factory=dict)  # 用户偏好设置
    
    def to_dict(self) -> Dict:
        """转换为字典（不包含敏感信息）"""
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'phone': self.phone,
            'display_name': self.display_name,
            'role': self.role.value,
            'is_active': self.is_active,
            'is_locked': self.is_locked,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'last_login_at': self.last_login_at.isoformat() if self.last_login_at else None,
            'last_login_ip': self.last_login_ip,
            'avatar': self.avatar,
            'preferences': self.preferences
        }
    
    def to_secure_dict(self) -> Dict:
        """转换为完整字典（包含敏感信息，用于存储）"""
        data = self.to_dict()
        data['password_hash'] = self.password_hash
        data['salt'] = self.salt
        data['login_fail_count'] = self.login_fail_count
        data['password_changed_at'] = self.password_changed_at.isoformat() if self.password_changed_at else None
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'User':
        """从字典创建用户对象"""
        user = cls()
        user.id = data.get('id', str(uuid.uuid4()))
        user.username = data.get('username', '')
        user.password_hash = data.get('password_hash', '')
        user.salt = data.get('salt', '')
        user.email = data.get('email', '')
        user.phone = data.get('phone', '')
        user.display_name = data.get('display_name', '')
        user.role = UserRole(data.get('role', 'operator'))
        user.is_active = data.get('is_active', True)
        user.is_locked = data.get('is_locked', False)
        user.avatar = data.get('avatar', '')
        user.preferences = data.get('preferences', {})
        user.login_fail_count = data.get('login_fail_count', 0)
        
        # 解析日期时间
        for field_name in ['created_at', 'updated_at', 'last_login_at', 'password_changed_at']:
            value = data.get(field_name)
            if value:
                try:
                    setattr(user, field_name, datetime.fromisoformat(value))
                except:
                    setattr(user, field_name, datetime.now())
        
        user.last_login_ip = data.get('last_login_ip', '')
        return user
    
    def has_permission(self, permission: Permission) -> bool:
        """检查用户是否有指定权限"""
        if not self.is_active or self.is_locked:
            return False
        return permission in ROLE_PERMISSIONS.get(self.role, [])
    
    def has_any_permission(self, permissions: List[Permission]) -> bool:
        """检查用户是否有任一指定权限"""
        return any(self.has_permission(p) for p in permissions)
    
    def has_all_permissions(self, permissions: List[Permission]) -> bool:
        """检查用户是否有所有指定权限"""
        return all(self.has_permission(p) for p in permissions)
    
    def get_permissions(self) -> List[Permission]:
        """获取用户所有权限"""
        if not self.is_active or self.is_locked:
            return []
        return ROLE_PERMISSIONS.get(self.role, [])
    
    def update_login_info(self, ip: str):
        """更新登录信息"""
        self.last_login_at = datetime.now()
        self.last_login_ip = ip
        self.login_fail_count = 0
    
    def record_login_failure(self):
        """记录登录失败"""
        self.login_fail_count += 1
        # 连续失败5次锁定账户
        if self.login_fail_count >= 5:
            self.is_locked = True
    
    def unlock(self):
        """解锁账户"""
        self.is_locked = False
        self.login_fail_count = 0
    
    def change_password(self, new_password_hash: str, new_salt: str):
        """修改密码"""
        self.password_hash = new_password_hash
        self.salt = new_salt
        self.password_changed_at = datetime.now()
        self.updated_at = datetime.now()


@dataclass
class LoginAttempt:
    """登录尝试记录"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    username: str = ""
    ip_address: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    success: bool = False
    failure_reason: str = ""
    user_agent: str = ""


@dataclass
class Session:
    """用户会话"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    token: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: datetime = field(default_factory=datetime.now)
    last_activity_at: datetime = field(default_factory=datetime.now)
    ip_address: str = ""
    user_agent: str = ""
    is_valid: bool = True
    
    def is_expired(self) -> bool:
        """检查会话是否过期"""
        return datetime.now() > self.expires_at
    
    def refresh(self, duration_minutes: int = 30):
        """刷新会话有效期"""
        self.last_activity_at = datetime.now()
        self.expires_at = datetime.now() + __import__('datetime').timedelta(minutes=duration_minutes)
    
    def invalidate(self):
        """使会话失效"""
        self.is_valid = False
