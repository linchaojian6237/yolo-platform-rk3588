# -*- coding: utf-8 -*-
"""
密码处理模块
提供安全的密码哈希、验证和强度检查功能
"""

import hashlib
import secrets
import re
from typing import Tuple, Optional


class PasswordHasher:
    """密码哈希处理器"""
    
    # 密码强度要求
    MIN_LENGTH = 8
    MAX_LENGTH = 128
    
    @staticmethod
    def generate_salt() -> str:
        """生成随机盐值"""
        return secrets.token_hex(32)  # 256位随机盐值
    
    @staticmethod
    def hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
        """
        对密码进行哈希处理
        
        Args:
            password: 原始密码
            salt: 盐值（可选，如果不提供则自动生成）
            
        Returns:
            Tuple[password_hash, salt]
        """
        if salt is None:
            salt = PasswordHasher.generate_salt()
        
        # 使用 PBKDF2 算法进行密钥派生
        # 迭代次数: 100,000 次（符合 OWASP 推荐标准）
        password_hash = hashlib.pbkdf2_hmac(
            'sha256',  # 哈希算法
            password.encode('utf-8'),  # 密码字节
            salt.encode('utf-8'),  # 盐值字节
            100000  # 迭代次数
        ).hex()
        
        return password_hash, salt
    
    @staticmethod
    def verify_password(password: str, password_hash: str, salt: str) -> bool:
        """
        验证密码
        
        Args:
            password: 待验证的原始密码
            password_hash: 存储的密码哈希
            salt: 存储的盐值
            
        Returns:
            密码是否匹配
        """
        try:
            computed_hash, _ = PasswordHasher.hash_password(password, salt)
            # 使用 secrets.compare_digest 防止时序攻击
            return secrets.compare_digest(computed_hash, password_hash)
        except Exception:
            return False
    
    @staticmethod
    def check_strength(password: str) -> Tuple[bool, str]:
        """
        检查密码强度
        
        Args:
            password: 待检查的密码
            
        Returns:
            Tuple[是否通过, 提示信息]
        """
        if not password:
            return False, "密码不能为空"
        
        if len(password) < PasswordHasher.MIN_LENGTH:
            return False, f"密码长度至少为 {PasswordHasher.MIN_LENGTH} 位"
        
        if len(password) > PasswordHasher.MAX_LENGTH:
            return False, f"密码长度不能超过 {PasswordHasher.MAX_LENGTH} 位"
        
        checks = {
            '小写字母': re.search(r'[a-z]', password) is not None,
            '大写字母': re.search(r'[A-Z]', password) is not None,
            '数字': re.search(r'\d', password) is not None,
            '特殊字符': re.search(r'[!@#$%^&*(),.?":{}|<>_\-=+\[\]\\;/`~]', password) is not None
        }
        
        passed_checks = sum(checks.values())
        
        if passed_checks < 3:
            missing = [k for k, v in checks.items() if not v]
            return False, f"密码必须包含以下类型中的至少3种: {', '.join(missing)}"
        
        # 检查常见弱密码
        common_passwords = [
            'password', '123456', '12345678', 'qwerty', 'abc123',
            'password123', 'admin', 'root', 'letmein', 'welcome'
        ]
        
        if password.lower() in common_passwords:
            return False, "密码过于简单，请使用更复杂的密码"
        
        # 检查连续字符
        if re.search(r'(.)\1{2,}', password):  # 连续3个相同字符
            return False, "密码不能包含连续重复的字符"
        
        if re.search(r'(012|123|234|345|456|567|678|789|890|abc|bcd|cde|def|efg|fgh|ghi|hij|ijk|jkl|klm|lmn|mno|nop|opq|pqr|qrs|rst|stu|tuv|uvw|vwx|wxy|xyz)', password.lower()):
            return False, "密码不能包含连续序列（如123、abc）"
        
        return True, "密码强度符合要求"
    
    @staticmethod
    def get_strength_level(password: str) -> int:
        """
        获取密码强度等级（0-4）
        
        Returns:
            0: 非常弱
            1: 弱
            2: 中等
            3: 强
            4: 非常强
        """
        if not password:
            return 0
        
        score = 0
        
        # 长度评分
        if len(password) >= 8:
            score += 1
        if len(password) >= 12:
            score += 1
        
        # 复杂度评分
        has_lower = re.search(r'[a-z]', password) is not None
        has_upper = re.search(r'[A-Z]', password) is not None
        has_digit = re.search(r'\d', password) is not None
        has_special = re.search(r'[!@#$%^&*(),.?":{}|<>_\-=+\[\]\\;/`~]', password) is not None
        
        complexity = sum([has_lower, has_upper, has_digit, has_special])
        
        if complexity >= 2:
            score += 1
        if complexity >= 3:
            score += 1
        
        # 额外加分
        if len(password) >= 16 and complexity >= 4:
            score += 1
        
        return min(score, 4)
    
    @staticmethod
    def get_strength_text(level: int) -> str:
        """获取密码强度文本描述"""
        levels = {
            0: "非常弱",
            1: "弱",
            2: "中等",
            3: "强",
            4: "非常强"
        }
        return levels.get(level, "未知")
    
    @staticmethod
    def get_strength_color(level: int) -> str:
        """获取密码强度对应的颜色"""
        colors = {
            0: "#f44336",  # 红色
            1: "#ff9800",  # 橙色
            2: "#ffc107",  # 黄色
            3: "#4caf50",  # 绿色
            4: "#2196f3"   # 蓝色
        }
        return colors.get(level, "#9e9e9e")


class PasswordPolicy:
    """密码策略管理"""
    
    def __init__(self):
        self.min_length = 8
        self.max_length = 128
        self.require_uppercase = True
        self.require_lowercase = True
        self.require_digits = True
        self.require_special = False
        self.max_age_days = 90  # 密码最大有效期（天）
        self.history_count = 5  # 记住最近5个密码，防止重复使用
        self.max_login_attempts = 5  # 最大登录失败次数
        self.lockout_duration_minutes = 30  # 锁定时间（分钟）
    
    def validate(self, password: str) -> Tuple[bool, str]:
        """验证密码是否符合策略"""
        return PasswordHasher.check_strength(password)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'min_length': self.min_length,
            'max_length': self.max_length,
            'require_uppercase': self.require_uppercase,
            'require_lowercase': self.require_lowercase,
            'require_digits': self.require_digits,
            'require_special': self.require_special,
            'max_age_days': self.max_age_days,
            'history_count': self.history_count,
            'max_login_attempts': self.max_login_attempts,
            'lockout_duration_minutes': self.lockout_duration_minutes
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'PasswordPolicy':
        """从字典创建策略对象"""
        policy = cls()
        for key, value in data.items():
            if hasattr(policy, key):
                setattr(policy, key, value)
        return policy
