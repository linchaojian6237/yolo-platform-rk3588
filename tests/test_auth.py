# -*- coding: utf-8 -*-
"""
用户认证模块测试
包含单元测试和集成测试
"""

import unittest
import os
import tempfile
import shutil
from datetime import datetime, timedelta

# 添加项目根目录到路径
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auth.models import User, UserRole, Permission, Session
from auth.password import PasswordHasher, PasswordPolicy
from auth.session import SessionManager
from auth.manager import AuthManager


class TestPasswordHasher(unittest.TestCase):
    """密码哈希测试"""
    
    def test_hash_password(self):
        """测试密码哈希"""
        password = "TestPassword123!"
        password_hash, salt = PasswordHasher.hash_password(password)
        
        self.assertIsNotNone(password_hash)
        self.assertIsNotNone(salt)
        self.assertEqual(len(salt), 64)  # 32字节 = 64十六进制字符
    
    def test_verify_password(self):
        """测试密码验证"""
        password = "TestPassword123!"
        password_hash, salt = PasswordHasher.hash_password(password)
        
        # 正确密码
        self.assertTrue(PasswordHasher.verify_password(password, password_hash, salt))
        
        # 错误密码
        self.assertFalse(PasswordHasher.verify_password("WrongPassword", password_hash, salt))
    
    def test_password_strength(self):
        """测试密码强度检查"""
        # 弱密码
        is_valid, msg = PasswordHasher.check_strength("123")
        self.assertFalse(is_valid)
        
        # 中等密码
        is_valid, msg = PasswordHasher.check_strength("Password123")
        self.assertTrue(is_valid)
        
        # 强密码
        is_valid, msg = PasswordHasher.check_strength("MyStr0ng!Pass")
        self.assertTrue(is_valid)
    
    def test_strength_level(self):
        """测试密码强度等级"""
        self.assertEqual(PasswordHasher.get_strength_level("123"), 0)
        self.assertEqual(PasswordHasher.get_strength_level("password"), 1)
        self.assertEqual(PasswordHasher.get_strength_level("Password123"), 2)
        self.assertEqual(PasswordHasher.get_strength_level("MyStr0ng!Pass"), 3)
        self.assertEqual(PasswordHasher.get_strength_level("V3ryStr0ng!P@ssw0rd"), 4)


class TestUserModel(unittest.TestCase):
    """用户模型测试"""
    
    def test_user_creation(self):
        """测试用户创建"""
        user = User(
            username="testuser",
            display_name="Test User",
            role=UserRole.OPERATOR,
            email="test@example.com"
        )
        
        self.assertEqual(user.username, "testuser")
        self.assertEqual(user.display_name, "Test User")
        self.assertEqual(user.role, UserRole.OPERATOR)
        self.assertTrue(user.is_active)
        self.assertFalse(user.is_locked)
    
    def test_user_permissions(self):
        """测试用户权限"""
        admin = User(role=UserRole.ADMIN)
        operator = User(role=UserRole.OPERATOR)
        viewer = User(role=UserRole.VIEWER)
        
        # 管理员拥有所有权限
        self.assertTrue(admin.has_permission(Permission.USER_CREATE))
        self.assertTrue(admin.has_permission(Permission.SYSTEM_CONFIG))
        
        # 操作员权限
        self.assertTrue(operator.has_permission(Permission.TRAINING_CREATE))
        self.assertFalse(operator.has_permission(Permission.USER_CREATE))
        
        # 查看者权限
        self.assertTrue(viewer.has_permission(Permission.TRAINING_READ))
        self.assertFalse(viewer.has_permission(Permission.TRAINING_CREATE))
    
    def test_user_serialization(self):
        """测试用户序列化"""
        user = User(
            username="testuser",
            display_name="Test User",
            role=UserRole.OPERATOR
        )
        
        # 转换为字典
        user_dict = user.to_dict()
        self.assertEqual(user_dict['username'], "testuser")
        self.assertEqual(user_dict['role'], "operator")
        
        # 从字典恢复
        restored_user = User.from_dict(user_dict)
        self.assertEqual(restored_user.username, user.username)
        self.assertEqual(restored_user.role, user.role)
    
    def test_login_failure_tracking(self):
        """测试登录失败跟踪"""
        user = User()
        
        self.assertEqual(user.login_fail_count, 0)
        
        # 记录失败
        for _ in range(4):
            user.record_login_failure()
        
        self.assertEqual(user.login_fail_count, 4)
        self.assertFalse(user.is_locked)
        
        # 第5次失败锁定账户
        user.record_login_failure()
        self.assertTrue(user.is_locked)
        
        # 解锁
        user.unlock()
        self.assertFalse(user.is_locked)
        self.assertEqual(user.login_fail_count, 0)


class TestSessionManager(unittest.TestCase):
    """会话管理器测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.session_manager = SessionManager(session_file=os.path.join(self.temp_dir, "sessions.json"))
        self.test_user = User(username="testuser", id="test-id-123")
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir)
    
    def test_create_session(self):
        """测试创建会话"""
        session = self.session_manager.create_session(
            user=self.test_user,
            ip_address="127.0.0.1"
        )
        
        self.assertIsNotNone(session)
        self.assertEqual(session.user_id, self.test_user.id)
        self.assertTrue(session.is_valid)
        self.assertFalse(session.is_expired())
    
    def test_validate_session(self):
        """测试验证会话"""
        session = self.session_manager.create_session(
            user=self.test_user,
            ip_address="127.0.0.1"
        )
        
        # 有效会话
        validated = self.session_manager.validate_session(session.token)
        self.assertIsNotNone(validated)
        
        # 无效token
        invalid = self.session_manager.validate_session("invalid-token")
        self.assertIsNone(invalid)
    
    def test_invalidate_session(self):
        """测试使会话失效"""
        session = self.session_manager.create_session(
            user=self.test_user,
            ip_address="127.0.0.1"
        )
        
        # 使会话失效
        result = self.session_manager.invalidate_session(session.token)
        self.assertTrue(result)
        
        # 验证已失效
        validated = self.session_manager.validate_session(session.token)
        self.assertIsNone(validated)
    
    def test_session_expiration(self):
        """测试会话过期"""
        # 创建1秒有效期的会话
        session = self.session_manager.create_session(
            user=self.test_user,
            ip_address="127.0.0.1",
            duration_minutes=1/60  # 1秒
        )
        
        # 立即验证应该有效
        self.assertFalse(session.is_expired())
        
        # 手动设置过期时间
        session.expires_at = datetime.now() - timedelta(seconds=1)
        
        # 现在应该过期
        self.assertTrue(session.is_expired())


class TestAuthManager(unittest.TestCase):
    """认证管理器测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.auth_manager = AuthManager(data_dir=self.temp_dir)
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir)
    
    def test_create_user(self):
        """测试创建用户"""
        success, message, user = self.auth_manager.create_user(
            username="newuser",
            password="TestPass123!",
            role=UserRole.OPERATOR,
            display_name="New User"
        )
        
        self.assertTrue(success)
        self.assertIsNotNone(user)
        self.assertEqual(user.username, "newuser")
    
    def test_create_duplicate_user(self):
        """测试创建重复用户"""
        self.auth_manager.create_user(
            username="duplicate",
            password="TestPass123!"
        )
        
        success, message, user = self.auth_manager.create_user(
            username="duplicate",
            password="TestPass123!"
        )
        
        self.assertFalse(success)
        self.assertIn("已存在", message)
    
    def test_login_success(self):
        """测试登录成功"""
        # 创建测试用户
        self.auth_manager.create_user(
            username="logintest",
            password="TestPass123!"
        )
        
        # 登录
        success, message, user, token = self.auth_manager.login(
            username="logintest",
            password="TestPass123!"
        )
        
        self.assertTrue(success)
        self.assertIsNotNone(user)
        self.assertIsNotNone(token)
        self.assertEqual(message, "登录成功")
    
    def test_login_failure(self):
        """测试登录失败"""
        # 创建测试用户
        self.auth_manager.create_user(
            username="failtest",
            password="TestPass123!"
        )
        
        # 错误密码
        success, message, user, token = self.auth_manager.login(
            username="failtest",
            password="WrongPassword"
        )
        
        self.assertFalse(success)
        self.assertIsNone(user)
        self.assertIsNone(token)
    
    def test_login_locked_account(self):
        """测试锁定账户登录"""
        # 创建测试用户
        self.auth_manager.create_user(
            username="locked",
            password="TestPass123!"
        )
        
        # 连续失败5次
        for _ in range(5):
            self.auth_manager.login("locked", "WrongPassword")
        
        # 账户应该被锁定
        success, message, user, token = self.auth_manager.login(
            username="locked",
            password="TestPass123!"
        )
        
        self.assertFalse(success)
        self.assertIn("锁定", message)
    
    def test_change_password(self):
        """测试修改密码"""
        # 创建测试用户
        self.auth_manager.create_user(
            username="pwdtest",
            password="OldPass123!"
        )
        
        # 修改密码
        success, message = self.auth_manager.change_password(
            username="pwdtest",
            old_password="OldPass123!",
            new_password="NewPass123!"
        )
        
        self.assertTrue(success)
        
        # 使用新密码登录
        success, message, user, token = self.auth_manager.login(
            username="pwdtest",
            password="NewPass123!"
        )
        
        self.assertTrue(success)
    
    def test_logout(self):
        """测试注销"""
        # 创建用户并登录
        self.auth_manager.create_user(
            username="logouttest",
            password="TestPass123!"
        )
        
        success, message, user, token = self.auth_manager.login(
            username="logouttest",
            password="TestPass123!"
        )
        
        # 注销
        result = self.auth_manager.logout(token)
        self.assertTrue(result)
        
        # 验证会话已失效
        validated_user = self.auth_manager.validate_session(token)
        self.assertIsNone(validated_user)
    
    def test_delete_user(self):
        """测试删除用户"""
        # 创建测试用户
        self.auth_manager.create_user(
            username="deletetest",
            password="TestPass123!"
        )
        
        # 删除用户
        success, message = self.auth_manager.delete_user("deletetest")
        
        self.assertTrue(success)
        
        # 验证用户已删除
        user = self.auth_manager.get_user("deletetest")
        self.assertIsNone(user)


class TestIntegration(unittest.TestCase):
    """集成测试"""
    
    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.auth_manager = AuthManager(data_dir=self.temp_dir)
    
    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir)
    
    def test_full_user_lifecycle(self):
        """测试完整用户生命周期"""
        # 1. 创建用户
        success, message, user = self.auth_manager.create_user(
            username="lifecycle",
            password="TestPass123!",
            role=UserRole.OPERATOR,
            display_name="Lifecycle Test"
        )
        self.assertTrue(success)
        
        # 2. 登录
        success, message, user, token = self.auth_manager.login(
            username="lifecycle",
            password="TestPass123!"
        )
        self.assertTrue(success)
        self.assertIsNotNone(token)
        
        # 3. 验证会话
        validated_user = self.auth_manager.validate_session(token)
        self.assertIsNotNone(validated_user)
        
        # 4. 更新用户信息
        success, message = self.auth_manager.update_user(
            username="lifecycle",
            display_name="Updated Name"
        )
        self.assertTrue(success)
        
        # 5. 修改密码
        success, message = self.auth_manager.change_password(
            username="lifecycle",
            old_password="TestPass123!",
            new_password="NewPass123!"
        )
        self.assertTrue(success)
        
        # 6. 使用新密码登录
        success, message, user, new_token = self.auth_manager.login(
            username="lifecycle",
            password="NewPass123!"
        )
        self.assertTrue(success)
        
        # 7. 注销
        result = self.auth_manager.logout(new_token)
        self.assertTrue(result)
        
        # 8. 删除用户
        success, message = self.auth_manager.delete_user("lifecycle")
        self.assertTrue(success)


if __name__ == '__main__':
    # 运行测试
    unittest.main(verbosity=2)
