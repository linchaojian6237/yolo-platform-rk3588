# -*- coding: utf-8 -*-
"""
会话管理模块
提供用户会话的创建、验证、刷新和销毁功能
"""

import json
import os
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from pathlib import Path

from .models import Session, User


class SessionManager:
    """会话管理器"""
    
    DEFAULT_SESSION_DURATION = 30  # 默认会话有效期（分钟）
    MAX_SESSION_DURATION = 480  # 最大会话有效期（8小时）
    
    def __init__(self, session_file: Optional[str] = None):
        """
        初始化会话管理器
        
        Args:
            session_file: 会话存储文件路径
        """
        if session_file is None:
            # 默认存储在项目目录的 data 文件夹中
            project_root = Path(__file__).parent.parent
            data_dir = project_root / "data"
            data_dir.mkdir(exist_ok=True)
            session_file = data_dir / "sessions.json"
        
        self.session_file = Path(session_file)
        self.sessions: Dict[str, Session] = {}  # token -> Session
        self.user_sessions: Dict[str, List[str]] = {}  # user_id -> [token1, token2, ...]
        
        self._load_sessions()
    
    def _load_sessions(self):
        """从文件加载会话"""
        if not self.session_file.exists():
            return
        
        try:
            with open(self.session_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for session_data in data.get('sessions', []):
                session = self._dict_to_session(session_data)
                if session and not session.is_expired() and session.is_valid:
                    self.sessions[session.token] = session
                    
                    # 建立用户-会话映射
                    if session.user_id not in self.user_sessions:
                        self.user_sessions[session.user_id] = []
                    self.user_sessions[session.user_id].append(session.token)
        except Exception as e:
            print(f"加载会话失败: {e}")
    
    def _save_sessions(self):
        """保存会话到文件"""
        try:
            data = {
                'sessions': [
                    self._session_to_dict(s) for s in self.sessions.values()
                ],
                'saved_at': datetime.now().isoformat()
            }
            
            with open(self.session_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存会话失败: {e}")
    
    def _session_to_dict(self, session: Session) -> dict:
        """会话对象转字典"""
        return {
            'id': session.id,
            'user_id': session.user_id,
            'token': session.token,
            'created_at': session.created_at.isoformat(),
            'expires_at': session.expires_at.isoformat(),
            'last_activity_at': session.last_activity_at.isoformat(),
            'ip_address': session.ip_address,
            'user_agent': session.user_agent,
            'is_valid': session.is_valid
        }
    
    def _dict_to_session(self, data: dict) -> Optional[Session]:
        """字典转会话对象"""
        try:
            session = Session()
            session.id = data.get('id', '')
            session.user_id = data.get('user_id', '')
            session.token = data.get('token', '')
            session.ip_address = data.get('ip_address', '')
            session.user_agent = data.get('user_agent', '')
            session.is_valid = data.get('is_valid', True)
            
            # 解析时间
            for field_name in ['created_at', 'expires_at', 'last_activity_at']:
                value = data.get(field_name)
                if value:
                    try:
                        setattr(session, field_name, datetime.fromisoformat(value))
                    except:
                        setattr(session, field_name, datetime.now())
            
            return session
        except Exception as e:
            print(f"解析会话数据失败: {e}")
            return None
    
    def create_session(
        self,
        user: User,
        ip_address: str = "",
        user_agent: str = "",
        duration_minutes: int = None
    ) -> Session:
        """
        创建新会话
        
        Args:
            user: 用户对象
            ip_address: IP地址
            user_agent: 用户代理字符串
            duration_minutes: 会话有效期（分钟）
            
        Returns:
            Session对象
        """
        if duration_minutes is None:
            duration_minutes = self.DEFAULT_SESSION_DURATION
        
        # 限制最大有效期
        duration_minutes = min(duration_minutes, self.MAX_SESSION_DURATION)
        
        session = Session()
        session.user_id = user.id
        session.ip_address = ip_address
        session.user_agent = user_agent
        session.created_at = datetime.now()
        session.expires_at = datetime.now() + timedelta(minutes=duration_minutes)
        session.last_activity_at = datetime.now()
        session.is_valid = True
        
        # 存储会话
        self.sessions[session.token] = session
        
        # 更新用户-会话映射
        if user.id not in self.user_sessions:
            self.user_sessions[user.id] = []
        self.user_sessions[user.id].append(session.token)
        
        # 保存到文件
        self._save_sessions()
        
        return session
    
    def validate_session(self, token: str) -> Optional[Session]:
        """
        验证会话是否有效
        
        Args:
            token: 会话令牌
            
        Returns:
            有效的Session对象，如果无效则返回None
        """
        session = self.sessions.get(token)
        
        if not session:
            return None
        
        if not session.is_valid:
            return None
        
        if session.is_expired():
            # 清理过期会话
            self.invalidate_session(token)
            return None
        
        # 更新最后活动时间
        session.last_activity_at = datetime.now()
        self._save_sessions()
        
        return session
    
    def invalidate_session(self, token: str) -> bool:
        """
        使会话失效（注销）
        
        Args:
            token: 会话令牌
            
        Returns:
            是否成功
        """
        session = self.sessions.get(token)
        if not session:
            return False
        
        session.invalidate()
        
        # 从用户-会话映射中移除
        if session.user_id in self.user_sessions:
            if token in self.user_sessions[session.user_id]:
                self.user_sessions[session.user_id].remove(token)
        
        # 保存到文件
        self._save_sessions()
        
        return True
    
    def invalidate_all_user_sessions(self, user_id: str) -> int:
        """
        使用户的所有会话失效
        
        Args:
            user_id: 用户ID
            
        Returns:
            失效的会话数量
        """
        tokens = self.user_sessions.get(user_id, [])
        count = 0
        
        for token in tokens[:]:
            if self.invalidate_session(token):
                count += 1
        
        # 清理用户-会话映射
        if user_id in self.user_sessions:
            del self.user_sessions[user_id]
        
        return count
    
    def refresh_session(self, token: str, duration_minutes: int = None) -> Optional[Session]:
        """
        刷新会话有效期
        
        Args:
            token: 会话令牌
            duration_minutes: 新的有效期（分钟）
            
        Returns:
            刷新后的Session对象，如果无效则返回None
        """
        if duration_minutes is None:
            duration_minutes = self.DEFAULT_SESSION_DURATION
        
        duration_minutes = min(duration_minutes, self.MAX_SESSION_DURATION)
        
        session = self.validate_session(token)
        if not session:
            return None
        
        session.refresh(duration_minutes)
        self._save_sessions()
        
        return session
    
    def get_session(self, token: str) -> Optional[Session]:
        """获取会话（不验证）"""
        return self.sessions.get(token)
    
    def get_user_sessions(self, user_id: str) -> List[Session]:
        """获取用户的所有有效会话"""
        tokens = self.user_sessions.get(user_id, [])
        sessions = []
        
        for token in tokens:
            session = self.validate_session(token)
            if session:
                sessions.append(session)
        
        return sessions
    
    def cleanup_expired_sessions(self) -> int:
        """
        清理所有过期会话
        
        Returns:
            清理的会话数量
        """
        expired_tokens = []
        
        for token, session in self.sessions.items():
            if session.is_expired() or not session.is_valid:
                expired_tokens.append(token)
        
        for token in expired_tokens:
            self.invalidate_session(token)
        
        return len(expired_tokens)
    
    def get_active_session_count(self) -> int:
        """获取当前活跃会话数量"""
        return sum(
            1 for session in self.sessions.values()
            if session.is_valid and not session.is_expired()
        )
    
    def is_user_logged_in(self, user_id: str) -> bool:
        """检查用户是否已登录（有有效会话）"""
        sessions = self.get_user_sessions(user_id)
        return len(sessions) > 0
