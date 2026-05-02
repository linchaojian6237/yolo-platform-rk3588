# -*- coding: utf-8 -*-
"""
活动日志管理器
记录和存储用户操作活动
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
from core.logger import Logger


class ActivityLogger:
    """
    活动日志管理器
    记录用户操作，支持持久化存储和查询
    """
    
    _instance = None
    
    def __new__(cls, log_file: str = "logs/activities.json"):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, log_file: str = "logs/activities.json"):
        if self._initialized:
            return
            
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.logger = Logger()
        self.activities: List[Dict] = []
        self._load_activities()
        
        self._initialized = True
    
    def log_activity(self, action: str, details: str, user: str = "system") -> Dict:
        """
        记录活动
        
        Args:
            action: 操作类型（如：创建数据集、开始训练等）
            details: 操作详情
            user: 用户标识
            
        Returns:
            活动记录字典
        """
        activity = {
            "id": self._generate_id(),
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "details": details,
            "user": user,
        }
        
        self.activities.append(activity)
        self._save_activities()
        
        self.logger.debug(f"记录活动: {action} - {details}")
        
        return activity
    
    def get_recent_activities(self, limit: int = 10) -> List[Dict]:
        """
        获取最近的活动记录
        
        Args:
            limit: 返回记录数量限制
            
        Returns:
            活动记录列表，按时间倒序排列
        """
        # 按时间戳倒序排序
        sorted_activities = sorted(
            self.activities,
            key=lambda x: x.get("timestamp", ""),
            reverse=True
        )
        
        return sorted_activities[:limit]
    
    def get_activity(self, activity_id: str) -> Optional[Dict]:
        """
        根据ID获取活动记录
        
        Args:
            activity_id: 活动ID
            
        Returns:
            活动记录字典，未找到返回None
        """
        for activity in self.activities:
            if activity.get("id") == activity_id:
                return activity
        return None
    
    def get_activities_by_type(self, action_type: str, limit: int = 10) -> List[Dict]:
        """
        根据操作类型获取活动记录
        
        Args:
            action_type: 操作类型
            limit: 返回记录数量限制
            
        Returns:
            活动记录列表
        """
        filtered = [
            activity for activity in self.activities
            if activity.get("action") == action_type
        ]
        
        # 按时间戳倒序排序
        sorted_activities = sorted(
            filtered,
            key=lambda x: x.get("timestamp", ""),
            reverse=True
        )
        
        return sorted_activities[:limit]
    
    def clear_activities(self, keep_days: int = 30):
        """
        清理旧的活动记录
        
        Args:
            keep_days: 保留最近几天的记录
        """
        if not self.activities:
            return
        
        cutoff_time = datetime.now().timestamp() - (keep_days * 24 * 60 * 60)
        
        original_count = len(self.activities)
        self.activities = [
            activity for activity in self.activities
            if self._get_timestamp(activity) > cutoff_time
        ]
        
        removed_count = original_count - len(self.activities)
        if removed_count > 0:
            self._save_activities()
            self.logger.info(f"清理了 {removed_count} 条旧活动记录")
    
    def _generate_id(self) -> str:
        """生成唯一ID"""
        return str(uuid.uuid4())[:8]
    
    def _get_timestamp(self, activity: Dict) -> float:
        """获取活动记录的时间戳"""
        try:
            timestamp_str = activity.get("timestamp", "")
            if timestamp_str:
                dt = datetime.fromisoformat(timestamp_str)
                return dt.timestamp()
        except:
            pass
        return 0
    
    def _load_activities(self):
        """从文件加载活动记录"""
        if self.log_file.exists():
            try:
                with open(self.log_file, 'r', encoding='utf-8') as f:
                    self.activities = json.load(f)
                    self.logger.info(f"加载了 {len(self.activities)} 条活动记录")
            except Exception as e:
                self.logger.error(f"加载活动记录失败: {e}")
                self.activities = []
    
    def _save_activities(self):
        """保存活动记录到文件"""
        try:
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(self.activities, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"保存活动记录失败: {e}")


# 便捷函数
def log_activity(action: str, details: str, user: str = "system") -> Dict:
    """记录活动的便捷函数"""
    return ActivityLogger().log_activity(action, details, user)


def get_recent_activities(limit: int = 10) -> List[Dict]:
    """获取最近活动的便捷函数"""
    return ActivityLogger().get_recent_activities(limit)
