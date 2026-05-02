# -*- coding: utf-8 -*-
"""
日志管理系统
提供统一的日志记录功能，支持文件和控制台输出
"""

import os
import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """带颜色的日志格式化器"""
    
    # ANSI颜色代码
    COLORS = {
        'DEBUG': '\033[36m',      # 青色
        'INFO': '\033[32m',       # 绿色
        'WARNING': '\033[33m',    # 黄色
        'ERROR': '\033[31m',      # 红色
        'CRITICAL': '\033[35m',   # 紫色
        'RESET': '\033[0m'        # 重置
    }
    
    def __init__(self, fmt: str, use_color: bool = True):
        super().__init__(fmt)
        self.use_color = use_color and sys.platform != 'win32'
    
    def format(self, record: logging.LogRecord) -> str:
        if self.use_color:
            color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
            reset = self.COLORS['RESET']
            record.levelname = f"{color}{record.levelname}{reset}"
        return super().format(record)


class Logger:
    """
    日志管理类
    单例模式，确保整个应用程序使用同一个日志实例
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        name: str = "YOLO26",
        level: str = "INFO",
        log_dir: str = "logs",
        max_bytes: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5,
        console_output: bool = True,
        file_output: bool = True
    ):
        if Logger._initialized:
            return
        
        self.name = name
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.log_dir = Path(log_dir)
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self.console_output = console_output
        self.file_output = file_output
        
        # 创建日志目录
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建日志记录器
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.level)
        self.logger.propagate = False
        
        # 清除现有处理器
        self.logger.handlers.clear()
        
        # 设置处理器
        self._setup_handlers()
        
        Logger._initialized = True
    
    def _setup_handlers(self):
        """设置日志处理器"""
        # 日志格式
        fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        datefmt = '%Y-%m-%d %H:%M:%S'
        
        # 控制台处理器
        if self.console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.level)
            console_formatter = ColoredFormatter(fmt, use_color=True)
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
        
        # 文件处理器
        if self.file_output:
            # 主日志文件
            log_file = self.log_dir / f"{self.name.lower()}.log"
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=self.max_bytes,
                backupCount=self.backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(self.level)
            file_formatter = logging.Formatter(fmt, datefmt)
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
            
            # 错误日志文件（单独记录错误）
            error_file = self.log_dir / f"{self.name.lower()}_error.log"
            error_handler = RotatingFileHandler(
                error_file,
                maxBytes=self.max_bytes,
                backupCount=self.backup_count,
                encoding='utf-8'
            )
            error_handler.setLevel(logging.ERROR)
            error_handler.setFormatter(file_formatter)
            self.logger.addHandler(error_handler)
    
    def debug(self, message: str, *args, **kwargs):
        """记录调试日志"""
        self.logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs):
        """记录信息日志"""
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs):
        """记录警告日志"""
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs):
        """记录错误日志"""
        self.logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs):
        """记录严重错误日志"""
        self.logger.critical(message, *args, **kwargs)
    
    def exception(self, message: str, *args, exc_info=True, **kwargs):
        """记录异常日志"""
        self.logger.exception(message, *args, exc_info=exc_info, **kwargs)
    
    def log_exception(self, exc: Exception, message: Optional[str] = None):
        """
        记录完整的异常信息
        
        Args:
            exc: 异常对象
            message: 附加消息
        """
        error_msg = message or "发生异常"
        error_detail = traceback.format_exc()
        self.logger.error(f"{error_msg}: {str(exc)}\n{error_detail}")
    
    def set_level(self, level: str):
        """
        设置日志级别
        
        Args:
            level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.logger.setLevel(self.level)
        for handler in self.logger.handlers:
            handler.setLevel(self.level)
    
    def add_file_handler(
        self,
        filename: str,
        level: str = "INFO",
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5
    ):
        """
        添加额外的文件处理器
        
        Args:
            filename: 日志文件名
            level: 日志级别
            max_bytes: 单个文件最大字节数
            backup_count: 备份文件数量
        """
        log_file = self.log_dir / filename
        handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            '%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
    
    def get_log_files(self) -> list:
        """获取所有日志文件列表"""
        log_files = []
        if self.log_dir.exists():
            for file in self.log_dir.iterdir():
                if file.suffix == '.log':
                    log_files.append({
                        'name': file.name,
                        'path': str(file),
                        'size': file.stat().st_size,
                        'modified': datetime.fromtimestamp(file.stat().st_mtime)
                    })
        return sorted(log_files, key=lambda x: x['modified'], reverse=True)
    
    def clear_logs(self, keep_days: int = 7):
        """
        清理旧日志文件
        
        Args:
            keep_days: 保留最近几天的日志
        """
        if not self.log_dir.exists():
            return
        
        cutoff_time = datetime.now().timestamp() - (keep_days * 24 * 60 * 60)
        
        for file in self.log_dir.iterdir():
            if file.suffix == '.log' and file.stat().st_mtime < cutoff_time:
                try:
                    file.unlink()
                    self.info(f"已删除旧日志文件: {file.name}")
                except Exception as e:
                    self.warning(f"删除日志文件失败 {file.name}: {e}")


# 便捷函数
def get_logger(name: str = "YOLO26") -> Logger:
    """获取日志实例"""
    return Logger(name)


def debug(message: str, *args, **kwargs):
    """记录调试日志"""
    Logger().debug(message, *args, **kwargs)


def info(message: str, *args, **kwargs):
    """记录信息日志"""
    Logger().info(message, *args, **kwargs)


def warning(message: str, *args, **kwargs):
    """记录警告日志"""
    Logger().warning(message, *args, **kwargs)


def error(message: str, *args, **kwargs):
    """记录错误日志"""
    Logger().error(message, *args, **kwargs)


def critical(message: str, *args, **kwargs):
    """记录严重错误日志"""
    Logger().critical(message, *args, **kwargs)


def exception(message: str, *args, **kwargs):
    """记录异常日志"""
    Logger().exception(message, *args, **kwargs)
