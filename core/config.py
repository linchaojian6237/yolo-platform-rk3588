# -*- coding: utf-8 -*-
"""
配置管理系统
支持YAML配置文件，提供默认配置和自定义配置合并功能
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field, asdict


@dataclass
class DataConfig:
    """数据集配置"""
    supported_formats: list = field(default_factory=lambda: [
        "coco", "pascal_voc", "yolo", "labelme", "via", 
        "cvat", "labelimg", "roboflow", "createml", "tfrecord"
    ])
    default_split_ratio: Dict[str, float] = field(default_factory=lambda: {
        "train": 0.7,
        "val": 0.2,
        "test": 0.1
    })
    max_workers: int = 4
    cache_enabled: bool = True
    auto_clean: bool = True


@dataclass
class AugmentationConfig:
    """数据增强配置"""
    enabled: bool = True
    geometric_transforms: list = field(default_factory=lambda: [
        "flip_horizontal", "flip_vertical", "rotate", "scale", 
        "translate", "shear", "perspective"
    ])
    color_transforms: list = field(default_factory=lambda: [
        "brightness", "contrast", "saturation", "hue",
        "gamma", "clahe", "equalize"
    ])
    noise_transforms: list = field(default_factory=lambda: [
        "gaussian_noise", "salt_pepper", "speckle", "poisson"
    ])
    blur_transforms: list = field(default_factory=lambda: [
        "gaussian_blur", "motion_blur", "median_blur"
    ])
    weather_transforms: list = field(default_factory=lambda: [
        "rain", "fog", "snow", "sun_flare"
    ])


@dataclass
class ModelConfig:
    """模型配置"""
    default_model: str = "yolov8n"
    supported_models: list = field(default_factory=lambda: [
        "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
        "yolov9t", "yolov9s", "yolov9m", "yolov9c", "yolov9e",
        "yolov10n", "yolov10s", "yolov10m", "yolov10b", "yolov10l", "yolov10x",
        "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
        "yolov12n", "yolov12s", "yolov12m", "yolov12l", "yolov12x"
    ])
    pretrained: bool = True
    device: str = "auto"  # auto, cpu, cuda, mps
    multi_gpu: bool = False
    mixed_precision: bool = True


@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 100
    batch_size: int = 16
    image_size: int = 640
    learning_rate: float = 0.01
    optimizer: str = "SGD"  # SGD, Adam, AdamW, Adamax
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    box_loss_gain: float = 7.5
    cls_loss_gain: float = 0.5
    dfl_loss_gain: float = 1.5
    patience: int = 50
    save_period: int = -1
    cache: bool = False
    workers: int = 8


@dataclass
class ExportConfig:
    """模型导出配置"""
    supported_formats: list = field(default_factory=lambda: [
        "torchscript", "onnx", "openvino", "engine", "coreml",
        "saved_model", "tflite", "edgetpu", "tfjs", "paddle"
    ])
    default_format: str = "onnx"
    half_precision: bool = False
    int8: bool = False
    simplify: bool = True
    opset: int = 12


@dataclass
class UIConfig:
    """UI配置"""
    theme: str = "light"  # light, dark, system
    font_family: str = "Microsoft YaHei"
    font_size: int = 10
    language: str = "zh_CN"
    show_welcome: bool = True
    auto_save: bool = True
    auto_save_interval: int = 300  # seconds


@dataclass
class SystemConfig:
    """系统配置"""
    log_level: str = "INFO"
    log_file: str = "logs/yolo26.log"
    temp_dir: str = "temp"
    workspace_dir: str = "workspace"
    max_memory_usage: float = 0.8
    max_gpu_memory: float = 0.9


class Config:
    """
    配置管理类
    支持从YAML文件加载配置，并提供默认配置
    """
    
    _instance = None
    
    def __new__(cls, config_path: Optional[str] = None):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config_path: Optional[str] = None):
        if self._initialized:
            return
            
        self._config_path = config_path or self._get_default_config_path()
        self._config = self._load_default_config()
        
        # 加载用户配置
        if os.path.exists(self._config_path):
            self._load_user_config()
        else:
            self._save_config()
        
        # 初始化数据目录
        self._init_data_dir()
        
        self._initialized = True
    
    def _init_data_dir(self):
        """初始化数据目录"""
        home_dir = Path.home()
        self.data_dir = str(home_dir / ".yolo26" / "data")
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
    
    def _get_default_config_path(self) -> str:
        """获取默认配置文件路径"""
        home_dir = Path.home()
        config_dir = home_dir / ".yolo26"
        config_dir.mkdir(exist_ok=True)
        return str(config_dir / "config.yaml")
    
    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置"""
        return {
            "data": asdict(DataConfig()),
            "augmentation": asdict(AugmentationConfig()),
            "model": asdict(ModelConfig()),
            "training": asdict(TrainingConfig()),
            "export": asdict(ExportConfig()),
            "ui": asdict(UIConfig()),
            "system": asdict(SystemConfig())
        }
    
    def _load_user_config(self):
        """加载用户配置文件"""
        try:
            with open(self._config_path, 'r', encoding='utf-8') as f:
                user_config = yaml.safe_load(f)
                if user_config:
                    self._deep_update(self._config, user_config)
        except Exception as e:
            print(f"加载配置文件失败: {e}，使用默认配置")
    
    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """深度更新字典"""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def _save_config(self):
        """保存配置到文件"""
        try:
            config_dir = Path(self._config_path).parent
            config_dir.mkdir(parents=True, exist_ok=True)
            
            with open(self._config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"保存配置文件失败: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键，支持点号分隔的路径，如 "training.batch_size"
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any, save: bool = True):
        """
        设置配置值
        
        Args:
            key: 配置键，支持点号分隔的路径
            value: 配置值
            save: 是否立即保存到文件
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        
        if save:
            self._save_config()
    
    def get_data_config(self) -> DataConfig:
        """获取数据集配置"""
        return DataConfig(**self._config.get("data", {}))
    
    def get_augmentation_config(self) -> AugmentationConfig:
        """获取数据增强配置"""
        return AugmentationConfig(**self._config.get("augmentation", {}))
    
    def get_model_config(self) -> ModelConfig:
        """获取模型配置"""
        return ModelConfig(**self._config.get("model", {}))
    
    def get_training_config(self) -> TrainingConfig:
        """获取训练配置"""
        return TrainingConfig(**self._config.get("training", {}))
    
    def get_export_config(self) -> ExportConfig:
        """获取导出配置"""
        return ExportConfig(**self._config.get("export", {}))
    
    def get_ui_config(self) -> UIConfig:
        """获取UI配置"""
        return UIConfig(**self._config.get("ui", {}))
    
    def get_system_config(self) -> SystemConfig:
        """获取系统配置"""
        return SystemConfig(**self._config.get("system", {}))
    
    def reset_to_default(self):
        """重置为默认配置"""
        self._config = self._load_default_config()
        self._save_config()
    
    def export_config(self, path: str):
        """
        导出配置到指定路径
        
        Args:
            path: 导出路径
        """
        try:
            with open(path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            raise Exception(f"导出配置失败: {e}")
    
    def import_config(self, path: str):
        """
        从指定路径导入配置
        
        Args:
            path: 配置文件路径
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                user_config = yaml.safe_load(f)
                if user_config:
                    self._deep_update(self._config, user_config)
                    self._save_config()
        except Exception as e:
            raise Exception(f"导入配置失败: {e}")
