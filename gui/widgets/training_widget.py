# -*- coding: utf-8 -*-
"""
模型训练组件 - 四页面重构版
页面1: 训练环境检测
页面2: 训练参数设定
页面3: 模型训练
页面4: 训练完成
"""

import os
import sys
import json
import time
import re
import psutil
import platform
import subprocess
import shutil
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from enum import Enum

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QFormLayout,
    QGroupBox, QProgressBar, QTextEdit, QCheckBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
    QSplitter, QScrollArea, QFrame, QGridLayout, QStackedWidget,
    QFileDialog, QDialog, QDialogButtonBox, QRadioButton,
    QButtonGroup, QSlider, QApplication, QSizePolicy, QSpacerItem, QListWidget, QListWidgetItem
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSize, QPropertyAnimation, QEasingCurve, QPoint
from PySide6.QtGui import QFont, QColor, QPalette, QIcon, QPainter, QPen, QPixmap

from core.config import Config
from core.logger import Logger
from core.theme_manager import get_theme_manager

# 导入依赖管理器用于检测_internal目录中的依赖
try:
    from dependency_manager import DependencyManager, LARGE_DEPENDENCIES
    DEPENDENCY_MANAGER_AVAILABLE = True
except ImportError:
    DEPENDENCY_MANAGER_AVAILABLE = False

# 尝试导入matplotlib用于训练曲线
import csv
try:
    import matplotlib
    matplotlib.use('Qt5Agg')
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("警告: matplotlib未安装，训练曲线功能将不可用")


# ==================== CUDA环境检测与PyTorch版本管理模块 ====================

class CudaVersion(Enum):
    """CUDA版本枚举"""
    CUDA_11_8 = "11.8"
    CUDA_12_1 = "12.1"
    CUDA_12_4 = "12.4"
    CUDA_12_6 = "12.6"
    CPU = "cpu"
    UNKNOWN = "unknown"


class PackageManager(Enum):
    """包管理器枚举"""
    PIP = "pip"
    CONDA = "conda"


@dataclass
class PyTorchVersionInfo:
    """PyTorch版本信息数据类"""
    torch_version: str
    torchvision_version: str
    torchaudio_version: str
    cuda_version: str
    python_min: Tuple[int, int] = (3, 8)
    python_max: Tuple[int, int] = (3, 13)
    
    def supports_python(self, py_version: Tuple[int, int]) -> bool:
        """检查是否支持指定的Python版本"""
        return self.python_min <= py_version <= self.python_max


class CudaPyTorchManager:
    """
    CUDA与PyTorch版本管理器
    
    负责:
    1. 自动检测系统CUDA版本
    2. 提供CUDA版本与PyTorch版本的映射关系
    3. 生成正确的PyTorch安装命令
    4. 验证CUDA与PyTorch的兼容性
    """
    
    # CUDA版本与PyTorch版本的推荐映射表
    # 基于PyTorch官方发布历史: https://pytorch.org/get-started/previous-versions/
    CUDA_PYTORCH_MAPPING: Dict[str, List[PyTorchVersionInfo]] = {
        "11.8": [
            PyTorchVersionInfo("2.0.0", "0.15.0", "2.0.0", "11.8", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.0.1", "0.15.2", "2.0.1", "11.8", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.0", "0.16.0", "2.1.0", "11.8", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.1", "0.16.1", "2.1.1", "11.8", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.2", "0.16.2", "2.1.2", "11.8", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.2.0", "0.17.0", "2.2.0", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.1", "0.17.1", "2.2.1", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.2", "0.17.2", "2.2.2", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.0", "0.18.0", "2.3.0", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.1", "0.18.1", "2.3.1", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.0", "0.19.0", "2.4.0", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.1", "0.19.1", "2.4.1", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.0", "0.20.0", "2.5.0", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.1", "0.20.1", "2.5.1", "11.8", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.6.0", "0.21.0", "2.6.0", "11.8", (3, 9), (3, 13)),
        ],
        "12.1": [
            PyTorchVersionInfo("2.1.0", "0.16.0", "2.1.0", "12.1", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.1", "0.16.1", "2.1.1", "12.1", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.2", "0.16.2", "2.1.2", "12.1", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.2.0", "0.17.0", "2.2.0", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.1", "0.17.1", "2.2.1", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.2", "0.17.2", "2.2.2", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.0", "0.18.0", "2.3.0", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.1", "0.18.1", "2.3.1", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.0", "0.19.0", "2.4.0", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.1", "0.19.1", "2.4.1", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.0", "0.20.0", "2.5.0", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.1", "0.20.1", "2.5.1", "12.1", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.6.0", "0.21.0", "2.6.0", "12.1", (3, 9), (3, 13)),
        ],
        "12.4": [
            PyTorchVersionInfo("2.4.0", "0.19.0", "2.4.0", "12.4", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.1", "0.19.1", "2.4.1", "12.4", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.0", "0.20.0", "2.5.0", "12.4", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.1", "0.20.1", "2.5.1", "12.4", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.6.0", "0.21.0", "2.6.0", "12.4", (3, 9), (3, 13)),
        ],
        "12.6": [
            PyTorchVersionInfo("2.6.0", "0.21.0", "2.6.0", "12.6", (3, 9), (3, 13)),
        ],
        "cpu": [
            PyTorchVersionInfo("2.0.0", "0.15.0", "2.0.0", "cpu", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.0.1", "0.15.2", "2.0.1", "cpu", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.0", "0.16.0", "2.1.0", "cpu", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.1", "0.16.1", "2.1.1", "cpu", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.1.2", "0.16.2", "2.1.2", "cpu", (3, 8), (3, 11)),
            PyTorchVersionInfo("2.2.0", "0.17.0", "2.2.0", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.1", "0.17.1", "2.2.1", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.2.2", "0.17.2", "2.2.2", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.0", "0.18.0", "2.3.0", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.3.1", "0.18.1", "2.3.1", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.0", "0.19.0", "2.4.0", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.4.1", "0.19.1", "2.4.1", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.0", "0.20.0", "2.5.0", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.5.1", "0.20.1", "2.5.1", "cpu", (3, 8), (3, 12)),
            PyTorchVersionInfo("2.6.0", "0.21.0", "2.6.0", "cpu", (3, 9), (3, 13)),
        ],
    }
    
    # 推荐的默认PyTorch版本（按CUDA版本）
    RECOMMENDED_VERSIONS: Dict[str, str] = {
        "11.8": "2.5.1",
        "12.1": "2.5.1",
        "12.4": "2.5.1",
        "12.6": "2.6.0",
        "cpu": "2.5.1",
    }
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._detected_cuda_version: Optional[str] = None
        self._nvidia_driver_info: Dict[str, Any] = {}
    
    @staticmethod
    def detect_cuda_version() -> Tuple[str, Dict[str, Any]]:
        """
        自动检测系统CUDA版本
        
        Returns:
            (cuda_version, detailed_info)
            cuda_version: CUDA版本号字符串 (如 "11.8", "12.1") 或 "cpu" 或 "unknown"
            detailed_info: 包含详细检测信息的字典
        """
        info = {
            "detection_method": None,
            "nvidia_smi_available": False,
            "driver_version": None,
            "cuda_driver_version": None,
            "runtime_version": None,
            "gpu_list": [],
            "errors": [],
            "warnings": [],
        }
        
        # 方法1: 通过nvidia-smi检测CUDA驱动版本
        try:
            result = subprocess.run(
                ["nvidia-smi"],
                capture_output=True, text=True, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW
            )
            if result.returncode == 0:
                info["nvidia_smi_available"] = True
                output = result.stdout
                
                # 解析CUDA驱动版本
                for line in output.split('\n'):
                    if "CUDA Version:" in line:
                        cuda_ver = line.split("CUDA Version:")[1].strip().split()[0]
                        info["cuda_driver_version"] = cuda_ver
                        info["detection_method"] = "nvidia-smi"
                        
                        # 提取主版本号 (如 12.1 从 12.1.89)
                        major_minor = '.'.join(cuda_ver.split('.')[:2])
                        info["runtime_version"] = major_minor
                        break
                
                # 解析驱动版本
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
                if result.returncode == 0:
                    info["driver_version"] = result.stdout.strip().split('\n')[0]
                
                # 解析GPU列表
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total,pci.bus_id,compute_cap", 
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
                if result.returncode == 0:
                    for i, line in enumerate(result.stdout.strip().split('\n')):
                        parts = [p.strip() for p in line.split(',')]
                        if len(parts) >= 3:
                            info["gpu_list"].append({
                                "id": i,
                                "name": parts[0],
                                "memory": parts[1],
                                "pci_id": parts[2] if len(parts) > 2 else "N/A",
                                "compute_cap": parts[3] if len(parts) > 3 else "N/A"
                            })
                
                if info["runtime_version"]:
                    return info["runtime_version"], info
                    
        except FileNotFoundError:
            info["errors"].append("nvidia-smi未找到，请检查NVIDIA驱动是否安装")
        except Exception as e:
            info["errors"].append(f"nvidia-smi检测失败: {str(e)}")
        
        # 方法2: 通过nvcc检测CUDA运行时版本
        try:
            result = subprocess.run(
                ["nvcc", "--version"],
                capture_output=True, text=True, timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW
            )
            if result.returncode == 0:
                output = result.stdout
                for line in output.split('\n'):
                    if "release" in line and "V" in line:
                        # 解析类似 "Cuda compilation tools, release 11.8, V11.8.89"
                        parts = line.split("release")
                        if len(parts) > 1:
                            cuda_ver = parts[1].split(",")[0].strip()
                            info["runtime_version"] = cuda_ver
                            if not info["detection_method"]:
                                info["detection_method"] = "nvcc"
                            return cuda_ver, info
        except FileNotFoundError:
            pass
        except Exception as e:
            info["errors"].append(f"nvcc检测失败: {str(e)}")
        
        # 方法3: 检查环境变量CUDA_PATH
        cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda_path:
            try:
                # 从路径中提取版本号
                version_match = re.search(r'CUDA[\s\/vV]*([\d.]+)', cuda_path)
                if version_match:
                    cuda_ver = version_match.group(1)
                    # 标准化为 x.y 格式
                    parts = cuda_ver.split('.')
                    if len(parts) >= 2:
                        cuda_ver = f"{parts[0]}.{parts[1]}"
                    info["runtime_version"] = cuda_ver
                    info["detection_method"] = "environment"
                    return cuda_ver, info
            except Exception as e:
                info["errors"].append(f"环境变量检测失败: {str(e)}")
        
        # 方法4: 通过已安装的PyTorch检测
        try:
            import torch
            if torch.version.cuda:
                cuda_ver = torch.version.cuda
                # 标准化为 x.y 格式
                parts = cuda_ver.split('.')
                if len(parts) >= 2:
                    cuda_ver = f"{parts[0]}.{parts[1]}"
                info["runtime_version"] = cuda_ver
                info["detection_method"] = "pytorch"
                info["warnings"].append("通过PyTorch检测到的CUDA版本可能与系统驱动版本不一致")
                return cuda_ver, info
        except ImportError:
            pass
        except Exception as e:
            info["errors"].append(f"PyTorch CUDA检测失败: {str(e)}")
        
        # 未检测到CUDA
        info["detection_method"] = "none"
        if info["nvidia_smi_available"]:
            info["warnings"].append("检测到NVIDIA驱动，但无法确定CUDA版本")
            return "unknown", info
        else:
            info["warnings"].append("未检测到NVIDIA GPU，将使用CPU模式")
            return "cpu", info
    
    def get_available_pytorch_versions(self, cuda_version: str) -> List[PyTorchVersionInfo]:
        """
        获取指定CUDA版本支持的所有PyTorch版本
        
        Args:
            cuda_version: CUDA版本号 (如 "11.8", "12.1")
            
        Returns:
            PyTorch版本信息列表
        """
        if cuda_version in self.CUDA_PYTORCH_MAPPING:
            return self.CUDA_PYTORCH_MAPPING[cuda_version]
        return []
    
    def get_recommended_pytorch_version(self, cuda_version: str, 
                                        py_version: Optional[Tuple[int, int]] = None) -> Optional[PyTorchVersionInfo]:
        """
        获取推荐的PyTorch版本
        
        Args:
            cuda_version: CUDA版本号
            py_version: Python版本元组 (major, minor)，默认为当前Python版本
            
        Returns:
            推荐的PyTorch版本信息，如果不存在则返回None
        """
        if py_version is None:
            py_version = (sys.version_info.major, sys.version_info.minor)
        
        versions = self.get_available_pytorch_versions(cuda_version)
        if not versions:
            return None
        
        # 获取默认推荐版本
        default_ver = self.RECOMMENDED_VERSIONS.get(cuda_version, "2.5.1")
        
        # 查找支持当前Python版本的最新推荐版本
        compatible_versions = [
            v for v in versions 
            if v.supports_python(py_version) and v.torch_version <= default_ver
        ]
        
        if compatible_versions:
            # 返回最新的兼容版本
            return compatible_versions[-1]
        
        # 如果没有兼容的推荐版本，返回最新的兼容版本
        compatible_versions = [v for v in versions if v.supports_python(py_version)]
        if compatible_versions:
            return compatible_versions[-1]
        
        return None
    
    def find_closest_cuda_version(self, cuda_version: str) -> Tuple[str, str]:
        """
        找到最接近的兼容CUDA版本
        
        当检测到的CUDA版本没有对应的PyTorch预编译包时，
        找到最接近的兼容版本（向下兼容）
        
        Args:
            cuda_version: 检测到的CUDA版本号 (如 "13.2", "12.8")
            
        Returns:
            (目标CUDA版本, 说明信息)
        """
        # 支持的CUDA版本列表（按版本号排序）
        supported_versions = self.get_cuda_version_list()
        if not supported_versions:
            return "cpu", "没有支持的CUDA版本，将使用CPU版本"
        
        # 将版本号转换为浮点数进行比较
        try:
            target_ver = float(cuda_version)
        except ValueError:
            return "cpu", f"无法解析CUDA版本 {cuda_version}，将使用CPU版本"
        
        # 查找小于等于目标版本的最新兼容版本
        compatible_versions = []
        for ver_str in supported_versions:
            try:
                ver_float = float(ver_str)
                if ver_float <= target_ver:
                    compatible_versions.append((ver_float, ver_str))
            except ValueError:
                continue
        
        if compatible_versions:
            # 按版本号排序，返回最大的兼容版本
            compatible_versions.sort(key=lambda x: x[0])
            closest_ver = compatible_versions[-1][1]
            
            if closest_ver != cuda_version:
                return closest_ver, f"CUDA {cuda_version} 没有对应的PyTorch包，将使用兼容版本 CUDA {closest_ver}"
            else:
                return closest_ver, f"使用 CUDA {closest_ver}"
        
        # 如果没有找到兼容版本（目标版本比所有支持的版本都低），使用最低版本
        if supported_versions:
            lowest_ver = min(supported_versions, key=lambda x: float(x))
            return lowest_ver, f"CUDA {cuda_version} 版本过低，将使用最低兼容版本 CUDA {lowest_ver}"
        
        return "cpu", "无法找到兼容的CUDA版本，将使用CPU版本"
    
    def generate_install_command(self, cuda_version: str, 
                                  package_manager: PackageManager = PackageManager.PIP,
                                  py_version: Optional[Tuple[int, int]] = None,
                                  mirror_url: Optional[str] = None,
                                  auto_fallback: bool = True) -> Tuple[List[str], PyTorchVersionInfo, str]:
        """
        生成PyTorch安装命令
        
        Args:
            cuda_version: CUDA版本号 ("11.8", "12.1", "12.4", "12.6", "cpu")
            package_manager: 包管理器类型
            py_version: Python版本元组，默认为当前Python版本
            mirror_url: PyPI镜像源URL
            auto_fallback: 当CUDA版本不支持时，是否自动选择最接近的兼容版本
            
        Returns:
            (安装命令列表, PyTorch版本信息, 说明信息)
        """
        if py_version is None:
            py_version = (sys.version_info.major, sys.version_info.minor)
        
        # 检查CUDA版本是否支持
        original_cuda_version = cuda_version
        fallback_message = ""
        
        if cuda_version not in ["cpu", "unknown"] and cuda_version not in self.CUDA_PYTORCH_MAPPING:
            if auto_fallback:
                # 自动选择最接近的兼容版本
                cuda_version, fallback_message = self.find_closest_cuda_version(cuda_version)
            else:
                fallback_message = f"CUDA {cuda_version} 不受支持"
        
        # 获取推荐的PyTorch版本
        version_info = self.get_recommended_pytorch_version(cuda_version, py_version)
        if not version_info:
            # 如果没有找到兼容版本，使用默认版本
            version_info = PyTorchVersionInfo("2.5.1", "0.20.1", "2.5.1", cuda_version, (3, 8), (3, 12))
        
        if package_manager == PackageManager.PIP:
            cmd = [sys.executable, "-m", "pip", "install", "--progress-bar", "on"]
            
            # 添加镜像源
            if mirror_url:
                cmd.extend(["-i", mirror_url])
            
            # 添加包版本
            cmd.extend([
                f"torch=={version_info.torch_version}",
                f"torchvision=={version_info.torchvision_version}",
                f"torchaudio=={version_info.torchaudio_version}",
            ])
            
            # 添加index-url
            if cuda_version == "cpu":
                cmd.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
            else:
                # 使用cuXXX格式
                cuda_short = cuda_version.replace(".", "")
                cmd.extend(["--index-url", f"https://download.pytorch.org/whl/cu{cuda_short}"])
            
            return cmd, version_info, fallback_message
        
        elif package_manager == PackageManager.CONDA:
            cmd = ["conda", "install", "-y"]
            
            if cuda_version == "cpu":
                cmd.extend([
                    f"pytorch=={version_info.torch_version}",
                    f"torchvision=={version_info.torchvision_version}",
                    f"torchaudio=={version_info.torchaudio_version}",
                    "cpuonly",
                    "-c", "pytorch"
                ])
            else:
                cmd.extend([
                    f"pytorch=={version_info.torch_version}",
                    f"torchvision=={version_info.torchvision_version}",
                    f"torchaudio=={version_info.torchaudio_version}",
                    f"pytorch-cuda={cuda_version}",
                    "-c", "pytorch",
                    "-c", "nvidia"
                ])
            
            return cmd, version_info, fallback_message
        
        return [], version_info, fallback_message
    
    def validate_compatibility(self, pytorch_version: str, cuda_version: str) -> Tuple[bool, List[str]]:
        """
        验证PyTorch版本与CUDA版本的兼容性
        
        Args:
            pytorch_version: PyTorch版本号
            cuda_version: CUDA版本号
            
        Returns:
            (是否兼容, 警告信息列表)
        """
        warnings = []
        
        versions = self.get_available_pytorch_versions(cuda_version)
        if not versions:
            warnings.append(f"CUDA {cuda_version} 没有已知的PyTorch版本映射")
            return False, warnings
        
        # 检查指定版本是否存在
        version_exists = any(v.torch_version == pytorch_version for v in versions)
        if not version_exists:
            warnings.append(f"PyTorch {pytorch_version} 可能不支持 CUDA {cuda_version}")
            return False, warnings
        
        return True, warnings
    
    def get_cuda_version_list(self) -> List[str]:
        """获取支持的CUDA版本列表"""
        return [k for k in self.CUDA_PYTORCH_MAPPING.keys() if k != "cpu"]
    
    @staticmethod
    def format_cuda_version(version: str) -> str:
        """格式化CUDA版本显示"""
        if version == "cpu":
            return "CPU (无CUDA)"
        elif version == "unknown":
            return "未知"
        else:
            return f"CUDA {version}"


class CudaEnvironmentDetector(QThread):
    """
    CUDA环境检测线程 - 增强版
    
    提供详细的GPU环境检测功能，包括:
    - GPU设备存在性检测
    - CUDA可用性验证
    - 已安装PyTorch版本检查
    - CUDA与PyTorch版本兼容性验证
    """
    
    detection_progress = Signal(int, str)  # 进度百分比, 状态消息
    detection_finished = Signal(bool, dict, str)  # 是否成功, 检测结果, 消息
    cuda_version_detected = Signal(str, dict)  # CUDA版本, 详细信息
    compatibility_result = Signal(bool, list)  # 是否兼容, 警告列表
    
    def __init__(self, manual_cuda_version: Optional[str] = None):
        """
        Args:
            manual_cuda_version: 手动指定的CUDA版本，如果为None则自动检测
        """
        super().__init__()
        self.manual_cuda_version = manual_cuda_version
        self.manager = CudaPyTorchManager()
        self._is_cancelled = False
    
    def cancel(self):
        """取消检测"""
        self._is_cancelled = True
    
    def run(self):
        """执行环境检测"""
        result = {
            "cuda_version": None,
            "cuda_detailed_info": {},
            "pytorch_version": None,
            "pytorch_cuda_version": None,
            "is_compatible": False,
            "gpu_available": False,
            "gpu_count": 0,
            "gpu_info": [],
            "warnings": [],
            "errors": [],
            "recommendations": [],
        }
        
        try:
            # 1. 检测CUDA版本
            self.detection_progress.emit(10, "检测CUDA版本...")
            
            if self.manual_cuda_version:
                # 使用手动指定的版本
                result["cuda_version"] = self.manual_cuda_version
                result["cuda_detailed_info"] = {
                    "detection_method": "manual",
                    "manual_version": self.manual_cuda_version,
                }
                self.cuda_version_detected.emit(self.manual_cuda_version, result["cuda_detailed_info"])
            else:
                # 自动检测
                cuda_ver, cuda_info = self.manager.detect_cuda_version()
                result["cuda_version"] = cuda_ver
                result["cuda_detailed_info"] = cuda_info
                self.cuda_version_detected.emit(cuda_ver, cuda_info)
                
                # 添加检测到的警告和错误
                result["warnings"].extend(cuda_info.get("warnings", []))
                result["errors"].extend(cuda_info.get("errors", []))
            
            if self._is_cancelled:
                return
            
            # 2. 检测PyTorch安装情况
            self.detection_progress.emit(30, "检测PyTorch...")
            
            try:
                import torch
                result["pytorch_version"] = torch.__version__
                result["pytorch_cuda_version"] = torch.version.cuda
                result["gpu_available"] = torch.cuda.is_available()
                result["gpu_count"] = torch.cuda.device_count() if result["gpu_available"] else 0
                
                if result["gpu_available"]:
                    for i in range(result["gpu_count"]):
                        props = torch.cuda.get_device_properties(i)
                        result["gpu_info"].append({
                            "id": i,
                            "name": props.name,
                            "memory_gb": props.total_memory / (1024**3),
                            "compute_capability": f"{props.major}.{props.minor}",
                        })
                
            except ImportError:
                result["errors"].append("PyTorch未安装")
                result["recommendations"].append("请先安装PyTorch")
            except Exception as e:
                result["errors"].append(f"PyTorch检测失败: {str(e)}")
            
            if self._is_cancelled:
                return
            
            # 3. 验证兼容性
            self.detection_progress.emit(60, "验证兼容性...")
            
            if result["pytorch_version"] and result["cuda_version"]:
                # 提取PyTorch版本号（去除+cuXXX后缀）
                pytorch_ver = result["pytorch_version"].split('+')[0]
                
                is_compatible, warnings = self.manager.validate_compatibility(
                    pytorch_ver, result["cuda_version"]
                )
                result["is_compatible"] = is_compatible
                result["warnings"].extend(warnings)
                
                self.compatibility_result.emit(is_compatible, warnings)
                
                if not is_compatible:
                    result["recommendations"].append(
                        f"当前PyTorch {pytorch_ver} 与 CUDA {result['cuda_version']} 可能不兼容，"
                        f"建议使用兼容的版本组合"
                    )
            
            if self._is_cancelled:
                return
            
            # 4. 生成推荐配置
            self.detection_progress.emit(80, "生成推荐配置...")
            
            if result["cuda_version"] and result["cuda_version"] not in ["cpu", "unknown"]:
                recommended = self.manager.get_recommended_pytorch_version(result["cuda_version"])
                if recommended:
                    result["recommended_pytorch"] = {
                        "version": recommended.torch_version,
                        "torchvision": recommended.torchvision_version,
                        "torchaudio": recommended.torchaudio_version,
                    }
            
            if self._is_cancelled:
                return
            
            # 5. 完成
            self.detection_progress.emit(100, "检测完成")
            
            success = len(result["errors"]) == 0
            message = "环境检测完成"
            if result["warnings"]:
                message += f"，发现 {len(result['warnings'])} 个警告"
            
            self.detection_finished.emit(success, result, message)
            
        except Exception as e:
            self.detection_finished.emit(False, result, f"检测失败: {str(e)}")


class PyTorchInstaller(QThread):
    """
    PyTorch安装线程 - 支持自动CUDA版本检测和版本匹配
    
    特性:
    - 根据检测到的CUDA版本自动选择兼容的PyTorch版本
    - 支持pip和conda两种包管理器
    - 详细的日志输出
    - 错误处理和备选方案
    """
    
    install_progress = Signal(int, str)  # 进度百分比, 状态消息
    install_log = Signal(str)  # 实时日志输出
    install_finished = Signal(bool, str)  # 是否成功, 消息
    
    def __init__(self, cuda_version: Optional[str] = None,
                 package_manager: PackageManager = PackageManager.PIP,
                 mirror_url: Optional[str] = None,
                 force_reinstall: bool = False):
        """
        Args:
            cuda_version: CUDA版本，如果为None则自动检测
            package_manager: 包管理器类型
            mirror_url: PyPI镜像源URL
            force_reinstall: 是否强制重新安装
        """
        super().__init__()
        self.cuda_version = cuda_version
        self.package_manager = package_manager
        self.mirror_url = mirror_url
        self.force_reinstall = force_reinstall
        self.manager = CudaPyTorchManager()
        self._is_cancelled = False
    
    def cancel(self):
        """取消安装"""
        self._is_cancelled = True
    
    def _emit_log(self, message: str):
        """发送日志信号"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.install_log.emit(f"[{timestamp}] {message}")
    
    def _run_command_with_progress(self, cmd: List[str], description: str,
                                    start_progress: int, end_progress: int) -> Tuple[bool, str]:
        """执行命令并报告进度"""
        self._emit_log(f"🚀 {description}")
        self._emit_log(f"💻 执行命令: {' '.join(cmd)}")
        
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                creationflags=subprocess.CREATE_NO_WINDOW
            )
            
            output_lines = []
            last_progress = start_progress
            
            while True:
                if self._is_cancelled:
                    process.terminate()
                    return False, "安装已取消"
                
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                
                if line:
                    line = line.rstrip()
                    output_lines.append(line)
                    self._emit_log(line)
                    
                    # 解析进度
                    if "Downloading" in line or "%" in line:
                        # 尝试提取百分比
                        match = re.search(r'(\d+)%', line)
                        if match:
                            percent = int(match.group(1))
                            progress = start_progress + int((percent / 100) * (end_progress - start_progress))
                            self.install_progress.emit(progress, f"{description} - {percent}%")
                    elif "Installing" in line:
                        self.install_progress.emit(
                            start_progress + int((end_progress - start_progress) * 0.8),
                            f"{description} - 安装中..."
                        )
                    elif "Successfully" in line:
                        self.install_progress.emit(end_progress, f"{description} - 完成")
            
            return_code = process.wait()
            
            if return_code != 0:
                error_output = '\n'.join(output_lines[-10:])
                return False, f"安装失败:\n{error_output}"
            
            return True, "安装成功"
            
        except Exception as e:
            return False, f"执行异常: {str(e)}"
    
    def run(self):
        """执行安装 - 支持CUDA版本自动回退"""
        try:
            # 1. 确定CUDA版本
            self.install_progress.emit(5, "检测CUDA版本...")
            
            if self.cuda_version:
                cuda_ver = self.cuda_version
                self._emit_log(f"使用手动指定的CUDA版本: {cuda_ver}")
            else:
                cuda_ver, cuda_info = self.manager.detect_cuda_version()
                self._emit_log(f"自动检测到CUDA版本: {cuda_ver}")
                if cuda_info.get("detection_method"):
                    self._emit_log(f"检测方法: {cuda_info['detection_method']}")
            
            if cuda_ver == "unknown":
                self._emit_log("⚠️ 无法确定CUDA版本，将使用CPU版本")
                cuda_ver = "cpu"
            
            if self._is_cancelled:
                return
            
            # 2. 生成安装命令（自动处理不支持的CUDA版本）
            self.install_progress.emit(10, "选择PyTorch版本...")
            
            cmd, version_info, fallback_msg = self.manager.generate_install_command(
                cuda_ver, self.package_manager,
                mirror_url=self.mirror_url,
                auto_fallback=True
            )
            
            # 显示版本回退信息
            if fallback_msg:
                self._emit_log(f"ℹ️ {fallback_msg}")
            
            if not cmd:
                self.install_finished.emit(False, "生成安装命令失败")
                return
            
            # 记录实际使用的CUDA版本
            actual_cuda_ver = version_info.cuda_version
            if actual_cuda_ver != cuda_ver and cuda_ver not in ["cpu", "unknown"]:
                self._emit_log(f"📋 原始CUDA版本: {cuda_ver}")
                self._emit_log(f"📋 实际使用版本: {actual_cuda_ver}")
            
            self._emit_log(f"选择PyTorch版本: {version_info.torch_version}")
            self._emit_log(f"torchvision: {version_info.torchvision_version}")
            self._emit_log(f"torchaudio: {version_info.torchaudio_version}")
            self._emit_log(f"CUDA版本: {actual_cuda_ver}")
            self._emit_log(f"包管理器: {self.package_manager.value}")
            
            # 3. 卸载现有版本（如果需要）
            if self._is_cancelled:
                return
            
            if self.force_reinstall:
                self.install_progress.emit(20, "卸载现有PyTorch...")
                self._emit_log("🗑️ 卸载现有PyTorch...")
                
                try:
                    uninstall_cmd = [sys.executable, "-m", "pip", "uninstall", 
                                     "torch", "torchvision", "torchaudio", "-y"]
                    subprocess.run(uninstall_cmd, capture_output=True, timeout=60,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                    self._emit_log("✅ 卸载完成")
                except Exception as e:
                    self._emit_log(f"⚠️ 卸载警告: {e}")
            
            if self._is_cancelled:
                return
            
            # 4. 执行安装
            self.install_progress.emit(25, "开始安装PyTorch...")
            
            success, message = self._run_command_with_progress(
                cmd, f"安装PyTorch {version_info.torch_version} (CUDA {actual_cuda_ver})",
                25, 95
            )
            
            if not success:
                self._emit_log(f"❌ 安装失败: {message}")
                self.install_finished.emit(False, message)
                return
            
            # 6. 验证安装
            self.install_progress.emit(95, "验证安装...")
            self._emit_log("🔍 验证安装...")
            
            try:
                # 使用子进程验证
                check_script = '''
import sys
import json

result = {"success": False, "torch_version": "", "cuda_available": False, "error": ""}

try:
    import torch
    result["success"] = True
    result["torch_version"] = torch.__version__
    result["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        result["cuda_version"] = torch.version.cuda
        result["gpu_count"] = torch.cuda.device_count()
        result["gpu_name"] = torch.cuda.get_device_name(0)
except Exception as e:
    result["error"] = str(e)

print(json.dumps(result))
'''
                result = subprocess.run(
                    [sys.executable, '-c', check_script],
                    capture_output=True, text=True, timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
                
                if result.returncode == 0:
                    import json
                    verify_result = json.loads(result.stdout.strip())
                    
                    if verify_result.get("success"):
                        self._emit_log(f"✅ PyTorch {verify_result['torch_version']} 安装成功")
                        if verify_result.get("cuda_available"):
                            self._emit_log(f"✅ CUDA可用: {verify_result.get('cuda_version', 'Unknown')}")
                            self._emit_log(f"✅ GPU: {verify_result.get('gpu_name', 'Unknown')}")
                        else:
                            self._emit_log("⚠️ CUDA不可用，将使用CPU模式")
                    else:
                        self._emit_log(f"⚠️ 验证警告: {verify_result.get('error', 'Unknown error')}")
                else:
                    self._emit_log("⚠️ 验证脚本执行失败")
                    
            except Exception as e:
                self._emit_log(f"⚠️ 验证过程出错: {e}")
            
            # 7. 完成
            self.install_progress.emit(100, "安装完成")
            self.install_finished.emit(True, f"PyTorch {version_info.torch_version} 安装成功")
            
        except Exception as e:
            self._emit_log(f"❌ 安装异常: {str(e)}")
            self.install_finished.emit(False, f"安装失败: {str(e)}")


# ==================== CUDA环境检测与PyTorch版本管理模块结束 ====================

# 尝试导入PyTorch和Ultralytics - 使用动态导入以支持_internal目录
def _ensure_internal_path():
    """确保_internal目录在sys.path中，并设置正确的导入环境"""
    import sys
    from pathlib import Path

    is_frozen = getattr(sys, 'frozen', False)
    if is_frozen:
        app_dir = Path(sys.executable).parent
    else:
        app_dir = Path(__file__).parent.parent.parent.parent

    internal_dir = app_dir / '_internal'

    if internal_dir.exists():
        internal_str = str(internal_dir)
        # 插入到最前面
        if internal_str not in sys.path:
            sys.path.insert(0, internal_str)

        # 设置 PYTHONPATH 环境变量
        import os
        current_pythonpath = os.environ.get('PYTHONPATH', '')
        if internal_str not in current_pythonpath:
            os.environ['PYTHONPATH'] = internal_str + os.pathsep + current_pythonpath

        # 使用 site.addsitedir 处理 .pth 文件
        try:
            import site
            site.addsitedir(internal_str)
        except Exception:
            pass

        # 对于 PyInstaller 打包后的环境，需要特殊处理
        if is_frozen:
            # 尝试手动加载 _internal 中的路径配置
            try:
                pth_files = list(internal_dir.glob('*.pth'))
                for pth_file in pth_files:
                    try:
                        with open(pth_file, 'r') as f:
                            for line in f:
                                line = line.strip()
                                if line and not line.startswith('#'):
                                    # 解析相对路径
                                    if line.startswith('.'):
                                        full_path = str(internal_dir / line)
                                    else:
                                        full_path = str(internal_dir / line) if not Path(line).is_absolute() else line
                                    if full_path not in sys.path:
                                        sys.path.insert(0, full_path)
                    except Exception:
                        pass
            except Exception:
                pass

# 先确保路径设置
_ensure_internal_path()

# 尝试导入PyTorch和Ultralytics
try:
    import torch
    import torchvision
    TORCH_AVAILABLE = True
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"[Import Debug] torch import failed: {e}")

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError as e:
    ULTRALYTICS_AVAILABLE = False
    print(f"[Import Debug] ultralytics import failed: {e}")


class TrainingPage(Enum):
    """训练页面枚举"""
    ENVIRONMENT = 0  # 环境检测
    PARAMETERS = 1   # 参数设定
    TRAINING = 2     # 模型训练
    COMPLETED = 3    # 训练完成


def get_nvidia_driver_info() -> Dict[str, Any]:
    """获取NVIDIA驱动详细信息"""
    info = {
        "driver_version": None,
        "cuda_version": None,
        "gpu_list": [],
        "status": "unknown"
    }
    
    try:
        # 获取驱动版本
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["driver_version"] = result.stdout.strip().split('\n')[0]
            info["status"] = "ok"
        
        # 获取CUDA版本
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["cuda_version"] = result.stdout.strip().split('\n')[0]
        
        # 获取GPU详细信息
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,pci.bus_id", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                parts = line.split(', ')
                if len(parts) >= 2:
                    info["gpu_list"].append({
                        "name": parts[0],
                        "memory": parts[1],
                        "pci_id": parts[2] if len(parts) > 2 else "N/A"
                    })
    except Exception as e:
        info["status"] = f"error: {str(e)}"
    
    return info


def get_gpu_diagnostics() -> Dict[str, Any]:
    """获取GPU诊断信息"""
    diagnostics = {
        "nvidia_driver": None,
        "cuda_available": False,
        "pytorch_cuda": None,
        "gpu_count": 0,
        "gpus": [],
        "recommendations": [],
        "install_status": {
            "torch": TORCH_AVAILABLE,
            "ultralytics": ULTRALYTICS_AVAILABLE
        }
    }
    
    # 1. 检测NVIDIA驱动
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            diagnostics["nvidia_driver"] = result.stdout.strip()
    except:
        diagnostics["recommendations"].append("未检测到NVIDIA驱动，请从 https://www.nvidia.cn/drivers/ 下载安装")
    
    # 2. 检测PyTorch CUDA
    if TORCH_AVAILABLE:
        diagnostics["pytorch_cuda"] = torch.version.cuda
        diagnostics["cuda_available"] = torch.cuda.is_available()
        
        if torch.cuda.is_available():
            diagnostics["gpu_count"] = torch.cuda.device_count()
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                diagnostics["gpus"].append({
                    "id": i,
                    "name": props.name,
                    "memory_gb": props.total_memory / (1024**3),
                    "compute_capability": f"{props.major}.{props.minor}"
                })
        else:
            if "+cpu" in torch.__version__:
                diagnostics["recommendations"].append(
                    "当前安装的是PyTorch CPU版本，请卸载后安装GPU版本:\n"
                    "pip uninstall torch torchvision torchaudio -y\n"
                    "pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118"
                )
            elif torch.version.cuda is None:
                diagnostics["recommendations"].append(
                    "PyTorch未编译CUDA支持，请重新安装GPU版本:\n"
                    "pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118"
                )
            else:
                diagnostics["recommendations"].append(
                    f"PyTorch CUDA版本 {torch.version.cuda} 已安装，但无法使用GPU，请检查CUDA驱动"
                )
    else:
        diagnostics["recommendations"].append("未安装PyTorch，请先安装: pip install torch torchvision")
    
    return diagnostics


def verify_gpu_setup() -> Tuple[bool, str]:
    """验证GPU设置是否正确
    
    Returns:
        (是否成功, 详细信息)
    """
    if not TORCH_AVAILABLE:
        return False, "PyTorch未安装"
    
    messages = []
    
    # 检查PyTorch版本
    messages.append(f"✓ PyTorch版本: {torch.__version__}")
    
    # 检查CUDA是否可用
    if torch.cuda.is_available():
        messages.append(f"✓ CUDA可用: {torch.version.cuda}")
        messages.append(f"✓ GPU数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            messages.append(f"  GPU {i}: {name} ({memory_gb:.1f} GB)")
        
        # 测试GPU计算
        try:
            test_tensor = torch.randn(100, 100).cuda()
            result = torch.matmul(test_tensor, test_tensor)
            messages.append("✓ GPU计算测试通过")
            return True, "\n".join(messages)
        except Exception as e:
            messages.append(f"✗ GPU计算测试失败: {e}")
            return False, "\n".join(messages)
    else:
        messages.append("✗ CUDA不可用")
        
        if "+cpu" in torch.__version__:
            messages.append("  原因: 安装的是PyTorch CPU版本")
            messages.append("  解决: 卸载后安装GPU版本")
        elif torch.version.cuda is None:
            messages.append("  原因: PyTorch未编译CUDA支持")
            messages.append("  解决: 重新安装GPU版本的PyTorch")
        else:
            messages.append(f"  PyTorch CUDA版本: {torch.version.cuda}")
            messages.append("  原因: CUDA驱动或运行时问题")
        
        return False, "\n".join(messages)


@dataclass
class EnvironmentInfo:
    """环境信息数据类 - 增强版"""
    python_version: str = ""
    pytorch_version: str = ""
    ultralytics_version: str = ""
    cuda_available: bool = False
    cuda_version: str = ""
    gpu_name: str = ""
    gpu_memory: float = 0.0
    cpu_name: str = ""
    cpu_cores: int = 0
    memory_total: float = 0.0
    # GPU驱动信息
    nvidia_driver_version: str = ""
    nvidia_cuda_driver_version: str = ""
    gpu_list: List[Dict] = None
    
    def __post_init__(self):
        if self.gpu_list is None:
            self.gpu_list = []
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TrainingConfig:
    """训练配置数据类"""
    # 模型参数
    model_type: str = "yolov8n"
    pretrained: bool = True

    # 数据集参数
    dataset_path: str = ""
    dataset_name: str = ""
    dataset_description: str = ""  # 数据集描述
    dataset_categories: List[str] = None  # 数据集类别列表

    # 基本训练参数
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    learning_rate: float = 0.01

    # 优化器参数
    optimizer: str = "SGD"
    momentum: float = 0.937
    weight_decay: float = 0.0005

    # 学习率调度
    lr_scheduler: str = "linear"
    warmup_epochs: int = 3
    warmup_momentum: float = 0.8

    # 其他参数
    device: str = "cpu"
    workers: int = 0  # 默认禁用多进程，避免Windows共享内存问题
    seed: int = 0
    amp: bool = True
    cache: Union[bool, str] = True  # 支持 False, True, "disk"

    # 保存/加载
    save: bool = True  # 保存训练检查点和预测结果
    save_period: int = 100  # 每x轮次保存一次检查点（-1表示禁用）

    # 断点继续训练
    resume: bool = True  # 从最后一个检查点恢复训练

    # 高级参数
    patience: int = 200  # 早停耐心值
    close_mosaic: int = 10  # 最后几轮禁用mosaic

    # 图像增强参数
    hsv_h: float = 0.015  # HSV色调增强
    hsv_s: float = 0.7    # HSV饱和度增强
    hsv_v: float = 0.4    # HSV亮度增强
    degrees: float = 0.0  # 图像旋转角度
    translate: float = 0.1  # 图像平移比例
    scale: float = 0.5  # 图像缩放增益
    shear: float = 0.0  # 图像剪切角度
    fliplr: float = 0.5  # 左右翻转概率
    flipud: float = 0.0  # 上下翻转概率
    mosaic: float = 1.0  # Mosaic增强概率
    mixup: float = 0.0  # MixUp增强概率
    copy_paste: float = 0.0  # Copy-Paste增强概率

    # 超参数
    lrf: float = 0.01  # 最终学习率系数
    nbs: int = 64  # 名义批次大小

    # 损失权重
    box: float = 7.5  # 边界框损失权重
    cls: float = 0.5  # 分类损失权重
    dfl: float = 1.5  # 分布焦点损失权重

    # 其他高级参数
    single_cls: bool = False  # 单类别训练模式
    rect: bool = False  # 矩形训练
    cos_lr: bool = False  # 余弦学习率调度
    multi_scale: bool = False  # 多尺度训练
    freeze: int = 0  # 冻结层数

    def __post_init__(self):
        if self.dataset_categories is None:
            self.dataset_categories = []

    def to_dict(self) -> Dict:
        return asdict(self)

    def save_to_file(self, filepath: str):
        """保存配置到文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'TrainingConfig':
        """从文件加载配置"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)


class EnvironmentChecker(QThread):
    """环境检测线程 - 增强版"""
    
    check_progress = Signal(int, str)  # 进度百分比, 状态消息
    check_finished = Signal(bool, EnvironmentInfo, str)  # 是否成功, 环境信息, 消息
    dependency_missing = Signal(list)  # 缺少的依赖列表
    driver_info_ready = Signal(dict)  # GPU驱动信息
    
    def __init__(self, check_gpu: bool = True):
        super().__init__()
        self.check_gpu = check_gpu
        self.should_install = False
    
    def _get_nvidia_driver_details(self) -> Dict[str, Any]:
        """获取NVIDIA驱动详细信息"""
        info = {
            "driver_version": None,
            "cuda_driver_version": None,
            "gpu_list": [],
            "status": "unknown"
        }
        
        try:
            # 获取驱动版本
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                info["driver_version"] = result.stdout.strip().split('\n')[0]
            
            # 获取CUDA驱动版本
            result = subprocess.run(
                ["nvidia-smi"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.split('\n'):
                    if "CUDA Version:" in line:
                        info["cuda_driver_version"] = line.split("CUDA Version:")[1].strip().split()[0]
                        break
            
            # 获取GPU详细信息
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,pci.bus_id,compute_cap", 
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for i, line in enumerate(result.stdout.strip().split('\n')):
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 3:
                        info["gpu_list"].append({
                            "id": i,
                            "name": parts[0],
                            "memory": parts[1],
                            "pci_id": parts[2] if len(parts) > 2 else "N/A",
                            "compute_cap": parts[3] if len(parts) > 3 else "N/A"
                        })
                info["status"] = "ok"
        except Exception as e:
            info["status"] = f"error: {str(e)}"
        
        return info
    
    def run(self):
        """运行环境检测 - 支持_internal目录依赖检测"""
        env_info = EnvironmentInfo()
        missing_deps = []
        warnings = []
        driver_info = {}
        
        # 首先使用DependencyManager检测_internal目录中的依赖
        internal_deps_available = {}
        if DEPENDENCY_MANAGER_AVAILABLE:
            try:
                self.check_progress.emit(3, "检测_internal目录依赖...")
                dep_manager = DependencyManager()
                internal_status = dep_manager.check_internal_directory()
                
                # 检测每个必需依赖
                for pkg_name in LARGE_DEPENDENCIES.keys():
                    if LARGE_DEPENDENCIES[pkg_name].get("required", False):
                        is_installed = dep_manager.check_dependency_in_internal(pkg_name)
                        internal_deps_available[pkg_name] = is_installed
                        
            except Exception as e:
                print(f"检测_internal目录依赖时出错: {e}")
        
        try:
            # 1. 检测Python版本
            self.check_progress.emit(5, "检测Python版本...")
            env_info.python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            
            if sys.version_info < (3, 8):
                missing_deps.append("Python 3.8+")
            
            time.sleep(0.2)
            
            # 2. 检测NVIDIA驱动 (GPU训练模式下)
            if self.check_gpu:
                self.check_progress.emit(15, "检测NVIDIA驱动...")
                driver_info = self._get_nvidia_driver_details()
                self.driver_info_ready.emit(driver_info)
                
                if driver_info["status"] != "ok":
                    warnings.append("未检测到NVIDIA驱动，GPU训练需要NVIDIA显卡驱动")
                
                time.sleep(0.2)
            
            # 3. 检测PyTorch - 优先使用_internal目录检测结果
            self.check_progress.emit(30, "检测PyTorch...")
            
            # 首先检查_internal目录中是否有torch
            torch_in_internal = internal_deps_available.get("torch", False)
            
            if TORCH_AVAILABLE or torch_in_internal:
                if TORCH_AVAILABLE:
                    env_info.pytorch_version = torch.__version__
                else:
                    env_info.pytorch_version = "已安装(在_internal目录中)"
                
                # 如果torch在_internal目录中但无法导入，添加警告
                if torch_in_internal and not TORCH_AVAILABLE:
                    warnings.append("PyTorch已安装在_internal目录中，但需要重启程序才能使用")
                
                # 检查是否是GPU版本（GPU训练模式下）
                if self.check_gpu:
                    if "+cpu" in env_info.pytorch_version:
                        warnings.append("当前安装的是PyTorch CPU版本，GPU训练需要GPU版本")
                        if "torch" not in missing_deps:
                            missing_deps.append("torch")
                    elif not torch.cuda.is_available():
                        warnings.append("PyTorch未检测到CUDA支持，请检查CUDA安装")
            else:
                missing_deps.append("torch")
                missing_deps.append("torchvision")
            
            time.sleep(0.2)
            
            # 4. 检测Ultralytics - 优先使用_internal目录检测结果
            self.check_progress.emit(45, "检测Ultralytics...")
            
            # 首先检查_internal目录中是否有ultralytics
            ultralytics_in_internal = internal_deps_available.get("ultralytics", False)
            
            # 检查torch是否已安装（ultralytics依赖torch）
            torch_available = TORCH_AVAILABLE or torch_in_internal
            
            if (ULTRALYTICS_AVAILABLE or ultralytics_in_internal) and torch_available:
                if ULTRALYTICS_AVAILABLE:
                    import ultralytics
                    env_info.ultralytics_version = ultralytics.__version__
                else:
                    env_info.ultralytics_version = "已安装(在_internal目录中)"
                
                # 如果ultralytics在_internal目录中但无法导入，添加警告
                if ultralytics_in_internal and not ULTRALYTICS_AVAILABLE:
                    warnings.append("Ultralytics已安装在_internal目录中，但需要重启程序才能使用")
            else:
                # ultralytics缺失，或者torch缺失导致ultralytics无法使用
                if not torch_available:
                    # 如果torch缺失，ultralytics实际上无法使用
                    missing_deps.append("ultralytics")
                    warnings.append("由于缺少torch依赖，ultralytics无法使用")
                elif not (ULTRALYTICS_AVAILABLE or ultralytics_in_internal):
                    missing_deps.append("ultralytics")
            
            time.sleep(0.2)
            
            # 5. 检测系统资源
            self.check_progress.emit(60, "检测系统资源...")
            env_info.cpu_name = platform.processor() or "Unknown"
            env_info.cpu_cores = psutil.cpu_count(logical=False) or 0
            
            mem = psutil.virtual_memory()
            env_info.memory_total = mem.total / (1024**3)
            
            time.sleep(0.2)
            
            # 6. 检测GPU/CUDA详细信息
            if self.check_gpu:
                self.check_progress.emit(80, "检测GPU/CUDA...")
                if TORCH_AVAILABLE:
                    env_info.cuda_available = torch.cuda.is_available()
                    if env_info.cuda_available:
                        env_info.cuda_version = torch.version.cuda or "Unknown"
                        env_info.gpu_name = torch.cuda.get_device_name(0)
                        env_info.gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                        
                        # 验证CUDA版本兼容性
                        if env_info.cuda_version != "Unknown":
                            cuda_major = env_info.cuda_version.split('.')[0]
                            if int(cuda_major) < 11:
                                warnings.append(f"CUDA版本 {env_info.cuda_version} 较旧，建议使用CUDA 11.8或更高版本")
                            
                            # 检查驱动版本兼容性
                            if driver_info.get("driver_version"):
                                driver_major = driver_info["driver_version"].split('.')[0]
                                if int(driver_major) < 450:
                                    warnings.append(f"NVIDIA驱动版本 {driver_info['driver_version']} 较旧，建议升级到450.xx或更高版本")
                    else:
                        # CUDA不可用时的详细诊断
                        if hasattr(torch.version, 'cuda') and torch.version.cuda is None:
                            warnings.append("PyTorch未编译CUDA支持，需要重新安装GPU版本")
                        else:
                            warnings.append("CUDA驱动或运行时未正确安装")
                        
                        # 驱动已安装但PyTorch无法使用CUDA
                        if driver_info.get("status") == "ok":
                            warnings.append("检测到NVIDIA驱动，但PyTorch无法使用CUDA，建议重新安装PyTorch GPU版本")
            
            time.sleep(0.2)
            
            # 7. 完成
            self.check_progress.emit(100, "检测完成")
            
            # 构建结果消息
            if missing_deps:
                self.dependency_missing.emit(missing_deps)
                msg = f"缺少依赖: {', '.join(missing_deps)}"
                if warnings:
                    msg += f"\n警告: {'; '.join(warnings)}"
                self.check_finished.emit(False, env_info, msg)
            elif warnings:
                msg = "环境检测通过，但存在警告:\n" + "\n".join(f"• {w}" for w in warnings)
                self.check_finished.emit(True, env_info, msg)
            else:
                self.check_finished.emit(True, env_info, "环境检测通过")
                
        except Exception as e:
            self.check_finished.emit(False, env_info, f"检测失败: {str(e)}")


class DependencyInstaller(QThread):
    """依赖安装线程 - 支持Python 3.12，带实时进度显示
    
    使用CudaPyTorchManager来生成正确的PyTorch安装命令，
    确保CUDA版本与PyTorch版本的兼容性。
    """
    
    install_progress = Signal(int, str)  # 进度百分比, 状态消息
    install_log = Signal(str)  # 实时日志输出
    install_finished = Signal(bool, str)  # 是否成功, 消息
    
    def __init__(self, dependencies: List[str], use_gpu: bool = False, force_reinstall: bool = False, mirror_url: str = None):
        super().__init__()
        self.dependencies = dependencies
        self.use_gpu = use_gpu
        self.force_reinstall = force_reinstall
        self.mirror_url = mirror_url  # PyPI镜像源URL
        self.start_time = None
        self.total_size = 0
        self.downloaded_size = 0
        self.cuda_manager = CudaPyTorchManager()

    def _get_torch_install_cmd(self) -> List[str]:
        """根据CUDA版本和Python版本获取正确的PyTorch安装命令 - 支持自动版本回退"""
        # 检测CUDA版本
        cuda_ver, cuda_info = self.cuda_manager.detect_cuda_version()
        original_cuda_ver = cuda_ver
        
        # 如果不使用GPU或检测失败，使用CPU版本
        if not self.use_gpu or cuda_ver in ["cpu", "unknown"]:
            cuda_ver = "cpu"
        
        # 使用CudaPyTorchManager生成安装命令（启用自动版本回退）
        cmd, version_info, fallback_msg = self.cuda_manager.generate_install_command(
            cuda_ver, PackageManager.PIP, mirror_url=self.mirror_url, auto_fallback=True
        )
        
        # 显示版本回退信息
        if fallback_msg:
            self.install_log.emit(f"ℹ️ {fallback_msg}")
        
        # 如果发生了版本回退，显示原始版本和实际使用版本
        actual_cuda_ver = version_info.cuda_version
        if actual_cuda_ver != original_cuda_ver and original_cuda_ver not in ["cpu", "unknown"]:
            self.install_log.emit(f"📋 原始CUDA版本: {original_cuda_ver}")
            self.install_log.emit(f"📋 实际使用版本: {actual_cuda_ver}")
        
        self.install_log.emit(f"📋 选择PyTorch版本: {version_info.torch_version}")
        self.install_log.emit(f"📋 对应CUDA版本: {actual_cuda_ver}")
        
        return cmd
    
    def _format_time(self, seconds: float) -> str:
        """格式化时间显示"""
        if seconds < 60:
            return f"{int(seconds)}秒"
        elif seconds < 3600:
            return f"{int(seconds // 60)}分{int(seconds % 60)}秒"
        else:
            return f"{int(seconds // 3600)}小时{int((seconds % 3600) // 60)}分"
    
    def _parse_pip_output(self, line: str) -> Tuple[int, str, dict]:
        """解析pip输出，提取进度信息
        
        Returns:
            (progress, message, extra_info)
            progress: 0-100的进度值，0表示无进度信息
            message: 格式化后的消息
            extra_info: 额外信息字典，包含下载进度、速度等
        """
        progress = 0
        message = line.strip()
        extra_info = {}
        
        # 调试：输出原始行内容
        if line and not line.startswith(' ') and not line.startswith('\t'):
            print(f"[PIP DEBUG] {line[:100]}")
        
        # 匹配下载进度行: "Downloading torch-2.5.1+cu118-cp312-cp312-win_amd64.whl (2700.1 MB)"
        if "Downloading" in line and "(" in line and ")" in line:
            # 尝试提取包名和大小
            match = re.search(r'Downloading\s+(\S+)\s+\(([^)]+)\)', line)
            if match:
                package = match.group(1)
                size = match.group(2)
                # 检查是否包含进度信息 (例如: "(2.7 GB 12% 15.2 MB/s 00:02:15)")
                progress_match = re.search(r'(\d+)%\s+([\d.]+\s+MB/s)\s+(\d+:\d+:\d+|\d+:\d+)', line)
                if progress_match:
                    # 包含进度信息
                    percent = int(progress_match.group(1))
                    speed = progress_match.group(2)
                    eta = progress_match.group(3)
                    message = f"📥 下载中 {percent}% | {speed} | 剩余 {eta}"
                    progress = percent
                    extra_info['percent'] = percent
                    extra_info['speed'] = speed
                    extra_info['eta'] = eta
                    extra_info['status'] = 'downloading'
                else:
                    # 仅包含大小信息
                    message = f"📥 开始下载 {package} ({size})"
                    extra_info['package'] = package
                    extra_info['total_size'] = size
                    extra_info['status'] = 'started'
        
        # 匹配单独一行的下载进度 (pip有时会分行输出)
        elif re.search(r'^\s*(\d+)%', line) and ('MB/s' in line or 'kB/s' in line):
            match = re.search(r'(\d+)%\s+([\d.]+\s+(?:MB|kB)/s)\s+(\d+:\d+:\d+|\d+:\d+)', line)
            if match:
                percent = int(match.group(1))
                speed = match.group(2)
                eta = match.group(3)
                message = f"📥 下载中 {percent}% | {speed} | 剩余 {eta}"
                progress = percent
                extra_info['percent'] = percent
                extra_info['speed'] = speed
                extra_info['eta'] = eta
                extra_info['status'] = 'downloading'
        
        # 匹配Collecting行
        elif line.startswith("Collecting"):
            package = line.replace("Collecting", "").strip()
            message = f"📦 正在获取 {package}"
            extra_info['status'] = 'collecting'
        
        # 匹配Installing行
        elif "Installing collected packages" in line:
            packages = line.split(":")[-1].strip()
            message = f"📦 正在安装: {packages}"
            extra_info['status'] = 'installing'
        
        # 匹配Successfully installed
        elif "Successfully installed" in line:
            packages = line.split(":")[-1].strip()
            message = f"✅ 安装成功: {packages}"
            progress = 100
            extra_info['status'] = 'completed'
        
        # 匹配Requirement already satisfied
        elif "Requirement already satisfied" in line:
            package = line.split(":")[0].replace("Requirement already satisfied:", "").strip()
            message = f"✓ {package} 已安装"
            extra_info['status'] = 'already_installed'
        
        # 匹配错误
        elif "ERROR" in line or "error" in line.lower():
            message = f"❌ 错误: {line}"
            extra_info['status'] = 'error'
        
        return progress, message, extra_info
    
    def _run_pip_with_progress(self, cmd: List[str], start_progress: int, end_progress: int, description: str) -> Tuple[bool, str]:
        """运行pip命令并实时报告进度 - 增强版下载进度显示"""
        self.install_log.emit(f"🚀 {description}")
        self.install_log.emit(f"💻 执行命令: {' '.join(cmd)}")

        try:
            # 使用Popen实现实时输出
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                creationflags=subprocess.CREATE_NO_WINDOW
            )

            output_lines = []
            last_status = "准备中..."
            current_download = None  # 当前下载的包信息
            download_progress = 0    # 当前下载进度

            # 进度更新线程
            import threading
            stop_progress = threading.Event()

            def update_progress():
                """定期更新进度条"""
                step = 0
                while not stop_progress.is_set():
                    # 根据下载状态计算进度
                    if current_download and download_progress > 0:
                        # 如果有下载进度，使用实际进度
                        progress_range = end_progress - start_progress
                        current_p = start_progress + int((download_progress / 100) * progress_range * 0.8)
                        self.install_progress.emit(current_p, f"{description} - {last_status}")
                    else:
                        # 否则使用模拟进度
                        progress = min(start_progress + step, end_progress - 10)
                        self.install_progress.emit(progress, f"{description} - {last_status}")
                    
                    step = min(step + 1, 20)
                    stop_progress.wait(0.5)  # 每0.5秒更新一次

            # 启动进度更新线程
            progress_thread = threading.Thread(target=update_progress)
            progress_thread.daemon = True
            progress_thread.start()

            try:
                while True:
                    line = process.stdout.readline()
                    if not line and process.poll() is not None:
                        break

                    if line:
                        line = line.rstrip()
                        output_lines.append(line)

                        # 解析pip输出，提取下载进度信息
                        # 格式1: "Downloading package-name (size)"
                        # 格式2: "   ━━━━━━━━━━━━━━━━━━━━━━━━ 100% 50.5 MB/s eta 0:00:00"
                        # 格式3: "Downloading package-name-1.0.0-py3-none-any.whl.metadata (2.3 kB)"
                        
                        if "Downloading" in line and "(" in line:
                            # 开始下载新包
                            match = re.search(r'Downloading\s+(\S+)', line)
                            if match:
                                pkg_name = match.group(1)[:40]  # 截断包名
                                current_download = pkg_name
                                # 提取文件大小
                                size_match = re.search(r'\(([\d.]+\s*(?:kB|MB|GB))\)', line)
                                size_str = f" ({size_match.group(1)})" if size_match else ""
                                last_status = f"📥 下载 {pkg_name}{size_str}"
                                download_progress = 0
                                self.install_log.emit(f"⬇️ 开始下载: {pkg_name}{size_str}")
                        
                        elif re.search(r'\d+%', line) and ('MB/s' in line or 'kB/s' in line or 'GB/s' in line):
                            # 下载进度行
                            progress_match = re.search(r'(\d+)%', line)
                            speed_match = re.search(r'([\d.]+\s*(?:MB|kB|GB)/s)', line)
                            eta_match = re.search(r'eta\s+(\d+:\d+:\d+|\d+:\d+)', line)
                            
                            if progress_match:
                                download_progress = int(progress_match.group(1))
                                progress_str = f"{download_progress}%"
                                speed_str = f" | {speed_match.group(1)}" if speed_match else ""
                                eta_str = f" | 剩余{eta_match.group(1)}" if eta_match else ""
                                
                                last_status = f"📥 {current_download or '下载中'} {progress_str}{speed_str}{eta_str}"
                                
                                # 每10%或完成时记录日志
                                if download_progress % 10 == 0 or download_progress >= 100:
                                    self.install_log.emit(f"📊 {last_status}")
                        
                        elif "Collecting" in line:
                            pkg = line.replace("Collecting", "").strip()[:40]
                            last_status = f"📦 收集依赖: {pkg}"
                            self.install_log.emit(f"📦 Collecting: {pkg}")
                        
                        elif "Requirement already satisfied" in line:
                            pkg = line.split(":")[0].replace("Requirement already satisfied", "").strip()[:40]
                            last_status = f"✓ {pkg} 已安装"
                            self.install_log.emit(f"✓ {pkg} 已安装")
                        
                        elif "Installing collected packages" in line:
                            pkgs = line.split(":")[-1].strip()[:50]
                            last_status = f"🔧 安装中: {pkgs}"
                            download_progress = 90  # 安装阶段设为90%
                            self.install_log.emit(f"🔧 Installing: {pkgs}")
                        
                        elif "Successfully installed" in line:
                            pkgs = line.split(":")[-1].strip()[:50]
                            last_status = f"✅ 安装成功"
                            download_progress = 100
                            self.install_log.emit(f"✅ Successfully installed: {pkgs}")
                        
                        elif "ERROR" in line or "error" in line.lower():
                            last_status = f"❌ 错误"
                            self.install_log.emit(f"❌ {line}")
                        
                        elif line.strip() and not line.startswith(' '):
                            # 其他重要输出
                            self.install_log.emit(line)

            finally:
                stop_progress.set()
                progress_thread.join(timeout=2)

            # 等待进程完成
            return_code = process.wait()

            # 最终进度
            if return_code == 0:
                self.install_progress.emit(end_progress, f"{description} - 完成")
            else:
                self.install_progress.emit(start_progress, f"{description} - 失败")

            if return_code != 0:
                error_output = '\n'.join(output_lines[-10:])
                return False, f"安装失败:\n{error_output}"

            return True, "安装成功"

        except Exception as e:
            return False, f"执行异常: {str(e)}"
    
    def run(self):
        """运行安装 - 带详细进度"""
        self.start_time = time.time()
        
        try:
            # 统计需要安装的依赖
            deps_to_install = []
            
            # 检查PyTorch相关依赖
            if "torch" in self.dependencies or self.force_reinstall:
                deps_to_install.append("PyTorch")
            
            # 检查其他依赖
            other_deps = [d for d in self.dependencies if d not in ["torch", "torchvision", "torchaudio"]]
            deps_to_install.extend(other_deps)
            
            total_deps = len(deps_to_install)
            self.install_log.emit(f"📋 安装计划: 共 {total_deps} 个组件")
            self.install_log.emit(f"   - {', '.join(deps_to_install)}")
            self.install_log.emit(f"⏱️ 预计安装时间: 10-30分钟 (取决于网络速度)")
            self.install_log.emit("-" * 50)
            
            # 安装PyTorch (GPU或CPU版本)
            if "torch" in self.dependencies or self.force_reinstall:
                self.install_progress.emit(2, "正在卸载现有PyTorch...")
                self.install_log.emit("🗑️ 正在卸载现有PyTorch...")
                
                # 卸载现有的torch
                try:
                    uninstall_result = subprocess.run(
                        [sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"],
                        capture_output=True, text=True, timeout=60
                    )
                    self.install_log.emit("✅ 卸载完成")
                except Exception as e:
                    self.install_log.emit(f"⚠️ 卸载警告: {e}")
                
                # 获取正确的安装命令
                install_cmd = self._get_torch_install_cmd()
                
                # 确定版本描述
                if self.use_gpu:
                    version_desc = f"PyTorch GPU版本 (CUDA 11.8)"
                else:
                    version_desc = f"PyTorch CPU版本"
                
                # 安装PyTorch并显示实时进度
                success, message = self._run_pip_with_progress(
                    install_cmd, 
                    5, 50, 
                    f"安装{version_desc} (Python {sys.version_info.major}.{sys.version_info.minor})"
                )
                
                if not success:
                    self.install_finished.emit(False, f"PyTorch安装失败: {message}")
                    return
                
                self.install_log.emit(f"✅ {version_desc}安装成功")
                self.install_progress.emit(50, "PyTorch安装完成")
            
            # 处理其他依赖
            if other_deps:
                self.install_log.emit(f"📦 开始安装其他依赖: {', '.join(other_deps)}")

                for i, dep in enumerate(other_deps):
                    start_p = 50 + int((i / len(other_deps)) * 45)
                    end_p = 50 + int(((i + 1) / len(other_deps)) * 45)

                    # 构建安装命令，添加镜像源
                    install_cmd = [sys.executable, "-m", "pip", "install", "--progress-bar", "on"]
                    if self.mirror_url:
                        install_cmd.extend(["-i", self.mirror_url])
                    install_cmd.append(dep)

                    success, message = self._run_pip_with_progress(
                        install_cmd,
                        start_p, end_p,
                        f"安装 {dep} ({i+1}/{len(other_deps)})"
                    )

                    if not success:
                        self.install_finished.emit(False, f"安装 {dep} 失败: {message}")
                        return
            
            # 计算总用时
            total_time = time.time() - self.start_time
            time_str = self._format_time(total_time)
            
            self.install_log.emit("-" * 50)
            self.install_log.emit(f"✅ 所有依赖安装成功！总用时: {time_str}")
            self.install_progress.emit(100, f"安装完成 (用时: {time_str})")
            self.install_finished.emit(True, f"所有依赖安装成功！总用时: {time_str}")
            
        except subprocess.TimeoutExpired:
            elapsed = time.time() - self.start_time
            self.install_log.emit(f"⏱️ 安装超时 (已用时: {self._format_time(elapsed)})")
            self.install_finished.emit(False, "安装超时，请检查网络连接")
        except Exception as e:
            self.install_log.emit(f"❌ 安装异常: {str(e)}")
            self.install_finished.emit(False, f"安装失败: {str(e)}")


class ModelDownloadThread(QThread):
    """模型下载线程"""

    progress = Signal(int, str)  # 进度百分比, 下载速度
    finished = Signal(str)  # 模型名称
    error = Signal(str)  # 错误信息

    def __init__(self, url: str, save_path: Path, model_name: str):
        super().__init__()
        self.url = url
        self.save_path = save_path
        self.model_name = model_name
        self._is_cancelled = False

    def run(self):
        """执行下载"""
        try:
            import urllib.request
            import time

            # 创建请求
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            req = urllib.request.Request(self.url, headers=headers)

            # 打开连接
            with urllib.request.urlopen(req, timeout=30) as response:
                total_size = int(response.headers.get('Content-Length', 0))
                downloaded = 0
                chunk_size = 8192
                start_time = time.time()

                # 确保目录存在
                self.save_path.parent.mkdir(parents=True, exist_ok=True)

                # 下载文件
                with open(self.save_path, 'wb') as f:
                    while True:
                        if self._is_cancelled:
                            # 删除未完成的文件
                            if self.save_path.exists():
                                self.save_path.unlink()
                            return

                        chunk = response.read(chunk_size)
                        if not chunk:
                            break

                        f.write(chunk)
                        downloaded += len(chunk)

                        # 计算进度和速度
                        if total_size > 0:
                            percent = int((downloaded / total_size) * 100)
                            elapsed = time.time() - start_time
                            speed = downloaded / elapsed if elapsed > 0 else 0

                            # 格式化速度
                            if speed > 1024 * 1024:
                                speed_str = f"{speed / (1024 * 1024):.1f} MB/s"
                            elif speed > 1024:
                                speed_str = f"{speed / 1024:.1f} KB/s"
                            else:
                                speed_str = f"{speed:.1f} B/s"

                            self.progress.emit(percent, speed_str)

            # 下载完成
            self.finished.emit(self.model_name)

        except Exception as e:
            # 删除未完成的文件
            if self.save_path.exists():
                try:
                    self.save_path.unlink()
                except:
                    pass
            self.error.emit(str(e))

    def cancel(self):
        """取消下载"""
        self._is_cancelled = True


class TrainingCurvesWidget(QWidget):
    """训练曲线显示组件 - 现代化美观的曲线显示"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.csv_path = None
        self.data = {
            'epochs': [],
            'box_loss': [],
            'cls_loss': [],
            'dfl_loss': [],
            'map50': [],
            'map50_95': []
        }
        self.best_values = {
            'box_loss': float('inf'),
            'cls_loss': float('inf'),
            'dfl_loss': float('inf'),
            'map50': 0.0,
            'map50_95': 0.0
        }
        self._setup_font()
        self._setup_ui()

    def _setup_font(self):
        """设置matplotlib中文字体"""
        if not MATPLOTLIB_AVAILABLE:
            return

        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        # 尝试设置中文字体
        chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei']
        font_found = False

        for font_name in chinese_fonts:
            try:
                # 检查字体是否可用
                font_path = font_manager.findfont(font_name, fallback_to_default=False)
                if font_path and font_name.lower() in font_path.lower():
                    plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                    font_found = True
                    print(f"使用字体: {font_name}")
                    break
            except:
                continue

        if not font_found:
            # 尝试从系统获取可用的中文字体
            try:
                fonts = font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
                for font in fonts:
                    try:
                        prop = font_manager.FontProperties(fname=font)
                        font_name = prop.get_name()
                        # 检查字体名称是否包含中文相关关键词
                        if any(keyword in font.lower() for keyword in ['simhei', 'simsun', 'yahei', 'microsoft', 'noto', 'cjk', 'chinese', 'hei', 'song']):
                            plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                            print(f"使用系统字体: {font_name}")
                            font_found = True
                            break
                    except:
                        continue
            except Exception as e:
                print(f"查找中文字体失败: {e}")

        # 解决负号显示问题
        plt.rcParams['axes.unicode_minus'] = False

        if not font_found:
            print("警告: 未找到中文字体，将使用英文标签")

    def _get_text(self, chinese_text, english_text):
        """获取文本，根据字体支持情况返回中文或英文"""
        if not MATPLOTLIB_AVAILABLE:
            return english_text

        # 检查当前字体是否支持中文
        try:
            import matplotlib.pyplot as plt
            font_name = plt.rcParams['font.sans-serif'][0] if plt.rcParams['font.sans-serif'] else 'DejaVu Sans'
            # 如果是默认字体，使用英文
            if font_name in ['DejaVu Sans', 'Bitstream Vera Sans']:
                return english_text
            return chinese_text
        except:
            return english_text

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        if not MATPLOTLIB_AVAILABLE:
            # matplotlib不可用时的提示
            label = QLabel("⚠️ matplotlib未安装，无法显示训练曲线\n\n请运行: pip install matplotlib")
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("color: #ff9800; font-size: 14px;")
            layout.addWidget(label)
            return

        # 创建matplotlib图形 - 使用GridSpec实现更好的分布式布局
        self.figure = Figure(figsize=(10, 8), dpi=100)

        # 使用GridSpec创建分布式布局，避免重叠
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(2, 1, figure=self.figure, hspace=0.4, top=0.92, bottom=0.1, left=0.12, right=0.92)

        # 创建子图
        self.ax_loss = self.figure.add_subplot(gs[0, 0])
        self.ax_map = self.figure.add_subplot(gs[1, 0])

        # 应用主题样式
        self._apply_theme_style()

        # 创建画布
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        # 初始化空线条
        self.lines = {
            'box_loss': None,
            'cls_loss': None,
            'dfl_loss': None,
            'map50': None,
            'map50_95': None
        }

    def _apply_theme_style(self):
        """应用主题样式 - 根据当前主题设置颜色"""
        if not MATPLOTLIB_AVAILABLE:
            return

        # 检测当前主题（通过检查父窗口或应用程序的调色板）
        # 首先尝试获取父窗口的调色板，如果没有则使用应用程序的调色板
        from PySide6.QtWidgets import QApplication
        parent = self.parent()
        if parent:
            palette = parent.palette()
        else:
            app = QApplication.instance()
            if app:
                palette = app.palette()
            else:
                palette = self.palette()
        
        # 获取窗口背景色的亮度来判断主题
        bg_color = palette.color(palette.ColorRole.Window)
        # 如果背景色亮度大于128，认为是浅色主题
        is_light_theme = bg_color.lightness() > 128

        if is_light_theme:
            # 浅色主题颜色
            figure_bg = '#f5f5f5'
            axes_bg = '#ffffff'
            text_color = '#333333'
            grid_color = '#cccccc'
            spine_color = '#666666'
        else:
            # 深色主题颜色
            figure_bg = '#1e1e1e'
            axes_bg = '#2d2d2d'
            text_color = '#ffffff'
            grid_color = '#666666'
            spine_color = '#ffffff'

        # 应用颜色到图表
        self.figure.patch.set_facecolor(figure_bg)

        for ax in [self.ax_loss, self.ax_map]:
            ax.set_facecolor(axes_bg)
            ax.tick_params(colors=text_color)
            ax.xaxis.label.set_color(text_color)
            ax.yaxis.label.set_color(text_color)
            ax.title.set_color(text_color)
            ax.grid(True, alpha=0.3, color=grid_color)
            ax.spines['bottom'].set_color(spine_color)
            ax.spines['top'].set_color(spine_color)
            ax.spines['left'].set_color(spine_color)
            ax.spines['right'].set_color(spine_color)

        # 更新标题和标签
        self.ax_loss.set_title(self._get_text('训练损失曲线', 'Training Loss Curves'), fontsize=12, fontweight='bold', color=text_color, pad=10)
        self.ax_loss.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=text_color)
        self.ax_loss.set_ylabel(self._get_text('损失值', 'Loss'), fontsize=10, color=text_color)

        self.ax_map.set_title(self._get_text('mAP指标曲线', 'mAP Metrics Curves'), fontsize=12, fontweight='bold', color=text_color, pad=10)
        self.ax_map.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=text_color)
        self.ax_map.set_ylabel(self._get_text('mAP值', 'mAP Value'), fontsize=10, color=text_color)

    def update_theme(self):
        """更新主题 - 供外部调用以刷新图表主题"""
        if MATPLOTLIB_AVAILABLE:
            self._apply_theme_style()
            self.canvas.draw()

    def set_csv_path(self, csv_path: str):
        """设置CSV文件路径 - 空路径时清空曲线"""
        self.csv_path = csv_path
        if not csv_path:
            # 清空数据并重绘空曲线
            self.data = {
                'epochs': [],
                'box_loss': [],
                'cls_loss': [],
                'dfl_loss': [],
                'map50': [],
                'map50_95': []
            }
            self.best_values = {
                'box_loss': float('inf'),
                'cls_loss': float('inf'),
                'dfl_loss': float('inf'),
                'map50': 0.0,
                'map50_95': 0.0
            }
            self._update_curves()
        else:
            self._load_data()

    def _load_data(self):
        """从CSV文件加载数据"""
        if not self.csv_path or not os.path.exists(self.csv_path):
            return

        try:
            with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                self.data = {
                    'epochs': [],
                    'box_loss': [],
                    'cls_loss': [],
                    'dfl_loss': [],
                    'map50': [],
                    'map50_95': []
                }

                for row in reader:
                    try:
                        # epoch 从 0-based 转换为 1-based 显示
                        epoch_val = int(row.get('epoch', 0)) + 1
                        self.data['epochs'].append(epoch_val)
                        self.data['box_loss'].append(float(row.get('train/box_loss', 0)))
                        self.data['cls_loss'].append(float(row.get('train/cls_loss', 0)))
                        self.data['dfl_loss'].append(float(row.get('train/dfl_loss', 0)))
                        self.data['map50'].append(float(row.get('metrics/mAP50(B)', 0)))
                        self.data['map50_95'].append(float(row.get('metrics/mAP50-95(B)', 0)))
                    except (ValueError, KeyError):
                        continue

                # 更新最佳值
                if self.data['box_loss']:
                    self.best_values['box_loss'] = min(self.data['box_loss'])
                if self.data['cls_loss']:
                    self.best_values['cls_loss'] = min(self.data['cls_loss'])
                if self.data['dfl_loss']:
                    self.best_values['dfl_loss'] = min(self.data['dfl_loss'])
                if self.data['map50']:
                    self.best_values['map50'] = max(self.data['map50'])
                if self.data['map50_95']:
                    self.best_values['map50_95'] = max(self.data['map50_95'])

            self._update_curves()
        except Exception as e:
            print(f"加载训练数据失败: {e}")

    def _get_theme_colors(self):
        """获取当前主题的颜色配置"""
        # 首先尝试获取父窗口的调色板，如果没有则使用应用程序的调色板
        from PySide6.QtWidgets import QApplication
        parent = self.parent()
        if parent:
            palette = parent.palette()
        else:
            app = QApplication.instance()
            if app:
                palette = app.palette()
            else:
                palette = self.palette()
        
        bg_color = palette.color(palette.ColorRole.Window)
        is_light_theme = bg_color.lightness() > 128

        if is_light_theme:
            return {
                'axes_bg': '#ffffff',
                'text_color': '#333333',
                'grid_color': '#cccccc',
                'spine_color': '#666666',
                'legend_bg': '#ffffff',
                'annotation_bg': '#ffffff'
            }
        else:
            return {
                'axes_bg': '#2d2d2d',
                'text_color': '#ffffff',
                'grid_color': '#666666',
                'spine_color': '#ffffff',
                'legend_bg': '#2d2d2d',
                'annotation_bg': '#2d2d2d'
            }

    def _update_curves(self):
        """更新曲线显示 - 添加最优值标记"""
        if not MATPLOTLIB_AVAILABLE:
            return

        # 获取当前主题颜色
        theme_colors = self._get_theme_colors()

        # 清除之前的线条（无论是否有数据都要清空）
        self.ax_loss.clear()
        self.ax_map.clear()

        # 如果没有数据，只重绘空坐标轴
        if not self.data['epochs']:
            # 重新设置样式
            for ax in [self.ax_loss, self.ax_map]:
                ax.set_facecolor(theme_colors['axes_bg'])
                ax.tick_params(colors=theme_colors['text_color'])
                ax.xaxis.label.set_color(theme_colors['text_color'])
                ax.yaxis.label.set_color(theme_colors['text_color'])
                ax.title.set_color(theme_colors['text_color'])
                ax.grid(True, alpha=0.3, color=theme_colors['grid_color'])
                ax.spines['bottom'].set_color(theme_colors['spine_color'])
                ax.spines['top'].set_color(theme_colors['spine_color'])
                ax.spines['left'].set_color(theme_colors['spine_color'])
                ax.spines['right'].set_color(theme_colors['spine_color'])

            # 设置标题和标签
            self.ax_loss.set_title(self._get_text('训练损失曲线', 'Training Loss Curves'), fontsize=12, fontweight='bold', color=theme_colors['text_color'], pad=10)
            self.ax_loss.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=theme_colors['text_color'])
            self.ax_loss.set_ylabel(self._get_text('损失值', 'Loss'), fontsize=10, color=theme_colors['text_color'])

            self.ax_map.set_title(self._get_text('mAP指标曲线', 'mAP Metrics Curves'), fontsize=12, fontweight='bold', color=theme_colors['text_color'], pad=10)
            self.ax_map.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=theme_colors['text_color'])
            self.ax_map.set_ylabel(self._get_text('mAP值', 'mAP Value'), fontsize=10, color=theme_colors['text_color'])

            # 刷新画布
            self.canvas.draw()
            return

        epochs = self.data['epochs']

        # 重新设置样式
        for ax in [self.ax_loss, self.ax_map]:
            ax.set_facecolor(theme_colors['axes_bg'])
            ax.tick_params(colors=theme_colors['text_color'])
            ax.xaxis.label.set_color(theme_colors['text_color'])
            ax.yaxis.label.set_color(theme_colors['text_color'])
            ax.title.set_color(theme_colors['text_color'])
            ax.grid(True, alpha=0.3, color=theme_colors['grid_color'])
            ax.spines['bottom'].set_color(theme_colors['spine_color'])
            ax.spines['top'].set_color(theme_colors['spine_color'])
            ax.spines['left'].set_color(theme_colors['spine_color'])
            ax.spines['right'].set_color(theme_colors['spine_color'])

        # 设置标题和标签
        self.ax_loss.set_title(self._get_text('训练损失曲线', 'Training Loss Curves'), fontsize=12, fontweight='bold', color=theme_colors['text_color'], pad=10)
        self.ax_loss.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=theme_colors['text_color'])
        self.ax_loss.set_ylabel(self._get_text('损失值', 'Loss'), fontsize=10, color=theme_colors['text_color'])

        self.ax_map.set_title(self._get_text('mAP指标曲线', 'mAP Metrics Curves'), fontsize=12, fontweight='bold', color=theme_colors['text_color'], pad=10)
        self.ax_map.set_xlabel(self._get_text('轮次 (Epoch)', 'Epoch'), fontsize=10, color=theme_colors['text_color'])
        self.ax_map.set_ylabel(self._get_text('mAP值', 'mAP Value'), fontsize=10, color=theme_colors['text_color'])

        # 绘制损失曲线
        if self.data['box_loss']:
            self.ax_loss.plot(epochs, self.data['box_loss'], 'b-', label='box_loss', linewidth=2)
        if self.data['cls_loss']:
            self.ax_loss.plot(epochs, self.data['cls_loss'], 'r-', label='cls_loss', linewidth=2)
        if self.data['dfl_loss']:
            self.ax_loss.plot(epochs, self.data['dfl_loss'], 'g-', label='dfl_loss', linewidth=2)

        self.ax_loss.legend(loc='upper right', facecolor=theme_colors['legend_bg'], edgecolor=theme_colors['spine_color'], labelcolor=theme_colors['text_color'])

        # 绘制mAP曲线并标记最优值
        if self.data['map50']:
            self.ax_map.plot(epochs, self.data['map50'], 'c-', label='mAP50', linewidth=2)
            # 标记mAP50最优值
            best_map50 = max(self.data['map50'])
            best_map50_idx = self.data['map50'].index(best_map50)
            best_map50_epoch = epochs[best_map50_idx]
            self.ax_map.plot(best_map50_epoch, best_map50, 'c*', markersize=15, markeredgecolor=theme_colors['spine_color'], markeredgewidth=1)
            self.ax_map.annotate(f'Best: {best_map50:.4f}\n@Epoch {best_map50_epoch}',
                                xy=(best_map50_epoch, best_map50),
                                xytext=(10, 10), textcoords='offset points',
                                fontsize=9, color='cyan',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor=theme_colors['annotation_bg'], edgecolor='cyan', alpha=0.8))

        if self.data['map50_95']:
            self.ax_map.plot(epochs, self.data['map50_95'], 'm-', label='mAP50-95', linewidth=2)
            # 标记mAP50-95最优值
            best_map5095 = max(self.data['map50_95'])
            best_map5095_idx = self.data['map50_95'].index(best_map5095)
            best_map5095_epoch = epochs[best_map5095_idx]
            self.ax_map.plot(best_map5095_epoch, best_map5095, 'm*', markersize=15, markeredgecolor=theme_colors['spine_color'], markeredgewidth=1)
            self.ax_map.annotate(f'Best: {best_map5095:.4f}\n@Epoch {best_map5095_epoch}',
                                xy=(best_map5095_epoch, best_map5095),
                                xytext=(10, -30), textcoords='offset points',
                                fontsize=9, color='magenta',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor=theme_colors['annotation_bg'], edgecolor='magenta', alpha=0.8))

        self.ax_map.legend(loc='lower right', facecolor=theme_colors['legend_bg'], edgecolor=theme_colors['spine_color'], labelcolor=theme_colors['text_color'])

        # 刷新画布 (GridSpec已处理布局，不需要tight_layout)
        self.canvas.draw()

    def refresh(self):
        """刷新数据"""
        self._load_data()

    def get_best_values(self) -> dict:
        """获取最佳值"""
        return self.best_values.copy()


class TrainingWorker(QThread):
    """训练工作线程"""

    # 信号定义
    epoch_started = Signal(int)  # 当前轮次
    epoch_finished = Signal(int, dict)  # 轮次, 指标
    batch_progress = Signal(int, int, int)  # 当前batch, 总batch, 当前epoch
    metrics_updated = Signal(dict)  # 训练指标
    log_message = Signal(str)  # 日志消息
    training_finished = Signal(bool, str, dict)  # 是否成功, 消息, 最终结果
    resource_usage = Signal(dict)  # 资源使用情况
    csv_path_updated = Signal(str)  # CSV文件路径更新
    
    def __init__(self, config: TrainingConfig, env_info: EnvironmentInfo):
        super().__init__()
        self.config = config
        self.env_info = env_info
        self.is_running = False
        self.is_paused = False
        self.should_stop = False
        self.model = None
        self.start_time = None
        self.metrics_history = []
        self.log_messages = []  # 收集所有日志消息
    
    def run(self):
        """运行训练 - 捕获并同步终端日志"""
        self.is_running = True
        self.start_time = time.time()
        final_results = {}

        # 创建日志捕获器
        class LogCapture:
            def __init__(self, emit_func, log_list):
                self.emit_func = emit_func
                self.log_list = log_list
                self.buffer = ""
                import re
                # 匹配ANSI转义字符
                self.ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

            def write(self, text):
                if text:
                    # 去除ANSI转义字符
                    text = self.ansi_escape.sub('', text)
                    self.buffer += text
                    if '\n' in self.buffer:
                        lines = self.buffer.split('\n')
                        for line in lines[:-1]:
                            line = line.strip()
                            if line:
                                self.emit_func(line)
                                self.log_list.append(line)
                        self.buffer = lines[-1]

            def flush(self):
                if self.buffer.strip():
                    text = self.ansi_escape.sub('', self.buffer.strip())
                    self.emit_func(text)
                    self.log_list.append(text)
                    self.buffer = ""

            def close(self):
                # 确保缓冲区内容被刷新
                self.flush()

        # 清空之前的日志
        self.log_messages.clear()

        # 初始化变量（必须在try块外，确保finally块可以访问）
        save_dir = None
        final_results = {}

        # 重定向stdout和stderr
        log_capture = LogCapture(self.log_message.emit, self.log_messages)
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = log_capture
        sys.stderr = log_capture

        try:
            self.log_message.emit("正在初始化训练...")

            # 检查必要的库
            if not ULTRALYTICS_AVAILABLE:
                raise ImportError("Ultralytics库未安装")

            # 加载模型
            self.log_message.emit(f"加载模型: {self.config.model_type}")
            model_path = self.config.model_type if not self.config.pretrained else f"{self.config.model_type}.pt"
            self.model = YOLO(model_path)
            
            # 准备训练参数
            device = "0" if self.config.device == "gpu" and self.env_info.cuda_available else "cpu"
            
            train_args = {
                'data': self.config.dataset_path,
                'epochs': self.config.epochs,
                'batch': self.config.batch_size,
                'imgsz': self.config.img_size,
                'lr0': self.config.learning_rate,
                'lrf': self.config.lrf,
                'momentum': self.config.momentum,
                'weight_decay': self.config.weight_decay,
                'warmup_epochs': self.config.warmup_epochs,
                'warmup_momentum': self.config.warmup_momentum,
                'optimizer': self.config.optimizer,
                'device': device,
                'workers': self.config.workers,
                'seed': self.config.seed,
                'amp': self.config.amp,
                'cache': self.config.cache,
                'project': 'runs/train',
                'name': f'exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                'exist_ok': True,
                'pretrained': self.config.pretrained,
                'verbose': False,
                'resume': self.config.resume,
                'save': self.config.save,
                'save_period': self.config.save_period if self.config.save_period > 0 else -1,
                'patience': self.config.patience,
                'close_mosaic': self.config.close_mosaic,
                'nbs': self.config.nbs,
                # 图像增强参数
                'hsv_h': self.config.hsv_h,
                'hsv_s': self.config.hsv_s,
                'hsv_v': self.config.hsv_v,
                'degrees': self.config.degrees,
                'translate': self.config.translate,
                'scale': self.config.scale,
                'shear': self.config.shear,
                'fliplr': self.config.fliplr,
                'flipud': self.config.flipud,
                'mosaic': self.config.mosaic,
                'mixup': self.config.mixup,
                'copy_paste': self.config.copy_paste,
                # 超参数
                'box': self.config.box,
                'cls': self.config.cls,
                'dfl': self.config.dfl,
                # 其他高级参数
                'single_cls': getattr(self.config, 'single_cls', False),
                'rect': getattr(self.config, 'rect', False),
                'cos_lr': getattr(self.config, 'cos_lr', False),
                'multi_scale': getattr(self.config, 'multi_scale', False),
                'freeze': getattr(self.config, 'freeze', 0),
            }
            
            # 打印详细的训练参数
            self.log_message.emit("=" * 60)
            if self.config.resume:
                self.log_message.emit("🚀 继续训练（从检查点恢复）...")
            else:
                self.log_message.emit("🚀 开始训练...")
            self.log_message.emit("=" * 60)
            self.log_message.emit(f"📊 训练参数:")
            self.log_message.emit(f"   • 模型: {self.config.model_type}")
            self.log_message.emit(f"   • 数据集: {self.config.dataset_path}")
            self.log_message.emit(f"   • 训练轮数: {self.config.epochs}")
            self.log_message.emit(f"   • 批次大小: {self.config.batch_size} (-1表示自动)")
            self.log_message.emit(f"   • 图像尺寸: {self.config.img_size}")
            self.log_message.emit(f"   • 学习率: {self.config.learning_rate}")
            self.log_message.emit(f"   • 优化器: {self.config.optimizer}")
            self.log_message.emit(f"   • 设备: {device}")
            self.log_message.emit(f"   • 工作线程: {self.config.workers}")
            if self.config.resume:
                self.log_message.emit(f"   • 断点续训: 启用")
            self.log_message.emit("=" * 60)

            # 训练回调
            def on_train_epoch_start(trainer):
                if self.should_stop:
                    trainer.stop = True
                    return

                # 等待暂停
                while self.is_paused and not self.should_stop:
                    time.sleep(0.1)

                self.epoch_started.emit(trainer.epoch)

            def on_train_epoch_end(trainer):
                if self.should_stop:
                    trainer.stop = True
                    return

                epoch = trainer.epoch
                metrics = trainer.metrics

                # 记录指标
                self.metrics_history.append({
                    'epoch': epoch + 1,
                    'metrics': metrics
                })

                self.epoch_finished.emit(epoch, metrics)
                self.metrics_updated.emit(metrics)

                # 发送资源使用情况
                self._send_resource_usage()

                # 每5轮或最后一轮发送CSV路径更新曲线
                try:
                    if hasattr(trainer, 'save_dir'):
                        csv_path = os.path.join(str(trainer.save_dir), 'results.csv')
                        if os.path.exists(csv_path):
                            self.csv_path_updated.emit(csv_path)
                except Exception:
                    pass

            def on_train_batch_end(trainer):
                if self.should_stop:
                    trainer.stop = True
                    return

                # 等待暂停
                while self.is_paused and not self.should_stop:
                    time.sleep(0.1)

                # 安全获取batch索引
                try:
                    batch = getattr(trainer, 'batch_index', 0)
                    total_batches = len(trainer.train_loader) if hasattr(trainer, 'train_loader') else 1
                    epoch = trainer.epoch
                    self.batch_progress.emit(batch, total_batches, epoch)
                except Exception as e:
                    # 如果获取失败，不发送进度更新
                    pass
            
            # 初始化save_dir变量
            save_dir = None

            # 添加回调
            self.model.add_callback('on_train_epoch_start', on_train_epoch_start)
            self.model.add_callback('on_train_epoch_end', on_train_epoch_end)
            self.model.add_callback('on_train_batch_end', on_train_batch_end)
            
            # 开始训练
            results = self.model.train(**train_args)

            # 获取训练结果目录并发送CSV路径
            try:
                if hasattr(results, 'save_dir'):
                    save_dir = str(results.save_dir)
                    csv_path = os.path.join(save_dir, 'results.csv')
                    if os.path.exists(csv_path):
                        self.csv_path_updated.emit(csv_path)
                        self.log_message.emit(f"📁 训练结果文件: {csv_path}")
            except Exception as e:
                self.log_message.emit(f"⚠️ 无法获取结果文件路径: {e}")

            # 检查是否被用户终止
            if self.should_stop:
                elapsed = time.time() - self.start_time
                final_results = {
                    'epochs': len(self.metrics_history),
                    'duration': elapsed,
                    'model_path': str(results.best) if hasattr(results, 'best') else '',
                    'metrics': self.metrics_history[-1]['metrics'] if self.metrics_history else {}
                }
                self.log_message.emit(f"训练已终止，已训练 {len(self.metrics_history)} 轮")
                self.training_finished.emit(False, "训练被用户终止", final_results)
            else:
                # 正常完成
                elapsed = time.time() - self.start_time
                final_results = {
                    'epochs': self.config.epochs,
                    'duration': elapsed,
                    'model_path': str(results.best) if hasattr(results, 'best') else '',
                    'metrics': self.metrics_history[-1]['metrics'] if self.metrics_history else {}
                }

                self.log_message.emit(f"训练完成！耗时: {timedelta(seconds=int(elapsed))}")
                self.training_finished.emit(True, "训练成功完成", final_results)

        except Exception as e:
            import traceback
            error_msg = f"训练失败: {str(e)}"
            self.log_message.emit(error_msg)
            self.log_message.emit("详细错误信息:")
            for line in traceback.format_exc().split('\n'):
                if line.strip():
                    self.log_message.emit(f"  {line}")
            self.training_finished.emit(False, error_msg, final_results)

        finally:
            # 恢复stdout和stderr
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            self.is_running = False

            # 保存训练日志到文件
            if save_dir and self.log_messages:
                try:
                    log_file_path = os.path.join(save_dir, 'trainlog.txt')
                    with open(log_file_path, 'w', encoding='utf-8') as f:
                        f.write(f"训练日志 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write("=" * 60 + "\n\n")
                        for line in self.log_messages:
                            f.write(line + '\n')
                    self.log_message.emit(f"📄 训练日志已保存: {log_file_path}")
                except Exception as e:
                    self.log_message.emit(f"⚠️ 保存训练日志失败: {e}")
    
    def _send_resource_usage(self):
        """发送资源使用情况 - 增强GPU检测"""
        usage = {
            'cpu_percent': psutil.cpu_percent(),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_used': psutil.virtual_memory().used / (1024**3),
            'memory_total': psutil.virtual_memory().total / (1024**3),
            'gpu_percent': None,
            'gpu_memory_used': None,
            'gpu_memory_total': None,
        }

        # GPU资源检测 - 优先使用nvidia-ml-py，备选torch.cuda
        if self.config.device == "gpu":
            # 尝试使用nvidia-smi获取GPU信息
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2
                )
                if result.returncode == 0:
                    parts = result.stdout.strip().split(', ')
                    if len(parts) >= 3:
                        usage['gpu_percent'] = float(parts[0])
                        usage['gpu_memory_used'] = float(parts[1]) / 1024  # MB to GB
                        usage['gpu_memory_total'] = float(parts[2]) / 1024  # MB to GB
            except Exception:
                pass

            # 如果nvidia-smi失败，尝试torch.cuda
            if usage['gpu_percent'] is None and TORCH_AVAILABLE and torch.cuda.is_available():
                try:
                    # 尝试使用pynvml（如果安装了nvidia-ml-py）
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        usage['gpu_percent'] = util.gpu
                        usage['gpu_memory_used'] = mem.used / (1024**3)
                        usage['gpu_memory_total'] = mem.total / (1024**3)
                    except ImportError:
                        # 使用torch.cuda作为备选
                        usage['gpu_memory_used'] = torch.cuda.memory_allocated() / (1024**3)
                        usage['gpu_memory_total'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                        # torch.cuda.utilization() 只在较新版本中可用
                        try:
                            usage['gpu_percent'] = torch.cuda.utilization()
                        except:
                            usage['gpu_percent'] = 0  # 无法获取使用率时设为0
                except Exception:
                    pass

        self.resource_usage.emit(usage)
    
    def pause(self):
        """暂停训练"""
        self.is_paused = True
        self.log_message.emit("训练已暂停")
    
    def resume(self):
        """继续训练"""
        self.is_paused = False
        self.log_message.emit("训练已继续")
    
    def stop(self):
        """停止训练"""
        self.should_stop = True
        self.log_message.emit("正在停止训练...")


class TrainingWidget(QWidget):
    """模型训练组件 - 四页面版"""

    # 信号定义
    goto_evaluation_requested = Signal()  # 请求跳转到评估界面
    training_data_updated = Signal(dict)  # 训练数据更新 - 用于同步到仪表盘

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self.config = config
        self.logger = Logger()
        self.theme_manager = get_theme_manager(config)
        
        # 初始化数据
        self.env_info = EnvironmentInfo()
        self.training_config = TrainingConfig()
        self.training_worker = None
        self.current_page = TrainingPage.ENVIRONMENT
        
        self._setup_ui()
        self._connect_theme_signals()
        self._apply_theme()
    
    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 页面堆叠
        self.page_stack = QStackedWidget()
        
        # 页面1: 环境检测
        self.env_page = self._create_environment_page()
        self.page_stack.addWidget(self.env_page)
        
        # 页面2: 参数设定
        self.params_page = self._create_parameters_page()
        self.page_stack.addWidget(self.params_page)
        
        # 页面3: 模型训练
        self.training_page = self._create_training_page()
        self.page_stack.addWidget(self.training_page)
        
        # 页面4: 训练完成
        self.completed_page = self._create_completed_page()
        self.page_stack.addWidget(self.completed_page)
        
        layout.addWidget(self.page_stack)
        
        # 设置当前页面
        self._set_page(TrainingPage.ENVIRONMENT)
    
    def set_dataset(self, dataset_id: str):
        """设置训练数据集 - 从数据集工作流调用"""
        try:
            # 刷新数据集列表
            self._refresh_managed_datasets()
            
            # 查找对应的数据集
            found = False
            for i in range(self.managed_dataset_combo.count()):
                item_data = self.managed_dataset_combo.itemData(i)
                if item_data and dataset_id in str(item_data):
                    self.managed_dataset_combo.setCurrentIndex(i)
                    found = True
                    break
            
            if not found:
                # 如果在管理列表中没找到，尝试作为本地路径设置
                dataset_path = os.path.join("datasets", dataset_id, "data.yaml")
                if os.path.exists(dataset_path):
                    self.local_dataset_path.setText(dataset_path)
                else:
                    self.logger.warning(f"数据集 {dataset_id} 未找到")
                    
            # 自动切换到参数设置页面
            self._set_page(TrainingPage.PARAMETERS)
            
        except Exception as e:
            self.logger.error(f"设置数据集失败: {e}")
    
    # ==================== 页面1: 环境检测 ====================
    
    def _create_environment_page(self) -> QWidget:
        """创建环境检测页面 - 全面重构版"""
        # 主页面使用滚动区域确保所有内容可见
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setFrameStyle(QFrame.NoFrame)
        
        # 内容容器
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        
        # 标题区域
        title_container = QWidget()
        title_layout = QVBoxLayout(title_container)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(5)
        
        title = QLabel("🔍 训练环境检测")
        title_font = QFont("Microsoft YaHei", 18, QFont.Bold)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(title)
        
        subtitle = QLabel("请选择训练模式并检测系统环境")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #888; font-size: 12px;")
        title_layout.addWidget(subtitle)
        
        layout.addWidget(title_container)
        
        # 训练模式选择
        mode_group = QGroupBox("训练模式")
        mode_group.setMaximumHeight(80)
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setSpacing(15)
        
        self.cpu_mode_btn = QRadioButton("🖥️ CPU训练")
        self.cpu_mode_btn.setChecked(True)
        self.cpu_mode_btn.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self.cpu_mode_btn)
        
        self.gpu_mode_btn = QRadioButton("🎮 GPU训练")
        self.gpu_mode_btn.toggled.connect(self._on_mode_changed)
        mode_layout.addWidget(self.gpu_mode_btn)
        
        mode_layout.addStretch()
        layout.addWidget(mode_group)

        # 镜像源配置
        mirror_group = QGroupBox("📦 镜像源配置")
        mirror_group.setMaximumHeight(80)
        mirror_layout = QHBoxLayout(mirror_group)
        mirror_layout.setSpacing(15)

        mirror_label = QLabel("PyPI镜像源:")
        mirror_layout.addWidget(mirror_label)

        self.mirror_combo = QComboBox()
        self.mirror_combo.setMinimumWidth(200)

        # 定义镜像源选项
        self.mirror_sources = {
            "清华源 (推荐)": "https://pypi.tuna.tsinghua.edu.cn/simple",
            "阿里源": "https://mirrors.aliyun.com/pypi/simple",
            "豆瓣源": "https://pypi.doubanio.com/simple",
            "中科大源": "https://pypi.mirrors.ustc.edu.cn/simple",
            "华为源": "https://repo.huaweicloud.com/repository/pypi/simple",
            "官方源": "https://pypi.org/simple",
        }

        for name, url in self.mirror_sources.items():
            self.mirror_combo.addItem(name, url)

        # 默认选择清华源
        self.mirror_combo.setCurrentIndex(0)
        mirror_layout.addWidget(self.mirror_combo)

        # 添加提示标签
        mirror_tip = QLabel("💡 国内用户建议使用清华源或阿里源，下载速度更快")
        mirror_tip.setStyleSheet("color: #888; font-size: 11px;")
        mirror_layout.addWidget(mirror_tip)

        mirror_layout.addStretch()
        layout.addWidget(mirror_group)

        # ==================== CUDA版本检测与PyTorch安装面板 ====================
        self.cuda_install_group = QGroupBox("🔧 CUDA环境检测与PyTorch安装")
        cuda_install_layout = QVBoxLayout(self.cuda_install_group)
        cuda_install_layout.setSpacing(10)
        cuda_install_layout.setContentsMargins(15, 15, 15, 15)
        
        # CUDA版本选择区域
        cuda_version_layout = QHBoxLayout()
        cuda_version_layout.setSpacing(10)
        
        # 自动检测/手动选择切换
        self.cuda_auto_detect_radio = QRadioButton("自动检测CUDA版本")
        self.cuda_auto_detect_radio.setChecked(True)
        self.cuda_auto_detect_radio.toggled.connect(self._on_cuda_detection_mode_changed)
        cuda_version_layout.addWidget(self.cuda_auto_detect_radio)
        
        self.cuda_manual_select_radio = QRadioButton("手动选择CUDA版本")
        self.cuda_manual_select_radio.toggled.connect(self._on_cuda_detection_mode_changed)
        cuda_version_layout.addWidget(self.cuda_manual_select_radio)
        
        cuda_version_layout.addStretch()
        cuda_install_layout.addLayout(cuda_version_layout)
        
        # CUDA版本选择下拉框
        cuda_select_layout = QHBoxLayout()
        cuda_select_layout.setSpacing(10)
        
        cuda_select_label = QLabel("CUDA版本:")
        cuda_select_layout.addWidget(cuda_select_label)
        
        self.cuda_version_combo = QComboBox()
        self.cuda_version_combo.setMinimumWidth(150)
        self.cuda_version_combo.setEnabled(False)  # 默认禁用，使用自动检测
        
        # 添加CUDA版本选项
        self.cuda_version_manager = CudaPyTorchManager()
        self.cuda_version_combo.addItem("自动检测", None)
        for cuda_ver in self.cuda_version_manager.get_cuda_version_list():
            self.cuda_version_combo.addItem(
                f"CUDA {cuda_ver}", cuda_ver
            )
        self.cuda_version_combo.addItem("CPU (无CUDA)", "cpu")
        
        cuda_select_layout.addWidget(self.cuda_version_combo)
        
        # 检测到的CUDA版本显示
        self.detected_cuda_label = QLabel("未检测")
        self.detected_cuda_label.setStyleSheet("color: #2196f3; font-weight: bold;")
        cuda_select_layout.addWidget(QLabel("检测到的版本:"))
        cuda_select_layout.addWidget(self.detected_cuda_label)
        
        cuda_select_layout.addStretch()
        cuda_install_layout.addLayout(cuda_select_layout)
        
        # 包管理器选择
        pkg_manager_layout = QHBoxLayout()
        pkg_manager_layout.setSpacing(10)
        
        pkg_manager_label = QLabel("包管理器:")
        pkg_manager_layout.addWidget(pkg_manager_label)
        
        self.pkg_manager_combo = QComboBox()
        self.pkg_manager_combo.setMinimumWidth(100)
        self.pkg_manager_combo.addItem("pip", PackageManager.PIP)
        self.pkg_manager_combo.addItem("conda", PackageManager.CONDA)
        pkg_manager_layout.addWidget(self.pkg_manager_combo)
        
        # PyTorch版本信息显示
        self.pytorch_version_info_label = QLabel("推荐PyTorch版本: 未选择")
        self.pytorch_version_info_label.setStyleSheet("color: #4caf50;")
        pkg_manager_layout.addWidget(self.pytorch_version_info_label)
        
        pkg_manager_layout.addStretch()
        cuda_install_layout.addLayout(pkg_manager_layout)
        
        # 安装命令预览
        cmd_preview_layout = QHBoxLayout()
        cmd_preview_label = QLabel("安装命令预览:")
        cmd_preview_layout.addWidget(cmd_preview_label)
        
        self.cmd_preview_text = QLineEdit()
        self.cmd_preview_text.setReadOnly(True)
        self.cmd_preview_text.setPlaceholderText("选择CUDA版本后将显示安装命令...")
        cmd_preview_layout.addWidget(self.cmd_preview_text, 1)
        
        # 刷新命令按钮
        self.refresh_cmd_btn = QPushButton("🔄 刷新")
        self.refresh_cmd_btn.setFixedWidth(80)
        self.refresh_cmd_btn.clicked.connect(self._update_install_command_preview)
        cmd_preview_layout.addWidget(self.refresh_cmd_btn)
        
        cuda_install_layout.addLayout(cmd_preview_layout)
        
        # CUDA检测与安装按钮区域
        cuda_btn_layout = QHBoxLayout()
        cuda_btn_layout.setSpacing(10)
        cuda_btn_layout.addStretch()
        
        self.detect_cuda_btn = QPushButton("🔍 检测CUDA环境")
        self.detect_cuda_btn.setFixedHeight(36)
        self.detect_cuda_btn.clicked.connect(self._start_cuda_detection)
        cuda_btn_layout.addWidget(self.detect_cuda_btn)
        
        self.install_pytorch_btn = QPushButton("📦 安装PyTorch")
        self.install_pytorch_btn.setFixedHeight(36)
        self.install_pytorch_btn.clicked.connect(self._start_pytorch_install)
        self.install_pytorch_btn.setEnabled(False)  # 默认禁用，检测后才启用
        cuda_btn_layout.addWidget(self.install_pytorch_btn)
        
        cuda_btn_layout.addStretch()
        cuda_install_layout.addLayout(cuda_btn_layout)
        
        # CUDA检测日志区域
        self.cuda_log_widget = QWidget()
        cuda_log_layout = QVBoxLayout(self.cuda_log_widget)
        cuda_log_layout.setContentsMargins(0, 0, 0, 0)
        cuda_log_layout.setSpacing(5)
        
        cuda_log_label = QLabel("CUDA检测与安装日志:")
        cuda_log_layout.addWidget(cuda_log_label)
        
        self.cuda_log_text = QTextEdit()
        self.cuda_log_text.setReadOnly(True)
        self.cuda_log_text.setMaximumHeight(120)
        self.cuda_log_text.setMinimumHeight(80)
        self.cuda_log_text.setPlaceholderText("CUDA检测与安装日志将显示在这里...")
        cuda_log_layout.addWidget(self.cuda_log_text)
        
        self.cuda_log_widget.hide()  # 默认隐藏
        cuda_install_layout.addWidget(self.cuda_log_widget)
        
        layout.addWidget(self.cuda_install_group)
        # ==================== CUDA版本检测与PyTorch安装面板结束 ====================
        
        # 默认隐藏CUDA安装面板（因为默认是CPU模式）
        self.cuda_install_group.hide()

        # 检测进度区域
        self.env_progress_widget = QWidget()
        self.env_progress_widget.setMaximumHeight(60)
        progress_layout = QVBoxLayout(self.env_progress_widget)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(5)
        
        self.env_progress_bar = QProgressBar()
        self.env_progress_bar.setMaximum(100)
        self.env_progress_bar.setTextVisible(True)
        self.env_progress_bar.setFormat("%p%")
        self.env_progress_bar.setFixedHeight(22)
        progress_layout.addWidget(self.env_progress_bar)
        
        self.env_status_label = QLabel("准备检测...")
        self.env_status_label.setAlignment(Qt.AlignCenter)
        self.env_status_label.setStyleSheet("font-size: 12px; color: #666;")
        progress_layout.addWidget(self.env_status_label)
        
        self.env_progress_widget.hide()
        layout.addWidget(self.env_progress_widget)
        
        # 信息展示区域 - 使用QSplitter实现可调整
        info_splitter = QSplitter(Qt.Vertical)
        info_splitter.setHandleWidth(3)
        info_splitter.setMinimumHeight(200)
        
        # GPU驱动信息卡片
        self.gpu_driver_card = QGroupBox("🎮 GPU驱动信息")
        self.gpu_driver_card.setMinimumHeight(80)
        
        driver_layout = QVBoxLayout(self.gpu_driver_card)
        driver_layout.setContentsMargins(8, 8, 8, 8)
        driver_layout.setSpacing(3)
        
        self.gpu_driver_text = QTextEdit()
        self.gpu_driver_text.setReadOnly(True)
        self.gpu_driver_text.setFrameStyle(QFrame.NoFrame)
        self.gpu_driver_text.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.gpu_driver_text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.gpu_driver_text.setMinimumHeight(80)
        self.gpu_driver_text.setStyleSheet("""
            QTextEdit {
                background-color: transparent;
                border: none;
                font-size: 12px;
                line-height: 1.5;
                padding: 0px;
            }
        """)
        driver_layout.addWidget(self.gpu_driver_text)
        
        self.gpu_driver_card.hide()
        info_splitter.addWidget(self.gpu_driver_card)
        
        # 软件环境信息卡片
        self.env_info_card = QGroupBox("📊 软件环境信息")
        self.env_info_card.setMinimumHeight(80)
        
        env_layout = QVBoxLayout(self.env_info_card)
        env_layout.setContentsMargins(8, 8, 8, 8)
        env_layout.setSpacing(3)
        
        self.env_info_text = QTextEdit()
        self.env_info_text.setReadOnly(True)
        self.env_info_text.setFrameStyle(QFrame.NoFrame)
        self.env_info_text.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.env_info_text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.env_info_text.setMinimumHeight(80)
        self.env_info_text.setStyleSheet("""
            QTextEdit {
                background-color: transparent;
                border: none;
                font-size: 12px;
                line-height: 1.5;
                padding: 0px;
            }
        """)
        env_layout.addWidget(self.env_info_text)
        
        self.env_info_card.hide()
        info_splitter.addWidget(self.env_info_card)
        
        # 设置分割器比例
        info_splitter.setSizes([100, 100])
        layout.addWidget(info_splitter, 1)
        
        # 缺少依赖提示区域
        self.missing_deps_widget = QWidget()
        missing_layout = QVBoxLayout(self.missing_deps_widget)
        missing_layout.setContentsMargins(0, 5, 0, 0)
        missing_layout.setSpacing(8)
        
        self.missing_deps_label = QLabel("")
        self.missing_deps_label.setStyleSheet("color: #ff6b6b; font-size: 11px;")
        self.missing_deps_label.setWordWrap(True)
        missing_layout.addWidget(self.missing_deps_label)
        
        # 安装按钮区域
        install_btn_layout = QHBoxLayout()
        install_btn_layout.setSpacing(8)
        
        self.install_deps_btn = QPushButton("📦 一键自动安装")
        self.install_deps_btn.setFixedHeight(32)
        self.install_deps_btn.clicked.connect(self._install_dependencies)
        install_btn_layout.addWidget(self.install_deps_btn)
        
        self.install_details_btn = QPushButton("📋 查看安装详情")
        self.install_details_btn.setFixedHeight(32)
        self.install_details_btn.clicked.connect(self._show_install_details)
        install_btn_layout.addWidget(self.install_details_btn)
        
        missing_layout.addLayout(install_btn_layout)
        
        # 安装进度详情
        self.install_details_text = QTextEdit()
        self.install_details_text.setObjectName("install_details_text")
        self.install_details_text.setMaximumHeight(100)
        self.install_details_text.setMinimumHeight(50)
        self.install_details_text.setReadOnly(True)
        # 样式由 _apply_theme 统一设置，支持主题切换
        self.install_details_text.hide()
        missing_layout.addWidget(self.install_details_text)
        
        self.missing_deps_widget.hide()
        layout.addWidget(self.missing_deps_widget)
        
        # 底部按钮区域
        btn_container = QWidget()
        btn_container.setMaximumHeight(60)
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(10)
        btn_layout.addStretch()
        
        self.check_env_btn = QPushButton("🔍 开始检测")
        self.check_env_btn.setFixedSize(140, 38)
        self.check_env_btn.clicked.connect(self._start_environment_check)
        btn_layout.addWidget(self.check_env_btn)
        
        self.retry_check_btn = QPushButton("🔄 重新检测")
        self.retry_check_btn.setFixedSize(140, 38)
        self.retry_check_btn.clicked.connect(self._start_environment_check)
        self.retry_check_btn.hide()
        btn_layout.addWidget(self.retry_check_btn)
        
        self.next_to_params_btn = QPushButton("下一步 ➡️")
        self.next_to_params_btn.setFixedSize(140, 38)
        self.next_to_params_btn.clicked.connect(lambda: self._set_page(TrainingPage.PARAMETERS))
        self.next_to_params_btn.hide()
        btn_layout.addWidget(self.next_to_params_btn)
        
        btn_layout.addStretch()
        layout.addWidget(btn_container)
        
        # 设置滚动区域的内容
        scroll_area.setWidget(page)
        
        # 返回滚动区域作为页面
        return scroll_area
    
    def _on_mode_changed(self):
        """训练模式改变 - 重置检测状态"""
        # 重置所有检测状态和信息
        self._reset_environment_check()

        if self.gpu_mode_btn.isChecked():
            self.env_status_label.setText("将检测GPU/CUDA环境...")
            self.gpu_driver_card.show()
            # 显示CUDA环境检测与PyTorch安装面板
            self.cuda_install_group.show()
        else:
            self.env_status_label.setText("将检测CPU训练环境...")
            self.gpu_driver_card.hide()
            # 隐藏CUDA环境检测与PyTorch安装面板
            self.cuda_install_group.hide()

    def _reset_environment_check(self):
        """重置环境检测状态"""
        # 隐藏信息卡片
        self.gpu_driver_card.hide()
        self.env_info_card.hide()

        # 隐藏CUDA安装面板（根据当前模式决定是否显示）
        if hasattr(self, 'cuda_install_group'):
            if self.gpu_mode_btn.isChecked():
                self.cuda_install_group.show()
            else:
                self.cuda_install_group.hide()

        # 隐藏进度区域
        self.env_progress_widget.hide()

        # 隐藏缺少依赖提示
        self.missing_deps_widget.hide()

        # 重置进度条
        self.env_progress_bar.setValue(0)
        self.env_progress_bar.setStyleSheet("")

        # 重置状态标签
        self.env_status_label.setText("准备检测...")

        # 清空信息文本
        self.gpu_driver_text.clear()
        self.env_info_text.clear()

        # 清空安装日志
        self.install_details_text.clear()

        # 重置按钮状态
        self.check_env_btn.show()
        self.retry_check_btn.hide()
        self.next_to_params_btn.hide()

        # 清除之前的检测结果
        if hasattr(self, 'env_info'):
            delattr(self, 'env_info')
        if hasattr(self, 'missing_deps'):
            delattr(self, 'missing_deps')

        # 如果有正在运行的检测线程，停止它
        if hasattr(self, 'env_checker') and self.env_checker.isRunning():
            self.env_checker.terminate()
            self.env_checker.wait(1000)
    
    def _start_environment_check(self):
        """开始环境检测 - 使用子进程重新检测库（隐藏窗口）"""
        # 重新检测库可用性（安装后需要重新导入）
        global TORCH_AVAILABLE, ULTRALYTICS_AVAILABLE

        try:
            import subprocess
            import json

            # 使用子进程检测库，避免当前进程的导入问题
            check_script = '''
import sys
import json

result = {"torch": false, "ultralytics": false, "torch_version": "", "ultralytics_version": ""}

try:
    import torch
    result["torch"] = True
    result["torch_version"] = torch.__version__
except Exception as e:
    result["torch_error"] = str(e)

try:
    import ultralytics
    result["ultralytics"] = True
    result["ultralytics_version"] = ultralytics.__version__
except Exception as e:
    result["ultralytics_error"] = str(e)

print(json.dumps(result))
'''

            # 执行检测脚本（隐藏cmd窗口）
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            
            proc = subprocess.run(
                [sys.executable, '-c', check_script],
                capture_output=True,
                text=True,
                timeout=30,
                startupinfo=startupinfo,
                creationflags=subprocess.CREATE_NO_WINDOW
            )

            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    result = json.loads(proc.stdout.strip())
                    TORCH_AVAILABLE = result.get("torch", False)
                    ULTRALYTICS_AVAILABLE = result.get("ultralytics", False)

                    # 如果库已安装，更新全局变量
                    if TORCH_AVAILABLE:
                        # 尝试在当前进程导入，如果失败则保持False
                        try:
                            import torch
                            TORCH_AVAILABLE = True
                        except:
                            pass

                    if ULTRALYTICS_AVAILABLE:
                        try:
                            from ultralytics import YOLO
                            ULTRALYTICS_AVAILABLE = True
                        except:
                            pass

                except json.JSONDecodeError:
                    pass

        except Exception as e:
            print(f"重新检测库时出错: {e}")

        # 重置UI状态
        self.env_progress_widget.show()
        self.env_info_card.hide()
        self.gpu_driver_card.hide()
        self.missing_deps_widget.hide()
        self.check_env_btn.hide()
        self.retry_check_btn.hide()
        self.next_to_params_btn.hide()
        
        self.env_progress_bar.setValue(0)
        self.env_progress_bar.setStyleSheet("")
        self.env_status_label.setText("正在检测环境...")
        
        # 创建检测线程
        check_gpu = self.gpu_mode_btn.isChecked()
        self.env_checker = EnvironmentChecker(check_gpu)
        self.env_checker.check_progress.connect(self._on_env_check_progress)
        self.env_checker.check_finished.connect(self._on_env_check_finished)
        self.env_checker.dependency_missing.connect(self._on_dependency_missing)
        self.env_checker.driver_info_ready.connect(self._on_driver_info_ready)
        self.env_checker.start()
    
    def _on_env_check_progress(self, progress: int, message: str):
        """环境检测进度"""
        self.env_progress_bar.setValue(progress)
        self.env_status_label.setText(message)
    
    def _on_driver_info_ready(self, driver_info: dict):
        """GPU驱动信息就绪 - 使用富文本显示"""
        if self.gpu_mode_btn.isChecked():
            self.gpu_driver_card.show()
            
            # 构建富文本内容
            if driver_info.get("status") == "ok":
                driver_ver = driver_info.get('driver_version', 'N/A')
                cuda_ver = driver_info.get('cuda_driver_version', 'N/A')
                
                html_content = f"""
                <table style='width: 100%; border-collapse: collapse; font-size: 13px;'>
                    <tr>
                        <td style='padding: 4px 8px; width: 50%;'>
                            <span style='color: #888;'>NVIDIA驱动版本:</span> 
                            <span style='color: #4caf50; font-weight: bold;'>{driver_ver}</span>
                        </td>
                        <td style='padding: 4px 8px; width: 50%;'>
                            <span style='color: #888;'>CUDA驱动版本:</span> 
                            <span style='color: #2196f3; font-weight: bold;'>{cuda_ver}</span>
                        </td>
                    </tr>
                """
                
                if driver_info.get("gpu_list"):
                    gpu = driver_info["gpu_list"][0]
                    gpu_name = gpu.get('name', 'N/A')
                    gpu_mem = gpu.get('memory', 'N/A')
                    compute_cap = gpu.get('compute_cap', 'N/A')
                    
                    # 截断过长的GPU名称
                    if len(gpu_name) > 40:
                        gpu_name = gpu_name[:37] + "..."
                    
                    html_content += f"""
                    <tr>
                        <td style='padding: 4px 8px;'>
                            <span style='color: #888;'>GPU型号:</span> 
                            <span style='color: #fff;'>{gpu_name}</span>
                        </td>
                        <td style='padding: 4px 8px;'>
                            <span style='color: #888;'>GPU显存:</span> 
                            <span style='color: #fff;'>{gpu_mem}</span>
                        </td>
                    </tr>
                    <tr>
                        <td style='padding: 4px 8px;'>
                            <span style='color: #888;'>计算能力:</span> 
                            <span style='color: #ff9800;'>{compute_cap}</span>
                        </td>
                        <td style='padding: 4px 8px;'>
                            <span style='color: #888;'>驱动状态:</span> 
                            <span style='color: #4caf50; font-weight: bold;'>✅ 正常</span>
                        </td>
                    </tr>
                    """
                
                html_content += "</table>"
                self.gpu_driver_text.setHtml(html_content)
            else:
                status_text = driver_info.get('status', '未知')
                html_content = f"""
                <table style='width: 100%; border-collapse: collapse; font-size: 13px;'>
                    <tr>
                        <td style='padding: 4px 8px;'>
                            <span style='color: #888;'>驱动状态:</span> 
                            <span style='color: #f44336; font-weight: bold;'>❌ {status_text}</span>
                        </td>
                    </tr>
                </table>
                """
                self.gpu_driver_text.setHtml(html_content)
    
    def _on_env_check_finished(self, success: bool, env_info: EnvironmentInfo, message: str):
        """环境检测完成 - 根据CPU/GPU模式设置训练参数中的设备"""
        self.env_info = env_info
        self.env_status_label.setText(message)

        # 更新环境信息显示
        self._update_env_info_display()
        self.env_info_card.show()

        if success:
            self.env_progress_bar.setStyleSheet("QProgressBar::chunk { background-color: #4caf50; }")
            self.retry_check_btn.show()
            self.next_to_params_btn.show()

            # 根据CPU/GPU模式设置训练参数中的设备
            self._sync_device_with_env_mode()
        else:
            self.env_progress_bar.setStyleSheet("QProgressBar::chunk { background-color: #f44336; }")
            self.retry_check_btn.show()

    def _sync_device_with_env_mode(self):
        """根据环境检测模式同步训练参数中的设备设置"""
        try:
            # 检查当前是CPU模式还是GPU模式
            is_gpu_mode = self.gpu_mode_btn.isChecked()

            if is_gpu_mode:
                # GPU模式：设置为GPU
                gpu_index = self.params_device.findText("GPU")
                if gpu_index >= 0:
                    self.params_device.setCurrentIndex(gpu_index)
                    self.logger.info("环境检测为GPU模式，已设置训练设备为GPU")
            else:
                # CPU模式：设置为CPU
                cpu_index = self.params_device.findText("CPU")
                if cpu_index >= 0:
                    self.params_device.setCurrentIndex(cpu_index)
                    self.logger.info("环境检测为CPU模式，已设置训练设备为CPU")

        except Exception as e:
            self.logger.warning(f"同步设备设置失败: {e}")
    
    def _on_dependency_missing(self, deps: List[str]):
        """缺少依赖"""
        self.missing_deps_label.setText(f"缺少依赖: {', '.join(deps)}")
        self.missing_deps_widget.show()
        self.missing_deps = deps
    
    def _install_dependencies(self):
        """安装依赖 - 智能匹配GPU版本，带实时进度"""
        if hasattr(self, 'missing_deps') and self.missing_deps:
            self.env_status_label.setText("正在安装依赖...")
            self.install_deps_btn.setEnabled(False)
            self.install_details_text.show()
            self.install_details_text.setText("准备安装...\n")

            use_gpu = self.gpu_mode_btn.isChecked()
            force_reinstall = "torch" in self.missing_deps and use_gpu

            # 获取选定的镜像源
            mirror_url = self.mirror_combo.currentData()
            if mirror_url:
                self._on_install_log(f"📡 使用镜像源: {self.mirror_combo.currentText()} ({mirror_url})")

            self.dep_installer = DependencyInstaller(self.missing_deps, use_gpu, force_reinstall, mirror_url)
            self.dep_installer.install_progress.connect(self._on_install_progress)
            self.dep_installer.install_log.connect(self._on_install_log)
            self.dep_installer.install_finished.connect(self._on_install_finished)
            self.dep_installer.start()
    
    def _show_install_details(self):
        """显示安装详情 - 根据检测到的CUDA版本动态显示"""
        py_version = sys.version_info
        
        # 检测CUDA版本并获取推荐的PyTorch版本
        cuda_ver, cuda_info = self.cuda_version_manager.detect_cuda_version()
        original_cuda_ver = cuda_ver
        
        # 确定训练模式
        is_gpu_mode = self.gpu_mode_btn.isChecked()
        
        if is_gpu_mode and cuda_ver not in ["cpu", "unknown"]:
            # GPU模式：使用generate_install_command获取推荐的PyTorch版本（支持自动版本回退）
            pkg_manager = PackageManager.PIP
            cmd, version_info, fallback_msg = self.cuda_version_manager.generate_install_command(
                cuda_ver, pkg_manager, auto_fallback=True
            )
            
            # 获取实际使用的CUDA版本（可能发生了版本回退）
            actual_cuda_ver = version_info.cuda_version
            cuda_short = actual_cuda_ver.replace(".", "")
            
            torch_ver = version_info.torch_version
            torchvision_ver = version_info.torchvision_version
            torchaudio_ver = version_info.torchaudio_version
            
            # 构建版本回退提示
            fallback_notice = ""
            if actual_cuda_ver != original_cuda_ver:
                fallback_notice = f"""
🔔 版本回退说明：
检测到CUDA {original_cuda_ver}，但PyTorch尚未提供该版本的预编译包。
将自动安装兼容的CUDA {actual_cuda_ver}版本（向下兼容）。
"""
            
            details = f"""
📋 安装详情说明

当前Python版本: {py_version.major}.{py_version.minor}.{py_version.micro}
检测到的CUDA版本: {original_cuda_ver}
实际安装CUDA版本: {actual_cuda_ver}
{fallback_notice}
根据您的GPU配置，将自动安装以下组件：

① PyTorch GPU版本 (CUDA {actual_cuda_ver})
   - torch=={torch_ver}+cu{cuda_short}
   - torchvision=={torchvision_ver}+cu{cuda_short}
   - torchaudio=={torchaudio_ver}+cu{cuda_short}

② Ultralytics (YOLO框架)
   - ultralytics>=8.0.0

⚠️ 注意事项：
- 安装过程需要网络连接
- 首次安装可能需要10-30分钟（取决于网络速度）
- 安装完成后请重新检测环境
- 如遇权限问题，请以管理员身份运行

💡 手动安装命令：
pip install torch=={torch_ver} torchvision=={torchvision_ver} torchaudio=={torchaudio_ver} --index-url https://download.pytorch.org/whl/cu{cuda_short}
pip install ultralytics
            """
        else:
            # CPU模式
            # 根据Python版本确定PyTorch版本
            if py_version >= (3, 12):
                torch_ver = "2.5.1"
                torchvision_ver = "0.20.1"
                torchaudio_ver = "2.5.1"
            else:
                torch_ver = "2.1.0"
                torchvision_ver = "0.16.0"
                torchaudio_ver = "2.1.0"
            
            details = f"""
📋 安装详情说明

当前Python版本: {py_version.major}.{py_version.minor}.{py_version.micro}
训练模式: CPU模式

将自动安装以下组件：

① PyTorch CPU版本
   - torch=={torch_ver}
   - torchvision=={torchvision_ver}
   - torchaudio=={torchaudio_ver}

② Ultralytics (YOLO框架)
   - ultralytics>=8.0.0

⚠️ 注意事项：
- 安装过程需要网络连接
- 首次安装可能需要10-30分钟（取决于网络速度）
- 安装完成后请重新检测环境
- 如遇权限问题，请以管理员身份运行
- CPU训练速度较慢，建议在有GPU的情况下使用GPU模式

💡 手动安装命令：
pip install torch=={torch_ver} torchvision=={torchvision_ver} torchaudio=={torchaudio_ver} --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
            """
        
        QMessageBox.information(self, "安装详情", details)
    
    def _on_install_progress(self, progress: int, message: str):
        """安装进度 - 更新进度条和状态"""
        self.env_progress_bar.setValue(progress)
        self.env_status_label.setText(message)
    
    def _on_install_log(self, log_message: str):
        """安装实时日志"""
        # 更新安装详情文本
        current_text = self.install_details_text.toPlainText()
        
        # 限制日志行数，避免文本过长
        lines = current_text.split('\n')
        if len(lines) > 100:
            lines = lines[-80:]  # 保留最后80行
            current_text = '\n'.join(lines)
        
        # 添加时间戳
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        self.install_details_text.setText(current_text + f"[{timestamp}] {log_message}\n")
        self.install_details_text.verticalScrollBar().setValue(
            self.install_details_text.verticalScrollBar().maximum()
        )
    
    def _on_install_finished(self, success: bool, message: str):
        """安装完成 - 提示用户手动重启软件"""
        self.env_status_label.setText(message)
        self.install_deps_btn.setEnabled(True)

        # 添加完成标记到日志
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._on_install_log(f"{'='*50}")
        self._on_install_log(f"安装{'成功' if success else '失败'} - {message}")
        self._on_install_log(f"{'='*50}")

        if success:
            self.missing_deps_widget.hide()
            # 显示安装成功提示，但不自动重启
            QMessageBox.information(
                self,
                "安装完成",
                "依赖库安装成功！\n\n"
                "请手动重启软件以使用新安装的依赖库。\n"
                "您可以通过系统托盘菜单或文件菜单中的重启选项来重启软件。"
            )
            self._on_install_log("[OK] 依赖安装完成，请手动重启软件")
        else:
            QMessageBox.critical(self, "错误", message)

    def _show_restart_dialog(self):
        """显示重启提示对话框，带5秒倒计时"""
        # 创建自定义对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("安装完成")
        dialog.setFixedSize(400, 200)
        dialog.setModal(True)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        # 图标和标题
        title_label = QLabel("✅ 依赖安装成功！")
        title_font = QFont("Microsoft YaHei", 14, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        # 说明文字
        info_label = QLabel(
            "新安装的库需要重启软件后才能生效。\n"
            "软件将在倒计时结束后自动重启。"
        )
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # 倒计时标签
        countdown_label = QLabel("5")
        countdown_font = QFont("Microsoft YaHei", 36, QFont.Bold)
        countdown_label.setFont(countdown_font)
        countdown_label.setAlignment(Qt.AlignCenter)
        countdown_label.setStyleSheet("color: #2196f3;")
        layout.addWidget(countdown_label)

        # 按钮区域
        btn_layout = QHBoxLayout()

        # 立即重启按钮
        restart_now_btn = QPushButton("立即重启")
        restart_now_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        restart_now_btn.clicked.connect(lambda: self._restart_application(dialog, countdown_timer))
        btn_layout.addWidget(restart_now_btn)

        # 稍后手动重启按钮
        later_btn = QPushButton("稍后手动重启")
        later_btn.setStyleSheet("""
            QPushButton {
                background-color: #757575;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #616161;
            }
        """)
        # 点击稍后重启时，停止倒计时定时器并关闭对话框
        later_btn.clicked.connect(lambda: self._cancel_restart(dialog, countdown_timer))
        btn_layout.addWidget(later_btn)

        layout.addLayout(btn_layout)

        # 创建倒计时定时器
        countdown_timer = QTimer(dialog)
        remaining_time = [5]  # 使用列表以便在闭包中修改

        def update_countdown():
            remaining_time[0] -= 1
            countdown_label.setText(str(remaining_time[0]))

            if remaining_time[0] <= 0:
                countdown_timer.stop()
                self._restart_application(dialog, countdown_timer)

        countdown_timer.timeout.connect(update_countdown)
        countdown_timer.start(1000)  # 每秒更新一次

        # 显示对话框
        dialog.exec_()

    def _cancel_restart(self, dialog=None, timer=None):
        """取消自动重启 - 用户选择稍后手动重启"""
        # 停止倒计时定时器
        if timer:
            timer.stop()

        # 关闭对话框
        if dialog:
            dialog.reject()

        # 记录日志
        self._on_install_log("⏸️ 已取消自动重启，请稍后手动重启软件")

    def _restart_application(self, dialog=None, timer=None):
        """重启应用程序"""
        # 停止定时器
        if timer:
            timer.stop()

        # 关闭对话框
        if dialog:
            dialog.accept()

        # 记录重启日志
        self._on_install_log("🔄 正在重启软件...")

        # 隐藏主窗口，提升用户体验
        main_window = self.window()
        if main_window:
            main_window.hide()
            self._on_install_log("🪟 已隐藏主窗口")

        # 使用QTimer延迟重启，确保UI有时间关闭
        QTimer.singleShot(800, self._perform_restart)

    def _perform_restart(self):
        """执行重启操作 - 无终端窗口，无确认对话框"""
        import os
        import sys
        import subprocess

        # 设置标志跳过关闭确认对话框
        main_window = self.window()
        if main_window and hasattr(main_window, '_skip_close_confirm'):
            main_window._skip_close_confirm = True

        # 获取当前执行的命令
        if getattr(sys, 'frozen', False):
            # 如果是打包后的exe
            executable = sys.executable
            args = sys.argv[1:]
        else:
            # 如果是Python脚本
            executable = sys.executable
            args = [sys.argv[0]] + sys.argv[1:]

        # Windows平台：隐藏终端窗口
        if sys.platform == 'win32':
            # SW_HIDE = 0 隐藏窗口
            # CREATE_NO_WINDOW = 0x08000000 不创建新控制台窗口
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = 0  # SW_HIDE

            subprocess.Popen(
                [executable] + args,
                startupinfo=startupinfo,
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
        else:
            # Linux/macOS：使用nohup在后台运行
            subprocess.Popen(
                [executable] + args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True
            )

        # 禁用关闭确认（如果存在）
        app = QApplication.instance()
        if app:
            app.setQuitOnLastWindowClosed(True)

        # 强制退出，使用sys.exit确保进程正确终止
        # 注意：使用sys.exit(0)而不是os._exit(0)，以确保单实例锁等清理操作执行
        sys.exit(0)

    # ==================== CUDA检测与安装功能方法 ====================

    def _on_cuda_detection_mode_changed(self):
        """CUDA检测模式改变回调"""
        is_manual = self.cuda_manual_select_radio.isChecked()
        self.cuda_version_combo.setEnabled(is_manual)
        
        if is_manual:
            self.detected_cuda_label.setText("手动选择模式")
            self.detected_cuda_label.setStyleSheet("color: #ff9800; font-weight: bold;")
        else:
            self.detected_cuda_label.setText("未检测")
            self.detected_cuda_label.setStyleSheet("color: #2196f3; font-weight: bold;")
        
        # 更新安装命令预览
        self._update_install_command_preview()

    def _update_install_command_preview(self):
        """更新安装命令预览"""
        try:
            # 确定CUDA版本
            if self.cuda_auto_detect_radio.isChecked():
                # 如果已经检测过，使用检测到的版本
                if hasattr(self, '_last_detected_cuda_version') and self._last_detected_cuda_version:
                    cuda_ver = self._last_detected_cuda_version
                else:
                    self.cmd_preview_text.setText("请先点击'检测CUDA环境'按钮")
                    self.pytorch_version_info_label.setText("推荐PyTorch版本: 请先检测CUDA")
                    self.pytorch_version_info_label.setStyleSheet("color: #ff9800;")
                    return
            else:
                # 手动选择
                cuda_ver = self.cuda_version_combo.currentData()
                if cuda_ver is None:
                    self.cmd_preview_text.setText("请选择CUDA版本")
                    self.pytorch_version_info_label.setText("推荐PyTorch版本: 未选择")
                    return
            
            # 获取包管理器
            pkg_manager = self.pkg_manager_combo.currentData()
            
            # 获取镜像源
            mirror_url = self.mirror_combo.currentData()
            
            # 生成安装命令（启用自动版本回退）
            cmd, version_info, fallback_msg = self.cuda_version_manager.generate_install_command(
                cuda_ver, pkg_manager, mirror_url=mirror_url, auto_fallback=True
            )
            
            # 更新命令预览
            if cmd:
                self.cmd_preview_text.setText(' '.join(cmd))
                
                # 如果有版本回退，在标签中显示提示
                if fallback_msg and cuda_ver not in ["cpu", "unknown"]:
                    self.pytorch_version_info_label.setText(
                        f"推荐PyTorch版本: {version_info.torch_version} "
                        f"(CUDA {version_info.cuda_version}) ⚠️版本回退"
                    )
                    self.pytorch_version_info_label.setStyleSheet("color: #ff9800;")
                else:
                    self.pytorch_version_info_label.setText(
                        f"推荐PyTorch版本: {version_info.torch_version} "
                        f"(torchvision {version_info.torchvision_version})"
                    )
                    self.pytorch_version_info_label.setStyleSheet("color: #4caf50;")
            else:
                self.cmd_preview_text.setText("生成命令失败")
                self.pytorch_version_info_label.setText("推荐PyTorch版本: 生成失败")
                self.pytorch_version_info_label.setStyleSheet("color: #f44336;")
                
        except Exception as e:
            self.cmd_preview_text.setText(f"生成命令出错: {str(e)}")
            self.pytorch_version_info_label.setText("推荐PyTorch版本: 出错")
            self.pytorch_version_info_label.setStyleSheet("color: #f44336;")

    def _start_cuda_detection(self):
        """开始CUDA环境检测"""
        # 显示日志区域
        self.cuda_log_widget.show()
        self.cuda_log_text.clear()
        
        # 确定CUDA版本
        manual_cuda_version = None
        if self.cuda_manual_select_radio.isChecked():
            manual_cuda_version = self.cuda_version_combo.currentData()
            if manual_cuda_version is None:
                QMessageBox.warning(self, "警告", "请选择CUDA版本或切换到自动检测模式")
                return
        
        # 创建检测线程
        self.cuda_detector = CudaEnvironmentDetector(manual_cuda_version)
        self.cuda_detector.detection_progress.connect(self._on_cuda_detection_progress)
        self.cuda_detector.detection_finished.connect(self._on_cuda_detection_finished)
        self.cuda_detector.cuda_version_detected.connect(self._on_cuda_version_detected)
        self.cuda_detector.compatibility_result.connect(self._on_compatibility_result)
        
        # 禁用按钮
        self.detect_cuda_btn.setEnabled(False)
        self.install_pytorch_btn.setEnabled(False)
        
        self._append_cuda_log("🔍 开始CUDA环境检测...")
        self.cuda_detector.start()

    def _on_cuda_detection_progress(self, progress: int, message: str):
        """CUDA检测进度回调"""
        self._append_cuda_log(f"[{progress}%] {message}")

    def _on_cuda_version_detected(self, cuda_version: str, detailed_info: dict):
        """CUDA版本检测完成回调"""
        self._last_detected_cuda_version = cuda_version
        
        # 更新显示
        display_text = self.cuda_version_manager.format_cuda_version(cuda_version)
        self.detected_cuda_label.setText(display_text)
        
        if cuda_version == "cpu":
            self.detected_cuda_label.setStyleSheet("color: #ff9800; font-weight: bold;")
        elif cuda_version == "unknown":
            self.detected_cuda_label.setStyleSheet("color: #f44336; font-weight: bold;")
        else:
            self.detected_cuda_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        
        # 记录详细信息
        if detailed_info.get("detection_method"):
            self._append_cuda_log(f"📋 检测方法: {detailed_info['detection_method']}")
        
        if detailed_info.get("driver_version"):
            self._append_cuda_log(f"📋 NVIDIA驱动版本: {detailed_info['driver_version']}")
        
        if detailed_info.get("gpu_list"):
            for gpu in detailed_info["gpu_list"]:
                self._append_cuda_log(f"📋 GPU {gpu['id']}: {gpu['name']} ({gpu['memory']})")
        
        # 更新安装命令预览
        self._update_install_command_preview()

    def _on_compatibility_result(self, is_compatible: bool, warnings: list):
        """兼容性检测结果回调"""
        if is_compatible:
            self._append_cuda_log("✅ CUDA与PyTorch版本兼容")
        else:
            self._append_cuda_log("⚠️ 版本兼容性问题:")
            for warning in warnings:
                self._append_cuda_log(f"   - {warning}")

    def _on_cuda_detection_finished(self, success: bool, result: dict, message: str):
        """CUDA检测完成回调"""
        self.detect_cuda_btn.setEnabled(True)
        
        if success:
            self._append_cuda_log(f"✅ {message}")
            self.install_pytorch_btn.setEnabled(True)
            
            # 显示检测结果摘要
            if result.get("pytorch_version"):
                self._append_cuda_log(f"📋 已安装PyTorch: {result['pytorch_version']}")
            
            if result.get("gpu_available"):
                self._append_cuda_log(f"📋 GPU可用: {result['gpu_count']} 个设备")
                for gpu in result.get("gpu_info", []):
                    self._append_cuda_log(
                        f"   - {gpu['name']} ({gpu['memory_gb']:.1f} GB, 计算能力 {gpu['compute_capability']})"
                    )
            else:
                self._append_cuda_log("⚠️ GPU不可用，将使用CPU模式")
            
            if result.get("recommended_pytorch"):
                rec = result["recommended_pytorch"]
                self._append_cuda_log(f"📋 推荐PyTorch版本: {rec['version']}")
                
        else:
            self._append_cuda_log(f"❌ {message}")
            
            # 显示错误和建议
            if result.get("errors"):
                self._append_cuda_log("错误详情:")
                for error in result["errors"]:
                    self._append_cuda_log(f"   - {error}")
            
            if result.get("recommendations"):
                self._append_cuda_log("建议:")
                for rec in result["recommendations"]:
                    self._append_cuda_log(f"   - {rec}")
            
            # 即使没有完全成功，也启用安装按钮（用户可能需要安装PyTorch）
            self.install_pytorch_btn.setEnabled(True)

    def _start_pytorch_install(self):
        """开始PyTorch安装"""
        # 确认对话框
        reply = QMessageBox.question(
            self,
            "确认安装",
            "即将安装PyTorch。此过程可能需要10-30分钟，取决于网络速度。\n\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        # 显示日志区域
        self.cuda_log_widget.show()
        self._append_cuda_log("📦 开始安装PyTorch...")
        
        # 确定CUDA版本
        cuda_version = None
        if self.cuda_auto_detect_radio.isChecked():
            if hasattr(self, '_last_detected_cuda_version'):
                cuda_version = self._last_detected_cuda_version
        else:
            cuda_version = self.cuda_version_combo.currentData()
        
        # 获取包管理器和镜像源
        pkg_manager = self.pkg_manager_combo.currentData()
        mirror_url = self.mirror_combo.currentData()
        
        # 创建安装线程
        self.pytorch_installer = PyTorchInstaller(
            cuda_version=cuda_version,
            package_manager=pkg_manager,
            mirror_url=mirror_url,
            force_reinstall=True
        )
        self.pytorch_installer.install_progress.connect(self._on_pytorch_install_progress)
        self.pytorch_installer.install_log.connect(self._on_pytorch_install_log)
        self.pytorch_installer.install_finished.connect(self._on_pytorch_install_finished)
        
        # 禁用按钮
        self.detect_cuda_btn.setEnabled(False)
        self.install_pytorch_btn.setEnabled(False)
        
        self.pytorch_installer.start()

    def _on_pytorch_install_progress(self, progress: int, message: str):
        """PyTorch安装进度回调"""
        self._append_cuda_log(f"[{progress}%] {message}")

    def _on_pytorch_install_log(self, log_message: str):
        """PyTorch安装日志回调"""
        self._append_cuda_log(log_message)

    def _on_pytorch_install_finished(self, success: bool, message: str):
        """PyTorch安装完成回调"""
        self.detect_cuda_btn.setEnabled(True)
        self.install_pytorch_btn.setEnabled(True)
        
        if success:
            self._append_cuda_log(f"✅ {message}")
            QMessageBox.information(
                self,
                "安装完成",
                f"{message}\n\n请重新检测环境以验证安装结果。"
            )
        else:
            self._append_cuda_log(f"❌ {message}")
            QMessageBox.critical(
                self,
                "安装失败",
                f"{message}\n\n请检查网络连接或尝试更换镜像源。"
            )

    def _append_cuda_log(self, message: str):
        """添加CUDA检测/安装日志"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.cuda_log_text.append(f"[{timestamp}] {message}")
        # 滚动到底部
        scrollbar = self.cuda_log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # ==================== CUDA检测与安装功能方法结束 ====================
    
    def _update_env_info_display(self):
        """更新环境信息显示 - 使用富文本"""
        # 截断过长的CPU名称
        cpu_name = self.env_info.cpu_name
        if len(cpu_name) > 45:
            cpu_name = cpu_name[:42] + "..."
        
        # 截断过长的PyTorch版本显示
        pytorch_ver = self.env_info.pytorch_version or '未安装'
        if len(pytorch_ver) > 25:
            pytorch_ver = pytorch_ver[:22] + "..."
        
        html_content = f"""
        <table style='width: 100%; border-collapse: collapse; font-size: 13px;'>
            <tr>
                <td style='padding: 4px 8px; width: 50%;'>
                    <span style='color: #888;'>Python版本:</span> 
                    <span style='color: #4caf50; font-weight: bold;'>{self.env_info.python_version}</span>
                </td>
                <td style='padding: 4px 8px; width: 50%;'>
                    <span style='color: #888;'>PyTorch版本:</span> 
                    <span style='color: #2196f3; font-weight: bold;'>{pytorch_ver}</span>
                </td>
            </tr>
            <tr>
                <td style='padding: 4px 8px;'>
                    <span style='color: #888;'>Ultralytics版本:</span> 
                    <span style='color: #9c27b0; font-weight: bold;'>{self.env_info.ultralytics_version or '未安装'}</span>
                </td>
                <td style='padding: 4px 8px;'>
                    <span style='color: #888;'>CUDA运行时版本:</span> 
                    <span style='color: #ff9800; font-weight: bold;'>{self.env_info.cuda_version or 'N/A'}</span>
                </td>
            </tr>
            <tr>
                <td style='padding: 4px 8px;'>
                    <span style='color: #888;'>CPU型号:</span> 
                    <span style='color: #fff;'>{cpu_name}</span>
                </td>
                <td style='padding: 4px 8px;'>
                    <span style='color: #888;'>系统内存:</span> 
                    <span style='color: #fff;'>{self.env_info.memory_total:.1f}GB</span>
                </td>
            </tr>
        </table>
        """
        
        self.env_info_text.setHtml(html_content)
    
    # ==================== 页面2: 参数设定 ====================
    
    def _create_parameters_page(self) -> QWidget:
        """创建参数设定页面"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # 标题
        title = QLabel("⚙️ 训练参数设定")
        title_font = QFont("Microsoft YaHei", 20, QFont.Bold)
        title.setFont(title_font)
        layout.addWidget(title)
        
        # 主分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧：模型和数据集选择
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        # 模型选择组 - 简化为选择界面
        model_group = QGroupBox("🤖 预训练模型")
        model_layout = QFormLayout(model_group)

        # 模型类型选择下拉框
        self.params_model_combo = QComboBox()
        self.params_model_combo.setMinimumWidth(250)
        model_layout.addRow("模型类型:", self.params_model_combo)

        # 模型描述
        self.model_desc_text = QLabel("请选择模型类型")
        self.model_desc_text.setWordWrap(True)
        self.model_desc_text.setStyleSheet("color: #888; font-size: 11px; padding: 5px;")
        model_layout.addRow("", self.model_desc_text)

        # 使用预训练权重选项
        self.pretrained_check = QCheckBox("使用预训练权重")
        self.pretrained_check.setChecked(True)
        self.pretrained_check.setToolTip("使用COCO数据集预训练的权重可以加速收敛")
        model_layout.addRow("", self.pretrained_check)

        # 预训练模型管理按钮 - 占满一行，自适应主题
        self.manage_models_btn = QPushButton("📦 预训练模型管理")
        self.manage_models_btn.setMinimumHeight(36)
        self.manage_models_btn.clicked.connect(self._open_model_manager_dialog)
        model_layout.addRow("", self.manage_models_btn)

        left_layout.addWidget(model_group)

        # 初始化模型列表
        self._init_model_definitions()
        self.params_model_combo.currentTextChanged.connect(self._on_model_selection_changed)
        
        # 数据集选择组
        dataset_group = QGroupBox("📁 数据集")
        dataset_layout = QFormLayout(dataset_group)

        # 从数据集管理中选择
        managed_dataset_layout = QHBoxLayout()
        managed_dataset_layout.setSpacing(5)

        self.managed_dataset_combo = QComboBox()
        self.managed_dataset_combo.setMinimumWidth(180)
        self.managed_dataset_combo.setPlaceholderText("请选择数据集...")
        managed_dataset_layout.addWidget(self.managed_dataset_combo, 1)

        refresh_dataset_btn = QPushButton("刷新")
        refresh_dataset_btn.setToolTip("刷新数据集列表")
        refresh_dataset_btn.setFixedWidth(60)
        refresh_dataset_btn.setMinimumHeight(28)
        refresh_dataset_btn.clicked.connect(self._refresh_managed_datasets)
        managed_dataset_layout.addWidget(refresh_dataset_btn)

        dataset_layout.addRow("数据集管理:", managed_dataset_layout)

        # 或选择本地数据集
        local_dataset_layout = QHBoxLayout()
        self.local_dataset_path = QLineEdit()
        self.local_dataset_path.setPlaceholderText("或选择本地 data.yaml 文件...")
        local_dataset_layout.addWidget(self.local_dataset_path)

        browse_dataset_btn = QPushButton("浏览")
        browse_dataset_btn.clicked.connect(self._browse_dataset)
        local_dataset_layout.addWidget(browse_dataset_btn)

        dataset_layout.addRow("本地路径:", local_dataset_layout)

        # 公开数据集
        self.public_dataset_combo = QComboBox()
        self.public_dataset_combo.addItems([
            "不使用公开数据集",
            "COCO128 (示例数据集)",
            "VOC (Visual Object Classes)",
        ])
        self.public_dataset_combo.setToolTip("下载公开数据集进行训练")
        dataset_layout.addRow("公开数据集:", self.public_dataset_combo)

        # 延迟初始化加载数据集列表（避免启动时加载失败）
        QTimer.singleShot(500, self._refresh_managed_datasets)
        
        left_layout.addWidget(dataset_group)
        left_layout.addStretch()
        
        splitter.addWidget(left_widget)
        
        # 右侧：参数配置
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # 参数选项卡 - 重构为多个分类
        params_tabs = QTabWidget()

        # 基本参数
        basic_tab = self._create_basic_params_tab()
        params_tabs.addTab(basic_tab, "⚙️ 基本参数")

        # 训练设置
        train_settings_tab = self._create_train_settings_tab()
        params_tabs.addTab(train_settings_tab, "🎯 训练设置")

        # 数据增强
        augment_tab = self._create_augmentation_tab()
        params_tabs.addTab(augment_tab, "🎨 数据增强")

        # 超参数
        hyperparams_tab = self._create_hyperparams_tab()
        params_tabs.addTab(hyperparams_tab, "📊 超参数")
        
        right_layout.addWidget(params_tabs)
        
        # 参数操作按钮
        params_btn_layout = QHBoxLayout()
        
        load_params_btn = QPushButton("📂 加载配置")
        load_params_btn.clicked.connect(self._load_training_config)
        params_btn_layout.addWidget(load_params_btn)
        
        save_params_btn = QPushButton("💾 保存配置")
        save_params_btn.clicked.connect(self._save_training_config)
        params_btn_layout.addWidget(save_params_btn)
        
        default_params_btn = QPushButton("🔄 恢复默认")
        default_params_btn.clicked.connect(self._reset_default_params)
        params_btn_layout.addWidget(default_params_btn)
        
        params_btn_layout.addStretch()
        right_layout.addLayout(params_btn_layout)
        
        splitter.addWidget(right_widget)
        splitter.setSizes([400, 600])
        
        layout.addWidget(splitter)
        
        # 底部按钮区域
        bottom_layout = QVBoxLayout()
        bottom_layout.setSpacing(10)
        
        # 按钮行
        btn_row_layout = QHBoxLayout()
        
        back_to_env_btn = QPushButton("⬅️ 返回")
        back_to_env_btn.clicked.connect(lambda: self._set_page(TrainingPage.ENVIRONMENT))
        btn_row_layout.addWidget(back_to_env_btn)
        
        btn_row_layout.addStretch()
        
        validate_btn = QPushButton("✅ 验证参数")
        validate_btn.clicked.connect(self._validate_parameters)
        btn_row_layout.addWidget(validate_btn)
        
        # 开始训练按钮
        self.start_training_btn = QPushButton("🚀 开始训练")
        self.start_training_btn.setMinimumHeight(45)
        self.start_training_btn.setMinimumWidth(150)
        self.start_training_btn.setProperty("class", "success")  # 标记为成功按钮，随主题切换
        self.start_training_btn.clicked.connect(self._start_training_from_params)
        btn_row_layout.addWidget(self.start_training_btn)
        
        bottom_layout.addLayout(btn_row_layout)
        layout.addLayout(bottom_layout)
        
        return page
    
    def _create_basic_params_tab(self) -> QWidget:
        """创建基本参数选项卡 - 最常用的参数"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(12)

        # 训练轮数
        self.params_epochs = QSpinBox()
        self.params_epochs.setRange(1, 5000)
        self.params_epochs.setValue(200)
        self.params_epochs.setToolTip("训练的总轮数\n建议: 100-500")
        layout.addRow("训练轮数:", self.params_epochs)

        # 批次大小
        self.params_batch = QSpinBox()
        self.params_batch.setRange(-1, 128)
        self.params_batch.setValue(-1)
        self.params_batch.setToolTip("每批次的图像数量\n-1表示自动批次\n建议: 8-32")
        layout.addRow("批次大小:", self.params_batch)

        # 图像尺寸
        self.params_imgsz = QSpinBox()
        self.params_imgsz.setRange(320, 2048)
        self.params_imgsz.setValue(640)
        self.params_imgsz.setSingleStep(32)
        self.params_imgsz.setToolTip("输入图像尺寸\n建议: 640, 1024, 1280")
        layout.addRow("图像尺寸:", self.params_imgsz)

        # 学习率
        self.params_lr = QDoubleSpinBox()
        self.params_lr.setRange(0.00001, 1.0)
        self.params_lr.setValue(0.01)
        self.params_lr.setDecimals(5)
        self.params_lr.setToolTip("初始学习率\nSGD: 0.01\nAdam: 0.001")
        layout.addRow("学习率:", self.params_lr)

        # 设备选择
        self.params_device = QComboBox()
        self.params_device.addItems(["CPU", "GPU", "GPU 0", "GPU 0,1", "GPU 0,1,2,3"])
        self.params_device.setToolTip("训练设备\nCPU: 使用CPU\nGPU: 自动选择\nGPU 0: 指定GPU 0")
        layout.addRow("设备:", self.params_device)

        # 优化器
        self.params_optimizer = QComboBox()
        self.params_optimizer.addItems(["auto", "SGD", "Adam", "AdamW", "Adamax", "NAdam", "RAdam", "RMSProp"])
        self.params_optimizer.setToolTip("优化器\nauto: 自动选择\nSGD: 适合大多数场景\nAdam: 收敛更快")
        layout.addRow("优化器:", self.params_optimizer)

        # 工作线程数
        self.params_workers = QSpinBox()
        self.params_workers.setRange(0, 32)
        self.params_workers.setValue(0)
        self.params_workers.setToolTip("数据加载的工作线程数\n0表示禁用多进程，避免Windows共享内存问题\n建议: 0-8")
        layout.addRow("工作线程:", self.params_workers)

        scroll.setWidget(widget)
        return scroll
    
    def _create_train_settings_tab(self) -> QWidget:
        """创建训练设置选项卡"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(10)

        # 保存检查点
        self.params_save = QCheckBox("保存训练检查点")
        self.params_save.setChecked(True)
        self.params_save.setToolTip("保存训练检查点和预测结果")
        layout.addRow("", self.params_save)

        # 保存周期
        self.params_save_period = QSpinBox()
        self.params_save_period.setRange(-1, 500)
        self.params_save_period.setValue(100)
        self.params_save_period.setToolTip("每x轮次保存一次检查点\n-1表示禁用\n建议: 50-100")
        layout.addRow("保存周期:", self.params_save_period)

        # 缓存数据
        self.params_cache = QComboBox()
        self.params_cache.addItems(["True", "disk", "False"])
        self.params_cache.setToolTip("使用缓存加载数据\nTrue: 内存缓存\ndisk: 磁盘缓存\nFalse: 不缓存")
        layout.addRow("数据缓存:", self.params_cache)

        # 早停耐心
        self.params_patience = QSpinBox()
        self.params_patience.setRange(0, 1000)
        self.params_patience.setValue(200)
        self.params_patience.setToolTip("早停等待轮数\n0表示禁用早停\n建议: 100-200")
        layout.addRow("早停耐心:", self.params_patience)

        # 混合精度
        self.params_amp = QCheckBox("启用混合精度训练(AMP)")
        self.params_amp.setChecked(True)
        self.params_amp.setToolTip("自动混合精度训练，可节省显存并加速")
        layout.addRow("", self.params_amp)

        # 单类别训练
        self.params_single_cls = QCheckBox("单类别训练")
        self.params_single_cls.setChecked(False)
        self.params_single_cls.setToolTip("将多类数据作为单类训练")
        layout.addRow("", self.params_single_cls)

        # 矩形训练
        self.params_rect = QCheckBox("矩形训练")
        self.params_rect.setChecked(False)
        self.params_rect.setToolTip("使用矩形批次进行训练/验证")
        layout.addRow("", self.params_rect)

        # 余弦学习率
        self.params_cos_lr = QCheckBox("余弦学习率调度")
        self.params_cos_lr.setChecked(False)
        self.params_cos_lr.setToolTip("使用余弦学习率调度器")
        layout.addRow("", self.params_cos_lr)

        # 关闭mosaic
        self.params_close_mosaic = QSpinBox()
        self.params_close_mosaic.setRange(0, 50)
        self.params_close_mosaic.setValue(10)
        self.params_close_mosaic.setToolTip("最后几轮禁用mosaic增强\n0表示不禁用")
        layout.addRow("关闭Mosaic:", self.params_close_mosaic)

        # 多尺度训练
        self.params_multi_scale = QCheckBox("多尺度训练")
        self.params_multi_scale.setChecked(False)
        self.params_multi_scale.setToolTip("训练期间使用多尺度")
        layout.addRow("", self.params_multi_scale)

        # 冻结层数
        self.params_freeze = QSpinBox()
        self.params_freeze.setRange(0, 100)
        self.params_freeze.setValue(0)
        self.params_freeze.setToolTip("冻结前n层\n0表示不冻结")
        layout.addRow("冻结层数:", self.params_freeze)

        scroll.setWidget(widget)
        return scroll

    def _create_val_settings_tab(self) -> QWidget:
        """创建验证/测试设置选项卡"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(10)

        # 验证开关
        self.params_val = QCheckBox("训练期间进行验证")
        self.params_val.setChecked(True)
        self.params_val.setToolTip("在训练期间进行验证/测试")
        layout.addRow("", self.params_val)

        # 验证分割
        self.params_split = QComboBox()
        self.params_split.addItems(["val", "test", "train"])
        self.params_split.setToolTip("用于验证的数据集分割")
        layout.addRow("验证分割:", self.params_split)

        # 置信度阈值
        self.params_conf = QDoubleSpinBox()
        self.params_conf.setRange(0.001, 1.0)
        self.params_conf.setValue(0.001)
        self.params_conf.setDecimals(3)
        self.params_conf.setToolTip("检测的对象置信度阈值\n验证默认: 0.001")
        layout.addRow("置信度阈值:", self.params_conf)

        # IoU阈值
        self.params_iou = QDoubleSpinBox()
        self.params_iou.setRange(0.1, 1.0)
        self.params_iou.setValue(0.7)
        self.params_iou.setDecimals(2)
        self.params_iou.setToolTip("NMS的IoU阈值")
        layout.addRow("IoU阈值:", self.params_iou)

        # 最大检测数
        self.params_max_det = QSpinBox()
        self.params_max_det.setRange(1, 1000)
        self.params_max_det.setValue(300)
        self.params_max_det.setToolTip("每张图片的最大检测数量")
        layout.addRow("最大检测数:", self.params_max_det)

        # 保存JSON
        self.params_save_json = QCheckBox("保存结果为JSON")
        self.params_save_json.setChecked(False)
        layout.addRow("", self.params_save_json)

        # 保存图表
        self.params_plots = QCheckBox("保存训练图表")
        self.params_plots.setChecked(True)
        layout.addRow("", self.params_plots)

        # 半精度验证
        self.params_half = QCheckBox("半精度验证(FP16)")
        self.params_half.setChecked(False)
        layout.addRow("", self.params_half)

        scroll.setWidget(widget)
        return scroll

    def _create_augmentation_tab(self) -> QWidget:
        """创建数据增强选项卡"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(10)

        # HSV色调
        self.params_hsv_h = QDoubleSpinBox()
        self.params_hsv_h.setRange(0.0, 1.0)
        self.params_hsv_h.setValue(0.015)
        self.params_hsv_h.setDecimals(3)
        self.params_hsv_h.setToolTip("HSV-色调增强比例")
        layout.addRow("HSV色调:", self.params_hsv_h)

        # HSV饱和度
        self.params_hsv_s = QDoubleSpinBox()
        self.params_hsv_s.setRange(0.0, 1.0)
        self.params_hsv_s.setValue(0.7)
        self.params_hsv_s.setDecimals(2)
        self.params_hsv_s.setToolTip("HSV-饱和度增强比例")
        layout.addRow("HSV饱和度:", self.params_hsv_s)

        # HSV亮度
        self.params_hsv_v = QDoubleSpinBox()
        self.params_hsv_v.setRange(0.0, 1.0)
        self.params_hsv_v.setValue(0.4)
        self.params_hsv_v.setDecimals(2)
        self.params_hsv_v.setToolTip("HSV-亮度增强比例")
        layout.addRow("HSV亮度:", self.params_hsv_v)

        # 旋转角度
        self.params_degrees = QDoubleSpinBox()
        self.params_degrees.setRange(0.0, 180.0)
        self.params_degrees.setValue(0.0)
        self.params_degrees.setDecimals(1)
        self.params_degrees.setToolTip("图像旋转角度(+/-度)")
        layout.addRow("旋转角度:", self.params_degrees)

        # 平移
        self.params_translate = QDoubleSpinBox()
        self.params_translate.setRange(0.0, 1.0)
        self.params_translate.setValue(0.1)
        self.params_translate.setDecimals(2)
        self.params_translate.setToolTip("图像平移比例")
        layout.addRow("平移:", self.params_translate)

        # 缩放
        self.params_scale = QDoubleSpinBox()
        self.params_scale.setRange(0.0, 1.0)
        self.params_scale.setValue(0.5)
        self.params_scale.setDecimals(2)
        self.params_scale.setToolTip("图像缩放增益")
        layout.addRow("缩放:", self.params_scale)

        # 剪切
        self.params_shear = QDoubleSpinBox()
        self.params_shear.setRange(0.0, 45.0)
        self.params_shear.setValue(0.0)
        self.params_shear.setDecimals(1)
        self.params_shear.setToolTip("图像剪切角度(+/-度)")
        layout.addRow("剪切:", self.params_shear)

        # 翻转概率
        self.params_fliplr = QDoubleSpinBox()
        self.params_fliplr.setRange(0.0, 1.0)
        self.params_fliplr.setValue(0.5)
        self.params_fliplr.setDecimals(2)
        self.params_fliplr.setToolTip("左右翻转概率")
        layout.addRow("左右翻转:", self.params_fliplr)

        # 上下翻转
        self.params_flipud = QDoubleSpinBox()
        self.params_flipud.setRange(0.0, 1.0)
        self.params_flipud.setValue(0.0)
        self.params_flipud.setDecimals(2)
        self.params_flipud.setToolTip("上下翻转概率")
        layout.addRow("上下翻转:", self.params_flipud)

        # Mosaic
        self.params_mosaic = QDoubleSpinBox()
        self.params_mosaic.setRange(0.0, 1.0)
        self.params_mosaic.setValue(1.0)
        self.params_mosaic.setDecimals(2)
        self.params_mosaic.setToolTip("Mosaic增强概率")
        layout.addRow("Mosaic:", self.params_mosaic)

        # MixUp
        self.params_mixup = QDoubleSpinBox()
        self.params_mixup.setRange(0.0, 1.0)
        self.params_mixup.setValue(0.0)
        self.params_mixup.setDecimals(2)
        self.params_mixup.setToolTip("MixUp增强概率")
        layout.addRow("MixUp:", self.params_mixup)

        # CopyPaste
        self.params_copy_paste = QDoubleSpinBox()
        self.params_copy_paste.setRange(0.0, 1.0)
        self.params_copy_paste.setValue(0.0)
        self.params_copy_paste.setDecimals(2)
        self.params_copy_paste.setToolTip("Copy-Paste增强概率(分割)")
        layout.addRow("Copy-Paste:", self.params_copy_paste)

        scroll.setWidget(widget)
        return scroll

    def _create_hyperparams_tab(self) -> QWidget:
        """创建超参数选项卡"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        widget = QWidget()
        layout = QFormLayout(widget)
        layout.setSpacing(10)

        # 动量
        self.params_momentum = QDoubleSpinBox()
        self.params_momentum.setRange(0.8, 0.99)
        self.params_momentum.setValue(0.937)
        self.params_momentum.setDecimals(3)
        self.params_momentum.setToolTip("SGD动量/Adam beta1")
        layout.addRow("动量:", self.params_momentum)

        # 权重衰减
        self.params_weight_decay = QDoubleSpinBox()
        self.params_weight_decay.setRange(0.0, 0.01)
        self.params_weight_decay.setValue(0.0005)
        self.params_weight_decay.setDecimals(5)
        self.params_weight_decay.setToolTip("优化器权重衰减")
        layout.addRow("权重衰减:", self.params_weight_decay)

        # 最终学习率系数
        self.params_lrf = QDoubleSpinBox()
        self.params_lrf.setRange(0.001, 0.1)
        self.params_lrf.setValue(0.01)
        self.params_lrf.setDecimals(3)
        self.params_lrf.setToolTip("最终学习率 = lr0 * lrf")
        layout.addRow("学习率系数:", self.params_lrf)

        # Warmup轮数
        self.params_warmup_epochs = QDoubleSpinBox()
        self.params_warmup_epochs.setRange(0.0, 10.0)
        self.params_warmup_epochs.setValue(3.0)
        self.params_warmup_epochs.setDecimals(1)
        self.params_warmup_epochs.setToolTip("预热轮数(可小数)")
        layout.addRow("Warmup轮数:", self.params_warmup_epochs)

        # Warmup动量
        self.params_warmup_momentum = QDoubleSpinBox()
        self.params_warmup_momentum.setRange(0.0, 1.0)
        self.params_warmup_momentum.setValue(0.8)
        self.params_warmup_momentum.setDecimals(2)
        layout.addRow("Warmup动量:", self.params_warmup_momentum)

        # 盒子损失增益
        self.params_box = QDoubleSpinBox()
        self.params_box.setRange(0.0, 20.0)
        self.params_box.setValue(7.5)
        self.params_box.setDecimals(2)
        layout.addRow("盒子损失增益:", self.params_box)

        # 分类损失增益
        self.params_cls = QDoubleSpinBox()
        self.params_cls.setRange(0.0, 5.0)
        self.params_cls.setValue(0.5)
        self.params_cls.setDecimals(2)
        layout.addRow("分类损失增益:", self.params_cls)

        # DFL损失增益
        self.params_dfl = QDoubleSpinBox()
        self.params_dfl.setRange(0.0, 5.0)
        self.params_dfl.setValue(1.5)
        self.params_dfl.setDecimals(2)
        layout.addRow("DFL损失增益:", self.params_dfl)

        # 名义批次大小
        self.params_nbs = QSpinBox()
        self.params_nbs.setRange(1, 256)
        self.params_nbs.setValue(64)
        self.params_nbs.setToolTip("名义批次大小，用于自动计算学习率")
        layout.addRow("名义批次:", self.params_nbs)

        scroll.setWidget(widget)
        return scroll
    
    def _update_model_desc(self, text: str):
        """更新模型描述 - 详细说明各版本特性"""
        # YOLO26 系列
        if "YOLO26n" in text:
            self.model_desc_text.setText("YOLO26n: YOLO26轻量版，专为边缘设备优化，速度极快，适合实时检测")
        elif "YOLO26s" in text:
            self.model_desc_text.setText("YOLO26s: YOLO26小型版，速度与精度均衡，适合移动端部署")
        elif "YOLO26m" in text:
            self.model_desc_text.setText("YOLO26m: YOLO26中型版，推荐配置，综合性能优秀，适合大多数场景")
        elif "YOLO26l" in text:
            self.model_desc_text.setText("YOLO26l: YOLO26大型版，高精度检测，适合服务器和高性能设备")
        elif "YOLO26x" in text:
            self.model_desc_text.setText("YOLO26x: YOLO26超大版，极致精度，适合高精度需求的研究场景")
        # YOLOv8 系列
        elif "YOLOv8n" in text:
            self.model_desc_text.setText("YOLOv8n: 最轻量级模型，速度最快，适合实时应用和边缘设备")
        elif "YOLOv8s" in text:
            self.model_desc_text.setText("YOLOv8s: 小型模型，速度和精度平衡，适合一般应用")
        elif "YOLOv8m" in text:
            self.model_desc_text.setText("YOLOv8m: 中型模型，推荐配置，精度较高")
        elif "YOLOv8l" in text:
            self.model_desc_text.setText("YOLOv8l: 大型模型，高精度，适合服务器部署")
        elif "YOLOv8x" in text:
            self.model_desc_text.setText("YOLOv8x: 超大型模型，最高精度，适合追求精度的场景")
        # YOLO11 系列 - 详细描述
        elif "YOLO11n" in text:
            self.model_desc_text.setText("YOLO11n: 下一代Nano模型，全新架构设计，比YOLOv8n更快更准，适合边缘计算")
        elif "YOLO11s" in text:
            self.model_desc_text.setText("YOLO11s: 下一代Small模型，优化特征提取，平衡速度与精度，适合实时应用")
        elif "YOLO11m" in text:
            self.model_desc_text.setText("YOLO11m: 下一代Medium模型，增强的特征融合，推荐配置，综合性能领先")
        elif "YOLO11l" in text:
            self.model_desc_text.setText("YOLO11l: 下一代Large模型，深层网络结构，高精度检测，适合生产环境")
        elif "YOLO11x" in text:
            self.model_desc_text.setText("YOLO11x: 下一代XLarge模型，最大参数量，极致检测精度，适合高精度任务")

    def _init_model_definitions(self):
        """初始化模型定义列表"""
        # 定义所有可用的模型
        self.model_definitions = {
            # YOLOv8 检测模型
            "YOLOv8n": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt", "size": "6.2MB", "desc": "最轻量级模型，速度最快"},
            "YOLOv8s": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt", "size": "22.5MB", "desc": "小型模型，速度和精度平衡"},
            "YOLOv8m": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt", "size": "52.1MB", "desc": "中型模型，推荐配置"},
            "YOLOv8l": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l.pt", "size": "87.3MB", "desc": "大型模型，高精度"},
            "YOLOv8x": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt", "size": "137.3MB", "desc": "超大型模型，最高精度"},
            # YOLOv8 分割模型
            "YOLOv8n-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt", "size": "6.4MB", "desc": "Nano分割模型"},
            "YOLOv8s-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt", "size": "23.7MB", "desc": "Small分割模型"},
            "YOLOv8m-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-seg.pt", "size": "55.1MB", "desc": "Medium分割模型"},
            "YOLOv8l-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-seg.pt", "size": "88.1MB", "desc": "Large分割模型"},
            "YOLOv8x-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-seg.pt", "size": "137.9MB", "desc": "XLarge分割模型"},
            # YOLOv8 姿态模型
            "YOLOv8n-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt", "size": "6.5MB", "desc": "Nano姿态估计模型"},
            "YOLOv8s-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-pose.pt", "size": "23.9MB", "desc": "Small姿态估计模型"},
            "YOLOv8m-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-pose.pt", "size": "55.3MB", "desc": "Medium姿态估计模型"},
            "YOLOv8l-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-pose.pt", "size": "88.2MB", "desc": "Large姿态估计模型"},
            "YOLOv8x-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-pose.pt", "size": "138.0MB", "desc": "XLarge姿态估计模型"},
            # YOLOv8 分类模型
            "YOLOv8n-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-cls.pt", "size": "5.3MB", "desc": "Nano分类模型"},
            "YOLOv8s-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-cls.pt", "size": "12.7MB", "desc": "Small分类模型"},
            "YOLOv8m-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-cls.pt", "size": "24.4MB", "desc": "Medium分类模型"},
            "YOLOv8l-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-cls.pt", "size": "41.0MB", "desc": "Large分类模型"},
            "YOLOv8x-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-cls.pt", "size": "63.6MB", "desc": "XLarge分类模型"},
            # YOLOv8 OBB模型
            "YOLOv8n-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-obb.pt", "size": "6.4MB", "desc": "Nano定向边界框模型"},
            "YOLOv8s-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-obb.pt", "size": "23.7MB", "desc": "Small定向边界框模型"},
            "YOLOv8m-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-obb.pt", "size": "55.1MB", "desc": "Medium定向边界框模型"},
            "YOLOv8l-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l-obb.pt", "size": "88.1MB", "desc": "Large定向边界框模型"},
            "YOLOv8x-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-obb.pt", "size": "137.9MB", "desc": "XLarge定向边界框模型"},

            # YOLO11 检测模型
            "YOLO11n": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt", "size": "5.4MB", "desc": "下一代Nano模型，全新架构"},
            "YOLO11s": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt", "size": "19.9MB", "desc": "下一代Small模型"},
            "YOLO11m": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt", "size": "41.2MB", "desc": "下一代Medium模型，推荐"},
            "YOLO11l": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l.pt", "size": "87.8MB", "desc": "下一代Large模型"},
            "YOLO11x": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt", "size": "138.8MB", "desc": "下一代XLarge模型"},
            # YOLO11 分割模型
            "YOLO11n-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt", "size": "5.9MB", "desc": "Nano分割模型"},
            "YOLO11s-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt", "size": "21.3MB", "desc": "Small分割模型"},
            "YOLO11m-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-seg.pt", "size": "44.0MB", "desc": "Medium分割模型"},
            "YOLO11l-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt", "size": "87.9MB", "desc": "Large分割模型"},
            "YOLO11x-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-seg.pt", "size": "138.1MB", "desc": "XLarge分割模型"},
            # YOLO11 姿态模型
            "YOLO11n-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt", "size": "5.5MB", "desc": "Nano姿态估计模型"},
            "YOLO11s-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt", "size": "20.1MB", "desc": "Small姿态估计模型"},
            "YOLO11m-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt", "size": "42.3MB", "desc": "Medium姿态估计模型"},
            "YOLO11l-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-pose.pt", "size": "87.9MB", "desc": "Large姿态估计模型"},
            "YOLO11x-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-pose.pt", "size": "138.1MB", "desc": "XLarge姿态估计模型"},
            # YOLO11 分类模型
            "YOLO11n-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-cls.pt", "size": "5.4MB", "desc": "Nano分类模型"},
            "YOLO11s-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-cls.pt", "size": "19.9MB", "desc": "Small分类模型"},
            "YOLO11m-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-cls.pt", "size": "40.8MB", "desc": "Medium分类模型"},
            "YOLO11l-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-cls.pt", "size": "68.9MB", "desc": "Large分类模型"},
            "YOLO11x-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-cls.pt", "size": "109.8MB", "desc": "XLarge分类模型"},
            # YOLO11 OBB模型
            "YOLO11n-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-obb.pt", "size": "5.5MB", "desc": "Nano定向边界框模型"},
            "YOLO11s-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-obb.pt", "size": "20.1MB", "desc": "Small定向边界框模型"},
            "YOLO11m-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-obb.pt", "size": "42.3MB", "desc": "Medium定向边界框模型"},
            "YOLO11l-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-obb.pt", "size": "87.9MB", "desc": "Large定向边界框模型"},
            "YOLO11x-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-obb.pt", "size": "138.1MB", "desc": "XLarge定向边界框模型"},

            # YOLO26 检测模型
            "YOLO26n": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt", "size": "5.4MB", "desc": "YOLO26轻量版，专为边缘设备优化"},
            "YOLO26s": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt", "size": "19.9MB", "desc": "YOLO26小型版，速度与精度均衡"},
            "YOLO26m": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt", "size": "41.2MB", "desc": "YOLO26中型版，推荐配置"},
            "YOLO26l": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt", "size": "87.8MB", "desc": "YOLO26大型版，高精度检测"},
            "YOLO26x": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt", "size": "138.8MB", "desc": "YOLO26超大版，极致精度"},
            # YOLO26 分割模型
            "YOLO26n-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt", "size": "5.9MB", "desc": "YOLO26 Nano分割模型"},
            "YOLO26s-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt", "size": "21.3MB", "desc": "YOLO26 Small分割模型"},
            "YOLO26m-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-seg.pt", "size": "44.0MB", "desc": "YOLO26 Medium分割模型"},
            "YOLO26l-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-seg.pt", "size": "87.9MB", "desc": "YOLO26 Large分割模型"},
            "YOLO26x-seg": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.pt", "size": "138.1MB", "desc": "YOLO26 XLarge分割模型"},
            # YOLO26 姿态模型
            "YOLO26n-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt", "size": "5.5MB", "desc": "YOLO26 Nano姿态估计模型"},
            "YOLO26s-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt", "size": "20.1MB", "desc": "YOLO26 Small姿态估计模型"},
            "YOLO26m-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-pose.pt", "size": "42.3MB", "desc": "YOLO26 Medium姿态估计模型"},
            "YOLO26l-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-pose.pt", "size": "87.9MB", "desc": "YOLO26 Large姿态估计模型"},
            "YOLO26x-pose": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt", "size": "138.1MB", "desc": "YOLO26 XLarge姿态估计模型"},
            # YOLO26 分类模型
            "YOLO26n-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt", "size": "5.4MB", "desc": "YOLO26 Nano分类模型"},
            "YOLO26s-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-cls.pt", "size": "19.9MB", "desc": "YOLO26 Small分类模型"},
            "YOLO26m-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-cls.pt", "size": "40.8MB", "desc": "YOLO26 Medium分类模型"},
            "YOLO26l-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-cls.pt", "size": "68.9MB", "desc": "YOLO26 Large分类模型"},
            "YOLO26x-cls": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-cls.pt", "size": "109.8MB", "desc": "YOLO26 XLarge分类模型"},
            # YOLO26 OBB模型
            "YOLO26n-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-obb.pt", "size": "5.5MB", "desc": "YOLO26 Nano定向边界框模型"},
            "YOLO26s-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-obb.pt", "size": "20.1MB", "desc": "YOLO26 Small定向边界框模型"},
            "YOLO26m-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-obb.pt", "size": "42.3MB", "desc": "YOLO26 Medium定向边界框模型"},
            "YOLO26l-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-obb.pt", "size": "87.9MB", "desc": "YOLO26 Large定向边界框模型"},
            "YOLO26x-obb": {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-obb.pt", "size": "138.1MB", "desc": "YOLO26 XLarge定向边界框模型"},
        }

        # 刷新模型列表
        self._refresh_model_combo()

    def _get_weights_dir(self) -> Path:
        """获取权重文件夹路径 - 在main.py同目录下"""
        from pathlib import Path
        import sys

        # 获取main.py所在目录（即程序入口点目录）
        if hasattr(sys, '_MEIPASS'):
            # PyInstaller打包后的情况
            base_dir = Path(sys._MEIPASS)
        else:
            # 正常Python运行
            # 尝试找到main.py所在目录
            main_file = None
            for frame in sys._current_frames().values():
                try:
                    # 尝试从调用栈中找到main.py
                    import inspect
                    for f in inspect.stack():
                        if f.filename.endswith('main.py'):
                            main_file = Path(f.filename)
                            break
                except:
                    pass
                if main_file:
                    break

            if main_file and main_file.exists():
                base_dir = main_file.parent
            else:
                # 回退：使用当前工作目录
                base_dir = Path.cwd()

        weights_dir = base_dir / "weights"
        weights_dir.mkdir(exist_ok=True)
        return weights_dir

    def _refresh_managed_datasets(self):
        """刷新数据集管理中的数据集列表"""
        try:
            from pathlib import Path
            import json

            # 清空当前列表
            self.managed_dataset_combo.clear()
            self.managed_dataset_combo.addItem("请选择数据集...", "")

            # 获取工作目录 - 使用多种方式尝试
            workspace_dir = None

            # 方式1: 从config获取
            if hasattr(self, 'config') and self.config:
                if hasattr(self.config, 'workspace_dir'):
                    workspace_dir = Path(self.config.workspace_dir)
                elif hasattr(self.config, 'get'):
                    workspace_dir = Path(self.config.get('workspace_dir', 'workspace'))

            # 方式2: 使用默认路径
            if workspace_dir is None:
                # 尝试从当前文件位置推导
                current_file = Path(__file__).resolve()
                # 假设路径是: gui/widgets/training_widget.py
                project_root = current_file.parent.parent.parent
                workspace_dir = project_root / "workspace"

            datasets_dir = workspace_dir / "datasets"

            self.logger.info(f"查找数据集目录: {datasets_dir}")

            if not datasets_dir.exists():
                self.logger.warning(f"数据集目录不存在: {datasets_dir}")
                self.managed_dataset_combo.addItem("暂无可用数据集", "")
                return

            # 遍历数据集目录
            dataset_count = 0
            for dataset_path in datasets_dir.iterdir():
                if dataset_path.is_dir():
                    # 检查是否存在 data.yaml 文件
                    data_yaml_path = dataset_path / "data.yaml"
                    if data_yaml_path.exists():
                        # 读取 dataset_info.json 获取信息
                        info_path = dataset_path / "dataset_info.json"
                        dataset_name = dataset_path.name
                        num_images = 0
                        num_classes = 0

                        if info_path.exists():
                            try:
                                with open(info_path, 'r', encoding='utf-8') as f:
                                    info = json.load(f)
                                    dataset_name = info.get('name', dataset_path.name)
                                    num_images = info.get('num_images', 0)
                                    num_classes = info.get('num_classes', 0)
                            except Exception as e:
                                self.logger.debug(f"读取 dataset_info.json 失败: {e}")

                        display_text = f"{dataset_name} ({num_images}张图像, {num_classes}类)"
                        self.managed_dataset_combo.addItem(display_text, str(data_yaml_path))
                        dataset_count += 1

            if dataset_count == 0:
                self.managed_dataset_combo.addItem("暂无可用数据集", "")
            else:
                self.logger.info(f"已加载 {dataset_count} 个数据集")

        except Exception as e:
            self.logger.error(f"刷新数据集列表失败: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            self.managed_dataset_combo.clear()
            self.managed_dataset_combo.addItem("加载失败", "")

    def _browse_dataset(self):
        """浏览数据集"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择数据集配置文件", "", "YAML文件 (*.yaml *.yml)"
        )
        if file_path:
            self.local_dataset_path.setText(file_path)
    
    def _load_training_config(self):
        """加载训练配置"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "加载配置", "", "JSON文件 (*.json)"
        )
        if file_path:
            try:
                config = TrainingConfig.load_from_file(file_path)
                self._apply_config_to_ui(config)
                QMessageBox.information(self, "成功", "配置已加载")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"加载失败: {str(e)}")
    
    def _save_training_config(self):
        """保存训练配置"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存配置", "training_config.json", "JSON文件 (*.json)"
        )
        if file_path:
            try:
                config = self._get_config_from_ui()
                config.save_to_file(file_path)
                QMessageBox.information(self, "成功", "配置已保存")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")
    
    def _reset_default_params(self):
        """恢复默认参数"""
        reply = QMessageBox.question(
            self, "确认", "确定要恢复默认参数吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            default_config = TrainingConfig()
            self._apply_config_to_ui(default_config)
    
    def _apply_config_to_ui(self, config: TrainingConfig):
        """应用配置到UI"""
        # 模型
        model_index = self.params_model_combo.findText(config.model_type, Qt.MatchStartsWith)
        if model_index >= 0:
            self.params_model_combo.setCurrentIndex(model_index)
        self.pretrained_check.setChecked(config.pretrained)
        
        # 基本参数
        self.params_epochs.setValue(config.epochs)
        self.params_batch.setValue(config.batch_size)
        self.params_imgsz.setValue(config.img_size)
        self.params_lr.setValue(config.learning_rate)
        
        # 高级参数
        opt_index = self.params_optimizer.findText(config.optimizer)
        if opt_index >= 0:
            self.params_optimizer.setCurrentIndex(opt_index)
        self.params_momentum.setValue(config.momentum)
        self.params_weight_decay.setValue(config.weight_decay)
        self.params_warmup.setValue(config.warmup_epochs)
        self.params_amp.setChecked(config.amp)
        self.params_augment.setChecked(True)  # 默认启用

    def _get_cache_display_text(self, cache_value) -> str:
        """获取缓存状态的显示文本"""
        if cache_value == "disk":
            return "磁盘缓存"
        elif cache_value == True:
            return "内存缓存"
        else:
            return "禁用"

    def _get_config_from_ui(self) -> TrainingConfig:
        """从UI获取配置"""
        config = TrainingConfig()

        # 模型 - 使用新的模型路径获取方式
        model_key = self.params_model_combo.currentData()
        if model_key:
            config.model_type = model_key.lower()
            # 检查模型是否已下载
            weights_dir = self._get_weights_dir()
            pt_file = weights_dir / f"{model_key.lower()}.pt"
            if pt_file.exists():
                config.model_path = str(pt_file)
            else:
                config.model_path = model_key.lower()  # YOLO会自动下载
        else:
            config.model_type = "yolo11n"
            config.model_path = "yolo11n"
        config.pretrained = self.pretrained_check.isChecked()

        # 数据集 - 优先使用数据集管理中选择的
        managed_dataset_path = self.managed_dataset_combo.currentData()
        if managed_dataset_path and managed_dataset_path != "":
            config.dataset_path = managed_dataset_path
        else:
            config.dataset_path = self.local_dataset_path.text()

        # 从 data.yaml 读取数据集名称和类别信息
        if config.dataset_path and os.path.exists(config.dataset_path):
            try:
                import yaml
                with open(config.dataset_path, 'r', encoding='utf-8') as f:
                    data_yaml = yaml.safe_load(f)

                # 获取数据集名称
                # 优先使用数据集管理下拉框中显示的名称（去掉括号内的统计信息）
                managed_dataset_text = self.managed_dataset_combo.currentText()
                if managed_dataset_text and managed_dataset_text != "请选择数据集..." and managed_dataset_text != "暂无可用数据集":
                    # 提取名称部分（去掉 " (200张图像, 4类)" 这样的后缀）
                    import re
                    match = re.match(r'(.+?)\s*\(', managed_dataset_text)
                    if match:
                        config.dataset_name = match.group(1).strip()
                    else:
                        config.dataset_name = managed_dataset_text.strip()
                else:
                    # 如果没有从下拉框获取到，使用数据集文件夹名称
                    dataset_dir = os.path.dirname(config.dataset_path)
                    config.dataset_name = os.path.basename(dataset_dir)

                # 获取类别信息
                names = data_yaml.get('names', [])
                if isinstance(names, dict):
                    # 如果是字典格式 {0: 'class1', 1: 'class2'}
                    config.dataset_categories = [names.get(i, f"类别{i}") for i in range(len(names))]
                elif isinstance(names, list):
                    # 如果是列表格式 ['class1', 'class2']
                    config.dataset_categories = names
                else:
                    config.dataset_categories = []
            except Exception as e:
                self.logger.warning(f"读取数据集配置失败: {e}")
                config.dataset_categories = []

        # 基本参数
        config.epochs = self.params_epochs.value()
        config.batch_size = self.params_batch.value()
        config.img_size = self.params_imgsz.value()
        config.learning_rate = self.params_lr.value()
        config.device = self.params_device.currentText().lower()
        config.optimizer = self.params_optimizer.currentText()
        config.workers = self.params_workers.value()

        # 训练设置
        config.save = self.params_save.isChecked()
        config.save_period = self.params_save_period.value()
        # 处理缓存参数: False, True, "disk"
        cache_text = self.params_cache.currentText()
        if cache_text == "True":
            config.cache = True
        elif cache_text == "disk":
            config.cache = "disk"
        else:
            config.cache = False
        config.patience = self.params_patience.value()
        config.amp = self.params_amp.isChecked()
        config.single_cls = self.params_single_cls.isChecked()
        config.rect = self.params_rect.isChecked()
        config.cos_lr = self.params_cos_lr.isChecked()
        config.close_mosaic = self.params_close_mosaic.value()
        config.multi_scale = self.params_multi_scale.isChecked()
        config.freeze = self.params_freeze.value()

        # 数据增强
        config.hsv_h = self.params_hsv_h.value()
        config.hsv_s = self.params_hsv_s.value()
        config.hsv_v = self.params_hsv_v.value()
        config.degrees = self.params_degrees.value()
        config.translate = self.params_translate.value()
        config.scale = self.params_scale.value()
        config.shear = self.params_shear.value()
        config.fliplr = self.params_fliplr.value()
        config.flipud = self.params_flipud.value()
        config.mosaic = self.params_mosaic.value()
        config.mixup = self.params_mixup.value()
        config.copy_paste = self.params_copy_paste.value()

        # 超参数
        config.momentum = self.params_momentum.value()
        config.weight_decay = self.params_weight_decay.value()
        config.lrf = self.params_lrf.value()
        config.warmup_epochs = self.params_warmup_epochs.value()
        config.warmup_momentum = self.params_warmup_momentum.value()
        config.box = self.params_box.value()
        config.cls = self.params_cls.value()
        config.dfl = self.params_dfl.value()
        config.nbs = self.params_nbs.value()

        return config
    
    def _validate_parameters(self) -> bool:
        """验证参数 - 包括检查模型是否已下载"""
        config = self._get_config_from_ui()

        errors = []

        if not config.dataset_path:
            errors.append("请选择数据集")
        elif not os.path.exists(config.dataset_path):
            errors.append("数据集路径不存在")

        if config.epochs < 1:
            errors.append("训练轮数必须大于0")

        if config.batch_size < -1:
            errors.append("批次大小必须大于等于-1（-1表示自动检测）")

        if config.learning_rate <= 0:
            errors.append("学习率必须大于0")

        # 检查模型是否已下载
        model_key = self.params_model_combo.currentData()
        if model_key:
            weights_dir = self._get_weights_dir()
            pt_file = weights_dir / f"{model_key.lower()}.pt"
            if not pt_file.exists():
                errors.append(f"模型 {model_key} 未下载，请先下载模型")

        if errors:
            QMessageBox.warning(self, "参数错误", "\n".join(errors))
            # 如果有模型未下载的错误，自动打开模型管理界面
            if any("未下载" in error for error in errors):
                self._open_model_manager_dialog()
            return False

        QMessageBox.information(self, "验证通过", "参数验证通过！")
        return True
    
    def _start_training_from_params(self):
        """从参数页面开始训练 - 重置界面后启动"""
        if not self._validate_parameters():
            return

        # 重置训练界面和完成界面
        self._reset_training_interface()

        # 重置数据集准备工作流界面
        self._reset_dataset_workflow()

        config = self._get_config_from_ui()
        config.resume = False  # 新训练，不恢复
        self.training_config = config
        self._set_page(TrainingPage.TRAINING)
        self._start_training_process()

    def _reset_dataset_workflow(self):
        """重置数据集准备工作流 - 调用数据集工作流的重置功能"""
        try:
            main_window = self.window()
            if hasattr(main_window, 'workflow_widget'):
                # 获取数据集工作流widget
                workflow_widget = main_window.workflow_widget
                if hasattr(workflow_widget, '_auto_reset_workflow'):
                    workflow_widget._auto_reset_workflow()
                    self.logger.info("数据集准备工作流已重置")
        except Exception as e:
            self.logger.warning(f"重置数据集准备工作流失败: {e}")

    def _resume_training_from_params(self):
        """从参数页面继续训练（断点续训）- 直接设置resume=True"""
        # 验证基本参数
        config = self._get_config_from_ui()
        if not config.dataset_path:
            QMessageBox.warning(self, "参数错误", "请选择数据集")
            return

        # 重置训练界面和完成界面
        self._reset_training_interface()

        # 设置resume=True，YOLO会自动从最后一个检查点恢复
        config.resume = True
        self.training_config = config
        self._set_page(TrainingPage.TRAINING)
        self._start_training_process()

    def _find_all_checkpoints(self) -> list:
        """查找所有可用的训练检查点（包括epoch*.pt和last.pt）"""
        checkpoints = []
        try:
            runs_dir = Path("runs/detect/runs/train")
            if not runs_dir.exists():
                return checkpoints

            # 查找所有exp目录（按修改时间排序，最新的在前）
            exp_dirs = sorted(runs_dir.glob("exp*"), key=lambda x: x.stat().st_mtime, reverse=True)

            for exp_dir in exp_dirs[:5]:  # 只检查最近5个训练目录
                weights_dir = exp_dir / "weights"
                if weights_dir.exists():
                    # 查找所有epoch*.pt文件
                    epoch_files = sorted(weights_dir.glob("epoch*.pt"), key=lambda x: x.name)
                    for epoch_file in epoch_files:
                        try:
                            # 提取epoch数字
                            epoch_num = int(epoch_file.stem.replace("epoch", ""))
                            checkpoints.append({
                                "path": str(epoch_file),
                                "name": f"{exp_dir.name} - Epoch {epoch_num}",
                                "epoch": epoch_num,
                                "time": datetime.fromtimestamp(epoch_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                                "size": f"{epoch_file.stat().st_size / (1024**2):.1f}MB"
                            })
                        except ValueError:
                            continue

                    # 添加last.pt
                    last_pt = weights_dir / "last.pt"
                    if last_pt.exists():
                        checkpoints.append({
                            "path": str(last_pt),
                            "name": f"{exp_dir.name} - 最后检查点 (last.pt)",
                            "epoch": -1,  # 最后检查点
                            "time": datetime.fromtimestamp(last_pt.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                            "size": f"{last_pt.stat().st_size / (1024**2):.1f}MB"
                        })

            # 按epoch排序，最后检查点放在最后
            checkpoints.sort(key=lambda x: (x["epoch"] == -1, x["epoch"]))
            return checkpoints
        except Exception as e:
            print(f"查找检查点失败: {e}")
            return checkpoints

    def _show_checkpoint_dialog(self, checkpoints: list) -> str:
        """显示检查点选择对话框，返回选中的检查点路径"""
        dialog = QDialog(self)
        dialog.setWindowTitle("选择检查点继续训练")
        dialog.setMinimumSize(500, 400)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        layout = QVBoxLayout(dialog)

        # 说明文字
        info_label = QLabel("请选择要恢复的训练检查点：")
        layout.addWidget(info_label)

        # 检查点列表
        list_widget = QListWidget()
        for ckpt in checkpoints:
            item_text = f"{ckpt['name']}\n时间: {ckpt['time']}  大小: {ckpt['size']}"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, ckpt["path"])
            item.setToolTip(f"路径: {ckpt['path']}")
            list_widget.addItem(item)

        # 默认选中最后一个
        if list_widget.count() > 0:
            list_widget.setCurrentRow(list_widget.count() - 1)

        layout.addWidget(list_widget)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        btn_layout.addWidget(cancel_btn)

        ok_btn = QPushButton("确定")
        ok_btn.setStyleSheet("background-color: #2196f3; color: white;")
        ok_btn.clicked.connect(dialog.accept)
        btn_layout.addWidget(ok_btn)

        layout.addLayout(btn_layout)

        if dialog.exec() == QDialog.Accepted:
            current_item = list_widget.currentItem()
            if current_item:
                return current_item.data(Qt.UserRole)
        return ""

    def _reset_training_interface(self):
        """重置训练界面和完成界面内容"""
        # 重置训练页面
        if hasattr(self, 'training_progress_bar'):
            self.training_progress_bar.setValue(0)
        if hasattr(self, 'current_epoch_display'):
            self.current_epoch_display.setText("当前轮次: 0/0")
        if hasattr(self, 'elapsed_time_label'):
            self.elapsed_time_label.setText("已用时间: 00:00:00")
        if hasattr(self, 'training_log_text'):
            self.training_log_text.clear()
        if hasattr(self, 'training_status_label'):
            self.training_status_label.setText("准备中...")
            self.training_status_label.setStyleSheet("")

        # 重置资源使用显示
        if hasattr(self, 'cpu_usage_label'):
            self.cpu_usage_label.setText("CPU: 0%")
        if hasattr(self, 'memory_usage_label'):
            self.memory_usage_label.setText("内存: 0%")
        if hasattr(self, 'gpu_usage_label'):
            self.gpu_usage_label.setText("GPU: N/A")
        if hasattr(self, 'gpu_memory_label'):
            self.gpu_memory_label.setText("GPU显存: N/A")

        # 重置训练指标表格
        if hasattr(self, 'training_metrics_table'):
            for row in range(self.training_metrics_table.rowCount()):
                self.training_metrics_table.setItem(row, 1, QTableWidgetItem("-"))
                self.training_metrics_table.setItem(row, 2, QTableWidgetItem("-"))

        # 重置训练曲线
        if hasattr(self, 'training_curves_widget'):
            self.training_curves_widget.set_csv_path("")

        # 重置完成页面
        if hasattr(self, 'completed_log_text'):
            self.completed_log_text.clear()
        if hasattr(self, 'completed_curves_widget'):
            self.completed_curves_widget.set_csv_path("")

        # 重置最优值标签
        if hasattr(self, 'best_map_labels'):
            for key in self.best_map_labels:
                self.best_map_labels[key].setText("--")

        # 重置最后轮次结果标签
        if hasattr(self, 'final_result_labels'):
            for key in self.final_result_labels:
                self.final_result_labels[key].setText("--")

        # 重置训练信息标签
        if hasattr(self, 'info_labels'):
            for key in self.info_labels:
                self.info_labels[key].setText("--")

        # 清除CSV路径
        if hasattr(self, 'csv_path'):
            self.csv_path = None

        # 清除训练结果
        if hasattr(self, 'training_results'):
            self.training_results = {}

        # 清除训练历史
        if hasattr(self, 'training_worker') and self.training_worker:
            self.training_worker.metrics_history = []
    
    # ==================== 页面3: 模型训练 ====================
    
    def _create_training_page(self) -> QWidget:
        """创建模型训练页面 - 重构版"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        # 标题
        title_layout = QHBoxLayout()

        title = QLabel("🚀 模型训练中")
        title_font = QFont("Microsoft YaHei", 18, QFont.Bold)
        title.setFont(title_font)
        title_layout.addWidget(title)

        title_layout.addStretch()

        # 状态指示器
        self.training_status_label = QLabel("准备中...")
        title_layout.addWidget(self.training_status_label)

        layout.addLayout(title_layout)

        # 主分割器
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：进度、资源和指标（占3/7）
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # 进度卡片 - 简化版
        progress_card = QGroupBox("📊 训练进度")
        progress_card.setMaximumHeight(140)
        progress_layout = QVBoxLayout(progress_card)
        progress_layout.setSpacing(8)

        # 总体进度
        self.training_progress_bar = QProgressBar()
        self.training_progress_bar.setMaximum(100)
        self.training_progress_bar.setTextVisible(True)
        self.training_progress_bar.setFormat("总体进度: %p%")
        self.training_progress_bar.setMinimumHeight(25)
        progress_layout.addWidget(self.training_progress_bar)

        # 当前轮次显示（文本形式，非进度条）
        self.current_epoch_display = QLabel("当前轮次: 0/0")
        self.current_epoch_display.setAlignment(Qt.AlignCenter)
        self.current_epoch_display.setStyleSheet("font-size: 14px; font-weight: bold; color: #2196f3;")
        progress_layout.addWidget(self.current_epoch_display)

        # 已用时间 - 居中显示
        self.elapsed_time_label = QLabel("已用时间: 00:00:00")
        self.elapsed_time_label.setAlignment(Qt.AlignCenter)
        self.elapsed_time_label.setStyleSheet("font-size: 12px; color: #666;")
        progress_layout.addWidget(self.elapsed_time_label)

        left_layout.addWidget(progress_card)

        # 资源使用卡片
        resource_card = QGroupBox("💻 资源使用")
        resource_card.setMaximumHeight(100)
        resource_layout = QGridLayout(resource_card)
        resource_layout.setSpacing(10)

        self.cpu_usage_label = QLabel("CPU: 0%")
        resource_layout.addWidget(self.cpu_usage_label, 0, 0)

        self.memory_usage_label = QLabel("内存: 0%")
        resource_layout.addWidget(self.memory_usage_label, 0, 1)

        self.gpu_usage_label = QLabel("GPU: N/A")
        resource_layout.addWidget(self.gpu_usage_label, 1, 0)

        self.gpu_memory_label = QLabel("GPU显存: N/A")
        resource_layout.addWidget(self.gpu_memory_label, 1, 1)

        left_layout.addWidget(resource_card)

        # 指标卡片 - 从results.csv读取，拉长填充剩余空间
        metrics_card = QGroupBox("📈 训练指标")
        metrics_layout = QVBoxLayout(metrics_card)

        self.training_metrics_table = QTableWidget()
        self.training_metrics_table.setColumnCount(3)
        self.training_metrics_table.setHorizontalHeaderLabels(["指标", "当前值", "最佳值"])
        self.training_metrics_table.horizontalHeader().setStretchLastSection(True)
        self.training_metrics_table.verticalHeader().setVisible(False)

        # 初始化指标行
        metrics = ["box_loss", "cls_loss", "dfl_loss", "mAP50", "mAP50-95"]
        self.training_metrics_table.setRowCount(len(metrics))
        for i, metric in enumerate(metrics):
            self.training_metrics_table.setItem(i, 0, QTableWidgetItem(metric))
            self.training_metrics_table.setItem(i, 1, QTableWidgetItem("-"))
            self.training_metrics_table.setItem(i, 2, QTableWidgetItem("-"))

        metrics_layout.addWidget(self.training_metrics_table)
        left_layout.addWidget(metrics_card, 1)  # 设置stretch factor为1，填充剩余空间

        splitter.addWidget(left_widget)

        # 右侧：日志和曲线（占4/7）- 使用QTabWidget切换
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.training_tab_widget = QTabWidget()

        # Tab 1: 训练日志
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        log_layout.setContentsMargins(0, 0, 0, 0)

        self.training_log_text = QTextEdit()
        self.training_log_text.setReadOnly(True)
        self.training_log_text.setLineWrapMode(QTextEdit.WidgetWidth)
        log_layout.addWidget(self.training_log_text)

        self.training_tab_widget.addTab(log_tab, "📝 训练日志")

        # Tab 2: 训练曲线
        curves_tab = QWidget()
        curves_layout = QVBoxLayout(curves_tab)
        curves_layout.setContentsMargins(0, 0, 0, 0)

        self.training_curves_widget = TrainingCurvesWidget()
        curves_layout.addWidget(self.training_curves_widget)

        self.training_tab_widget.addTab(curves_tab, "📈 训练曲线")

        right_layout.addWidget(self.training_tab_widget)
        splitter.addWidget(right_widget)

        # 设置分割器比例：左侧占3/7(约43%)，右侧占4/7(约57%)
        splitter.setSizes([350, 650])
        splitter.setStretchFactor(0, 3)  # 左侧拉伸因子3
        splitter.setStretchFactor(1, 4)  # 右侧拉伸因子4
        layout.addWidget(splitter, 1)

        # 延迟应用主题到训练曲线widget（确保父窗口层次结构已建立）
        QTimer.singleShot(100, self._apply_theme_to_curves)

        # 控制按钮
        control_layout = QHBoxLayout()

        self.pause_btn = QPushButton("⏸️ 暂停")
        self.pause_btn.setMinimumHeight(40)
        self.pause_btn.clicked.connect(self._pause_training)
        control_layout.addWidget(self.pause_btn)

        self.resume_btn = QPushButton("▶️ 继续")
        self.resume_btn.setMinimumHeight(40)
        self.resume_btn.clicked.connect(self._resume_training)
        self.resume_btn.hide()
        control_layout.addWidget(self.resume_btn)

        control_layout.addStretch()

        self.stop_training_btn = QPushButton("⏹️ 终止训练")
        self.stop_training_btn.setMinimumHeight(40)
        self.stop_training_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #d32f2f;
            }
        """)
        self.stop_training_btn.clicked.connect(self._stop_training_process)
        control_layout.addWidget(self.stop_training_btn)

        control_layout.addSpacing(10)

        # 查看训练结果按钮（训练完成后显示）
        self.view_results_btn = QPushButton("📊 查看训练结果")
        self.view_results_btn.setMinimumHeight(40)
        self.view_results_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                border-radius: 6px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #388e3c;
            }
        """)
        self.view_results_btn.clicked.connect(self._view_training_results)
        self.view_results_btn.hide()  # 初始隐藏
        control_layout.addWidget(self.view_results_btn)

        layout.addLayout(control_layout)

        return page
    
    def _start_training_process(self):
        """开始训练进程"""
        # 重置UI
        self.training_progress_bar.setValue(0)
        self.training_log_text.clear()
        self.training_status_label.setText("训练中...")
        self.training_status_label.setStyleSheet("color: #4caf50;")

        # 重置当前轮次显示
        self.current_epoch_display.setText(f"当前轮次: 0/{self.training_config.epochs}")

        # 重置指标
        for row in range(self.training_metrics_table.rowCount()):
            self.training_metrics_table.setItem(row, 1, QTableWidgetItem("-"))
            self.training_metrics_table.setItem(row, 2, QTableWidgetItem("-"))

        # 重置训练曲线
        if hasattr(self, 'training_curves_widget'):
            self.training_curves_widget.set_csv_path("")

        # 重置控制按钮状态
        if hasattr(self, 'view_results_btn'):
            self.view_results_btn.hide()
        if hasattr(self, 'stop_training_btn'):
            self.stop_training_btn.show()
        if hasattr(self, 'pause_btn'):
            self.pause_btn.show()
        if hasattr(self, 'resume_btn'):
            self.resume_btn.hide()

        # 创建训练线程
        self.training_worker = TrainingWorker(self.training_config, self.env_info)
        self.training_worker.epoch_started.connect(self._on_training_epoch_started)
        self.training_worker.epoch_finished.connect(self._on_training_epoch_finished)
        self.training_worker.batch_progress.connect(self._on_training_batch_progress)
        self.training_worker.metrics_updated.connect(self._on_training_metrics_updated)
        self.training_worker.log_message.connect(self._on_training_log_message)
        self.training_worker.training_finished.connect(self._on_training_finished)
        self.training_worker.resource_usage.connect(self._on_resource_usage_updated)
        self.training_worker.csv_path_updated.connect(self._on_csv_path_updated)

        # 启动训练
        self.training_worker.start()

        # 启动资源监控定时器
        self.resource_timer = QTimer()
        self.resource_timer.timeout.connect(self._update_elapsed_time)
        self.resource_timer.start(1000)  # 每秒更新

        self.training_start_time = time.time()
    
    def _on_training_epoch_started(self, epoch: int):
        """训练轮次开始"""
        self.current_epoch_display.setText(f"当前轮次: {epoch + 1}/{self.training_config.epochs}")

    def _on_training_epoch_finished(self, epoch: int, metrics: dict):
        """训练轮次完成 - 更新进度、指标和曲线"""
        progress = int((epoch + 1) / self.training_config.epochs * 100)
        self.training_progress_bar.setValue(progress)
        self.current_epoch_display.setText(f"当前轮次: {epoch + 1}/{self.training_config.epochs}")

        # 从results.csv刷新指标和曲线
        if hasattr(self, 'csv_path') and self.csv_path and os.path.exists(self.csv_path):
            self._refresh_metrics_from_csv()
            if hasattr(self, 'training_curves_widget'):
                self.training_curves_widget.refresh()
        
        # 发送训练数据更新信号到仪表盘
        training_data = {
            'epoch': epoch + 1,
            'epochs': self.training_config.epochs,
            'metrics': metrics,
            'csv_path': getattr(self, 'csv_path', None),
            'is_running': True
        }
        self.training_data_updated.emit(training_data)

    def _on_training_batch_progress(self, batch: int, total: int, epoch: int):
        """训练批次进度 - 简化版不再显示批次进度"""
        # 批次进度不再显示，只记录日志
        pass
    
    def _on_training_metrics_updated(self, metrics: dict):
        """训练指标更新"""
        metric_mapping = {
            "train/box_loss": ("box_loss", "{:.4f}"),
            "train/cls_loss": ("cls_loss", "{:.4f}"),
            "train/dfl_loss": ("dfl_loss", "{:.4f}"),
            "metrics/mAP50(B)": ("mAP50", "{:.4f}"),
            "metrics/mAP50-95(B)": ("mAP50-95", "{:.4f}"),
        }
        
        for key, (display_name, fmt) in metric_mapping.items():
            if key in metrics:
                value = metrics[key]
                for row in range(self.training_metrics_table.rowCount()):
                    item = self.training_metrics_table.item(row, 0)
                    if item and item.text() == display_name:
                        self.training_metrics_table.setItem(row, 1, QTableWidgetItem(fmt.format(value)))
                        
                        # 更新最佳值
                        best_item = self.training_metrics_table.item(row, 2)
                        if best_item:
                            best_text = best_item.text()
                            if best_text == "-":
                                best_val = value
                            else:
                                try:
                                    best_val = float(best_text)
                                except:
                                    best_val = value
                            
                            if "loss" in display_name:
                                if value < best_val:
                                    self.training_metrics_table.setItem(row, 2, QTableWidgetItem(fmt.format(value)))
                            else:
                                if value > best_val:
                                    self.training_metrics_table.setItem(row, 2, QTableWidgetItem(fmt.format(value)))
                        break
    
    def _on_training_log_message(self, message: str):
        """训练日志消息"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.training_log_text.append(f"[{timestamp}] {message}")
        
        scrollbar = self.training_log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def _on_resource_usage_updated(self, usage: dict):
        """资源使用更新 - 修复GPU显示"""
        self.cpu_usage_label.setText(f"CPU: {usage.get('cpu_percent', 0):.1f}%")
        self.memory_usage_label.setText(f"内存: {usage.get('memory_percent', 0):.1f}%")

        # GPU显示 - 检查是否有有效值
        gpu_percent = usage.get('gpu_percent')
        gpu_memory_used = usage.get('gpu_memory_used')
        gpu_memory_total = usage.get('gpu_memory_total')

        if gpu_percent is not None:
            self.gpu_usage_label.setText(f"GPU: {gpu_percent:.1f}%")
        else:
            self.gpu_usage_label.setText("GPU: N/A")

        if gpu_memory_used is not None and gpu_memory_total is not None:
            self.gpu_memory_label.setText(f"GPU显存: {gpu_memory_used:.1f}/{gpu_memory_total:.1f}GB")
        else:
            self.gpu_memory_label.setText("GPU显存: N/A")

    def _on_csv_path_updated(self, csv_path: str):
        """CSV文件路径更新"""
        self.csv_path = csv_path
        if hasattr(self, 'training_curves_widget'):
            self.training_curves_widget.set_csv_path(csv_path)

    def _refresh_metrics_from_csv(self):
        """从CSV文件刷新训练指标"""
        if not hasattr(self, 'csv_path') or not self.csv_path or not os.path.exists(self.csv_path):
            return

        try:
            with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

                if not rows:
                    return

                # 获取最后一行数据（最新epoch）
                latest_row = rows[-1]

                # 指标映射
                metric_mapping = {
                    'train/box_loss': ('box_loss', '{:.4f}', 'min'),
                    'train/cls_loss': ('cls_loss', '{:.4f}', 'min'),
                    'train/dfl_loss': ('dfl_loss', '{:.4f}', 'min'),
                    'metrics/mAP50(B)': ('mAP50', '{:.4f}', 'max'),
                    'metrics/mAP50-95(B)': ('mAP50-95', '{:.4f}', 'max'),
                }

                for csv_key, (display_name, fmt, opt_type) in metric_mapping.items():
                    if csv_key in latest_row:
                        try:
                            current_value = float(latest_row[csv_key])

                            # 计算最佳值
                            all_values = []
                            for row in rows:
                                try:
                                    all_values.append(float(row[csv_key]))
                                except (ValueError, KeyError):
                                    continue

                            if opt_type == 'min':
                                best_value = min(all_values) if all_values else current_value
                            else:
                                best_value = max(all_values) if all_values else current_value

                            # 更新表格
                            for row_idx in range(self.training_metrics_table.rowCount()):
                                item = self.training_metrics_table.item(row_idx, 0)
                                if item and item.text() == display_name:
                                    self.training_metrics_table.setItem(row_idx, 1, QTableWidgetItem(fmt.format(current_value)))
                                    self.training_metrics_table.setItem(row_idx, 2, QTableWidgetItem(fmt.format(best_value)))
                                    break
                        except (ValueError, KeyError):
                            continue

        except Exception as e:
            print(f"刷新指标失败: {e}")

    def _update_elapsed_time(self):
        """更新已用时间"""
        if hasattr(self, 'training_start_time'):
            elapsed = time.time() - self.training_start_time
            elapsed_str = str(timedelta(seconds=int(elapsed)))
            self.elapsed_time_label.setText(f"已用时间: {elapsed_str}")
    
    def _on_training_finished(self, success: bool, message: str, results: dict):
        """训练完成 - 成功时显示查看结果按钮，终止时返回参数设置页面"""
        if hasattr(self, 'resource_timer'):
            self.resource_timer.stop()

        self.training_status_label.setText("已完成" if success else "已停止")
        self.training_status_label.setStyleSheet("color: #4caf50;" if success else "color: #f44336;")

        # 保存结果
        self.training_results = results
        
        # 发送训练完成信号到仪表盘
        training_data = {
            'epoch': results.get('epochs', 0),
            'epochs': results.get('epochs', 0),
            'metrics': results.get('metrics', {}),
            'csv_path': getattr(self, 'csv_path', None),
            'is_running': False,
            'success': success
        }
        self.training_data_updated.emit(training_data)

        # 根据训练结果决定跳转页面
        if success:
            # 训练成功完成，显示查看结果按钮，不自动跳转
            if hasattr(self, 'view_results_btn'):
                self.view_results_btn.show()
            if hasattr(self, 'stop_training_btn'):
                self.stop_training_btn.hide()
            if hasattr(self, 'pause_btn'):
                self.pause_btn.hide()
            if hasattr(self, 'resume_btn'):
                self.resume_btn.hide()
            
            # 先更新完成页面数据，然后自动导出训练结果PDF到训练目录
            self._update_completed_page()
            QTimer.singleShot(500, self._auto_export_training_pdf)
        else:
            # 训练被终止，返回参数设置页面
            QTimer.singleShot(1000, lambda: self._set_page(TrainingPage.PARAMETERS))

    def _view_training_results(self):
        """查看训练结果 - 从训练页面跳转到完成页面"""
        self._set_page(TrainingPage.COMPLETED)
    
    def _pause_training(self):
        """暂停训练"""
        if self.training_worker:
            self.training_worker.pause()
            self.pause_btn.hide()
            self.resume_btn.show()
            self.training_status_label.setText("已暂停")
    
    def _resume_training(self):
        """继续训练"""
        if self.training_worker:
            self.training_worker.resume()
            self.resume_btn.hide()
            self.pause_btn.show()
            self.training_status_label.setText("训练中...")
    
    def _stop_training_process(self):
        """停止训练进程"""
        reply = QMessageBox.question(
            self, "确认", "确定要终止训练吗？当前进度将丢失。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            if self.training_worker:
                self.training_worker.stop()
    
    # ==================== 页面4: 训练完成 ====================
    
    def _create_completed_page(self) -> QWidget:
        """创建训练完成页面 - 重构版，包含完整信息"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # 标题
        title = QLabel("✅ 模型训练完成！🎉")
        title_font = QFont("Microsoft YaHei", 50, QFont.Bold)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 40px; color: #4caf50; margin: 10px 0;")
        layout.addWidget(title)

        # 主分割器：左侧信息，右侧曲线
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：详细信息
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # mAP最优结果卡片
        best_map_card = QGroupBox("🏆 mAP最优结果")
        best_map_layout = QGridLayout(best_map_card)
        best_map_layout.setSpacing(10)

        self.best_map_labels = {}
        best_map_items = [
            ("best_map50_epoch", "mAP50最优轮次", "--"),
            ("best_map50_value", "mAP50最优值", "--"),
            ("best_map5095_epoch", "mAP50-95最优轮次", "--"),
            ("best_map5095_value", "mAP50-95最优值", "--"),
        ]
        for i, (key, label, default) in enumerate(best_map_items):
            lbl_title = QLabel(f"{label}:")
            lbl_title.setStyleSheet("font-size: 12px; color: #888;")
            lbl_value = QLabel(default)
            lbl_value.setStyleSheet("font-size: 14px; font-weight: bold; color: #2196f3;")
            self.best_map_labels[key] = lbl_value
            best_map_layout.addWidget(lbl_title, i // 2, (i % 2) * 2)
            best_map_layout.addWidget(lbl_value, i // 2, (i % 2) * 2 + 1)

        left_layout.addWidget(best_map_card)

        # 最后轮次结果卡片
        final_result_card = QGroupBox("📊 最后轮次结果")
        final_result_layout = QGridLayout(final_result_card)
        final_result_layout.setSpacing(10)

        self.final_result_labels = {}
        final_items = [
            ("final_epoch", "最后轮次", "--"),
            ("final_map50", "mAP50", "--"),
            ("final_map5095", "mAP50-95", "--"),
            ("final_box_loss", "box_loss", "--"),
            ("final_cls_loss", "cls_loss", "--"),
            ("final_dfl_loss", "dfl_loss", "--"),
        ]
        for i, (key, label, default) in enumerate(final_items):
            lbl_title = QLabel(f"{label}:")
            lbl_title.setStyleSheet("font-size: 12px; color: #888;")
            lbl_value = QLabel(default)
            lbl_value.setStyleSheet("font-size: 13px; font-weight: bold;")
            self.final_result_labels[key] = lbl_value
            final_result_layout.addWidget(lbl_title, i // 2, (i % 2) * 2)
            final_result_layout.addWidget(lbl_value, i // 2, (i % 2) * 2 + 1)

        left_layout.addWidget(final_result_card)

        # 训练信息卡片
        info_card = QGroupBox("ℹ️ 训练信息")
        info_layout = QGridLayout(info_card)
        info_layout.setSpacing(10)

        self.info_labels = {}
        info_items = [
            ("training_duration", "训练耗时", "--"),
            ("best_model", "最优模型", "--"),
            ("last_model", "最后模型", "--"),
        ]
        for i, (key, label, default) in enumerate(info_items):
            lbl_title = QLabel(f"{label}:")
            lbl_title.setStyleSheet("font-size: 12px; color: #888;")
            lbl_value = QLabel(default)
            lbl_value.setStyleSheet("font-size: 12px;")
            lbl_value.setWordWrap(True)
            self.info_labels[key] = lbl_value
            info_layout.addWidget(lbl_title, i, 0)
            info_layout.addWidget(lbl_value, i, 1)

        left_layout.addWidget(info_card)

        # 模型操作按钮 - 第一行
        model_btn_layout1 = QHBoxLayout()

        open_model_path_btn = QPushButton("📂 打开模型路径")
        open_model_path_btn.setMinimumHeight(40)
        open_model_path_btn.clicked.connect(self._open_model_path)
        model_btn_layout1.addWidget(open_model_path_btn)

        save_model_as_btn = QPushButton("💾 模型另存为")
        save_model_as_btn.setMinimumHeight(40)
        save_model_as_btn.clicked.connect(self._save_model_as)
        model_btn_layout1.addWidget(save_model_as_btn)

        left_layout.addLayout(model_btn_layout1)

        # 模型操作按钮 - 第二行
        model_btn_layout2 = QHBoxLayout()

        open_train_result_btn = QPushButton("📁 打开训练结果路径")
        open_train_result_btn.setMinimumHeight(40)
        open_train_result_btn.clicked.connect(self._open_train_result_path)
        model_btn_layout2.addWidget(open_train_result_btn)

        view_params_btn = QPushButton("📋 查看训练参数")
        view_params_btn.setMinimumHeight(40)
        view_params_btn.clicked.connect(self._view_training_params)
        model_btn_layout2.addWidget(view_params_btn)

        left_layout.addLayout(model_btn_layout2)

        # 导出PDF按钮
        export_pdf_btn = QPushButton("📄 导出训练结果PDF")
        export_pdf_btn.setMinimumHeight(40)
        export_pdf_btn.clicked.connect(self._export_training_pdf)
        left_layout.addWidget(export_pdf_btn)

        left_layout.addStretch()
        splitter.addWidget(left_widget)

        # 右侧：训练曲线和日志
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 使用Tab切换曲线和日志
        completed_tab = QTabWidget()

        # Tab 1: 训练曲线
        curves_tab = QWidget()
        curves_layout = QVBoxLayout(curves_tab)
        curves_layout.setContentsMargins(0, 0, 0, 0)

        self.completed_curves_widget = TrainingCurvesWidget()
        curves_layout.addWidget(self.completed_curves_widget)

        completed_tab.addTab(curves_tab, "📈 训练曲线")

        # Tab 2: 训练日志
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        log_layout.setContentsMargins(0, 0, 0, 0)

        self.completed_log_text = QTextEdit()
        self.completed_log_text.setReadOnly(True)
        log_layout.addWidget(self.completed_log_text)

        # 日志操作按钮
        log_btn_layout = QHBoxLayout()
        log_btn_layout.addStretch()

        view_full_log_btn = QPushButton("📄 查看完整日志")
        view_full_log_btn.clicked.connect(self._view_full_log)
        log_btn_layout.addWidget(view_full_log_btn)

        export_log_btn = QPushButton("📤 导出日志")
        export_log_btn.clicked.connect(self._export_log)
        log_btn_layout.addWidget(export_log_btn)

        log_layout.addLayout(log_btn_layout)
        completed_tab.addTab(log_tab, "📝 训练日志")

        right_layout.addWidget(completed_tab)
        splitter.addWidget(right_widget)

        # 设置分割器比例
        splitter.setSizes([400, 600])
        layout.addWidget(splitter, 1)

        # 底部操作按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        view_training_btn = QPushButton("👁️ 查看训练过程")
        view_training_btn.setMinimumHeight(45)
        view_training_btn.setMinimumWidth(150)
        view_training_btn.setStyleSheet("""
            QPushButton {
                background-color: #9c27b0;
                color: white;
                font-weight: bold;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #7b1fa2;
            }
        """)
        view_training_btn.clicked.connect(self._view_training_process)
        btn_layout.addWidget(view_training_btn)

        retrain_btn = QPushButton("🔄 重新训练")
        retrain_btn.setMinimumHeight(45)
        retrain_btn.setMinimumWidth(150)
        retrain_btn.setStyleSheet("""
            QPushButton {
                background-color: #ff9800;
                color: white;
                font-weight: bold;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #f57c00;
            }
        """)
        retrain_btn.clicked.connect(self._retrain_model)
        btn_layout.addWidget(retrain_btn)

        back_home_btn = QPushButton("🏠 返回首页")
        back_home_btn.setMinimumHeight(45)
        back_home_btn.setMinimumWidth(150)
        back_home_btn.clicked.connect(lambda: self._set_page(TrainingPage.ENVIRONMENT))
        btn_layout.addWidget(back_home_btn)

        eval_btn = QPushButton("🧪 模型评估")
        eval_btn.setMinimumHeight(45)
        eval_btn.setMinimumWidth(150)
        eval_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
                color: white;
                font-weight: bold;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """)
        eval_btn.clicked.connect(self._goto_evaluation)
        btn_layout.addWidget(eval_btn)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        return page
    
    def _update_completed_page(self):
        """更新完成页面数据 - 重构版"""
        # 复制日志
        self.completed_log_text.setText(self.training_log_text.toPlainText())

        # 更新训练曲线
        if hasattr(self, 'csv_path') and self.csv_path and os.path.exists(self.csv_path):
            self.completed_curves_widget.set_csv_path(self.csv_path)

        # 从CSV文件获取详细数据
        if hasattr(self, 'csv_path') and self.csv_path and os.path.exists(self.csv_path):
            try:
                with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)

                    if rows:
                        # 获取最优值
                        map50_values = [float(row.get('metrics/mAP50(B)', 0)) for row in rows]
                        map5095_values = [float(row.get('metrics/mAP50-95(B)', 0)) for row in rows]
                        epochs = [int(row.get('epoch', 0)) for row in rows]

                        best_map50 = max(map50_values)
                        best_map50_idx = map50_values.index(best_map50)
                        best_map50_epoch = epochs[best_map50_idx] + 1  # 转换为 1-based

                        best_map5095 = max(map5095_values)
                        best_map5095_idx = map5095_values.index(best_map5095)
                        best_map5095_epoch = epochs[best_map5095_idx] + 1  # 转换为 1-based

                        # 更新最优值标签
                        self.best_map_labels['best_map50_epoch'].setText(str(best_map50_epoch))
                        self.best_map_labels['best_map50_value'].setText(f"{best_map50:.4f}")
                        self.best_map_labels['best_map5095_epoch'].setText(str(best_map5095_epoch))
                        self.best_map_labels['best_map5095_value'].setText(f"{best_map5095:.4f}")

                        # 更新最后轮次结果
                        last_row = rows[-1]
                        final_epoch = int(last_row.get('epoch', 0)) + 1  # 转换为 1-based
                        self.final_result_labels['final_epoch'].setText(str(final_epoch))
                        self.final_result_labels['final_map50'].setText(f"{float(last_row.get('metrics/mAP50(B)', 0)):.4f}")
                        self.final_result_labels['final_map5095'].setText(f"{float(last_row.get('metrics/mAP50-95(B)', 0)):.4f}")
                        self.final_result_labels['final_box_loss'].setText(f"{float(last_row.get('train/box_loss', 0)):.4f}")
                        self.final_result_labels['final_cls_loss'].setText(f"{float(last_row.get('train/cls_loss', 0)):.4f}")
                        self.final_result_labels['final_dfl_loss'].setText(f"{float(last_row.get('train/dfl_loss', 0)):.4f}")

            except Exception as e:
                print(f"更新完成页面数据失败: {e}")

        # 更新训练信息
        if hasattr(self, 'training_results'):
            results = self.training_results

            if 'duration' in results:
                duration = results['duration']
                duration_str = str(timedelta(seconds=int(duration)))
                self.info_labels['training_duration'].setText(duration_str)

        # 更新模型信息
        weights_dir = self._get_training_weights_dir()
        if weights_dir and os.path.exists(weights_dir):
            best_path = os.path.join(weights_dir, 'best.pt')
            last_path = os.path.join(weights_dir, 'last.pt')
            
            if os.path.exists(best_path):
                size = os.path.getsize(best_path) / (1024**2)
                self.info_labels['best_model'].setText(f"best.pt ({size:.2f} MB)")
            else:
                self.info_labels['best_model'].setText("未找到")
            
            if os.path.exists(last_path):
                size = os.path.getsize(last_path) / (1024**2)
                self.info_labels['last_model'].setText(f"last.pt ({size:.2f} MB)")
            else:
                self.info_labels['last_model'].setText("未找到")

    def _get_training_weights_dir(self) -> str:
        """获取训练结果weights目录路径（用于训练完成后的模型操作）"""
        # 优先从csv_path推断
        if hasattr(self, 'csv_path') and self.csv_path:
            train_dir = os.path.dirname(self.csv_path)
            weights_dir = os.path.join(train_dir, 'weights')
            if os.path.exists(weights_dir):
                return weights_dir
        
        # 从training_results推断
        if hasattr(self, 'training_results') and 'model_path' in self.training_results:
            model_path = self.training_results['model_path']
            if model_path:
                # 如果路径包含weights，返回weights目录
                if 'weights' in model_path:
                    return os.path.dirname(os.path.abspath(model_path))
                # 否则假设是train目录下的best.pt，返回weights目录
                train_dir = os.path.dirname(os.path.abspath(model_path))
                weights_dir = os.path.join(train_dir, 'weights')
                if os.path.exists(weights_dir):
                    return weights_dir
                return train_dir
        
        return ""

    def _open_model_path(self):
        """打开模型所在路径 - 打开weights文件夹"""
        weights_dir = self._get_training_weights_dir()
        
        if weights_dir and os.path.exists(weights_dir):
            import subprocess
            import platform
            try:
                if platform.system() == "Windows":
                    subprocess.run(["explorer", weights_dir])
                elif platform.system() == "Darwin":
                    subprocess.run(["open", weights_dir])
                else:
                    subprocess.run(["xdg-open", weights_dir])
            except Exception as e:
                QMessageBox.warning(self, "警告", f"无法打开路径: {str(e)}")
        else:
            QMessageBox.warning(self, "警告", "模型路径不存在")

    def _save_model_as(self):
        """模型另存为 - 提供best.pt和last.pt选择"""
        weights_dir = self._get_training_weights_dir()
        
        if not weights_dir or not os.path.exists(weights_dir):
            QMessageBox.warning(self, "警告", "模型路径不存在")
            return
        
        # 创建选择对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("选择要保存的模型")
        dialog.setMinimumWidth(400)
        
        layout = QVBoxLayout(dialog)
        
        # 说明文字
        info_label = QLabel("请选择要保存的模型文件：")
        layout.addWidget(info_label)
        
        # 模型选择
        model_group = QButtonGroup(dialog)
        
        best_path = os.path.join(weights_dir, 'best.pt')
        last_path = os.path.join(weights_dir, 'last.pt')
        
        selected_model = {'path': best_path}  # 默认选择best.pt
        
        if os.path.exists(best_path):
            best_radio = QRadioButton(f"best.pt (最优模型) - {os.path.getsize(best_path)/(1024**2):.2f} MB")
            best_radio.setChecked(True)
            model_group.addButton(best_radio)
            layout.addWidget(best_radio)
        
        if os.path.exists(last_path):
            last_radio = QRadioButton(f"last.pt (最后模型) - {os.path.getsize(last_path)/(1024**2):.2f} MB")
            model_group.addButton(last_radio)
            layout.addWidget(last_radio)
            if not os.path.exists(best_path):
                last_radio.setChecked(True)
                selected_model['path'] = last_path
        
        def on_selection_changed():
            if best_radio.isChecked():
                selected_model['path'] = best_path
            else:
                selected_model['path'] = last_path
        
        if os.path.exists(best_path):
            best_radio.toggled.connect(on_selection_changed)
        
        layout.addSpacing(20)
        
        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        btn_layout.addWidget(cancel_btn)
        
        ok_btn = QPushButton("确定")
        ok_btn.setStyleSheet("background-color: #2196f3; color: white;")
        ok_btn.clicked.connect(dialog.accept)
        btn_layout.addWidget(ok_btn)
        
        layout.addLayout(btn_layout)
        
        if dialog.exec() != QDialog.Accepted:
            return
        
        # 选择保存路径
        source_path = selected_model['path']
        default_name = os.path.basename(source_path).replace('.pt', f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "模型另存为", default_name,
            "PyTorch模型 (*.pt)"
        )
        
        if file_path:
            try:
                shutil.copy2(source_path, file_path)
                QMessageBox.information(self, "成功", f"模型已保存到: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

    def _view_training_params(self):
        """查看训练参数"""
        dialog = QDialog(self)
        dialog.setWindowTitle("训练参数")
        dialog.setMinimumSize(500, 400)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        layout = QVBoxLayout(dialog)

        text_edit = QTextEdit()
        text_edit.setReadOnly(True)

        if hasattr(self, 'training_config'):
            config = self.training_config
            params_text = f"""
<b>模型配置:</b><br>
• 模型类型: {config.model_type}<br>
• 预训练: {'是' if config.pretrained else '否'}<br><br>

<b>训练参数:</b><br>
• 训练轮数: {config.epochs}<br>
• 批次大小: {config.batch_size}<br>
• 图像尺寸: {config.img_size}<br>
• 学习率: {config.learning_rate}<br>
• 优化器: {config.optimizer}<br>
• 设备: {config.device}<br>
• 工作线程: {config.workers}<br><br>

<b>高级参数:</b><br>
• 动量: {config.momentum}<br>
• 权重衰减: {config.weight_decay}<br>
• 预热轮数: {config.warmup_epochs}<br>
• AMP混合精度: {'启用' if config.amp else '禁用'}<br>
• 缓存: {self._get_cache_display_text(config.cache)}<br>
"""
            text_edit.setHtml(params_text)
        else:
            text_edit.setText("无训练参数信息")

        layout.addWidget(text_edit)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)

        dialog.exec()

    def _export_training_pdf(self):
        """导出训练结果为PDF（多页完整版）- 手动导出"""
        # 获取保存路径
        weights_dir = self._get_training_weights_dir()
        if not weights_dir:
            QMessageBox.warning(self, "错误", "无法获取训练目录")
            return

        train_dir = os.path.dirname(weights_dir)
        default_pdf_path = os.path.join(train_dir, "训练结果.pdf")

        pdf_path, _ = QFileDialog.getSaveFileName(
            self, "导出训练结果PDF", default_pdf_path,
            "PDF文件 (*.pdf)"
        )

        if not pdf_path:
            return

        # 调用通用的PDF生成方法
        success = self._generate_training_pdf(pdf_path, weights_dir)
        if success:
            QMessageBox.information(self, "成功", f"训练结果PDF已保存到:\n{pdf_path}")

    def _generate_training_pdf(self, pdf_path: str, weights_dir: str) -> bool:
        """生成训练结果PDF的通用方法"""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib import colors
            from reportlab.lib.units import cm
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
        except ImportError:
            if hasattr(self, '_on_training_log_message'):
                self._on_training_log_message("[警告] 缺少 reportlab 依赖，无法导出PDF报告")
            else:
                QMessageBox.warning(self, "缺少依赖", "请安装 reportlab: pip install reportlab")
            return False

        train_dir = os.path.dirname(weights_dir)

        try:
            # 尝试注册中文字体
            chinese_font = 'Helvetica'
            try:
                font_paths = [
                    'C:/Windows/Fonts/simhei.ttf',
                    'C:/Windows/Fonts/simsun.ttc',
                    'C:/Windows/Fonts/msyh.ttc',
                    'C:/Windows/Fonts/msyhbd.ttc',
                ]
                for font_path in font_paths:
                    if os.path.exists(font_path):
                        font_name = os.path.basename(font_path).split('.')[0]
                        try:
                            pdfmetrics.registerFont(TTFont(font_name, font_path))
                            chinese_font = font_name
                            break
                        except:
                            continue
            except:
                pass

            # 创建PDF文档
            doc = SimpleDocTemplate(
                pdf_path,
                pagesize=A4,
                rightMargin=2*cm,
                leftMargin=2*cm,
                topMargin=2*cm,
                bottomMargin=2*cm
            )

            elements = []
            styles = getSampleStyleSheet()

            # 定义样式
            title_style = ParagraphStyle(
                'CustomTitle', parent=styles['Heading1'],
                fontName=chinese_font, fontSize=20,
                textColor=colors.HexColor('#2196f3'),
                spaceAfter=12, alignment=1
            )
            chapter_style = ParagraphStyle(
                'ChapterStyle', parent=styles['Heading2'],
                fontName=chinese_font, fontSize=14,
                textColor=colors.HexColor('#1565c0'),
                spaceAfter=10, spaceBefore=15
            )
            section_style = ParagraphStyle(
                'SectionStyle', parent=styles['Heading3'],
                fontName=chinese_font, fontSize=11,
                textColor=colors.HexColor('#424242'),
                spaceAfter=6, spaceBefore=10
            )
            normal_style = ParagraphStyle(
                'NormalStyle', parent=styles['Normal'],
                fontName=chinese_font, fontSize=9,
                leading=14
            )

            # ========== 封面 ==========
            elements.append(Spacer(1, 4*cm))
            elements.append(Paragraph("YOLO模型训练结果报告", title_style))
            elements.append(Spacer(1, 1*cm))
            
            # 训练时间
            date_style = ParagraphStyle(
                'DateStyle', parent=styles['Normal'],
                fontName=chinese_font, fontSize=10,
                textColor=colors.grey, alignment=1
            )
            elements.append(Paragraph(f"生成时间: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}", date_style))
            elements.append(Spacer(1, 2*cm))

            # 模型信息摘要
            if hasattr(self, 'training_config'):
                config = self.training_config
                # 获取正确的数据集名称
                dataset_display_name = config.dataset_name
                if not dataset_display_name and config.dataset_path:
                    # 从路径中提取数据集名称
                    dataset_display_name = os.path.basename(os.path.dirname(config.dataset_path))
                    if dataset_display_name.lower() == 'data.yaml':
                        dataset_display_name = os.path.basename(os.path.dirname(os.path.dirname(config.dataset_path)))

                summary_data = [
                    ['模型类型', config.model_type],
                    ['数据集', dataset_display_name or '未知'],
                    ['训练轮次', str(config.epochs)],
                    ['批次大小', str(config.batch_size)],
                    ['图像尺寸', str(config.img_size)],
                    ['优化器', config.optimizer],
                    ['学习率', str(config.learning_rate)],
                ]
                summary_table = Table(summary_data, colWidths=[5*cm, 8*cm])
                summary_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e3f2fd')),
                    ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#1565c0')),
                    ('FONTNAME', (0, 0), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
                    ('ALIGN', (1, 0), (1, -1), 'LEFT'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('LEFTPADDING', (0, 0), (-1, -1), 10),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                ]))
                elements.append(summary_table)

            elements.append(PageBreak())

            # ========== 第一章：数据集信息 ==========
            elements.append(Paragraph("一、数据集信息", chapter_style))
            
            # 1.1 基本信息
            elements.append(Paragraph("1.1 基本信息", section_style))
            dataset_info_data = [['项目', '内容']]

            dataset_path = ''
            dataset_display_name = ''
            dataset_description = ''
            nc = 0
            names = []

            if hasattr(self, 'training_config') and self.training_config.dataset_path:
                dataset_path = self.training_config.dataset_path
                # 获取正确的数据集名称
                dataset_display_name = self.training_config.dataset_name
                if not dataset_display_name:
                    dataset_display_name = os.path.basename(os.path.dirname(dataset_path))
                    if dataset_display_name.lower() == 'data.yaml':
                        dataset_display_name = os.path.basename(os.path.dirname(os.path.dirname(dataset_path)))

                dataset_info_data.append(['数据集路径', dataset_path])
                dataset_info_data.append(['数据集名称', dataset_display_name])

                # 获取数据集描述
                dataset_description = getattr(self.training_config, 'dataset_description', '')
                if dataset_description:
                    dataset_info_data.append(['数据集描述', dataset_description])

            # 尝试读取data.yaml获取类别信息
            if dataset_path:
                yaml_path = os.path.join(os.path.dirname(dataset_path), 'data.yaml') if dataset_path.endswith('.yaml') else dataset_path
                if os.path.exists(yaml_path):
                    try:
                        import yaml
                        with open(yaml_path, 'r', encoding='utf-8') as f:
                            data_yaml = yaml.safe_load(f)
                        nc = data_yaml.get('nc', 0)
                        names = data_yaml.get('names', [])
                        dataset_info_data.append(['类别数量', str(nc)])

                        # 训练/验证/测试路径
                        train_path = data_yaml.get('train', '')
                        val_path = data_yaml.get('val', '')
                        test_path = data_yaml.get('test', '')
                        if train_path:
                            dataset_info_data.append(['训练集路径', str(train_path)])
                        if val_path:
                            dataset_info_data.append(['验证集路径', str(val_path)])
                        if test_path:
                            dataset_info_data.append(['测试集路径', str(test_path)])
                    except Exception as e:
                        pass

            if len(dataset_info_data) > 1:
                dataset_table = Table(dataset_info_data, colWidths=[4*cm, 11*cm])
                dataset_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2196f3')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('ALIGN', (0, 0), (0, -1), 'CENTER'),
                    ('ALIGN', (1, 0), (1, -1), 'LEFT'),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(dataset_table)
                elements.append(Spacer(1, 0.5*cm))

            # 1.2 类别详情 - 优先使用 training_config 中保存的类别名称
            # 从 training_config 获取类别名称
            config_categories = getattr(self.training_config, 'dataset_categories', None)
            if config_categories and len(config_categories) > 0:
                names = config_categories
            elif names:
                # 处理从 data.yaml 读取的类别名称
                if isinstance(names, dict):
                    names = [names.get(i, f"类别{i}") for i in range(len(names))]
                elif not isinstance(names, list):
                    names = []

            if names and len(names) > 0:
                elements.append(Paragraph("1.2 类别详情", section_style))
                category_data = [['类别ID', '类别名称']]
                for idx, name in enumerate(names):
                    category_data.append([str(idx), str(name)])

                category_table = Table(category_data, colWidths=[4*cm, 11*cm])
                category_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#9c27b0')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(category_table)
                elements.append(Spacer(1, 0.5*cm))

            # 1.2 样本统计
            elements.append(Paragraph("1.2 样本统计", section_style))
            sample_stats_data = [['划分', '图片数量', '标注数量', '占比']]
            
            # 尝试统计样本数量
            total_train = total_val = total_test = 0
            if dataset_path:
                base_dir = os.path.dirname(dataset_path) if dataset_path.endswith('.yaml') else dataset_path
                for split in ['train', 'val', 'test']:
                    split_dir = os.path.join(base_dir, split, 'images')
                    if os.path.exists(split_dir):
                        count = len([f for f in os.listdir(split_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                        if split == 'train':
                            total_train = count
                        elif split == 'val':
                            total_val = count
                        elif split == 'test':
                            total_test = count
            
            total = total_train + total_val + total_test
            if total > 0:
                sample_stats_data.append(['训练集', str(total_train), '-', f'{total_train/total*100:.1f}%'])
                sample_stats_data.append(['验证集', str(total_val), '-', f'{total_val/total*100:.1f}%'])
                if total_test > 0:
                    sample_stats_data.append(['测试集', str(total_test), '-', f'{total_test/total*100:.1f}%'])
                sample_stats_data.append(['总计', str(total), '-', '100%'])
            else:
                sample_stats_data.append(['训练集', '统计中...', '-', '-'])
                sample_stats_data.append(['验证集', '统计中...', '-', '-'])
                sample_stats_data.append(['总计', '-', '-', '-'])
            
            stats_table = Table(sample_stats_data, colWidths=[3*cm, 3*cm, 3*cm, 3*cm])
            stats_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4caf50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
            ]))
            elements.append(stats_table)
            elements.append(Spacer(1, 0.5*cm))

            # 1.3 预处理方法
            elements.append(Paragraph("1.3 预处理方法", section_style))
            if hasattr(self, 'training_config'):
                preprocess_data = [
                    ['预处理项目', '配置值'],
                    ['图像尺寸', f'{self.training_config.img_size}x{self.training_config.img_size}'],
                    ['数据增强', 'Mosaic, MixUp, RandomFlip'],
                    ['归一化', 'ImageNet均值/标准差'],
                    ['缓存设置', self._get_cache_display_text(self.training_config.cache)],
                ]
                preprocess_table = Table(preprocess_data, colWidths=[5*cm, 10*cm])
                preprocess_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ff9800')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(preprocess_table)

            elements.append(PageBreak())

            # ========== 第二章：训练参数配置 ==========
            elements.append(Paragraph("二、训练参数配置", chapter_style))
            
            if hasattr(self, 'training_config'):
                config = self.training_config
                
                # 2.1 基本参数
                elements.append(Paragraph("2.1 基本训练参数", section_style))
                basic_params = [
                    ['参数名称', '参数值', '说明'],
                    ['模型类型', config.model_type, '预训练模型'],
                    ['训练轮次', str(config.epochs), '总训练epoch数'],
                    ['批次大小', str(config.batch_size), '每批次样本数'],
                    ['图像尺寸', str(config.img_size), '输入图像尺寸'],
                    ['初始学习率', str(config.learning_rate), '优化器初始学习率'],
                    ['设备', config.device, '训练设备'],
                    ['工作线程', str(config.workers), '数据加载线程数'],
                    ['随机种子', str(config.seed), '随机数种子'],
                ]
                basic_table = Table(basic_params, colWidths=[4*cm, 4*cm, 7*cm])
                basic_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2196f3')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(basic_table)
                elements.append(Spacer(1, 0.5*cm))

                # 2.2 优化器参数
                elements.append(Paragraph("2.2 优化器参数", section_style))
                optimizer_params = [
                    ['参数名称', '参数值'],
                    ['优化器类型', config.optimizer],
                    ['动量', str(config.momentum)],
                    ['权重衰减', str(config.weight_decay)],
                    ['学习率调度', config.lr_scheduler],
                    ['预热轮次', str(config.warmup_epochs)],
                    ['预热动量', str(config.warmup_momentum)],
                ]
                opt_table = Table(optimizer_params, colWidths=[5*cm, 10*cm])
                opt_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4caf50')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(opt_table)
                elements.append(Spacer(1, 0.5*cm))

                # 2.3 其他配置
                elements.append(Paragraph("2.3 其他配置", section_style))
                other_params = [
                    ['配置项', '状态'],
                    ['预训练权重', '启用' if config.pretrained else '禁用'],
                    ['混合精度训练(AMP)', '启用' if config.amp else '禁用'],
                    ['数据缓存', self._get_cache_display_text(config.cache)],
                    ['自动保存', '启用' if config.save else '禁用'],
                    ['断点续训', '启用' if config.resume else '禁用'],
                ]
                other_table = Table(other_params, colWidths=[5*cm, 10*cm])
                other_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#ff9800')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(other_table)
                elements.append(Spacer(1, 0.5*cm))

                # 2.4 高级参数与超参数
                elements.append(Paragraph("2.4 高级参数与超参数", section_style))
                advanced_params = [
                    ['参数名称', '参数值', '说明'],
                    ['早停耐心值', str(getattr(config, 'patience', 200)), '早停等待轮数'],
                    ['关闭Mosaic', str(getattr(config, 'close_mosaic', 10)), '最后几轮禁用mosaic'],
                    ['保存周期', str(getattr(config, 'save_period', 100)), '每x轮保存检查点'],
                    ['学习率系数(LRF)', str(getattr(config, 'lrf', 0.01)), '最终学习率 = lr0 * lrf'],
                    ['名义批次(NBS)', str(getattr(config, 'nbs', 64)), '名义批次大小'],
                ]
                advanced_table = Table(advanced_params, colWidths=[4*cm, 3*cm, 6*cm])
                advanced_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#795548')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(advanced_table)
                elements.append(Spacer(1, 0.5*cm))

                # 2.5 图像增强参数
                elements.append(Paragraph("2.5 图像增强参数", section_style))
                augment_params = [
                    ['参数名称', '参数值', '说明'],
                    ['HSV色调', str(getattr(config, 'hsv_h', 0.015)), 'HSV-色调增强比例'],
                    ['HSV饱和度', str(getattr(config, 'hsv_s', 0.7)), 'HSV-饱和度增强比例'],
                    ['HSV亮度', str(getattr(config, 'hsv_v', 0.4)), 'HSV-亮度增强比例'],
                    ['旋转角度', str(getattr(config, 'degrees', 0.0)), '图像旋转角度(+/-度)'],
                    ['平移比例', str(getattr(config, 'translate', 0.1)), '图像平移比例'],
                    ['缩放增益', str(getattr(config, 'scale', 0.5)), '图像缩放增益'],
                    ['剪切角度', str(getattr(config, 'shear', 0.0)), '图像剪切角度(+/-度)'],
                    ['左右翻转', str(getattr(config, 'fliplr', 0.5)), '左右翻转概率'],
                    ['上下翻转', str(getattr(config, 'flipud', 0.0)), '上下翻转概率'],
                    ['Mosaic', str(getattr(config, 'mosaic', 1.0)), 'Mosaic增强概率'],
                    ['MixUp', str(getattr(config, 'mixup', 0.0)), 'MixUp增强概率'],
                    ['Copy-Paste', str(getattr(config, 'copy_paste', 0.0)), 'Copy-Paste增强概率(分割)'],
                ]
                augment_table = Table(augment_params, colWidths=[4*cm, 3*cm, 6*cm])
                augment_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#009688')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
                ]))
                elements.append(augment_table)

            elements.append(PageBreak())

            # ========== 第三章：训练过程记录 ==========
            elements.append(Paragraph("三、训练过程记录", chapter_style))

            # 3.1 训练曲线
            elements.append(Paragraph("3.1 训练曲线", section_style))
            if hasattr(self, 'completed_curves_widget') and MATPLOTLIB_AVAILABLE:
                curve_path = os.path.join(train_dir, "temp_curves.png")
                try:
                    widget = self.completed_curves_widget

                    # 使用 matplotlib 直接创建图表导出，确保正确显示
                    import matplotlib.pyplot as plt
                    from matplotlib.gridspec import GridSpec

                    # 创建新的图表（白色背景，适合PDF）
                    fig = plt.figure(figsize=(12, 8), dpi=150)
                    fig.patch.set_facecolor('white')

                    # 使用 GridSpec 创建子图
                    gs = GridSpec(2, 1, figure=fig, hspace=0.3, top=0.92, bottom=0.1, left=0.12, right=0.92)
                    ax_loss = fig.add_subplot(gs[0, 0])
                    ax_map = fig.add_subplot(gs[1, 0])

                    # 获取数据
                    data = widget.data
                    epochs = data['epochs']

                    if epochs and len(epochs) > 0:
                        # 绘制损失曲线
                        if data['box_loss']:
                            ax_loss.plot(epochs, data['box_loss'], 'b-', label='box_loss', linewidth=2)
                        if data['cls_loss']:
                            ax_loss.plot(epochs, data['cls_loss'], 'r-', label='cls_loss', linewidth=2)
                        if data['dfl_loss']:
                            ax_loss.plot(epochs, data['dfl_loss'], 'g-', label='dfl_loss', linewidth=2)

                        ax_loss.set_xlabel('Epoch', fontsize=10)
                        ax_loss.set_ylabel('Loss', fontsize=10)
                        ax_loss.set_title('Training Loss Curves', fontsize=12, fontweight='bold')
                        ax_loss.legend(loc='upper right')
                        ax_loss.grid(True, alpha=0.3)

                        # 绘制 mAP 曲线
                        if data['map50']:
                            ax_map.plot(epochs, data['map50'], 'c-', label='mAP50', linewidth=2)
                            # 标记最优值
                            best_map50 = max(data['map50'])
                            best_map50_idx = data['map50'].index(best_map50)
                            best_map50_epoch = epochs[best_map50_idx]
                            ax_map.plot(best_map50_epoch, best_map50, 'c*', markersize=12)
                            ax_map.annotate(f'Best: {best_map50:.4f} @Epoch {best_map50_epoch}',
                                           xy=(best_map50_epoch, best_map50),
                                           xytext=(10, 10), textcoords='offset points',
                                           bbox=dict(boxstyle='round,pad=0.3', facecolor='cyan', alpha=0.7),
                                           fontsize=8)

                        if data['map50_95']:
                            ax_map.plot(epochs, data['map50_95'], 'm-', label='mAP50-95', linewidth=2)
                            # 标记最优值
                            best_map5095 = max(data['map50_95'])
                            best_map5095_idx = data['map50_95'].index(best_map5095)
                            best_map5095_epoch = epochs[best_map5095_idx]
                            ax_map.plot(best_map5095_epoch, best_map5095, 'm*', markersize=12)
                            ax_map.annotate(f'Best: {best_map5095:.4f} @Epoch {best_map5095_epoch}',
                                           xy=(best_map5095_epoch, best_map5095),
                                           xytext=(10, -20), textcoords='offset points',
                                           bbox=dict(boxstyle='round,pad=0.3', facecolor='magenta', alpha=0.7),
                                           fontsize=8)

                        ax_map.set_xlabel('Epoch', fontsize=10)
                        ax_map.set_ylabel('mAP Value', fontsize=10)
                        ax_map.set_title('mAP Metrics Curves', fontsize=12, fontweight='bold')
                        ax_map.legend(loc='lower right')
                        ax_map.grid(True, alpha=0.3)

                    # 保存图表
                    plt.savefig(curve_path, dpi=150, bbox_inches='tight', facecolor='white')
                    plt.close(fig)

                    # 添加图像到PDF
                    img = Image(curve_path)
                    # 计算合适的显示尺寸
                    max_width = 16*cm
                    max_height = 22*cm
                    aspect = img.imageHeight / img.imageWidth

                    if img.imageWidth > max_width:
                        img.drawWidth = max_width
                        img.drawHeight = max_width * aspect
                    else:
                        img.drawWidth = img.imageWidth
                        img.drawHeight = img.imageHeight

                    if img.drawHeight > max_height:
                        img.drawHeight = max_height
                        img.drawWidth = max_height / aspect

                    elements.append(img)
                    elements.append(Spacer(1, 0.3*cm))
                except Exception as e:
                    import traceback
                    elements.append(Paragraph(f"曲线导出失败: {str(e)}", normal_style))
                    print(f"曲线导出错误详情: {traceback.format_exc()}")

            # 3.2 训练指标
            elements.append(Paragraph("3.2 训练指标", section_style))
            metrics_data = [['指标名称', '最终值', '最优值', '最优轮次']]
            
            if hasattr(self, 'final_result_labels') and hasattr(self, 'best_map_labels'):
                metrics_data.append([
                    'mAP50',
                    self.final_result_labels['final_map50'].text(),
                    self.best_map_labels['best_map50_value'].text(),
                    self.best_map_labels['best_map50_epoch'].text()
                ])
                metrics_data.append([
                    'mAP50-95',
                    self.final_result_labels['final_map5095'].text(),
                    self.best_map_labels['best_map5095_value'].text(),
                    self.best_map_labels['best_map5095_epoch'].text()
                ])
                metrics_data.append([
                    'box_loss',
                    self.final_result_labels['final_box_loss'].text(),
                    '-', '-'
                ])
                metrics_data.append([
                    'cls_loss',
                    self.final_result_labels['final_cls_loss'].text(),
                    '-', '-'
                ])
                metrics_data.append([
                    'dfl_loss',
                    self.final_result_labels['final_dfl_loss'].text(),
                    '-', '-'
                ])
            
            metrics_table = Table(metrics_data, colWidths=[4*cm, 3*cm, 3*cm, 3*cm])
            metrics_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2196f3')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
            ]))
            elements.append(metrics_table)

            elements.append(PageBreak())

            # ========== 第四章：结果分析 ==========
            elements.append(Paragraph("四、结果分析", chapter_style))

            # 4.1 模型输出
            elements.append(Paragraph("4.1 模型输出", section_style))
            output_data = [['项目', '详情']]
            
            if hasattr(self, 'info_labels'):
                output_data.append(['训练耗时', self.info_labels['training_duration'].text()])
                output_data.append(['最优模型', self.info_labels['best_model'].text()])
                output_data.append(['最后模型', self.info_labels['last_model'].text()])
            
            # 添加模型路径
            output_data.append(['模型保存路径', weights_dir])
            
            output_table = Table(output_data, colWidths=[4*cm, 11*cm])
            output_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4caf50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
            ]))
            elements.append(output_table)
            elements.append(Spacer(1, 0.5*cm))

            # 4.2 最优轮次详情
            elements.append(Paragraph("4.2 最优轮次详情", section_style))
            if hasattr(self, 'best_map_labels'):
                best_map50 = self.best_map_labels['best_map50_value'].text()
                best_map50_epoch = self.best_map_labels['best_map50_epoch'].text()
                best_map5095 = self.best_map_labels['best_map5095_value'].text()
                best_map5095_epoch = self.best_map_labels['best_map5095_epoch'].text()

                best_epoch_data = [
                    ['指标', '最优值', '最优轮次'],
                    ['mAP50', best_map50, best_map50_epoch],
                    ['mAP50-95', best_map5095, best_map5095_epoch],
                ]
                best_epoch_table = Table(best_epoch_data, colWidths=[4*cm, 4*cm, 4*cm])
                best_epoch_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e91e63')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTNAME', (0, 0), (-1, 0), chinese_font),
                    ('FONTSIZE', (0, 0), (-1, 0), 9),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 1), (-1, -1), chinese_font),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#fce4ec')]),
                ]))
                elements.append(best_epoch_table)
                elements.append(Spacer(1, 0.5*cm))

            # 4.3 训练可视化结果
            elements.append(Paragraph("4.3 训练可视化结果", section_style))

            # 获取训练目录下的图像文件
            train_viz_images = []
            viz_image_files = [
                ('labels.jpg', '数据集标签分布'),
                ('confusion_matrix.png', '混淆矩阵'),
                ('confusion_matrix_normalized.png', '归一化混淆矩阵'),
                ('BoxF1_curve.png', 'Box F1-Confidence 曲线'),
                ('BoxP_curve.png', 'Box Precision-Confidence 曲线'),
                ('BoxR_curve.png', 'Box Recall-Confidence 曲线'),
                ('BoxPR_curve.png', 'Box PR 曲线'),
                ('results.png', '训练结果汇总'),
            ]

            for img_file, img_desc in viz_image_files:
                img_path = os.path.join(train_dir, img_file)
                if os.path.exists(img_path):
                    train_viz_images.append((img_path, img_desc))

            # 添加训练批次图像（最多3个）
            for i in range(3):
                batch_file = f'train_batch{i}.jpg'
                batch_path = os.path.join(train_dir, batch_file)
                if os.path.exists(batch_path):
                    train_viz_images.append((batch_path, f'训练批次 {i} 样本'))

            # 添加验证批次图像
            val_batch_files = [
                ('val_batch0_labels.jpg', '验证批次标签'),
                ('val_batch0_pred.jpg', '验证批次预测'),
            ]
            for img_file, img_desc in val_batch_files:
                img_path = os.path.join(train_dir, img_file)
                if os.path.exists(img_path):
                    train_viz_images.append((img_path, img_desc))

            # 将图像添加到PDF（每页2个图像）
            if train_viz_images:
                for idx, (img_path, img_desc) in enumerate(train_viz_images):
                    try:
                        # 添加图像标题
                        elements.append(Paragraph(f"{img_desc}", section_style))

                        # 添加图像（自适应页面宽度，保持宽高比）
                        img = Image(img_path)
                        # 计算合适的显示尺寸，保持原始宽高比
                        max_width = 16*cm  # 最大宽度
                        max_height = 20*cm  # 最大高度
                        orig_width = img.imageWidth
                        orig_height = img.imageHeight
                        aspect = orig_height / orig_width

                        # 如果图像宽度大于最大宽度，按比例缩放
                        if orig_width > max_width:
                            img.drawWidth = max_width
                            img.drawHeight = max_width * aspect
                        else:
                            # 保持原始尺寸
                            img.drawWidth = orig_width
                            img.drawHeight = orig_height

                        # 如果高度超过最大高度，再次缩放
                        if img.drawHeight > max_height:
                            img.drawHeight = max_height
                            img.drawWidth = max_height / aspect

                        elements.append(img)
                        elements.append(Spacer(1, 0.3*cm))

                        # 每2个图像后添加分页（最后一个除外）
                        if (idx + 1) % 2 == 0 and idx < len(train_viz_images) - 1:
                            elements.append(PageBreak())
                    except Exception as e:
                        elements.append(Paragraph(f"图像加载失败 ({img_desc}): {str(e)}", normal_style))

                elements.append(PageBreak())

            # 4.4 结果总结
            elements.append(Paragraph("4.4 结果总结", section_style))
            conclusion_text = ""
            if hasattr(self, 'best_map_labels'):
                best_map50 = self.best_map_labels['best_map50_value'].text()
                best_map50_epoch = self.best_map_labels['best_map50_epoch'].text()
                best_map5095 = self.best_map_labels['best_map5095_value'].text()
                best_map5095_epoch = self.best_map_labels['best_map5095_epoch'].text()

                # 确定最优轮次（以mAP50-95为准）
                best_epoch = best_map5095_epoch if best_map5095_epoch != '-' else best_map50_epoch

                conclusion_text = f"""
                <b>训练概况</b><br/>
                本次训练使用 {config.model_type if hasattr(self, 'training_config') else 'YOLO'} 模型，
                在 {config.epochs if hasattr(self, 'training_config') else '-'} 个轮次的训练后完成。<br/><br/>

                <b>最优性能指标</b><br/>
                • mAP50: {best_map50} (第 {best_map50_epoch} 轮)<br/>
                • mAP50-95: {best_map5095} (第 {best_map5095_epoch} 轮)<br/><br/>

                <b>最优模型</b><br/>
                综合评估，模型在第 <b>{best_epoch}</b> 轮达到最优性能，
                最优模型已保存至 weights/best.pt，可直接用于推理部署。<br/><br/>

                <b>建议</b><br/>
                如需进一步提升模型性能，建议：<br/>
                • 调整学习率策略<br/>
                • 增加数据增强强度<br/>
                • 收集更多训练数据<br/>
                • 尝试更大的模型架构
                """
            else:
                conclusion_text = "训练完成，模型已保存。"

            conclusion_para = Paragraph(conclusion_text, normal_style)
            elements.append(conclusion_para)

            # 生成PDF
            doc.build(elements)

            # 删除临时图片
            if os.path.exists(curve_path):
                os.remove(curve_path)

            return True

        except Exception as e:
            if hasattr(self, '_on_training_log_message'):
                self._on_training_log_message(f"[警告] 导出PDF失败: {str(e)}")
            else:
                QMessageBox.critical(self, "错误", f"导出PDF失败:\n{str(e)}")
            return False

    def _auto_export_training_pdf(self):
        """自动导出训练结果PDF到训练目录 - 训练完成后自动调用（多页完整版）"""
        # 获取训练目录
        weights_dir = self._get_training_weights_dir()
        if not weights_dir:
            self._on_training_log_message("[警告] 无法获取训练目录，跳过PDF自动导出")
            return

        train_dir = os.path.dirname(weights_dir)
        # 获取训练文件夹名称
        train_folder_name = os.path.basename(train_dir)
        # 新文件名格式：模型训练报告_训练文件夹名称.pdf
        pdf_filename = f"模型训练报告_{train_folder_name}.pdf"
        pdf_path = os.path.join(train_dir, pdf_filename)

        # 调用通用的PDF生成方法
        success = self._generate_training_pdf(pdf_path, weights_dir)
        if success:
            self._on_training_log_message(f"[信息] 训练结果PDF已自动导出到: {pdf_path}")

    def _view_training_process(self):
        """查看训练过程 - 返回训练页面"""
        self._set_page(TrainingPage.TRAINING)

    def _retrain_model(self):
        """重新训练 - 返回参数设置页面并初始化界面"""
        reply = QMessageBox.question(
            self, "确认", "确定要重新训练吗？将使用上次的参数设置。",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            # 重置训练界面和完成界面
            self._reset_training_interface()
            self._set_page(TrainingPage.PARAMETERS)
    
    def _view_full_log(self):
        """查看完整日志"""
        dialog = QDialog(self)
        dialog.setWindowTitle("完整训练日志")
        dialog.setMinimumSize(800, 600)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(dialog)

        layout = QVBoxLayout(dialog)
        
        log_text = QTextEdit()
        log_text.setReadOnly(True)
        log_text.setText(self.training_log_text.toPlainText())
        layout.addWidget(log_text)
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)
        
        dialog.exec()
    
    def _export_log(self):
        """导出日志"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出日志", f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt)"
        )
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.training_log_text.toPlainText())
                QMessageBox.information(self, "成功", f"日志已导出到: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
    
    def _open_train_result_path(self):
        """打开训练结果路径 - 打开训练结果文件夹"""
        if hasattr(self, 'csv_path') and self.csv_path:
            train_dir = os.path.dirname(self.csv_path)
        else:
            train_dir = None

        if train_dir and os.path.exists(train_dir):
            import subprocess
            import platform
            try:
                if platform.system() == "Windows":
                    subprocess.run(["explorer", train_dir])
                elif platform.system() == "Darwin":
                    subprocess.run(["open", train_dir])
                else:
                    subprocess.run(["xdg-open", train_dir])
            except Exception as e:
                QMessageBox.warning(self, "警告", f"无法打开路径: {str(e)}")
        else:
            QMessageBox.warning(self, "警告", "训练结果路径不存在")

    def _goto_evaluation(self):
        """跳转到模型评估界面 - 释放资源并导航"""
        # 释放训练资源
        self._release_training_resources()

        # 发送信号通知主窗口跳转到评估界面
        self.goto_evaluation_requested.emit()

    def _release_training_resources(self):
        """释放训练占用的资源"""
        # 停止训练线程
        if hasattr(self, 'training_thread') and self.training_thread:
            if self.training_thread.isRunning():
                self.training_thread.stop()
                self.training_thread.wait(1000)

        # 清理模型引用
        if hasattr(self, 'training_thread') and self.training_thread:
            self.training_thread.model = None

        # 强制垃圾回收
        import gc
        gc.collect()

        self.logger.info("训练资源已释放")

    def _deploy_model(self):
        """部署模型"""
        QMessageBox.information(self, "提示", "模型部署功能开发中...")

    # ==================== 公共方法 ====================

    def show_environment_page(self):
        """显示环境检测页面 - 从数据集工作流调用"""
        self._set_page(TrainingPage.ENVIRONMENT)

    def _set_page(self, page: TrainingPage):
        """设置当前页面"""
        self.current_page = page
        self.page_stack.setCurrentIndex(page.value)

        if page == TrainingPage.COMPLETED:
            self._update_completed_page()

    def _connect_theme_signals(self):
        """连接主题变更信号"""
        self.theme_manager.theme_changed.connect(self._on_theme_changed)
    
    def _on_theme_changed(self):
        """主题变更处理"""
        self._apply_theme()

        # 更新训练曲线 widget 的主题
        self._apply_theme_to_curves()

    def _apply_theme_to_curves(self):
        """应用主题到训练曲线widget"""
        if hasattr(self, 'training_curves_widget'):
            self.training_curves_widget.update_theme()
        if hasattr(self, 'completed_curves_widget'):
            self.completed_curves_widget.update_theme()

    def _apply_theme(self):
        """应用主题样式"""
        theme_data = self.theme_manager.get_current_theme_data()
        colors = theme_data["colors"]
        
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {colors['background']};
                color: {colors['text_primary']};
            }}
            QGroupBox {{
                background-color: {colors['surface']};
                border: 1px solid {colors['border']};
                border-radius: 8px;
                margin-top: 12px;
                font-weight: bold;
                color: {colors['text_primary']};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
            QPushButton {{
                background-color: {colors['primary']};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {colors['primary_light']};
            }}
            QPushButton:pressed {{
                background-color: {colors['primary_dark']};
            }}
            QPushButton:disabled {{
                background-color: {colors['border']};
                color: {colors['text_disabled']};
            }}
            QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px;
            }}
            QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
                border: 1px solid {colors['primary']};
            }}
            QTextEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
            }}
            QTextEdit#install_details_text {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                font-size: 10px;
            }}
            QLineEdit {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                border-radius: 4px;
                padding: 6px;
            }}
            QLineEdit:read-only {{
                background-color: {colors['card']};
                color: {colors['text_secondary']};
            }}
            QTableWidget {{
                background-color: {colors['surface']};
                color: {colors['text_primary']};
                border: 1px solid {colors['border']};
                gridline-color: {colors['border']};
            }}
            QTableWidget::item:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QHeaderView::section {{
                background-color: {colors['card']};
                color: {colors['text_primary']};
                padding: 6px;
                border: 1px solid {colors['border']};
            }}
            QProgressBar {{
                border: 1px solid {colors['border']};
                border-radius: 4px;
                text-align: center;
                background-color: {colors['surface']};
            }}
            QProgressBar::chunk {{
                background-color: {colors['primary']};
                border-radius: 4px;
            }}
            QTabWidget::pane {{
                border: 1px solid {colors['border']};
                background-color: {colors['surface']};
            }}
            QTabBar::tab {{
                background-color: {colors['card']};
                color: {colors['text_secondary']};
                padding: 8px 16px;
                border: 1px solid {colors['border']};
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }}
            QTabBar::tab:selected {{
                background-color: {colors['primary']};
                color: white;
            }}
            QRadioButton, QCheckBox {{
                color: {colors['text_primary']};
            }}
            QLabel {{
                color: {colors['text_primary']};
            }}
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
        """)

    def update_theme(self):
        """更新主题 - 供外部调用"""
        self._apply_theme()
        self._apply_theme_to_curves()

    def _open_model_manager_dialog(self):
        """打开预训练模型管理对话框"""
        dialog = ModelManagerDialog(self, self.model_definitions, self._get_weights_dir())
        dialog.exec()
        # 对话框关闭后刷新主界面的模型列表
        self._refresh_model_combo()

    def _refresh_model_combo(self):
        """刷新主界面的模型选择下拉框 - 包含文件大小异常检测"""
        current_text = self.params_model_combo.currentText()
        self.params_model_combo.clear()

        weights_dir = Path(self._get_weights_dir())

        # 添加检测模型（用于训练的主要模型）
        detection_models = [
            ("YOLOv8n (Nano - 轻量快速)", "yolov8n"),
            ("YOLOv8s (Small - 平衡)", "yolov8s"),
            ("YOLOv8m (Medium - 推荐)", "yolov8m"),
            ("YOLOv8l (Large - 高精度)", "yolov8l"),
            ("YOLOv8x (XLarge - 最高精度)", "yolov8x"),
            ("YOLO11n (Nano - 轻量快速)", "yolo11n"),
            ("YOLO11s (Small - 平衡)", "yolo11s"),
            ("YOLO11m (Medium - 推荐)", "yolo11m"),
            ("YOLO11l (Large - 高精度)", "yolo11l"),
            ("YOLO11x (XLarge - 最高精度)", "yolo11x"),
            ("YOLO26n (Nano - 轻量快速)", "yolo26n"),
            ("YOLO26s (Small - 平衡)", "yolo26s"),
            ("YOLO26m (Medium - 推荐)", "yolo26m"),
            ("YOLO26l (Large - 高精度)", "yolo26l"),
            ("YOLO26x (XLarge - 最高精度)", "yolo26x"),
        ]

        for display_name, model_key in detection_models:
            pt_file = weights_dir / f"{model_key}.pt"
            # 查找模型定义（键是大小写混合，如 YOLOv8n）
            # 将 model_key (yolov8n) 转换为 YOLOv8n 格式
            model_key_capitalized = model_key[0:4].upper() + model_key[4:]
            model_info = self.model_definitions.get(model_key_capitalized, {})
            expected_size_str = model_info.get("size", "0MB")
            expected_size_mb = self._parse_size_for_combo(expected_size_str)

            if pt_file.exists():
                file_size = pt_file.stat().st_size / (1024 * 1024)
                # 检查文件大小是否异常
                size_valid = self._validate_file_size_for_combo(file_size, expected_size_mb)

                if size_valid:
                    display_name += " [✓]"
                else:
                    display_name += " [⚠ 大小异常]"
            else:
                display_name += " [⬇️]"
            self.params_model_combo.addItem(display_name, model_key)

        # 恢复之前的选择
        if current_text:
            index = self.params_model_combo.findText(current_text.split(" [")[0], Qt.MatchStartsWith)
            if index >= 0:
                self.params_model_combo.setCurrentIndex(index)

    def _parse_size_for_combo(self, size_str: str) -> float:
        """解析大小字符串为MB数值（供下拉框使用）"""
        try:
            size_str = size_str.upper().replace('MB', '').replace('GB', '*1024').replace('KB', '/1024')
            return float(eval(size_str))
        except:
            return 0.0

    def _validate_file_size_for_combo(self, actual_size_mb: float, expected_size_mb: float) -> bool:
        """验证文件大小（供下拉框使用，与ModelManagerDialog使用相同逻辑）"""
        if expected_size_mb <= 0:
            return True

        # 根据模型大小设置不同的阈值（固定差异值）
        if expected_size_mb < 10:  # 小模型（如YOLOv8n约6MB）
            tolerance = 2  # 小模型允许±2MB差异
            min_absolute = 3
        elif expected_size_mb < 50:  # 中型模型（如YOLOv8s约21MB）
            tolerance = 5  # 中型模型允许±5MB差异
            min_absolute = 10
        elif expected_size_mb < 100:  # 大型模型（如YOLOv8l约83MB）
            tolerance = 10  # 大型模型允许±10MB差异
            min_absolute = 50
        else:  # 超大型模型（如YOLOv8x约131MB）
            tolerance = 20  # 超大模型允许±20MB差异
            min_absolute = 100

        min_size = max(min_absolute, expected_size_mb - tolerance)
        max_size = expected_size_mb + tolerance

        return min_size <= actual_size_mb <= max_size

    def _on_model_selection_changed(self, text: str):
        """模型选择改变时更新描述"""
        if not text:
            return

        # 提取模型key
        model_key = text.split(" [")[0].split(" (")[0]

        # 更新描述
        if "YOLOv8n" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLOv8n: 最轻量级模型，速度最快，适合实时应用和边缘设备")
        elif "YOLOv8s" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLOv8s: 小型模型，速度和精度平衡，适合一般应用")
        elif "YOLOv8m" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLOv8m: 中型模型，推荐配置，精度较高")
        elif "YOLOv8l" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLOv8l: 大型模型，高精度，适合服务器部署")
        elif "YOLOv8x" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLOv8x: 超大型模型，最高精度，适合追求精度的场景")
        elif "YOLO11n" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO11n: 下一代Nano模型，全新架构设计，比YOLOv8n更快更准，适合边缘计算")
        elif "YOLO11s" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO11s: 下一代Small模型，优化特征提取，平衡速度与精度，适合实时应用")
        elif "YOLO11m" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO11m: 下一代Medium模型，增强的特征融合，推荐配置，综合性能领先")
        elif "YOLO11l" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO11l: 下一代Large模型，深层网络结构，高精度检测，适合生产环境")
        elif "YOLO11x" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO11x: 下一代XLarge模型，最大参数量，极致检测精度，适合高精度任务")
        elif "YOLO26n" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO26n: YOLO26轻量版，专为边缘设备优化，速度极快，适合实时检测")
        elif "YOLO26s" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO26s: YOLO26小型版，速度与精度均衡，适合移动端部署")
        elif "YOLO26m" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO26m: YOLO26中型版，推荐配置，综合性能优秀，适合大多数场景")
        elif "YOLO26l" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO26l: YOLO26大型版，高精度检测，适合服务器和高性能设备")
        elif "YOLO26x" in text and "seg" not in text.lower() and "pose" not in text.lower() and "cls" not in text.lower() and "obb" not in text.lower():
            self.model_desc_text.setText("YOLO26x: YOLO26超大版，极致精度，适合高精度需求的研究场景")


class ModelManagerDialog(QDialog):
    """预训练模型管理对话框"""

    def __init__(self, parent, model_definitions, weights_dir):
        super().__init__(parent)
        self.model_definitions = model_definitions
        self.weights_dir = Path(weights_dir)
        self.logger = logging.getLogger("YOLO26.ModelManager")
        self.is_dark_theme = parent.is_dark_theme if hasattr(parent, 'is_dark_theme') else True

        self.setWindowTitle("📦 预训练模型管理")
        self.setMinimumSize(600, 500)

        # 设置对话框图标
        from ..resources import set_dialog_icon
        set_dialog_icon(self)

        self._init_ui()
        self._refresh_model_list()

    def _init_ui(self):
        """初始化界面"""
        layout = QVBoxLayout(self)

        # 说明标签
        desc_label = QLabel("勾选需要下载的模型，点击下载按钮开始下载")
        desc_label.setStyleSheet("color: #666; font-size: 12px;")
        layout.addWidget(desc_label)

        # 模型列表
        self.model_list_widget = QListWidget()
        self.model_list_widget.setSelectionMode(QListWidget.MultiSelection)
        layout.addWidget(self.model_list_widget)

        # 统计信息
        self.stats_label = QLabel("共 0 个模型 | 已下载 0 个 | 未下载 0 个")
        self.stats_label.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self.stats_label)

        # 下载进度
        self.download_progress = QProgressBar()
        self.download_progress.setVisible(False)
        layout.addWidget(self.download_progress)

        # 当前下载状态
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #2196f3; font-size: 11px;")
        layout.addWidget(self.status_label)

        # 网速警告
        self.speed_warning_label = QLabel("")
        self.speed_warning_label.setStyleSheet("color: #ff9800; font-size: 11px;")
        layout.addWidget(self.speed_warning_label)

        # 按钮区域
        btn_layout = QHBoxLayout()

        self.select_all_btn = QPushButton("☑️ 全选")
        self.select_all_btn.clicked.connect(self._select_all)
        btn_layout.addWidget(self.select_all_btn)

        self.select_none_btn = QPushButton("⬜ 全不选")
        self.select_none_btn.clicked.connect(self._select_none)
        btn_layout.addWidget(self.select_none_btn)

        self.download_btn = QPushButton("⬇️ 下载选中")
        self.download_btn.setProperty("class", "primary")
        self.download_btn.clicked.connect(self._download_selected)
        btn_layout.addWidget(self.download_btn)

        self.pause_btn = QPushButton("⏸️ 暂停")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._pause_download)
        btn_layout.addWidget(self.pause_btn)

        # 添加删除和重新下载按钮
        self.delete_btn = QPushButton("🗑️ 删除选中")
        self.delete_btn.setProperty("class", "danger")
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_layout.addWidget(self.delete_btn)

        self.redownload_btn = QPushButton("🔄 重新下载")
        self.redownload_btn.setProperty("class", "warning")
        self.redownload_btn.clicked.connect(self._redownload_selected)
        btn_layout.addWidget(self.redownload_btn)

        btn_layout.addStretch()

        self.open_folder_btn = QPushButton("📁 打开权重文件夹")
        self.open_folder_btn.clicked.connect(self._open_weights_folder)
        btn_layout.addWidget(self.open_folder_btn)

        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.close_btn)

        layout.addLayout(btn_layout)

    def _refresh_model_list(self):
        """刷新模型列表"""
        self.model_list_widget.clear()

        categories = [
            ("--- YOLOv8 检测模型 ---", []),
            ("YOLOv8n (检测 - Nano)", ["YOLOv8n"]),
            ("YOLOv8s (检测 - Small)", ["YOLOv8s"]),
            ("YOLOv8m (检测 - Medium)", ["YOLOv8m"]),
            ("YOLOv8l (检测 - Large)", ["YOLOv8l"]),
            ("YOLOv8x (检测 - XLarge)", ["YOLOv8x"]),
            ("--- YOLOv8 分割模型 ---", []),
            ("YOLOv8n-seg (分割 - Nano)", ["YOLOv8n-seg"]),
            ("YOLOv8s-seg (分割 - Small)", ["YOLOv8s-seg"]),
            ("YOLOv8m-seg (分割 - Medium)", ["YOLOv8m-seg"]),
            ("YOLOv8l-seg (分割 - Large)", ["YOLOv8l-seg"]),
            ("YOLOv8x-seg (分割 - XLarge)", ["YOLOv8x-seg"]),
            ("--- YOLOv8 姿态模型 ---", []),
            ("YOLOv8n-pose (姿态 - Nano)", ["YOLOv8n-pose"]),
            ("YOLOv8s-pose (姿态 - Small)", ["YOLOv8s-pose"]),
            ("YOLOv8m-pose (姿态 - Medium)", ["YOLOv8m-pose"]),
            ("YOLOv8l-pose (姿态 - Large)", ["YOLOv8l-pose"]),
            ("YOLOv8x-pose (姿态 - XLarge)", ["YOLOv8x-pose"]),
            ("--- YOLOv8 分类模型 ---", []),
            ("YOLOv8n-cls (分类 - Nano)", ["YOLOv8n-cls"]),
            ("YOLOv8s-cls (分类 - Small)", ["YOLOv8s-cls"]),
            ("YOLOv8m-cls (分类 - Medium)", ["YOLOv8m-cls"]),
            ("YOLOv8l-cls (分类 - Large)", ["YOLOv8l-cls"]),
            ("YOLOv8x-cls (分类 - XLarge)", ["YOLOv8x-cls"]),
            ("--- YOLOv8 OBB模型 ---", []),
            ("YOLOv8n-obb (OBB - Nano)", ["YOLOv8n-obb"]),
            ("YOLOv8s-obb (OBB - Small)", ["YOLOv8s-obb"]),
            ("YOLOv8m-obb (OBB - Medium)", ["YOLOv8m-obb"]),
            ("YOLOv8l-obb (OBB - Large)", ["YOLOv8l-obb"]),
            ("YOLOv8x-obb (OBB - XLarge)", ["YOLOv8x-obb"]),
            ("--- YOLO11 检测模型 ---", []),
            ("YOLO11n (检测 - Nano)", ["YOLO11n"]),
            ("YOLO11s (检测 - Small)", ["YOLO11s"]),
            ("YOLO11m (检测 - Medium)", ["YOLO11m"]),
            ("YOLO11l (检测 - Large)", ["YOLO11l"]),
            ("YOLO11x (检测 - XLarge)", ["YOLO11x"]),
            ("--- YOLO11 分割模型 ---", []),
            ("YOLO11n-seg (分割 - Nano)", ["YOLO11n-seg"]),
            ("YOLO11s-seg (分割 - Small)", ["YOLO11s-seg"]),
            ("YOLO11m-seg (分割 - Medium)", ["YOLO11m-seg"]),
            ("YOLO11l-seg (分割 - Large)", ["YOLO11l-seg"]),
            ("YOLO11x-seg (分割 - XLarge)", ["YOLO11x-seg"]),
            ("--- YOLO11 姿态模型 ---", []),
            ("YOLO11n-pose (姿态 - Nano)", ["YOLO11n-pose"]),
            ("YOLO11s-pose (姿态 - Small)", ["YOLO11s-pose"]),
            ("YOLO11m-pose (姿态 - Medium)", ["YOLO11m-pose"]),
            ("YOLO11l-pose (姿态 - Large)", ["YOLO11l-pose"]),
            ("YOLO11x-pose (姿态 - XLarge)", ["YOLO11x-pose"]),
            ("--- YOLO11 分类模型 ---", []),
            ("YOLO11n-cls (分类 - Nano)", ["YOLO11n-cls"]),
            ("YOLO11s-cls (分类 - Small)", ["YOLO11s-cls"]),
            ("YOLO11m-cls (分类 - Medium)", ["YOLO11m-cls"]),
            ("YOLO11l-cls (分类 - Large)", ["YOLO11l-cls"]),
            ("YOLO11x-cls (分类 - XLarge)", ["YOLO11x-cls"]),
            ("--- YOLO11 OBB模型 ---", []),
            ("YOLO11n-obb (OBB - Nano)", ["YOLO11n-obb"]),
            ("YOLO11s-obb (OBB - Small)", ["YOLO11s-obb"]),
            ("YOLO11m-obb (OBB - Medium)", ["YOLO11m-obb"]),
            ("YOLO11l-obb (OBB - Large)", ["YOLO11l-obb"]),
            ("YOLO11x-obb (OBB - XLarge)", ["YOLO11x-obb"]),
            ("--- YOLO26 检测模型 ---", []),
            ("YOLO26n (检测 - Nano)", ["YOLO26n"]),
            ("YOLO26s (检测 - Small)", ["YOLO26s"]),
            ("YOLO26m (检测 - Medium)", ["YOLO26m"]),
            ("YOLO26l (检测 - Large)", ["YOLO26l"]),
            ("YOLO26x (检测 - XLarge)", ["YOLO26x"]),
            ("--- YOLO26 分割模型 ---", []),
            ("YOLO26n-seg (分割 - Nano)", ["YOLO26n-seg"]),
            ("YOLO26s-seg (分割 - Small)", ["YOLO26s-seg"]),
            ("YOLO26m-seg (分割 - Medium)", ["YOLO26m-seg"]),
            ("YOLO26l-seg (分割 - Large)", ["YOLO26l-seg"]),
            ("YOLO26x-seg (分割 - XLarge)", ["YOLO26x-seg"]),
            ("--- YOLO26 姿态模型 ---", []),
            ("YOLO26n-pose (姿态 - Nano)", ["YOLO26n-pose"]),
            ("YOLO26s-pose (姿态 - Small)", ["YOLO26s-pose"]),
            ("YOLO26m-pose (姿态 - Medium)", ["YOLO26m-pose"]),
            ("YOLO26l-pose (姿态 - Large)", ["YOLO26l-pose"]),
            ("YOLO26x-pose (姿态 - XLarge)", ["YOLO26x-pose"]),
            ("--- YOLO26 分类模型 ---", []),
            ("YOLO26n-cls (分类 - Nano)", ["YOLO26n-cls"]),
            ("YOLO26s-cls (分类 - Small)", ["YOLO26s-cls"]),
            ("YOLO26m-cls (分类 - Medium)", ["YOLO26m-cls"]),
            ("YOLO26l-cls (分类 - Large)", ["YOLO26l-cls"]),
            ("YOLO26x-cls (分类 - XLarge)", ["YOLO26x-cls"]),
            ("--- YOLO26 OBB模型 ---", []),
            ("YOLO26n-obb (OBB - Nano)", ["YOLO26n-obb"]),
            ("YOLO26s-obb (OBB - Small)", ["YOLO26s-obb"]),
            ("YOLO26m-obb (OBB - Medium)", ["YOLO26m-obb"]),
            ("YOLO26l-obb (OBB - Large)", ["YOLO26l-obb"]),
            ("YOLO26x-obb (OBB - XLarge)", ["YOLO26x-obb"]),
        ]

        total_count = 0
        downloaded_count = 0
        not_downloaded_count = 0

        for display_name, model_keys in categories:
            if not model_keys:
                item = QListWidgetItem(display_name)
                item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
                item.setBackground(QColor(60, 60, 60))
                item.setForeground(QColor(200, 200, 200))
                self.model_list_widget.addItem(item)
            else:
                model_key = model_keys[0]
                model_info = self.model_definitions.get(model_key, {})
                pt_file = self.weights_dir / f"{model_key.lower()}.pt"

                total_count += 1

                # 获取期望的文件大小（MB）
                expected_size_str = model_info.get("size", "0MB")
                expected_size_mb = self._parse_size(expected_size_str)

                if pt_file.exists():
                    file_size = pt_file.stat().st_size / (1024 * 1024)

                    # 校验文件大小
                    size_valid = self._validate_file_size(file_size, expected_size_mb)

                    if size_valid:
                        downloaded_count += 1
                        status_text = f"✓ {display_name} [{file_size:.1f}MB]"
                        item = QListWidgetItem(status_text)
                        item.setForeground(QColor(76, 175, 80))  # 绿色 - 正常
                        item.setData(Qt.UserRole, {"key": model_key, "downloaded": True, "valid": True})
                    else:
                        # 文件存在但大小异常
                        downloaded_count += 1  # 仍然算已下载，但标记为异常
                        status_text = f"⚠ {display_name} [{file_size:.1f}MB/期望{expected_size_mb:.1f}MB]"
                        item = QListWidgetItem(status_text)
                        item.setForeground(QColor(244, 67, 54))  # 红色 - 异常
                        item.setData(Qt.UserRole, {"key": model_key, "downloaded": True, "valid": False, "size": file_size})
                else:
                    not_downloaded_count += 1
                    status_text = f"☐ {display_name} [{expected_size_str}]"
                    item = QListWidgetItem(status_text)
                    item.setForeground(QColor(255, 152, 0))  # 橙色 - 未下载
                    item.setData(Qt.UserRole, {"key": model_key, "downloaded": False})

                self.model_list_widget.addItem(item)

        self.stats_label.setText(
            f"共 {total_count} 个模型 | 已下载 {downloaded_count} 个 | 未下载 {not_downloaded_count} 个"
        )

    def _parse_size(self, size_str: str) -> float:
        """解析大小字符串为MB数值"""
        try:
            size_str = size_str.upper().replace('MB', '').replace('GB', '*1024').replace('KB', '/1024')
            return float(eval(size_str))
        except:
            return 0.0

    def _validate_file_size(self, actual_size_mb: float, expected_size_mb: float) -> bool:
        """验证文件大小是否在合理范围内（根据模型大小设置不同阈值）"""
        if expected_size_mb <= 0:
            return True  # 没有期望值，跳过验证

        # 根据模型大小设置不同的阈值（固定差异值）
        if expected_size_mb < 10:  # 小模型（如YOLOv8n约6MB）
            tolerance = 2  # 小模型允许±2MB差异
            min_absolute = 3
        elif expected_size_mb < 50:  # 中型模型（如YOLOv8s约21MB）
            tolerance = 5  # 中型模型允许±5MB差异
            min_absolute = 10
        elif expected_size_mb < 100:  # 大型模型（如YOLOv8l约83MB）
            tolerance = 10  # 大型模型允许±10MB差异
            min_absolute = 50
        else:  # 超大型模型（如YOLOv8x约131MB）
            tolerance = 20  # 超大模型允许±20MB差异
            min_absolute = 100

        min_size = max(min_absolute, expected_size_mb - tolerance)
        max_size = expected_size_mb + tolerance

        return min_size <= actual_size_mb <= max_size

    def _delete_selected(self):
        """删除选中的模型文件"""
        selected_items = self.model_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要删除的模型")
            return

        # 收集已下载的模型
        models_to_delete = []
        for item in selected_items:
            data = item.data(Qt.UserRole)
            if data and data.get("downloaded", False):
                models_to_delete.append(data["key"])

        if not models_to_delete:
            QMessageBox.information(self, "提示", "选中的模型都未下载")
            return

        # 确认删除
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除以下 {len(models_to_delete)} 个模型文件吗？\n\n" +
            "\n".join(models_to_delete[:10]) +
            ("\n..." if len(models_to_delete) > 10 else "") +
            "\n\n此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        # 执行删除
        deleted_count = 0
        failed_count = 0
        for model_key in models_to_delete:
            pt_file = self.weights_dir / f"{model_key.lower()}.pt"
            try:
                if pt_file.exists():
                    pt_file.unlink()
                    deleted_count += 1
                    self.logger.info(f"已删除模型文件: {pt_file}")
            except Exception as e:
                failed_count += 1
                self.logger.error(f"删除失败 {pt_file}: {e}")

        # 刷新列表
        self._refresh_model_list()

        # 显示结果
        if failed_count > 0:
            QMessageBox.warning(self, "删除结果", f"成功删除 {deleted_count} 个，失败 {failed_count} 个")
        else:
            QMessageBox.information(self, "删除成功", f"已成功删除 {deleted_count} 个模型文件")

    def _redownload_selected(self):
        """重新下载选中的模型（先删除再下载）"""
        selected_items = self.model_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要重新下载的模型")
            return

        # 收集已下载的模型（包括大小异常的）
        models_to_redownload = []
        for item in selected_items:
            data = item.data(Qt.UserRole)
            if data and data.get("downloaded", False):
                models_to_redownload.append(data["key"])

        if not models_to_redownload:
            QMessageBox.information(self, "提示", "选中的模型都未下载，请使用'下载选中'按钮")
            return

        # 确认重新下载
        reply = QMessageBox.question(
            self, "确认重新下载",
            f"确定要重新下载以下 {len(models_to_redownload)} 个模型吗？\n\n" +
            "\n".join(models_to_redownload[:10]) +
            ("\n..." if len(models_to_redownload) > 10 else "") +
            "\n\n现有文件将被删除并重新下载！",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        # 先删除现有文件
        for model_key in models_to_redownload:
            pt_file = self.weights_dir / f"{model_key.lower()}.pt"
            try:
                if pt_file.exists():
                    pt_file.unlink()
                    self.logger.info(f"已删除旧模型文件: {pt_file}")
            except Exception as e:
                self.logger.error(f"删除旧文件失败 {pt_file}: {e}")

        # 刷新列表
        self._refresh_model_list()

        # 添加到下载队列
        self.download_queue = models_to_redownload
        self.is_paused = False
        self.current_download_index = 0
        self.total_download_count = len(self.download_queue)

        # 禁用/启用按钮
        self.download_btn.setEnabled(False)
        self.delete_btn.setEnabled(False)
        self.redownload_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("⏸️ 暂停")
        self.select_all_btn.setEnabled(False)
        self.select_none_btn.setEnabled(False)

        # 显示进度条
        self.download_progress.setVisible(True)
        self.download_progress.setMaximum(self.total_download_count)
        self.download_progress.setValue(0)

        # 开始下载
        self._download_next()

    def _select_all(self):
        """全选未下载的模型"""
        for i in range(self.model_list_widget.count()):
            item = self.model_list_widget.item(i)
            data = item.data(Qt.UserRole)
            if data and not data.get("downloaded", False):
                item.setSelected(True)

    def _select_none(self):
        """全不选"""
        self.model_list_widget.clearSelection()

    def _download_selected(self):
        """下载选中的模型"""
        selected_items = self.model_list_widget.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "警告", "请先选择要下载的模型")
            return

        # 收集需要下载的模型
        self.download_queue = []
        for item in selected_items:
            data = item.data(Qt.UserRole)
            if data and not data.get("downloaded", False):
                self.download_queue.append(data["key"])

        if not self.download_queue:
            QMessageBox.information(self, "提示", "选中的模型都已下载")
            return

        # 开始批量下载
        self.is_paused = False
        self.current_download_index = 0
        self.total_download_count = len(self.download_queue)

        # 禁用/启用按钮
        self.download_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("⏸️ 暂停")
        self.select_all_btn.setEnabled(False)
        self.select_none_btn.setEnabled(False)

        # 显示进度条
        self.download_progress.setVisible(True)
        self.download_progress.setMaximum(self.total_download_count)
        self.download_progress.setValue(0)

        # 开始下载
        self._download_next()

    def _download_next(self):
        """下载队列中的下一个模型"""
        if self.is_paused:
            self.status_label.setText("下载已暂停")
            return

        if self.current_download_index >= len(self.download_queue):
            # 全部下载完成
            self._on_download_finished()
            return

        model_key = self.download_queue[self.current_download_index]
        self.current_download_index += 1

        model_info = self.model_definitions.get(model_key)
        if not model_info:
            self._download_next()
            return

        url = model_info["url"]
        pt_file = self.weights_dir / f"{model_key.lower()}.pt"

        # 更新状态
        self.status_label.setText(
            f"正在下载: {model_key} ({self.current_download_index}/{self.total_download_count})"
        )
        self.download_progress.setValue(self.current_download_index - 1)

        # 创建下载线程（带重试机制）
        self.current_thread = RobustModelDownloadThread(url, pt_file, model_key)
        self.current_thread.progress.connect(self._on_download_progress)
        self.current_thread.finished.connect(self._on_model_download_finished)
        self.current_thread.error.connect(self._on_model_download_error)
        self.current_thread.speed_warning.connect(self._on_speed_warning)
        self.current_thread.start()

    def _on_download_progress(self, percent: int, speed: str):
        """下载进度更新"""
        self.status_label.setText(
            f"正在下载: {self.current_thread.model_name} "
            f"({self.current_download_index}/{self.total_download_count}) - {percent}% | {speed}"
        )

    def _on_speed_warning(self, message: str):
        """网速警告"""
        self.speed_warning_label.setText(f"⚠️ {message}")
        self.speed_warning_label.setVisible(True)

    def _on_model_download_finished(self, model_key: str):
        """单个模型下载完成"""
        self.speed_warning_label.setVisible(False)
        self.download_progress.setValue(self.current_download_index)
        # 继续下载下一个
        self._download_next()

    def _on_model_download_error(self, error_msg: str):
        """单个模型下载失败"""
        self.logger.error(f"模型 {self.current_thread.model_name} 下载失败: {error_msg}")
        self.speed_warning_label.setVisible(False)
        # 继续下载下一个
        self._download_next()

    def _on_download_finished(self):
        """全部下载完成"""
        self.download_progress.setVisible(False)
        self.status_label.setText("下载完成！")
        self.speed_warning_label.setVisible(False)

        # 启用按钮
        self.download_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.select_all_btn.setEnabled(True)
        self.select_none_btn.setEnabled(True)

        # 刷新列表
        self._refresh_model_list()

        QMessageBox.information(self, "下载完成", f"批量下载完成！共 {self.total_download_count} 个模型")

    def _pause_download(self):
        """暂停/继续下载"""
        if self.is_paused:
            # 继续下载
            self.is_paused = False
            self.pause_btn.setText("⏸️ 暂停")
            self._download_next()
        else:
            # 暂停下载
            self.is_paused = True
            self.pause_btn.setText("▶️ 继续")
            if hasattr(self, 'current_thread') and self.current_thread:
                self.current_thread.cancel()

    def _open_weights_folder(self):
        """打开权重文件夹"""
        self.weights_dir.mkdir(exist_ok=True)
        import os
        import platform
        if platform.system() == "Windows":
            os.startfile(str(self.weights_dir))
        elif platform.system() == "Darwin":
            os.system(f'open "{self.weights_dir}"')
        else:
            os.system(f'xdg-open "{self.weights_dir}"')


class RobustModelDownloadThread(QThread):
    """带重试机制和网速检测的模型下载线程"""

    progress = Signal(int, str)  # 进度百分比, 速度
    finished = Signal(str)  # 模型名称
    error = Signal(str)  # 错误信息
    speed_warning = Signal(str)  # 网速警告

    def __init__(self, url: str, save_path: Path, model_name: str):
        super().__init__()
        self.url = url
        self.save_path = save_path
        self.model_name = model_name
        self._is_cancelled = False
        self.max_retries = 3
        self.speed_threshold = 50 * 1024  # 50KB/s 阈值
        self.logger = logging.getLogger("YOLO26.ModelDownload")

    def run(self):
        """执行下载（带重试）"""
        for attempt in range(self.max_retries):
            if self._is_cancelled:
                return

            try:
                self._download_with_speed_check()
                return  # 下载成功
            except Exception as e:
                error_msg = str(e)
                self.logger.warning(f"模型 {self.model_name} 下载尝试 {attempt + 1}/{self.max_retries} 失败: {error_msg}")

                if attempt < self.max_retries - 1:
                    # 等待后重试
                    time.sleep(2 ** attempt)  # 指数退避
                else:
                    # 所有重试都失败
                    self.error.emit(error_msg)

    def _download_with_speed_check(self):
        """下载并检测网速"""
        import urllib.request

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        req = urllib.request.Request(self.url, headers=headers)

        with urllib.request.urlopen(req, timeout=30) as response:
            total_size = int(response.headers.get('Content-Length', 0))
            downloaded = 0
            chunk_size = 8192
            start_time = time.time()
            last_check_time = start_time
            last_check_downloaded = 0

            self.save_path.parent.mkdir(parents=True, exist_ok=True)

            with open(self.save_path, 'wb') as f:
                while True:
                    if self._is_cancelled:
                        if self.save_path.exists():
                            self.save_path.unlink()
                        return

                    chunk = response.read(chunk_size)
                    if not chunk:
                        break

                    f.write(chunk)
                    downloaded += len(chunk)

                    # 计算进度和速度
                    if total_size > 0:
                        percent = int((downloaded / total_size) * 100)
                        elapsed = time.time() - start_time
                        speed = downloaded / elapsed if elapsed > 0 else 0

                        # 格式化速度
                        if speed > 1024 * 1024:
                            speed_str = f"{speed / (1024 * 1024):.1f} MB/s"
                        elif speed > 1024:
                            speed_str = f"{speed / 1024:.1f} KB/s"
                        else:
                            speed_str = f"{speed:.1f} B/s"

                        self.progress.emit(percent, speed_str)

                        # 每5秒检查一次网速
                        current_time = time.time()
                        if current_time - last_check_time >= 5:
                            recent_speed = (downloaded - last_check_downloaded) / (current_time - last_check_time)
                            if recent_speed < self.speed_threshold:
                                self.speed_warning.emit(f"网速较慢 ({recent_speed/1024:.1f} KB/s)，请检查网络连接")

                            last_check_time = current_time
                            last_check_downloaded = downloaded

        self.finished.emit(self.model_name)

    def cancel(self):
        """取消下载"""
        self._is_cancelled = True
