# -*- coding: utf-8 -*-
"""
YOLO Platform - 启动器
负责检查依赖并在需要时显示安装界面
"""

import sys
import os
import subprocess
from pathlib import Path

def check_dependencies():
    """检查核心依赖是否已安装"""
    required_modules = [
        'numpy',
        'cv2',
        'torch',
        'torchvision',
        'ultralytics',
        'pandas',
        'matplotlib',
        'PIL',
    ]
    
    missing = []
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    
    return missing

def run_dependency_installer():
    """运行依赖安装器"""
    try:
        from PySide6.QtWidgets import QApplication
        from dependency_installer import DependencyInstallDialog
        
        app = QApplication(sys.argv)
        dialog = DependencyInstallDialog(first_run=True)
        result = dialog.exec()
        return result == 1  # QDialog.Accepted
    except Exception as e:
        print(f"依赖安装器启动失败: {e}")
        return False

def main():
    """主函数"""
    # 检查依赖
    missing = check_dependencies()
    
    if missing:
        print(f"缺少依赖: {missing}")
        print("启动依赖安装器...")
        
        # 运行依赖安装器
        if not run_dependency_installer():
            print("依赖安装未完成，退出")
            sys.exit(1)
        
        # 重新检查依赖
        missing = check_dependencies()
        if missing:
            print(f"仍有依赖缺失: {missing}")
            print("请手动安装依赖后重试")
            sys.exit(1)
    
    # 启动主程序
    print("启动 YOLO Platform...")
    try:
        from main import main as main_app
        main_app()
    except Exception as e:
        print(f"启动失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
