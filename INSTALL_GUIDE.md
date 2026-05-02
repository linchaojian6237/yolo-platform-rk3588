# YOLO 26 Platform - 安装指南

## 问题诊断

您当前的Python版本是 **3.14**（开发版），这会导致以下问题：
1. 许多包还没有支持Python 3.14的版本
2. 依赖冲突和安装失败

## 解决方案

### 方案一：使用Python 3.10（推荐）

Python 3.10是目前最稳定、兼容性最好的版本。

#### 步骤1：下载并安装Python 3.10

1. 访问 https://www.python.org/downloads/release/python-31011/
2. 下载 **Windows installer (64-bit)**
3. 运行安装程序，勾选 **"Add Python to PATH"**
4. 选择 **"Install Now"**

#### 步骤2：创建虚拟环境

```bash
# 使用Python 3.10创建虚拟环境
C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe -m venv venv

# 激活虚拟环境
venv\Scripts\activate
```

#### 步骤3：安装依赖

```bash
# 升级pip
python -m pip install --upgrade pip

# 安装核心依赖
pip install -r requirements-minimal.txt
```

### 方案二：使用Anaconda（推荐新手）

Anaconda可以更好地管理Python环境和依赖。

#### 步骤1：安装Anaconda

1. 访问 https://www.anaconda.com/download
2. 下载并安装Anaconda

#### 步骤2：创建Python 3.10环境

```bash
# 创建环境
conda create -n yolo26 python=3.10

# 激活环境
conda activate yolo26

# 安装依赖
pip install -r requirements-minimal.txt
```

### 方案三：使用pyenv（Linux/Mac）

```bash
# 安装Python 3.10
pyenv install 3.10.13

# 创建虚拟环境
pyenv virtualenv 3.10.13 yolo26

# 激活环境
pyenv activate yolo26

# 安装依赖
pip install -r requirements-minimal.txt
```

## 验证安装

安装完成后，验证环境：

```bash
# 检查Python版本
python --version
# 应该显示 Python 3.10.x

# 检查关键包
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import PySide6; print(f'PySide6: {PySide6.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "from ultralytics import YOLO; print('Ultralytics: OK')"
```

## 运行程序

```bash
python main.py
```

## 常见问题

### Q1: 安装pycocotools失败

**Windows用户：**
```bash
# 安装Visual C++构建工具
# 或者使用预编译版本
pip install pycocotools-windows
```

**Linux/Mac用户：**
```bash
# 安装Cython和C编译器
pip install Cython
# Ubuntu/Debian
sudo apt-get install python3-dev
# Mac
xcode-select --install
pip install pycocotools
```

### Q2: PyTorch安装失败

访问 https://pytorch.org/get-started/locally/ 获取适合您系统的安装命令。

例如，CPU版本：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

CUDA 11.8版本：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Q3: 权限错误 (OSError: [WinError 5] 拒绝访问)

**Windows用户：**

方法1：使用 `--user` 参数安装到用户目录
```bash
pip install --user -r requirements-minimal.txt
```

方法2：以管理员身份运行PowerShell/命令提示符
1. 右键点击PowerShell/命令提示符
2. 选择"以管理员身份运行"
3. 重新运行安装命令

方法3：修改虚拟环境的pip安装位置
```bash
# 在虚拟环境中安装（推荐）
python -m venv venv
venv\Scripts\activate
pip install -r requirements-minimal.txt
```

方法4：更改Python包安装目录权限
```powershell
# 以管理员身份运行PowerShell，然后执行
icacls "C:\Users\%USERNAME%\AppData\Roaming\Python" /grant %USERNAME%:F /T
```

### Q4: 安装速度慢

使用国内镜像源：
```bash
# 临时使用
pip install -r requirements-minimal.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 永久设置
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

## 系统要求

- **操作系统**: Windows 10/11, Linux, macOS
- **Python版本**: 3.8 - 3.12 (推荐 3.10)
- **内存**: 8GB+ (推荐 16GB)
- **磁盘空间**: 10GB+
- **GPU**: 可选，NVIDIA GPU支持CUDA 11.8+

## 下一步

安装成功后，请参考 [README.md](README.md) 了解如何使用YOLO 26 Platform。

## 获取帮助

如果遇到问题：
1. 查看 [README.md](README.md) 中的故障排除部分
2. 提交Issue到项目仓库
3. 联系技术支持
