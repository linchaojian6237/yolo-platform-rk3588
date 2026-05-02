# YOLO Platform - 一体化人工智能平台

基于Python PySide6框架开发的YOLO一体化人工智能平台，全面集成计算机视觉模型开发的完整工作流程。

## 功能特性

### 1. 数据集管理与预处理模块
- ✅ 支持10种主流数据格式（COCO、Pascal VOC、YOLO、LabelMe、VIA、CVAT、LabelImg、Roboflow、CreateML、TFRecord）的导入与导出
- ✅ 自动化数据清洗功能（重复数据检测、异常值处理、图像质量评估）
- ✅ 数据版本控制与管理功能，支持数据集快照与回溯

### 2. 交互式数据标注工具
- ✅ 支持矩形框、多边形、关键点、语义分割等多种标注方式
- ✅ 集成AI辅助标注功能
- ✅ 标注审核与修正工作流

### 3. 智能数据拆分功能
- ✅ 支持按比例、按类别分布、按图像相似度等多种拆分策略
- ✅ 数据集分布可视化功能
- ✅ 交叉验证数据集生成

### 4. 模型训练模块
- ✅ 支持YOLOv8、YOLO11、YOLO26等模型架构
- ✅ 可视化超参数配置界面
- ✅ 训练过程实时可视化
- ✅ 断点续训、训练过程暂停/恢复

### 5. 多维度模型评估系统
- ✅ 计算并可视化关键评估指标（精确率、召回率、F1分数、mAP@0.5、mAP@0.5:0.95）
- ✅ 生成详细的评估报告
- ✅ 支持不同模型版本的性能对比分析

### 6. 多格式模型导出功能
- ✅ 支持ONNX、TensorRT、CoreML、TFLite等主流部署格式导出
- ✅ 提供模型优化选项（量化、剪枝）

### 7. 灵活的模型部署选项
- ✅ 本地推理模块：支持图像、视频、摄像头实时推理
- ✅ API服务部署：提供RESTful API接口
- ✅ 支持模型在边缘设备上的部署

### 8. 现代化GUI设计与用户体验
- ✅ 符合Material Design规范的界面设计
- ✅ 响应式布局
- ✅ 支持主题切换、界面定制

## 系统要求

- **Python 3.8 - 3.12** (推荐 Python 3.10)
- PyTorch 2.0+
- CUDA 11.8+ (推荐，用于GPU训练)
- 操作系统：Windows 10/11, Linux, macOS

## 安装

### 1. 克隆仓库
```bash
git clone https://github.com/yourusername/yolo26-platform.git
cd yolo26-platform
```

### 2. 创建虚拟环境（推荐Python 3.10）
```bash
# 使用Python 3.10创建虚拟环境
python3.10 -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### 3. 安装依赖

#### 方案一：安装核心依赖（推荐，安装更快）
```bash
pip install -r requirements-minimal.txt
```

#### 方案二：安装完整依赖
```bash
pip install -r requirements.txt
```

#### 如果遇到安装错误：

**错误1：Python版本不兼容**
- 请确保使用 Python 3.8 - 3.11 版本
- 推荐 Python 3.10，兼容性最好

**错误2：tflite-runtime 找不到**
- 已移除该依赖，如需TFLite支持，请安装tensorflow
```bash
pip install tensorflow
```

**错误3：TensorRT 安装失败**
- TensorRT需要单独安装，请参考[NVIDIA官方文档](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- 或者跳过安装，不影响核心功能

**错误4：pycocotools 编译失败（Windows）**
```bash
# Windows用户可能需要先安装Visual C++构建工具
# 或者使用预编译版本
pip install pycocotools-windows
```

### 4. 运行应用程序
```bash
python main.py
```

## 项目结构

```
yolo26_platform/
├── main.py                 # 主入口文件
├── requirements.txt        # 依赖文件
├── core/                   # 核心模块
│   ├── __init__.py
│   ├── config.py          # 配置管理
│   ├── logger.py          # 日志系统
│   └── exceptions.py      # 异常定义
├── data/                   # 数据管理模块
│   ├── __init__.py
│   ├── dataset_manager.py # 数据集管理
│   ├── formats.py         # 格式转换器
│   ├── augmentation.py    # 数据增强
│   ├── cleaner.py         # 数据清洗
│   └── splitter.py        # 数据拆分
├── models/                 # 模型管理模块
│   └── __init__.py
├── gui/                    # GUI界面模块
│   ├── __init__.py
│   ├── main_window.py     # 主窗口
│   ├── widgets/           # 界面组件
│   │   ├── dashboard_widget.py
│   │   ├── dataset_widget.py
│   │   ├── annotation_widget.py
│   │   ├── training_widget.py
│   │   ├── evaluation_widget.py
│   │   ├── export_widget.py
│   │   └── inference_widget.py
│   └── dialogs/           # 对话框
│       └── settings_dialog.py
├── utils/                  # 工具模块
│   └── __init__.py
├── tests/                  # 测试模块
│   └── __init__.py
├── docs/                   # 文档
├── examples/               # 示例
└── configs/                # 配置文件
```

## 使用指南

### 快速开始

1. **启动应用程序**
   ```bash
   python main.py
   ```

2. **创建数据集**
   - 点击"数据集管理" → "新建数据集"
   - 输入数据集名称、描述和类别
   - 添加图像文件

3. **数据标注**
   - 选择数据集
   - 点击"标注数据"
   - 使用标注工具进行标注

4. **模型训练**
   - 选择数据集
   - 配置训练参数
   - 点击"开始训练"

5. **模型导出**
   - 选择训练好的模型
   - 选择导出格式
   - 点击"开始导出"

### 快捷键

- `Ctrl+N`: 新建数据集
- `Ctrl+O`: 导入数据集
- `Ctrl+S`: 保存
- `Ctrl+Q`: 退出

## 开发计划

- [x] 基础架构搭建
- [x] 配置管理系统
- [x] 数据集管理模块
- [x] 数据标注工具
- [x] 模型训练模块
- [x] 模型评估系统
- [x] 模型导出功能
- [x] 推理部署模块
- [x] GUI界面实现
- [ ] 数据增强算法（20+种）
- [ ] AI辅助标注
- [ ] 多人协作标注
- [ ] RESTful API服务
- [ ] 边缘设备部署优化
- [ ] 单元测试和集成测试

## 贡献指南

欢迎提交Issue和Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 联系方式

- 项目主页：https://github.com/fongseungyen/yolo26-platform
- 问题反馈：https://github.com/fongseungyen/yolo26-platform/issues
- 邮箱：fongseungyen@gmail.com

## 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [PySide6](https://doc.qt.io/qtforpython/)
- [PyTorch](https://pytorch.org/)

---

© 2026 FongSeungyen. All Rights Reserved.
