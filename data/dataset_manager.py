# -*- coding: utf-8 -*-
"""
数据集管理器
提供数据集的创建、加载、保存、版本控制等功能
"""

import os
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass, field, asdict
import threading

from PIL import Image

from core.logger import Logger
from core.exceptions import DatasetError, ValidationError
from .formats import FormatConverter

@dataclass
class DatasetInfo:
    """数据集信息"""
    id: str
    name: str
    description: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    format: str = "yolo"
    num_images: int = 0
    num_classes: int = 0
    classes: List[str] = field(default_factory=list)
    splits: Dict[str, int] = field(default_factory=dict)
    path: str = ""
    version: str = "1.0.0"
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageInfo:
    """图像信息"""
    id: str
    filename: str
    path: str
    width: int
    height: int
    format: str
    size: int
    hash: str = ""
    annotations: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DatasetManager:
    """
    数据集管理器
    管理数据集的生命周期，包括创建、加载、保存、版本控制等
    """
    
    def __init__(self, workspace_dir: str = "workspace/datasets"):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.logger = Logger()
        self.format_converter = FormatConverter()
        self._datasets: Dict[str, DatasetInfo] = {}
        self._lock = threading.RLock()
        
        # 加载现有数据集
        self._load_existing_datasets()
    
    def _load_existing_datasets(self):
        """加载工作区中现有的数据集"""
        if not self.workspace_dir.exists():
            return
        
        for dataset_dir in self.workspace_dir.iterdir():
            if dataset_dir.is_dir():
                info_file = dataset_dir / "dataset_info.json"
                if info_file.exists():
                    try:
                        with open(info_file, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            dataset_info = DatasetInfo(**data)
                            self._datasets[dataset_info.id] = dataset_info
                    except Exception as e:
                        self.logger.warning(f"加载数据集信息失败 {dataset_dir.name}: {e}")
    
    def create_dataset(
        self,
        name: str,
        description: str = "",
        format: str = "yolo",
        classes: Optional[List[str]] = None
    ) -> DatasetInfo:
        """
        创建新数据集
        
        Args:
            name: 数据集名称
            description: 数据集描述
            format: 数据格式
            classes: 类别列表
            
        Returns:
            数据集信息
        """
        with self._lock:
            # 生成唯一ID
            dataset_id = self._generate_dataset_id(name)
            
            # 检查名称是否已存在
            for ds in self._datasets.values():
                if ds.name == name:
                    raise DatasetError(f"数据集名称 '{name}' 已存在", dataset_id)
            
            # 创建数据集目录结构
            dataset_dir = self.workspace_dir / dataset_id
            dataset_dir.mkdir(parents=True, exist_ok=True)
            
            # 创建子目录
            (dataset_dir / "images").mkdir(exist_ok=True)
            (dataset_dir / "labels").mkdir(exist_ok=True)
            (dataset_dir / "annotations").mkdir(exist_ok=True)
            (dataset_dir / "versions").mkdir(exist_ok=True)
            
            # 创建数据集信息
            dataset_info = DatasetInfo(
                id=dataset_id,
                name=name,
                description=description,
                format=format,
                classes=classes or [],
                num_classes=len(classes) if classes else 0,
                path=str(dataset_dir),
                splits={"train": 0, "val": 0, "test": 0}
            )
            
            # 保存数据集信息
            self._save_dataset_info(dataset_info)
            
            # 添加到内存
            self._datasets[dataset_id] = dataset_info
            
            self.logger.info(f"创建数据集成功: {name} (ID: {dataset_id})")
            
            return dataset_info
    
    def import_dataset(
        self,
        source_path: str,
        name: str,
        source_format: str,
        description: str = ""
    ) -> DatasetInfo:
        """
        导入外部数据集
        
        Args:
            source_path: 源数据路径
            name: 数据集名称
            source_format: 源数据格式
            description: 数据集描述
            
        Returns:
            数据集信息
        """
        with self._lock:
            # 创建新数据集
            dataset_info = self.create_dataset(name, description, "yolo")
            
            try:
                # 转换数据格式
                self.format_converter.convert(
                    source_path=source_path,
                    target_path=dataset_info.path,
                    source_format=source_format,
                    target_format="yolo"
                )
                
                # 更新数据集信息
                self._update_dataset_stats(dataset_info.id)
                
                self.logger.info(f"导入数据集成功: {name} from {source_path}")
                
                return self._datasets[dataset_info.id]
                
            except Exception as e:
                # 清理失败的数据集
                self.delete_dataset(dataset_info.id)
                raise DatasetError(f"导入数据集失败: {str(e)}", dataset_info.id)
    
    def load_dataset(self, dataset_id: str) -> DatasetInfo:
        """
        加载数据集
        
        Args:
            dataset_id: 数据集ID
            
        Returns:
            数据集信息
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        return self._datasets[dataset_id]
    
    def get_dataset_list(self) -> List[DatasetInfo]:
        """获取所有数据集列表"""
        return list(self._datasets.values())
    
    def delete_dataset(self, dataset_id: str, permanent: bool = False):
        """
        删除数据集
        
        Args:
            dataset_id: 数据集ID
            permanent: 是否永久删除
        """
        with self._lock:
            if dataset_id not in self._datasets:
                raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
            
            dataset_info = self._datasets[dataset_id]
            dataset_dir = Path(dataset_info.path)
            
            if permanent:
                # 永久删除
                if dataset_dir.exists():
                    shutil.rmtree(dataset_dir)
                del self._datasets[dataset_id]
                self.logger.info(f"永久删除数据集: {dataset_info.name}")
            else:
                # 移动到回收站
                trash_dir = self.workspace_dir / ".trash" / dataset_id
                trash_dir.parent.mkdir(parents=True, exist_ok=True)
                if dataset_dir.exists():
                    shutil.move(str(dataset_dir), str(trash_dir))
                del self._datasets[dataset_id]
                self.logger.info(f"删除数据集到回收站: {dataset_info.name}")
    
    def export_dataset(
        self,
        dataset_id: str,
        target_path: str,
        target_format: str,
        splits: Optional[List[str]] = None
    ):
        """
        导出数据集
        
        Args:
            dataset_id: 数据集ID
            target_path: 目标路径
            target_format: 目标格式
            splits: 要导出的数据划分
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        
        try:
            self.format_converter.convert(
                source_path=dataset_info.path,
                target_path=target_path,
                source_format="yolo",
                target_format=target_format,
                splits=splits
            )
            
            self.logger.info(f"导出数据集成功: {dataset_info.name} -> {target_format}")
            
        except Exception as e:
            raise DatasetError(f"导出数据集失败: {str(e)}", dataset_id)
    
    def create_version(self, dataset_id: str, version_name: str, description: str = ""):
        """
        创建数据集版本快照
        
        Args:
            dataset_id: 数据集ID
            version_name: 版本名称
            description: 版本描述
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        version_dir = dataset_dir / "versions" / version_name
        
        # 创建版本目录
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制当前数据
        for item in ["images", "labels", "annotations"]:
            src = dataset_dir / item
            dst = version_dir / item
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
        
        # 保存版本信息
        version_info = {
            "version": version_name,
            "description": description,
            "created_at": datetime.now().isoformat(),
            "dataset_info": asdict(dataset_info)
        }
        
        with open(version_dir / "version_info.json", 'w', encoding='utf-8') as f:
            json.dump(version_info, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"创建版本成功: {dataset_info.name} v{version_name}")
    
    def restore_version(self, dataset_id: str, version_name: str):
        """
        恢复到指定版本
        
        Args:
            dataset_id: 数据集ID
            version_name: 版本名称
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        version_dir = dataset_dir / "versions" / version_name
        
        if not version_dir.exists():
            raise DatasetError(f"版本不存在: {version_name}", dataset_id)
        
        # 备份当前版本
        backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.create_version(dataset_id, backup_name, "自动备份")
        
        # 恢复版本
        for item in ["images", "labels", "annotations"]:
            src = version_dir / item
            dst = dataset_dir / item
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
        
        # 加载版本信息
        version_info_file = version_dir / "version_info.json"
        if version_info_file.exists():
            with open(version_info_file, 'r', encoding='utf-8') as f:
                version_info = json.load(f)
                # 更新数据集信息
                old_info = self._datasets[dataset_id]
                restored_info = DatasetInfo(**version_info["dataset_info"])
                restored_info.id = old_info.id
                restored_info.name = old_info.name
                restored_info.path = old_info.path
                restored_info.updated_at = datetime.now().isoformat()
                self._datasets[dataset_id] = restored_info
                self._save_dataset_info(restored_info)
        
        self.logger.info(f"恢复版本成功: {dataset_info.name} -> v{version_name}")
    
    def get_versions(self, dataset_id: str) -> List[Dict]:
        """
        获取数据集的所有版本
        
        Args:
            dataset_id: 数据集ID
            
        Returns:
            版本列表
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        versions_dir = Path(dataset_info.path) / "versions"
        
        versions = []
        if versions_dir.exists():
            for version_dir in versions_dir.iterdir():
                if version_dir.is_dir():
                    info_file = version_dir / "version_info.json"
                    if info_file.exists():
                        with open(info_file, 'r', encoding='utf-8') as f:
                            versions.append(json.load(f))
        
        return sorted(versions, key=lambda x: x["created_at"], reverse=True)
    
    def add_images(
        self,
        dataset_id: str,
        image_paths: List[str],
        annotations: Optional[List[List[Dict]]] = None
    ) -> List[ImageInfo]:
        """
        添加图像到数据集
        
        Args:
            dataset_id: 数据集ID
            image_paths: 图像路径列表
            annotations: 标注列表（可选）
            
        Returns:
            图像信息列表
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        images_dir = dataset_dir / "images"
        labels_dir = dataset_dir / "labels"
        
        image_infos = []
        
        for i, image_path in enumerate(image_paths):
            try:
                src_path = Path(image_path)
                if not src_path.exists():
                    self.logger.warning(f"图像不存在: {image_path}")
                    continue
                
                # 计算图像hash
                image_hash = self._calculate_file_hash(src_path)
                
                # 检查重复
                if self._is_duplicate(dataset_id, image_hash):
                    self.logger.warning(f"跳过重复图像: {src_path.name}")
                    continue
                
                # 复制图像 - 使用原始文件名
                dst_filename = src_path.name
                dst_path = images_dir / dst_filename
                shutil.copy2(src_path, dst_path)
                
                # 获取图像信息
                with Image.open(dst_path) as img:
                    width, height = img.size
                    format = img.format.lower() if img.format else "unknown"
                
                # 创建图像信息
                image_info = ImageInfo(
                    id=image_hash,
                    filename=dst_filename,
                    path=str(dst_path),
                    width=width,
                    height=height,
                    format=format,
                    size=dst_path.stat().st_size,
                    hash=image_hash,
                    annotations=annotations[i] if annotations and i < len(annotations) else []
                )
                
                # 保存标注 - 使用原始文件名（不含扩展名）
                if image_info.annotations:
                    image_stem = src_path.stem  # 获取文件名（不含扩展名）
                    self._save_annotations(dataset_id, image_stem, image_info.annotations)
                
                image_infos.append(image_info)
                
            except Exception as e:
                self.logger.error(f"添加图像失败 {image_path}: {e}")
        
        # 更新数据集统计
        self._update_dataset_stats(dataset_id)
        
        self.logger.info(f"添加 {len(image_infos)} 张图像到数据集: {dataset_info.name}")

        return image_infos

    def add_image(
        self,
        dataset_id: str,
        image_path: str,
        annotations: Optional[List[Dict]] = None
    ) -> Optional[ImageInfo]:
        """
        添加单张图像到数据集

        Args:
            dataset_id: 数据集ID
            image_path: 图像路径
            annotations: 标注列表（可选）

        Returns:
            图像信息，如果失败则返回None
        """
        results = self.add_images(dataset_id, [image_path], [annotations] if annotations else None)
        return results[0] if results else None

    def remove_images(self, dataset_id: str, image_ids: List[str]):
        """
        从数据集中移除图像
        
        Args:
            dataset_id: 数据集ID
            image_ids: 图像ID列表
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        images_dir = dataset_dir / "images"
        labels_dir = dataset_dir / "labels"
        
        for image_id in image_ids:
            # 查找并删除图像
            for image_file in images_dir.iterdir():
                if image_file.name.startswith(image_id):
                    image_file.unlink()
                    break
            
            # 删除标注文件
            label_file = labels_dir / f"{image_id}.txt"
            if label_file.exists():
                label_file.unlink()
        
        # 更新数据集统计
        self._update_dataset_stats(dataset_id)
        
        self.logger.info(f"从数据集移除 {len(image_ids)} 张图像: {dataset_info.name}")
    
    def get_image_list(self, dataset_id: str, split: Optional[str] = None) -> List[ImageInfo]:
        """
        获取数据集的图像列表
        
        Args:
            dataset_id: 数据集ID
            split: 数据划分（train/val/test）
            
        Returns:
            图像信息列表
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        images_dir = dataset_dir / "images"
        labels_dir = dataset_dir / "labels"
        
        image_infos = []
        
        # 如果指定了split，读取对应的txt文件
        if split:
            split_file = dataset_dir / f"{split}.txt"
            if split_file.exists():
                with open(split_file, 'r') as f:
                    image_files = [line.strip() for line in f if line.strip()]
            else:
                image_files = []
        else:
            image_files = [str(f.relative_to(images_dir)) for f in images_dir.iterdir()
                          if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']]
        
        for image_file in image_files:
            image_path = images_dir / image_file
            if not image_path.exists():
                continue
            
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    format = img.format.lower() if img.format else "unknown"
                
                # 计算hash
                image_hash = self._calculate_file_hash(image_path)
                
                # 读取标注
                label_file = labels_dir / f"{image_path.stem}.txt"
                annotations = []
                if label_file.exists():
                    annotations = self._load_yolo_annotations(label_file, width, height)
                
                image_info = ImageInfo(
                    id=image_hash,
                    filename=image_path.name,
                    path=str(image_path),
                    width=width,
                    height=height,
                    format=format,
                    size=image_path.stat().st_size,
                    hash=image_hash,
                    annotations=annotations
                )
                
                image_infos.append(image_info)
                
            except Exception as e:
                self.logger.warning(f"加载图像信息失败 {image_path}: {e}")
        
        return image_infos
    
    def update_classes(self, dataset_id: str, classes: List[str]):
        """
        更新数据集类别
        
        Args:
            dataset_id: 数据集ID
            classes: 类别列表
        """
        if dataset_id not in self._datasets:
            raise DatasetError(f"数据集不存在: {dataset_id}", dataset_id)
        
        dataset_info = self._datasets[dataset_id]
        dataset_info.classes = classes
        dataset_info.num_classes = len(classes)
        dataset_info.updated_at = datetime.now().isoformat()
        
        # 保存类别文件
        dataset_dir = Path(dataset_info.path)
        classes_file = dataset_dir / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        self._save_dataset_info(dataset_info)
        
        self.logger.info(f"更新数据集类别: {dataset_info.name} -> {len(classes)} 个类别")
    
    def _generate_dataset_id(self, name: str) -> str:
        """生成数据集唯一ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        hash_input = f"{name}_{timestamp}"
        hash_value = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        return f"ds_{timestamp}_{hash_value}"
    
    def _save_dataset_info(self, dataset_info: DatasetInfo):
        """保存数据集信息"""
        info_file = Path(dataset_info.path) / "dataset_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(asdict(dataset_info), f, indent=2, ensure_ascii=False)
    
    def _update_dataset_stats(self, dataset_id: str):
        """更新数据集统计信息"""
        if dataset_id not in self._datasets:
            return
        
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        images_dir = dataset_dir / "images"
        
        # 统计图像数量
        num_images = len([f for f in images_dir.iterdir()
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']])
        
        # 统计各split数量
        splits = {}
        for split in ["train", "val", "test"]:
            split_file = dataset_dir / f"{split}.txt"
            if split_file.exists():
                with open(split_file, 'r') as f:
                    splits[split] = len([line for line in f if line.strip()])
            else:
                splits[split] = 0
        
        dataset_info.num_images = num_images
        dataset_info.splits = splits
        dataset_info.updated_at = datetime.now().isoformat()
        
        self._save_dataset_info(dataset_info)
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """计算文件MD5哈希"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()[:16]
    
    def _is_duplicate(self, dataset_id: str, image_hash: str) -> bool:
        """检查图像是否重复"""
        dataset_info = self._datasets[dataset_id]
        dataset_dir = Path(dataset_info.path)
        images_dir = dataset_dir / "images"
        
        for image_file in images_dir.iterdir():
            if image_file.name.startswith(image_hash):
                return True
        return False
    
    def _save_annotations(self, dataset_id: str, image_id: str, annotations: List[Dict]):
        """保存YOLO格式标注"""
        dataset_info = self._datasets[dataset_id]
        labels_dir = Path(dataset_info.path) / "labels"

        label_file = labels_dir / f"{image_id}.txt"
        with open(label_file, 'w') as f:
            for ann in annotations:
                class_id = ann.get("class_id", 0)

                # 支持两种格式：bbox列表 或 x_center/y_center/width/height
                if "bbox" in ann:
                    # bbox格式: [x_center, y_center, width, height]
                    bbox = ann["bbox"]
                    x_center, y_center, width, height = bbox[0], bbox[1], bbox[2], bbox[3]
                else:
                    # 独立字段格式
                    x_center = ann.get("x_center", 0)
                    y_center = ann.get("y_center", 0)
                    width = ann.get("width", 0)
                    height = ann.get("height", 0)

                f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")
    
    def _load_yolo_annotations(self, label_file: Path, img_width: int, img_height: int) -> List[Dict]:
        """加载YOLO格式标注"""
        annotations = []
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # 转换为像素坐标
                    x = (x_center - width / 2) * img_width
                    y = (y_center - height / 2) * img_height
                    w = width * img_width
                    h = height * img_height
                    
                    annotations.append({
                        "class_id": class_id,
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                        "x_center": x_center,
                        "y_center": y_center,
                        "norm_width": width,
                        "norm_height": height
                    })
        
        return annotations
