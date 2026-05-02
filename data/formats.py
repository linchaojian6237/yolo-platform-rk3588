# -*- coding: utf-8 -*-
"""
数据格式转换器
支持10种以上主流数据格式的导入与导出
"""

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict
import shutil

from PIL import Image

from core.logger import Logger
from core.exceptions import DatasetError, ValidationError


class FormatConverter:
    """
    数据格式转换器
    支持COCO、Pascal VOC、YOLO、LabelMe、VIA、CVAT等格式
    """
    
    # 支持的格式
    SUPPORTED_FORMATS = [
        "coco", "pascal_voc", "yolo", "labelme", "via",
        "cvat", "labelimg", "roboflow", "createml", "tfrecord"
    ]
    
    def __init__(self):
        self.logger = Logger()
    
    def convert(
        self,
        source_path: str,
        target_path: str,
        source_format: str,
        target_format: str,
        splits: Optional[List[str]] = None
    ):
        """
        转换数据格式
        
        Args:
            source_path: 源数据路径
            target_path: 目标路径
            source_format: 源格式
            target_format: 目标格式
            splits: 要转换的数据划分
        """
        source_format = source_format.lower()
        target_format = target_format.lower()
        
        if source_format not in self.SUPPORTED_FORMATS:
            raise ValidationError(f"不支持的源格式: {source_format}")
        if target_format not in self.SUPPORTED_FORMATS:
            raise ValidationError(f"不支持的目标格式: {target_format}")
        
        self.logger.info(f"转换数据格式: {source_format} -> {target_format}")
        
        # 首先转换为中间格式（YOLO格式作为中间格式）
        if source_format != "yolo":
            temp_path = Path(target_path) / ".temp_import"
            temp_path.mkdir(parents=True, exist_ok=True)
            self._import_to_yolo(source_path, str(temp_path), source_format)
            source_path = str(temp_path)
        
        # 然后转换为目标格式
        if target_format != "yolo":
            self._export_from_yolo(source_path, target_path, target_format, splits)
        else:
            # 直接复制YOLO格式
            self._copy_yolo_format(source_path, target_path, splits)
        
        # 清理临时文件
        temp_path = Path(target_path) / ".temp_import"
        if temp_path.exists():
            shutil.rmtree(temp_path)
        
        self.logger.info("数据格式转换完成")
    
    def _import_to_yolo(self, source_path: str, target_path: str, source_format: str):
        """导入为YOLO格式"""
        if source_format == "coco":
            self._import_coco(source_path, target_path)
        elif source_format == "pascal_voc":
            self._import_pascal_voc(source_path, target_path)
        elif source_format == "labelme":
            self._import_labelme(source_path, target_path)
        elif source_format == "via":
            self._import_via(source_path, target_path)
        elif source_format == "cvat":
            self._import_cvat(source_path, target_path)
        elif source_format == "labelimg":
            self._import_labelimg(source_path, target_path)
        elif source_format == "roboflow":
            self._import_roboflow(source_path, target_path)
        elif source_format == "createml":
            self._import_createml(source_path, target_path)
        else:
            raise ValidationError(f"导入格式未实现: {source_format}")
    
    def _export_from_yolo(
        self,
        source_path: str,
        target_path: str,
        target_format: str,
        splits: Optional[List[str]] = None
    ):
        """从YOLO格式导出"""
        if target_format == "coco":
            self._export_coco(source_path, target_path, splits)
        elif target_format == "pascal_voc":
            self._export_pascal_voc(source_path, target_path, splits)
        elif target_format == "labelme":
            self._export_labelme(source_path, target_path, splits)
        elif target_format == "via":
            self._export_via(source_path, target_path, splits)
        elif target_format == "cvat":
            self._export_cvat(source_path, target_path, splits)
        elif target_format == "createml":
            self._export_createml(source_path, target_path, splits)
        else:
            raise ValidationError(f"导出格式未实现: {target_format}")
    
    def _import_coco(self, source_path: str, target_path: str):
        """从COCO格式导入"""
        source_path = Path(source_path)
        
        # 查找annotations文件
        anno_file = source_path / "annotations.json"
        if not anno_file.exists():
            anno_file = source_path / "annotations" / "instances_default.json"
        
        if not anno_file.exists():
            raise DatasetError("找不到COCO标注文件")
        
        # 加载COCO数据
        with open(anno_file, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 提取类别信息
        categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cat_id in sorted(categories.keys()):
                f.write(f"{categories[cat_id]}\n")
        
        # 处理图像和标注
        images_info = {img['id']: img for img in coco_data.get('images', [])}
        annotations = defaultdict(list)
        
        for ann in coco_data.get('annotations', []):
            image_id = ann['image_id']
            annotations[image_id].append(ann)
        
        # 复制图像并转换标注
        for image_id, image_info in images_info.items():
            # 复制图像
            src_image = source_path / image_info['file_name']
            if not src_image.exists():
                src_image = source_path / "images" / image_info['file_name']
            
            if src_image.exists():
                dst_image = images_dir / src_image.name
                shutil.copy2(src_image, dst_image)
                
                # 转换标注为YOLO格式
                img_width = image_info['width']
                img_height = image_info['height']
                
                label_file = labels_dir / f"{dst_image.stem}.txt"
                with open(label_file, 'w') as f:
                    for ann in annotations.get(image_id, []):
                        cat_id = ann['category_id']
                        # 将COCO类别ID映射到YOLO类别ID（从0开始）
                        yolo_class_id = list(sorted(categories.keys())).index(cat_id)
                        
                        bbox = ann['bbox']  # [x, y, width, height]
                        x_center = (bbox[0] + bbox[2] / 2) / img_width
                        y_center = (bbox[1] + bbox[3] / 2) / img_height
                        width = bbox[2] / img_width
                        height = bbox[3] / img_height
                        
                        f.write(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        self.logger.info(f"导入COCO格式完成: {len(images_info)} 张图像")
    
    def _import_pascal_voc(self, source_path: str, target_path: str):
        """从Pascal VOC格式导入"""
        source_path = Path(source_path)
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 查找所有XML标注文件
        anno_files = list(source_path.glob("*.xml"))
        if not anno_files:
            anno_files = list((source_path / "Annotations").glob("*.xml"))
        
        # 收集所有类别
        all_classes = set()
        for anno_file in anno_files:
            tree = ET.parse(anno_file)
            root = tree.getroot()
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                all_classes.add(class_name)
        
        classes = sorted(list(all_classes))
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        # 处理每个标注文件
        for anno_file in anno_files:
            tree = ET.parse(anno_file)
            root = tree.getroot()
            
            # 获取图像信息
            filename = root.find('filename').text
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            # 查找并复制图像
            src_image = source_path / filename
            if not src_image.exists():
                src_image = source_path / "JPEGImages" / filename
            
            if src_image.exists():
                dst_image = images_dir / src_image.name
                shutil.copy2(src_image, dst_image)
                
                # 转换标注
                label_file = labels_dir / f"{dst_image.stem}.txt"
                with open(label_file, 'w') as f:
                    for obj in root.findall('object'):
                        class_name = obj.find('name').text
                        class_id = classes.index(class_name)
                        
                        bbox = obj.find('bndbox')
                        xmin = float(bbox.find('xmin').text)
                        ymin = float(bbox.find('ymin').text)
                        xmax = float(bbox.find('xmax').text)
                        ymax = float(bbox.find('ymax').text)
                        
                        x_center = ((xmin + xmax) / 2) / img_width
                        y_center = ((ymin + ymax) / 2) / img_height
                        width = (xmax - xmin) / img_width
                        height = (ymax - ymin) / img_height
                        
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        self.logger.info(f"导入Pascal VOC格式完成: {len(anno_files)} 张图像")
    
    def _import_labelme(self, source_path: str, target_path: str):
        """从LabelMe格式导入"""
        source_path = Path(source_path)
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 查找所有JSON标注文件
        json_files = list(source_path.glob("*.json"))
        
        # 收集所有类别
        all_classes = set()
        for json_file in json_files:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for shape in data.get('shapes', []):
                    all_classes.add(shape['label'])
        
        classes = sorted(list(all_classes))
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        # 处理每个标注文件
        for json_file in json_files:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            image_path = source_path / data['imagePath']
            if not image_path.exists():
                image_path = json_file.parent / data['imagePath']
            
            if image_path.exists():
                # 复制图像
                dst_image = images_dir / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 转换标注
                img_height = data['imageHeight']
                img_width = data['imageWidth']
                
                label_file = labels_dir / f"{dst_image.stem}.txt"
                with open(label_file, 'w') as f:
                    for shape in data.get('shapes', []):
                        if shape['shape_type'] == 'rectangle':
                            class_name = shape['label']
                            class_id = classes.index(class_name)
                            
                            points = shape['points']
                            x1, y1 = points[0]
                            x2, y2 = points[1]
                            
                            x_center = ((x1 + x2) / 2) / img_width
                            y_center = ((y1 + y2) / 2) / img_height
                            width = abs(x2 - x1) / img_width
                            height = abs(y2 - y1) / img_height
                            
                            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        self.logger.info(f"导入LabelMe格式完成: {len(json_files)} 张图像")
    
    def _import_via(self, source_path: str, target_path: str):
        """从VIA (VGG Image Annotator)格式导入"""
        source_path = Path(source_path)
        
        # 查找VIA标注文件
        via_file = None
        for pattern in ["*.json", "via_region_data.json", "via_project.json"]:
            files = list(source_path.glob(pattern))
            if files:
                via_file = files[0]
                break
        
        if not via_file:
            raise DatasetError("找不到VIA标注文件")
        
        # 加载VIA数据
        with open(via_file, 'r', encoding='utf-8') as f:
            via_data = json.load(f)
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 收集所有类别
        all_classes = set()
        for image_key, image_data in via_data.items():
            if isinstance(image_data, dict) and 'regions' in image_data:
                for region in image_data['regions']:
                    region_attrs = region.get('region_attributes', {})
                    if 'class' in region_attrs:
                        all_classes.add(region_attrs['class'])
                    elif 'label' in region_attrs:
                        all_classes.add(region_attrs['label'])
        
        classes = sorted(list(all_classes))
        if not classes:
            classes = ["object"]
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        # 处理每个图像
        for image_key, image_data in via_data.items():
            if not isinstance(image_data, dict):
                continue
            
            filename = image_data.get('filename', '')
            if not filename:
                continue
            
            # 查找图像
            src_image = source_path / filename
            if not src_image.exists():
                continue
            
            # 复制图像
            dst_image = images_dir / src_image.name
            shutil.copy2(src_image, dst_image)
            
            # 获取图像尺寸
            try:
                with Image.open(src_image) as img:
                    img_width, img_height = img.size
            except:
                img_width = image_data.get('width', 0)
                img_height = image_data.get('height', 0)
            
            # 转换标注
            label_file = labels_dir / f"{dst_image.stem}.txt"
            with open(label_file, 'w') as f:
                for region in image_data.get('regions', []):
                    shape_attrs = region.get('shape_attributes', {})
                    region_attrs = region.get('region_attributes', {})
                    
                    # 获取类别
                    class_name = region_attrs.get('class', region_attrs.get('label', 'object'))
                    if class_name in classes:
                        class_id = classes.index(class_name)
                    else:
                        class_id = 0
                    
                    # 处理矩形
                    if shape_attrs.get('name') == 'rect':
                        x = shape_attrs.get('x', 0)
                        y = shape_attrs.get('y', 0)
                        width = shape_attrs.get('width', 0)
                        height = shape_attrs.get('height', 0)
                        
                        x_center = (x + width / 2) / img_width
                        y_center = (y + height / 2) / img_height
                        norm_width = width / img_width
                        norm_height = height / img_height
                        
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}\n")
        
        self.logger.info(f"导入VIA格式完成")
    
    def _import_cvat(self, source_path: str, target_path: str):
        """从CVAT格式导入"""
        source_path = Path(source_path)
        
        # 查找CVAT标注文件（XML格式）
        cvat_file = None
        for pattern in ["*.xml", "annotations.xml"]:
            files = list(source_path.glob(pattern))
            if files:
                cvat_file = files[0]
                break
        
        if not cvat_file:
            raise DatasetError("找不到CVAT标注文件")
        
        # 解析CVAT XML
        tree = ET.parse(cvat_file)
        root = tree.getroot()
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 提取类别
        labels_elem = root.find('meta/task/labels')
        classes = []
        if labels_elem is not None:
            for label in labels_elem.findall('label'):
                name = label.find('name')
                if name is not None:
                    classes.append(name.text)
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        # 处理每个图像
        for image_elem in root.findall('image'):
            filename = image_elem.get('name')
            width = int(image_elem.get('width'))
            height = int(image_elem.get('height'))
            
            # 查找并复制图像
            src_image = source_path / filename
            if not src_image.exists():
                src_image = source_path / "images" / filename
            
            if src_image.exists():
                dst_image = images_dir / src_image.name
                shutil.copy2(src_image, dst_image)
                
                # 转换标注
                label_file = labels_dir / f"{dst_image.stem}.txt"
                with open(label_file, 'w') as f:
                    for box in image_elem.findall('box'):
                        label = box.get('label')
                        if label in classes:
                            class_id = classes.index(label)
                            
                            xtl = float(box.get('xtl'))
                            ytl = float(box.get('ytl'))
                            xbr = float(box.get('xbr'))
                            ybr = float(box.get('ybr'))
                            
                            x_center = ((xtl + xbr) / 2) / width
                            y_center = ((ytl + ybr) / 2) / height
                            box_width = (xbr - xtl) / width
                            box_height = (ybr - ytl) / height
                            
                            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")
        
        self.logger.info(f"导入CVAT格式完成")
    
    def _import_labelimg(self, source_path: str, target_path: str):
        """从LabelImg格式导入（与Pascal VOC类似）"""
        self._import_pascal_voc(source_path, target_path)
    
    def _import_roboflow(self, source_path: str, target_path: str):
        """从Roboflow格式导入"""
        # Roboflow通常导出为YOLO格式，直接复制
        self._copy_yolo_format(source_path, target_path)
    
    def _import_createml(self, source_path: str, target_path: str):
        """从CreateML格式导入"""
        source_path = Path(source_path)
        
        # 查找JSON文件
        json_file = source_path / "annotations.json"
        if not json_file.exists():
            json_file = source_path / "CreateML.json"
        
        if not json_file.exists():
            raise DatasetError("找不到CreateML标注文件")
        
        # 加载CreateML数据
        with open(json_file, 'r', encoding='utf-8') as f:
            createml_data = json.load(f)
        
        # 创建目录
        images_dir = Path(target_path) / "images"
        labels_dir = Path(target_path) / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 收集所有类别
        all_classes = set()
        for item in createml_data:
            for annotation in item.get('annotations', []):
                all_classes.add(annotation.get('label', 'object'))
        
        classes = sorted(list(all_classes))
        
        # 保存类别文件
        classes_file = Path(target_path) / "classes.txt"
        with open(classes_file, 'w', encoding='utf-8') as f:
            for cls in classes:
                f.write(f"{cls}\n")
        
        # 处理每个图像
        for item in createml_data:
            filename = item.get('image', '')
            if not filename:
                continue
            
            # 查找图像
            src_image = source_path / filename
            if not src_image.exists():
                continue
            
            # 复制图像
            dst_image = images_dir / src_image.name
            shutil.copy2(src_image, dst_image)
            
            # 获取图像尺寸
            try:
                with Image.open(src_image) as img:
                    img_width, img_height = img.size
            except:
                continue
            
            # 转换标注
            label_file = labels_dir / f"{dst_image.stem}.txt"
            with open(label_file, 'w') as f:
                for annotation in item.get('annotations', []):
                    label = annotation.get('label', 'object')
                    if label in classes:
                        class_id = classes.index(label)
                        
                        coords = annotation.get('coordinates', {})
                        x = coords.get('x', 0)
                        y = coords.get('y', 0)
                        width = coords.get('width', 0)
                        height = coords.get('height', 0)
                        
                        x_center = (x + width / 2) / img_width
                        y_center = (y + height / 2) / img_height
                        norm_width = width / img_width
                        norm_height = height / img_height
                        
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}\n")
        
        self.logger.info(f"导入CreateML格式完成")
    
    def _export_coco(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为COCO格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 构建COCO数据结构
            coco_data = {
                "info": {
                    "description": f"YOLO 26 Dataset - {split}",
                    "version": "1.0",
                    "year": 2024,
                    "contributor": "YOLO 26 Platform",
                    "date_created": "2024-01-01"
                },
                "licenses": [],
                "images": [],
                "annotations": [],
                "categories": []
            }
            
            # 添加类别
            for i, cls in enumerate(classes):
                coco_data["categories"].append({
                    "id": i,
                    "name": cls,
                    "supercategory": ""
                })
            
            # 处理图像
            annotation_id = 1
            for i, image_file in enumerate(image_files):
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                except:
                    continue
                
                # 添加图像信息
                coco_data["images"].append({
                    "id": i + 1,
                    "file_name": image_file,
                    "width": width,
                    "height": height
                })
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                x = x_center - box_width / 2
                                y = y_center - box_height / 2
                                
                                coco_data["annotations"].append({
                                    "id": annotation_id,
                                    "image_id": i + 1,
                                    "category_id": class_id,
                                    "bbox": [x, y, box_width, box_height],
                                    "area": box_width * box_height,
                                    "iscrowd": 0
                                })
                                annotation_id += 1
            
            # 保存COCO文件
            output_file = target_path / f"instances_{split}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(coco_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"导出COCO格式完成")
    
    def _export_pascal_voc(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为Pascal VOC格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        
        # 创建目录结构
        anno_dir = target_path / "Annotations"
        image_dir = target_path / "JPEGImages"
        sets_dir = target_path / "ImageSets" / "Main"
        
        for dir_path in [anno_dir, image_dir, sets_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 保存split列表
            split_list_file = sets_dir / f"{split}.txt"
            with open(split_list_file, 'w') as f:
                for image_file in image_files:
                    f.write(f"{Path(image_file).stem}\n")
            
            # 处理每个图像
            for image_file in image_files:
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 复制图像
                dst_image = image_dir / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                        depth = len(img.getbands())
                except:
                    continue
                
                # 创建VOC XML
                root = ET.Element("annotation")
                ET.SubElement(root, "folder").text = "JPEGImages"
                ET.SubElement(root, "filename").text = image_path.name
                
                size = ET.SubElement(root, "size")
                ET.SubElement(size, "width").text = str(width)
                ET.SubElement(size, "height").text = str(height)
                ET.SubElement(size, "depth").text = str(depth)
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                xmin = int(x_center - box_width / 2)
                                ymin = int(y_center - box_height / 2)
                                xmax = int(x_center + box_width / 2)
                                ymax = int(y_center + box_height / 2)
                                
                                obj = ET.SubElement(root, "object")
                                ET.SubElement(obj, "name").text = classes[class_id] if class_id < len(classes) else "unknown"
                                ET.SubElement(obj, "pose").text = "Unspecified"
                                ET.SubElement(obj, "truncated").text = "0"
                                ET.SubElement(obj, "difficult").text = "0"
                                
                                bbox = ET.SubElement(obj, "bndbox")
                                ET.SubElement(bbox, "xmin").text = str(max(0, xmin))
                                ET.SubElement(bbox, "ymin").text = str(max(0, ymin))
                                ET.SubElement(bbox, "xmax").text = str(min(width, xmax))
                                ET.SubElement(bbox, "ymax").text = str(min(height, ymax))
                
                # 保存XML
                xml_file = anno_dir / f"{Path(image_file).stem}.xml"
                tree = ET.ElementTree(root)
                tree.write(xml_file, encoding='utf-8', xml_declaration=True)
        
        self.logger.info(f"导出Pascal VOC格式完成")
    
    def _export_labelme(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为LabelMe格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 处理每个图像
            for image_file in image_files:
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 复制图像
                dst_image = target_path / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                except:
                    continue
                
                # 创建LabelMe JSON
                labelme_data = {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": [],
                    "imagePath": image_path.name,
                    "imageData": None,
                    "imageHeight": height,
                    "imageWidth": width
                }
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                xmin = x_center - box_width / 2
                                ymin = y_center - box_height / 2
                                xmax = x_center + box_width / 2
                                ymax = y_center + box_height / 2
                                
                                shape = {
                                    "label": classes[class_id] if class_id < len(classes) else "unknown",
                                    "points": [[xmin, ymin], [xmax, ymax]],
                                    "group_id": None,
                                    "shape_type": "rectangle",
                                    "flags": {}
                                }
                                labelme_data["shapes"].append(shape)
                
                # 保存JSON
                json_file = target_path / f"{Path(image_file).stem}.json"
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(labelme_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"导出LabelMe格式完成")
    
    def _export_via(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为VIA格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 构建VIA数据结构
            via_data = {}
            
            # 处理每个图像
            for i, image_file in enumerate(image_files):
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 复制图像
                dst_image = target_path / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                        size = image_path.stat().st_size
                except:
                    continue
                
                # 创建图像键
                image_key = f"{image_path.name}{size}"
                
                via_data[image_key] = {
                    "filename": image_path.name,
                    "size": size,
                    "regions": [],
                    "file_attributes": {}
                }
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                xmin = int(x_center - box_width / 2)
                                ymin = int(y_center - box_height / 2)
                                
                                region = {
                                    "shape_attributes": {
                                        "name": "rect",
                                        "x": xmin,
                                        "y": ymin,
                                        "width": int(box_width),
                                        "height": int(box_height)
                                    },
                                    "region_attributes": {
                                        "class": classes[class_id] if class_id < len(classes) else "unknown"
                                    }
                                }
                                via_data[image_key]["regions"].append(region)
            
            # 保存VIA文件
            via_file = target_path / f"via_region_data_{split}.json"
            with open(via_file, 'w', encoding='utf-8') as f:
                json.dump(via_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"导出VIA格式完成")
    
    def _export_cvat(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为CVAT格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 创建CVAT XML
            root = ET.Element("annotations")
            
            # 添加元数据
            meta = ET.SubElement(root, "meta")
            task = ET.SubElement(meta, "task")
            ET.SubElement(task, "id").text = "1"
            ET.SubElement(task, "name").text = f"YOLO26_{split}"
            ET.SubElement(task, "size").text = str(len(image_files))
            
            labels = ET.SubElement(task, "labels")
            for cls in classes:
                label = ET.SubElement(labels, "label")
                ET.SubElement(label, "name").text = cls
            
            # 处理每个图像
            for i, image_file in enumerate(image_files):
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 复制图像
                dst_image = target_path / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                except:
                    continue
                
                # 创建图像元素
                image_elem = ET.SubElement(root, "image")
                image_elem.set("id", str(i))
                image_elem.set("name", image_path.name)
                image_elem.set("width", str(width))
                image_elem.set("height", str(height))
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                xmin = x_center - box_width / 2
                                ymin = y_center - box_height / 2
                                xmax = x_center + box_width / 2
                                ymax = y_center + box_height / 2
                                
                                box = ET.SubElement(image_elem, "box")
                                box.set("label", classes[class_id] if class_id < len(classes) else "unknown")
                                box.set("xtl", str(max(0, xmin)))
                                box.set("ytl", str(max(0, ymin)))
                                box.set("xbr", str(min(width, xmax)))
                                box.set("ybr", str(min(height, ymax)))
            
            # 保存CVAT文件
            cvat_file = target_path / f"annotations_{split}.xml"
            tree = ET.ElementTree(root)
            tree.write(cvat_file, encoding='utf-8', xml_declaration=True)
        
        self.logger.info(f"导出CVAT格式完成")
    
    def _export_createml(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """导出为CreateML格式"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 加载类别
        classes_file = source_path / "classes.txt"
        classes = []
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                classes = [line.strip() for line in f if line.strip()]
        
        # 确定要处理的splits
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if not split_file.exists():
                continue
            
            # 读取split中的图像列表
            with open(split_file, 'r') as f:
                image_files = [line.strip() for line in f if line.strip()]
            
            # 构建CreateML数据结构
            createml_data = []
            
            # 处理每个图像
            for image_file in image_files:
                image_path = source_path / "images" / image_file
                if not image_path.exists():
                    continue
                
                # 复制图像
                dst_image = target_path / image_path.name
                shutil.copy2(image_path, dst_image)
                
                # 获取图像信息
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size
                except:
                    continue
                
                # 创建图像项
                image_item = {
                    "image": image_path.name,
                    "annotations": []
                }
                
                # 加载标注
                label_file = source_path / "labels" / f"{Path(image_file).stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * width
                                y_center = float(parts[2]) * height
                                box_width = float(parts[3]) * width
                                box_height = float(parts[4]) * height
                                
                                xmin = x_center - box_width / 2
                                ymin = y_center - box_height / 2
                                
                                annotation = {
                                    "label": classes[class_id] if class_id < len(classes) else "unknown",
                                    "coordinates": {
                                        "x": int(xmin),
                                        "y": int(ymin),
                                        "width": int(box_width),
                                        "height": int(box_height)
                                    },
                                    "type": "rectangle"
                                }
                                image_item["annotations"].append(annotation)
                
                createml_data.append(image_item)
            
            # 保存CreateML文件
            createml_file = target_path / f"annotations_{split}.json"
            with open(createml_file, 'w', encoding='utf-8') as f:
                json.dump(createml_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"导出CreateML格式完成")
    
    def _copy_yolo_format(
        self,
        source_path: str,
        target_path: str,
        splits: Optional[List[str]] = None
    ):
        """复制YOLO格式数据"""
        source_path = Path(source_path)
        target_path = Path(target_path)
        target_path.mkdir(parents=True, exist_ok=True)
        
        # 复制目录结构
        for subdir in ["images", "labels"]:
            src_dir = source_path / subdir
            dst_dir = target_path / subdir
            if src_dir.exists():
                if dst_dir.exists():
                    shutil.rmtree(dst_dir)
                shutil.copytree(src_dir, dst_dir)
        
        # 复制配置文件
        for config_file in ["classes.txt", "dataset_info.json"]:
            src_file = source_path / config_file
            if src_file.exists():
                shutil.copy2(src_file, target_path / config_file)
        
        # 复制split文件
        if splits is None:
            splits = ['train', 'val', 'test']
        
        for split in splits:
            split_file = source_path / f"{split}.txt"
            if split_file.exists():
                shutil.copy2(split_file, target_path / f"{split}.txt")
        
        self.logger.info(f"复制YOLO格式完成")
