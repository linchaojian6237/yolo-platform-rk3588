# -*- coding: utf-8 -*-
"""
自定义异常类
定义应用程序中使用的所有自定义异常
"""


class YOLO26Exception(Exception):
    """基础异常类"""
    
    def __init__(self, message: str = None, code: str = None, details: dict = None):
        self.message = message or "发生未知错误"
        self.code = code or "UNKNOWN_ERROR"
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self):
        if self.details:
            return f"[{self.code}] {self.message} - Details: {self.details}"
        return f"[{self.code}] {self.message}"
    
    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details
        }


class ValidationError(YOLO26Exception):
    """数据验证错误"""
    
    def __init__(self, message: str = "数据验证失败", field: str = None, details: dict = None):
        super().__init__(message, "VALIDATION_ERROR", details)
        self.field = field


class ResourceError(YOLO26Exception):
    """资源错误"""
    
    def __init__(self, message: str = "资源操作失败", resource_type: str = None, resource_id: str = None):
        details = {}
        if resource_type:
            details["resource_type"] = resource_type
        if resource_id:
            details["resource_id"] = resource_id
        super().__init__(message, "RESOURCE_ERROR", details)


class DatasetError(YOLO26Exception):
    """数据集错误"""
    
    def __init__(self, message: str = "数据集操作失败", dataset_id: str = None, details: dict = None):
        error_details = details or {}
        if dataset_id:
            error_details["dataset_id"] = dataset_id
        super().__init__(message, "DATASET_ERROR", error_details)


class ModelError(YOLO26Exception):
    """模型错误"""
    
    def __init__(self, message: str = "模型操作失败", model_id: str = None, details: dict = None):
        error_details = details or {}
        if model_id:
            error_details["model_id"] = model_id
        super().__init__(message, "MODEL_ERROR", error_details)


class TrainingError(YOLO26Exception):
    """训练错误"""
    
    def __init__(self, message: str = "训练过程出错", task_id: str = None, details: dict = None):
        error_details = details or {}
        if task_id:
            error_details["task_id"] = task_id
        super().__init__(message, "TRAINING_ERROR", error_details)


class ExportError(YOLO26Exception):
    """导出错误"""
    
    def __init__(self, message: str = "模型导出失败", format: str = None, details: dict = None):
        error_details = details or {}
        if format:
            error_details["format"] = format
        super().__init__(message, "EXPORT_ERROR", error_details)


class InferenceError(YOLO26Exception):
    """推理错误"""
    
    def __init__(self, message: str = "推理过程出错", details: dict = None):
        super().__init__(message, "INFERENCE_ERROR", details)


class AnnotationError(YOLO26Exception):
    """标注错误"""
    
    def __init__(self, message: str = "标注操作失败", image_id: str = None, details: dict = None):
        error_details = details or {}
        if image_id:
            error_details["image_id"] = image_id
        super().__init__(message, "ANNOTATION_ERROR", error_details)


class ConfigurationError(YOLO26Exception):
    """配置错误"""
    
    def __init__(self, message: str = "配置错误", config_key: str = None, details: dict = None):
        error_details = details or {}
        if config_key:
            error_details["config_key"] = config_key
        super().__init__(message, "CONFIGURATION_ERROR", error_details)


class NetworkError(YOLO26Exception):
    """网络错误"""
    
    def __init__(self, message: str = "网络连接失败", url: str = None, details: dict = None):
        error_details = details or {}
        if url:
            error_details["url"] = url
        super().__init__(message, "NETWORK_ERROR", error_details)


class PermissionError(YOLO26Exception):
    """权限错误"""
    
    def __init__(self, message: str = "权限不足", action: str = None, resource: str = None):
        error_details = {}
        if action:
            error_details["action"] = action
        if resource:
            error_details["resource"] = resource
        super().__init__(message, "PERMISSION_ERROR", error_details)


class TimeoutError(YOLO26Exception):
    """超时错误"""
    
    def __init__(self, message: str = "操作超时", timeout: float = None, details: dict = None):
        error_details = details or {}
        if timeout:
            error_details["timeout"] = timeout
        super().__init__(message, "TIMEOUT_ERROR", error_details)


class NotFoundError(YOLO26Exception):
    """未找到错误"""
    
    def __init__(self, message: str = "资源未找到", resource_type: str = None, resource_id: str = None):
        details = {}
        if resource_type:
            details["resource_type"] = resource_type
        if resource_id:
            details["resource_id"] = resource_id
        super().__init__(message, "NOT_FOUND_ERROR", details)


class ConflictError(YOLO26Exception):
    """冲突错误"""
    
    def __init__(self, message: str = "资源冲突", details: dict = None):
        super().__init__(message, "CONFLICT_ERROR", details)


class StorageError(YOLO26Exception):
    """存储错误"""
    
    def __init__(self, message: str = "存储操作失败", storage_type: str = None, details: dict = None):
        error_details = details or {}
        if storage_type:
            error_details["storage_type"] = storage_type
        super().__init__(message, "STORAGE_ERROR", error_details)


class GPUError(YOLO26Exception):
    """GPU错误"""
    
    def __init__(self, message: str = "GPU操作失败", gpu_id: int = None, details: dict = None):
        error_details = details or {}
        if gpu_id is not None:
            error_details["gpu_id"] = gpu_id
        super().__init__(message, "GPU_ERROR", error_details)
