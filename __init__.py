"""
YOLOv8 to ONNX Converter Package

A comprehensive toolkit for converting YOLOv8 models to ONNX format
with performance benchmarking capabilities.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .src.yolo_to_onnx import YOLOv8Converter
from .src.onnx_inference import ONNXInferenceEngine
from .src.performance_benchmark import PerformanceBenchmark
from .src.config import Config, get_config

__all__ = [
    'YOLOv8Converter',
    'ONNXInferenceEngine', 
    'PerformanceBenchmark',
    'Config',
    'get_config'
]