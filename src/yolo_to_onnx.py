"""
YOLOv8 to ONNX Converter

This module provides functionality to convert YOLOv8 models to ONNX format
with optimizations for better performance.
"""

import os
import sys
import torch
import logging
from pathlib import Path
from typing import Optional, Tuple, Union
import warnings

# Suppress ONNX warnings
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from ultralytics import YOLO
    import onnx
    import onnxsim
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install ultralytics onnx onnxsim")
    sys.exit(1)


class YOLOv8Converter:
    """
    YOLOv8 model converter to ONNX format with optimization options.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the converter with a YOLOv8 model.
        
        Args:
            model_path (str): Path to the YOLOv8 model (.pt file)
        """
        self.model_path = Path(model_path)
        self.logger = self._setup_logger()
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            self.model = YOLO(str(self.model_path))
            self.logger.info(f"Successfully loaded model: {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def convert_to_onnx(
        self, 
        output_path: str,
        input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
        opset_version: int = 11,
        simplify: bool = True,
        dynamic_axes: bool = False,
        half_precision: bool = False
    ) -> bool:
        """
        Convert YOLOv8 model to ONNX format.
        
        Args:
            output_path (str): Output path for ONNX model
            input_shape (Tuple[int, int, int, int]): Input tensor shape (batch, channels, height, width)
            opset_version (int): ONNX opset version
            simplify (bool): Whether to simplify the ONNX model
            dynamic_axes (bool): Whether to use dynamic input shapes
            half_precision (bool): Whether to use FP16 precision
            
        Returns:
            bool: True if conversion successful, False otherwise
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.logger.info(f"Starting ONNX conversion...")
            self.logger.info(f"Input shape: {input_shape}")
            self.logger.info(f"Output path: {output_path}")
            self.logger.info(f"Opset version: {opset_version}")
            
            # Prepare export arguments
            export_args = {
                'format': 'onnx',
                'imgsz': input_shape[2:],  # Height and width
                'opset': opset_version,
                'simplify': simplify,
                'half': half_precision
            }
            
            # Add dynamic axes if requested
            if dynamic_axes:
                export_args['dynamic'] = True
            
            # Export to ONNX
            self.model.export(**export_args)
            
            # Move to desired output path if different
            default_onnx_path = self.model_path.with_suffix('.onnx')
            if default_onnx_path != output_path:
                if default_onnx_path.exists():
                    default_onnx_path.rename(output_path)
            
            # Verify the exported model
            if self._verify_onnx_model(output_path):
                self.logger.info(f"✅ ONNX conversion successful: {output_path}")
                
                # Print model info
                self._print_model_info(output_path)
                return True
            else:
                self.logger.error("❌ ONNX model verification failed")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ ONNX conversion failed: {e}")
            return False
    
    def _verify_onnx_model(self, onnx_path: Path) -> bool:
        """
        Verify the exported ONNX model.
        
        Args:
            onnx_path (Path): Path to ONNX model
            
        Returns:
            bool: True if model is valid, False otherwise
        """
        try:
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)
            self.logger.info("ONNX model verification passed")
            return True
        except Exception as e:
            self.logger.error(f"ONNX model verification failed: {e}")
            return False
    
    def _print_model_info(self, onnx_path: Path):
        """Print information about the converted ONNX model."""
        try:
            model = onnx.load(str(onnx_path))
            
            # Get input/output info
            inputs = model.graph.input
            outputs = model.graph.output
            
            print("\n" + "="*50)
            print("ONNX Model Information")
            print("="*50)
            print(f"Model path: {onnx_path}")
            print(f"Model size: {onnx_path.stat().st_size / 1024 / 1024:.2f} MB")
            print(f"ONNX version: {model.opset_import[0].version}")
            
            print("\nInputs:")
            for inp in inputs:
                shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                        for dim in inp.type.tensor_type.shape.dim]
                print(f"  - {inp.name}: {shape}")
            
            print("\nOutputs:")
            for out in outputs:
                shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                        for dim in out.type.tensor_type.shape.dim]
                print(f"  - {out.name}: {shape}")
            
            print("="*50)
            
        except Exception as e:
            self.logger.warning(f"Could not print model info: {e}")
    
    def convert_with_batch_sizes(
        self, 
        output_dir: str,
        batch_sizes: list = [1, 4, 8, 16],
        input_size: Tuple[int, int] = (640, 640)
    ):
        """
        Convert model with multiple batch sizes for benchmarking.
        
        Args:
            output_dir (str): Output directory for ONNX models
            batch_sizes (list): List of batch sizes to convert
            input_size (Tuple[int, int]): Input image dimensions (height, width)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        successful_conversions = []
        
        for batch_size in batch_sizes:
            output_path = output_dir / f"yolov8_batch{batch_size}.onnx"
            input_shape = (batch_size, 3, input_size[0], input_size[1])
            
            self.logger.info(f"Converting with batch size: {batch_size}")
            
            if self.convert_to_onnx(
                output_path=str(output_path),
                input_shape=input_shape,
                simplify=True
            ):
                successful_conversions.append((batch_size, output_path))
        
        self.logger.info(f"Successfully converted {len(successful_conversions)} models")
        return successful_conversions


def main():
    """Main function for command line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert YOLOv8 model to ONNX format")
    parser.add_argument("--model", "-m", required=True, 
                       help="Path to YOLOv8 model (.pt file)")
    parser.add_argument("--output", "-o", required=True,
                       help="Output path for ONNX model")
    parser.add_argument("--input-size", default=640, type=int,
                       help="Input image size (default: 640)")
    parser.add_argument("--batch-size", default=1, type=int,
                       help="Batch size (default: 1)")
    parser.add_argument("--opset", default=11, type=int,
                       help="ONNX opset version (default: 11)")
    parser.add_argument("--simplify", action="store_true",
                       help="Simplify ONNX model")
    parser.add_argument("--dynamic", action="store_true",
                       help="Use dynamic input shapes")
    parser.add_argument("--half", action="store_true",
                       help="Use half precision (FP16)")
    parser.add_argument("--multi-batch", action="store_true",
                       help="Convert with multiple batch sizes for benchmarking")
    
    args = parser.parse_args()
    
    try:
        converter = YOLOv8Converter(args.model)
        
        if args.multi_batch:
            # Convert with multiple batch sizes
            output_dir = Path(args.output).parent / "multi_batch_models"
            converter.convert_with_batch_sizes(
                output_dir=str(output_dir),
                input_size=(args.input_size, args.input_size)
            )
        else:
            # Single conversion
            input_shape = (args.batch_size, 3, args.input_size, args.input_size)
            success = converter.convert_to_onnx(
                output_path=args.output,
                input_shape=input_shape,
                opset_version=args.opset,
                simplify=args.simplify,
                dynamic_axes=args.dynamic,
                half_precision=args.half
            )
            
            if not success:
                sys.exit(1)
                
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()