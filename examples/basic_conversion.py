#!/usr/bin/env python3
"""
Example: Basic YOLOv8 to ONNX Conversion

This example demonstrates how to convert a YOLOv8 model to ONNX format
and run basic inference.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pathlib import Path
from src.yolo_to_onnx import YOLOv8Converter
from src.onnx_inference import ONNXInferenceEngine
from src.config import get_config


def main():
    """Basic conversion and inference example."""
    print("=" * 60)
    print("YOLOv8 to ONNX Conversion - Basic Example")
    print("=" * 60)
    
    # Load configuration
    config = get_config()
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    model_dir = base_dir / "models"
    output_dir = base_dir / "output"
    
    # Create directories
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    
    # Model paths
    pytorch_model = model_dir / "yolov8n.pt"
    onnx_model = output_dir / "yolov8n.onnx"
    
    print(f"PyTorch model: {pytorch_model}")
    print(f"ONNX model: {onnx_model}")
    
    # Step 1: Download YOLOv8 model (if not exists)
    if not pytorch_model.exists():
        print("\n📥 Downloading YOLOv8n model...")
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")  # This will download the model
            # Move to our models directory
            import shutil
            shutil.move("yolov8n.pt", pytorch_model)
            print("✅ Model downloaded successfully!")
        except Exception as e:
            print(f"❌ Failed to download model: {e}")
            print("Please download yolov8n.pt manually and place it in the models directory")
            return
    
    # Step 2: Convert to ONNX
    print(f"\n🔄 Converting PyTorch model to ONNX...")
    try:
        converter = YOLOv8Converter(str(pytorch_model))
        
        # Convert with different settings
        success = converter.convert_to_onnx(
            output_path=str(onnx_model),
            input_shape=(1, 3, 640, 640),  # batch_size=1, channels=3, height=640, width=640
            opset_version=11,
            simplify=True,
            dynamic_axes=False,
            half_precision=False
        )
        
        if success:
            print("✅ Conversion successful!")
        else:
            print("❌ Conversion failed!")
            return
            
    except Exception as e:
        print(f"❌ Conversion error: {e}")
        return
    
    # Step 3: Test ONNX inference
    print(f"\n🧪 Testing ONNX inference...")
    try:
        # Initialize ONNX inference engine
        engine = ONNXInferenceEngine(str(onnx_model))
        
        # Create a dummy image for testing
        import numpy as np
        dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Run inference
        results, inference_time = engine.predict(
            dummy_image,
            conf_threshold=0.5,
            nms_threshold=0.45
        )
        
        print(f"✅ Inference completed in {inference_time:.4f}s")
        print(f"   Found {len(results)} detections")
        
        # Print detection details
        for i, detection in enumerate(results[:5]):  # Show first 5 detections
            bbox = detection['bbox']
            conf = detection['confidence']
            class_id = detection['class_id']
            print(f"   Detection {i+1}: Class {class_id}, Confidence {conf:.3f}")
        
    except Exception as e:
        print(f"❌ Inference error: {e}")
        return
    
    # Step 4: Quick benchmark
    print(f"\n⚡ Running quick benchmark...")
    try:
        # Benchmark the ONNX model
        benchmark_results = engine.benchmark(
            input_shape=(1, 3, 640, 640),
            num_runs=50,
            warmup_runs=5
        )
        
        print(f"   Mean inference time: {benchmark_results['mean_time_ms']:.2f} ± {benchmark_results['std_time_ms']:.2f} ms")
        print(f"   FPS: {benchmark_results['fps']:.2f}")
        print(f"   Min/Max time: {benchmark_results['min_time_ms']:.2f}/{benchmark_results['max_time_ms']:.2f} ms")
        
    except Exception as e:
        print(f"⚠️  Benchmark error: {e}")
    
    print(f"\n✅ Example completed successfully!")
    print(f"   ONNX model saved to: {onnx_model}")
    print(f"   You can now use this model for fast inference")


if __name__ == "__main__":
    main()