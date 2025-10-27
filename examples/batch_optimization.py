#!/usr/bin/env python3
"""
Example: Batch Processing and Optimization

This example demonstrates batch conversion of multiple models
and optimization techniques for different use cases.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pathlib import Path
from src.yolo_to_onnx import YOLOv8Converter
from src.onnx_inference import ONNXInferenceEngine
from src.config import get_config
import time


def main():
    """Batch processing and optimization example."""
    print("=" * 60)
    print("YOLOv8 Batch Processing and Optimization Example")
    print("=" * 60)
    
    # Load configuration
    config = get_config()
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    model_dir = base_dir / "models"
    output_dir = base_dir / "output" / "batch_example"
    
    # Create directories
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download YOLOv8 models if needed
    model_variants = ['yolov8n.pt', 'yolov8s.pt']
    
    print("\n📥 Checking and downloading models...")
    for model_name in model_variants:
        model_path = model_dir / model_name
        if not model_path.exists():
            print(f"   Downloading {model_name}...")
            try:
                from ultralytics import YOLO
                model = YOLO(model_name)
                import shutil
                shutil.move(model_name, model_path)
                print(f"   ✅ {model_name} downloaded")
            except Exception as e:
                print(f"   ❌ Failed to download {model_name}: {e}")
                continue
    
    # Step 1: Batch conversion with different configurations
    print(f"\n🔄 Batch conversion with different configurations...")
    
    conversion_configs = [
        {
            'name': 'standard',
            'input_shape': (1, 3, 640, 640),
            'opset_version': 11,
            'simplify': True,
            'half_precision': False
        },
        {
            'name': 'optimized',
            'input_shape': (1, 3, 640, 640),
            'opset_version': 12,
            'simplify': True,
            'half_precision': False
        },
        {
            'name': 'half_precision',
            'input_shape': (1, 3, 640, 640),
            'opset_version': 11,
            'simplify': True,
            'half_precision': True
        }
    ]
    
    converted_models = {}
    
    for model_name in model_variants:
        if not (model_dir / model_name).exists():
            continue
            
        print(f"\n   Converting {model_name}...")
        
        try:
            converter = YOLOv8Converter(str(model_dir / model_name))
            model_converted = {}
            
            for config in conversion_configs:
                config_name = config['name']
                output_path = output_dir / f"{model_name.replace('.pt', '')}_{config_name}.onnx"
                
                print(f"     - {config_name} configuration...")
                
                success = converter.convert_to_onnx(
                    output_path=str(output_path),
                    input_shape=config['input_shape'],
                    opset_version=config['opset_version'],
                    simplify=config['simplify'],
                    half_precision=config['half_precision']
                )
                
                if success:
                    model_converted[config_name] = output_path
                    print(f"       ✅ Success: {output_path.name}")
                else:
                    print(f"       ❌ Failed")
            
            converted_models[model_name] = model_converted
            
        except Exception as e:
            print(f"     ❌ Error converting {model_name}: {e}")
    
    # Step 2: Performance comparison across configurations
    print(f"\n⚡ Comparing performance across configurations...")
    
    performance_results = {}
    
    for model_name, model_configs in converted_models.items():
        print(f"\n   Testing {model_name}:")
        model_results = {}
        
        for config_name, onnx_path in model_configs.items():
            print(f"     - {config_name} configuration...")
            
            try:
                # Initialize engine
                engine = ONNXInferenceEngine(str(onnx_path))
                
                # Quick benchmark
                results = engine.benchmark(
                    input_shape=(1, 3, 640, 640),
                    num_runs=30,
                    warmup_runs=5
                )
                
                model_results[config_name] = {
                    'mean_time_ms': results['mean_time_ms'],
                    'fps': results['fps'],
                    'model_size_mb': onnx_path.stat().st_size / (1024 * 1024)
                }
                
                print(f"       ⏱️  {results['mean_time_ms']:.2f} ms/frame")
                print(f"       🚀 {results['fps']:.2f} FPS")
                print(f"       💾 {model_results[config_name]['model_size_mb']:.2f} MB")
                
            except Exception as e:
                print(f"       ❌ Error: {e}")
        
        performance_results[model_name] = model_results
    
    # Step 3: Multi-batch size optimization
    print(f"\n📦 Multi-batch size optimization...")
    
    # Use the best performing model for multi-batch testing
    if converted_models:
        test_model_name = list(converted_models.keys())[0]
        test_model_path = model_dir / test_model_name
        
        if test_model_path.exists():
            print(f"   Using {test_model_name} for batch testing...")
            
            try:
                converter = YOLOv8Converter(str(test_model_path))
                
                # Convert with multiple batch sizes
                batch_output_dir = output_dir / "multi_batch"
                batch_models = converter.convert_with_batch_sizes(
                    output_dir=str(batch_output_dir),
                    batch_sizes=[1, 4, 8, 16],
                    input_size=(640, 640)
                )
                
                print(f"   ✅ Created {len(batch_models)} batch-optimized models")
                
                # Test each batch size
                print(f"   Testing batch performance...")
                batch_results = {}
                
                for batch_size, model_path in batch_models:
                    try:
                        engine = ONNXInferenceEngine(str(model_path))
                        
                        results = engine.benchmark(
                            input_shape=(batch_size, 3, 640, 640),
                            num_runs=20,
                            warmup_runs=3
                        )
                        
                        batch_results[batch_size] = {
                            'throughput': results['throughput_batch_per_sec'],
                            'latency_per_sample': results['mean_time_ms'] / batch_size
                        }
                        
                        print(f"     Batch {batch_size}: {batch_results[batch_size]['throughput']:.2f} samples/sec")
                        
                    except Exception as e:
                        print(f"     ❌ Batch {batch_size} error: {e}")
                
                # Find optimal batch size
                if batch_results:
                    optimal_batch = max(batch_results.keys(), 
                                      key=lambda x: batch_results[x]['throughput'])
                    print(f"   🏆 Optimal batch size: {optimal_batch}")
                
            except Exception as e:
                print(f"   ❌ Multi-batch error: {e}")
    
    # Step 4: Generate summary report
    print(f"\n📝 Generating summary report...")
    
    report_content = f"""
# YOLOv8 ONNX Batch Processing and Optimization Report

## Models Processed
"""
    
    for model_name in model_variants:
        if model_name in converted_models:
            report_content += f"- {model_name}: ✅ Converted\n"
        else:
            report_content += f"- {model_name}: ❌ Failed\n"
    
    report_content += f"\n## Performance Comparison\n\n"
    
    for model_name, results in performance_results.items():
        report_content += f"### {model_name}\n\n"
        report_content += "| Configuration | Time (ms) | FPS | Size (MB) |\n"
        report_content += "|---------------|-----------|-----|----------|\n"
        
        for config_name, metrics in results.items():
            report_content += f"| {config_name} | {metrics['mean_time_ms']:.2f} | {metrics['fps']:.2f} | {metrics['model_size_mb']:.2f} |\n"
        
        report_content += "\n"
    
    # Save report
    report_path = output_dir / "batch_processing_report.md"
    with open(report_path, 'w') as f:
        f.write(report_content)
    
    print(f"   Report saved to: {report_path}")
    
    print(f"\n✅ Batch processing and optimization completed!")
    print(f"   Output directory: {output_dir}")
    print(f"   Total models created: {sum(len(configs) for configs in converted_models.values())}")


if __name__ == "__main__":
    main()