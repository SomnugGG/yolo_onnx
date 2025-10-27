#!/usr/bin/env python3
"""
Example: Advanced Performance Benchmark

This example demonstrates comprehensive performance benchmarking
between PyTorch and ONNX models with various configurations.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pathlib import Path
from src.yolo_to_onnx import YOLOv8Converter
from src.performance_benchmark import PerformanceBenchmark
from src.config import get_config


def main():
    """Advanced benchmarking example."""
    print("=" * 60)
    print("YOLOv8 Performance Benchmark - Advanced Example")
    print("=" * 60)
    
    # Load configuration
    config = get_config()
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    model_dir = base_dir / "models"
    output_dir = base_dir / "output" / "benchmark_example"
    
    # Create directories
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Model paths
    pytorch_model = model_dir / "yolov8n.pt"
    onnx_model = output_dir / "yolov8n_benchmark.onnx"
    
    print(f"PyTorch model: {pytorch_model}")
    print(f"ONNX model: {onnx_model}")
    
    # Step 1: Ensure models exist
    if not pytorch_model.exists():
        print("\n📥 Downloading YOLOv8n model...")
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            import shutil
            shutil.move("yolov8n.pt", pytorch_model)
            print("✅ Model downloaded!")
        except Exception as e:
            print(f"❌ Failed to download model: {e}")
            return
    
    # Step 2: Convert to ONNX if needed
    if not onnx_model.exists():
        print(f"\n🔄 Converting to ONNX...")
        try:
            converter = YOLOv8Converter(str(pytorch_model))
            success = converter.convert_to_onnx(
                output_path=str(onnx_model),
                input_shape=(1, 3, 640, 640),
                opset_version=11,
                simplify=True
            )
            
            if not success:
                print("❌ Conversion failed!")
                return
                
        except Exception as e:
            print(f"❌ Conversion error: {e}")
            return
    
    # Step 3: Run comprehensive benchmark
    print(f"\n⚡ Running comprehensive benchmark...")
    try:
        # Initialize benchmark suite
        benchmark = PerformanceBenchmark()
        
        # Configure benchmark parameters
        batch_sizes = [1, 4, 8]
        input_sizes = [(640, 640), (416, 416)]
        
        print(f"   Batch sizes: {batch_sizes}")
        print(f"   Input sizes: {input_sizes}")
        print(f"   Number of runs: {benchmark.config['num_runs']}")
        
        # Run comparison
        results = benchmark.compare_models(
            pytorch_model_path=str(pytorch_model),
            onnx_model_path=str(onnx_model),
            batch_sizes=batch_sizes,
            input_sizes=input_sizes
        )
        
        print("✅ Benchmark completed!")
        
        # Step 4: Analyze results
        print(f"\n📊 Analyzing results...")
        df = benchmark.analyze_results(results)
        
        if not df.empty:
            print("\nPerformance Summary:")
            print(df[['Framework', 'Device', 'Batch Size', 'Input Size', 'Mean Time (ms)', 'FPS']].to_string(index=False))
            
            # Calculate speedup
            pytorch_fps = df[df['Framework'] == 'PyTorch']['FPS'].mean()
            onnx_fps = df[df['Framework'] == 'ONNX']['FPS'].mean()
            
            if pytorch_fps > 0 and onnx_fps > 0:
                speedup = onnx_fps / pytorch_fps
                print(f"\n🚀 Average ONNX speedup: {speedup:.2f}x")
            
            # Find best configuration
            best_config = df.loc[df['FPS'].idxmax()]
            print(f"\n🏆 Best performing configuration:")
            print(f"   Framework: {best_config['Framework']}")
            print(f"   Device: {best_config['Device']}")
            print(f"   Batch Size: {best_config['Batch Size']}")
            print(f"   Input Size: {best_config['Input Size']}")
            print(f"   FPS: {best_config['FPS']:.2f}")
        
        # Step 5: Generate visualizations
        print(f"\n📈 Generating performance plots...")
        plot_dir = output_dir / "plots"
        benchmark.generate_performance_plots(results, str(plot_dir))
        print(f"   Plots saved to: {plot_dir}")
        
        # Step 6: Generate report
        print(f"\n📝 Generating benchmark report...")
        report_path = output_dir / "benchmark_report.html"
        benchmark.generate_report(results, str(report_path))
        print(f"   Report saved to: {report_path}")
        
        # Step 7: Save raw results
        results_path = output_dir / "benchmark_results.json"
        benchmark.save_results(results, str(results_path))
        print(f"   Raw results saved to: {results_path}")
        
    except Exception as e:
        print(f"❌ Benchmark error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n✅ Advanced benchmark completed successfully!")
    print(f"   Results directory: {output_dir}")
    print(f"   Open {output_dir / 'benchmark_report.html'} to view the detailed report")


if __name__ == "__main__":
    main()