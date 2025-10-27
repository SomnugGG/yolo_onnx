#!/usr/bin/env python3
"""
YOLOv8 to ONNX Quick Start Script

This script provides a quick way to convert YOLOv8 models to ONNX
and run basic performance tests.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.yolo_to_onnx import YOLOv8Converter
from src.onnx_inference import ONNXInferenceEngine
from src.performance_benchmark import PerformanceBenchmark


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 to ONNX Quick Start")
    parser.add_argument("--model", "-m", required=True, help="YOLOv8 model path")
    parser.add_argument("--output", "-o", help="Output ONNX model path")
    parser.add_argument("--benchmark", "-b", action="store_true", help="Run benchmark")
    parser.add_argument("--input-size", "-s", type=int, default=640, help="Input size")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    
    args = parser.parse_args()
    
    # Set default output path if not provided
    if not args.output:
        model_path = Path(args.model)
        args.output = str(model_path.with_suffix('.onnx'))
    
    print(f"🚀 YOLOv8 to ONNX Converter")
    print(f"   Input model: {args.model}")
    print(f"   Output model: {args.output}")
    print(f"   Input size: {args.input_size}x{args.input_size}")
    print(f"   Batch size: {args.batch_size}")
    
    try:
        # Step 1: Convert to ONNX
        print(f"\n🔄 Converting to ONNX...")
        converter = YOLOv8Converter(args.model)
        
        success = converter.convert_to_onnx(
            output_path=args.output,
            input_shape=(args.batch_size, 3, args.input_size, args.input_size),
            simplify=True
        )
        
        if not success:
            print("❌ Conversion failed!")
            return 1
        
        print("✅ Conversion successful!")
        
        # Step 2: Test inference
        print(f"\n🧪 Testing ONNX inference...")
        engine = ONNXInferenceEngine(args.output)
        
        # Quick benchmark
        results = engine.benchmark(
            input_shape=(args.batch_size, 3, args.input_size, args.input_size),
            num_runs=30,
            warmup_runs=5
        )
        
        print(f"   ⏱️  Average time: {results['mean_time_ms']:.2f} ms")
        print(f"   🚀 FPS: {results['fps']:.2f}")
        
        # Step 3: Optional benchmark
        if args.benchmark:
            print(f"\n⚡ Running comprehensive benchmark...")
            benchmark = PerformanceBenchmark()
            
            comparison_results = benchmark.compare_models(
                pytorch_model_path=args.model,
                onnx_model_path=args.output,
                batch_sizes=[args.batch_size],
                input_sizes=[(args.input_size, args.input_size)]
            )
            
            # Generate quick report
            output_dir = Path("quick_benchmark_results")
            output_dir.mkdir(exist_ok=True)
            
            benchmark.save_results(comparison_results, str(output_dir / "results.json"))
            benchmark.generate_report(comparison_results, str(output_dir / "report.html"))
            
            print(f"   📊 Benchmark completed!")
            print(f"   📝 Report saved to: {output_dir / 'report.html'}")
        
        print(f"\n✅ All done! ONNX model ready at: {args.output}")
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())