"""
Performance Benchmark Suite

This module provides comprehensive performance comparison between 
PyTorch YOLOv8 and ONNX models across different configurations.
"""

import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional
import logging
import psutil
import GPUtil
from concurrent.futures import ThreadPoolExecutor
import warnings

warnings.filterwarnings("ignore")

try:
    import torch
    from ultralytics import YOLO
    import onnxruntime as ort
    from src.onnx_inference import ONNXInferenceEngine
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install required dependencies")
    exit(1)


class PerformanceBenchmark:
    """
    Comprehensive performance benchmark suite for YOLOv8 models.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the benchmark suite.
        
        Args:
            config_path (str, optional): Path to configuration file
        """
        self.logger = self._setup_logger()
        self.results = {}
        self.system_info = self._get_system_info()
        
        # Default benchmark configuration
        self.config = {
            'batch_sizes': [1, 4, 8, 16],
            'input_sizes': [(640, 640), (416, 416), (1024, 1024)],
            'num_runs': 100,
            'warmup_runs': 10,
            'providers': ['CPUExecutionProvider', 'CUDAExecutionProvider'],
            'precisions': ['fp32', 'fp16'],
            'optimization_levels': ['basic', 'extended']
        }
        
        if config_path and Path(config_path).exists():
            self._load_config(config_path)
    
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
    
    def _get_system_info(self) -> Dict:
        """Get system information for benchmark context."""
        info = {
            'cpu': {
                'model': psutil.cpu_count(logical=False),
                'logical_cores': psutil.cpu_count(logical=True),
                'frequency': psutil.cpu_freq().max if psutil.cpu_freq() else 'Unknown',
                'memory_gb': psutil.virtual_memory().total / (1024**3)
            },
            'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            'torch_version': torch.__version__,
            'onnxruntime_version': ort.__version__
        }
        
        # GPU information
        try:
            gpus = GPUtil.getGPUs()
            info['gpu'] = []
            for gpu in gpus:
                info['gpu'].append({
                    'name': gpu.name,
                    'memory_gb': gpu.memoryTotal / 1024,
                    'driver': gpu.driver
                })
        except:
            info['gpu'] = 'Not available'
        
        return info
    
    def _load_config(self, config_path: str):
        """Load configuration from file."""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.config.update(config)
            self.logger.info(f"Configuration loaded from {config_path}")
        except Exception as e:
            self.logger.warning(f"Could not load config: {e}")
    
    def benchmark_pytorch_model(
        self, 
        model_path: str,
        batch_size: int = 1,
        input_size: Tuple[int, int] = (640, 640),
        num_runs: int = 100,
        warmup_runs: int = 10,
        use_cuda: bool = None
    ) -> Dict:
        """
        Benchmark PyTorch YOLOv8 model.
        
        Args:
            model_path (str): Path to PyTorch model
            batch_size (int): Batch size for inference
            input_size (Tuple[int, int]): Input image size
            num_runs (int): Number of benchmark runs
            warmup_runs (int): Number of warmup runs
            use_cuda (bool): Whether to use CUDA
            
        Returns:
            Dict: Benchmark results
        """
        self.logger.info(f"Benchmarking PyTorch model: {model_path}")
        
        # Load model
        model = YOLO(model_path)
        
        # Determine device
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        
        device = 'cuda' if use_cuda else 'cpu'
        
        if use_cuda and torch.cuda.is_available():
            model.model = model.model.cuda()
        
        # Create dummy input
        dummy_input = torch.randn(batch_size, 3, input_size[0], input_size[1])
        if use_cuda and torch.cuda.is_available():
            dummy_input = dummy_input.cuda()
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model.model(dummy_input)
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Benchmark
        times = []
        memory_usage = []
        
        with torch.no_grad():
            for _ in range(num_runs):
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                
                start_time = time.time()
                _ = model.model(dummy_input)
                
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                end_time = time.time()
                times.append((end_time - start_time) * 1000)  # Convert to ms
                
                if use_cuda and torch.cuda.is_available():
                    memory_usage.append(torch.cuda.max_memory_allocated() / 1024**2)  # MB
        
        # Calculate statistics
        times = np.array(times)
        
        results = {
            'framework': 'pytorch',
            'device': device,
            'batch_size': batch_size,
            'input_size': input_size,
            'mean_time_ms': np.mean(times),
            'std_time_ms': np.std(times),
            'min_time_ms': np.min(times),
            'max_time_ms': np.max(times),
            'median_time_ms': np.median(times),
            'fps': batch_size * 1000 / np.mean(times),
            'throughput': batch_size * 1000 / np.mean(times)
        }
        
        if memory_usage:
            results['memory_usage_mb'] = {
                'mean': np.mean(memory_usage),
                'max': np.max(memory_usage)
            }
        
        return results
    
    def benchmark_onnx_model(
        self,
        model_path: str,
        providers: List[str] = None,
        batch_size: int = 1,
        input_size: Tuple[int, int] = (640, 640),
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict:
        """
        Benchmark ONNX model.
        
        Args:
            model_path (str): Path to ONNX model
            providers (List[str]): ONNX Runtime providers
            batch_size (int): Batch size for inference
            input_size (Tuple[int, int]): Input image size
            num_runs (int): Number of benchmark runs
            warmup_runs (int): Number of warmup runs
            
        Returns:
            Dict: Benchmark results
        """
        self.logger.info(f"Benchmarking ONNX model: {model_path}")
        
        if providers is None:
            providers = ['CPUExecutionProvider']
        
        # Initialize ONNX engine
        engine = ONNXInferenceEngine(model_path, providers=providers)
        
        # Run benchmark
        input_shape = (batch_size, 3, input_size[0], input_size[1])
        results = engine.benchmark(input_shape, num_runs, warmup_runs)
        
        # Add metadata
        results.update({
            'framework': 'onnx',
            'providers': providers,
            'batch_size': batch_size,
            'input_size': input_size
        })
        
        return results
    
    def compare_models(
        self,
        pytorch_model_path: str,
        onnx_model_path: str,
        batch_sizes: List[int] = None,
        input_sizes: List[Tuple[int, int]] = None,
        providers: List[str] = None
    ) -> Dict:
        """
        Compare PyTorch and ONNX models across different configurations.
        
        Args:
            pytorch_model_path (str): Path to PyTorch model
            onnx_model_path (str): Path to ONNX model
            batch_sizes (List[int]): Batch sizes to test
            input_sizes (List[Tuple[int, int]]): Input sizes to test
            providers (List[str]): ONNX providers to test
            
        Returns:
            Dict: Comparison results
        """
        if batch_sizes is None:
            batch_sizes = self.config['batch_sizes']
        if input_sizes is None:
            input_sizes = self.config['input_sizes']
        if providers is None:
            providers = self.config['providers']
        
        comparison_results = {
            'pytorch': {},
            'onnx': {},
            'system_info': self.system_info
        }
        
        # Test different configurations
        for batch_size in batch_sizes:
            for input_size in input_sizes:
                config_key = f"batch_{batch_size}_size_{input_size[0]}x{input_size[1]}"
                
                # PyTorch benchmark
                try:
                    pytorch_results = self.benchmark_pytorch_model(
                        pytorch_model_path,
                        batch_size=batch_size,
                        input_size=input_size,
                        num_runs=self.config['num_runs'],
                        warmup_runs=self.config['warmup_runs']
                    )
                    comparison_results['pytorch'][config_key] = pytorch_results
                except Exception as e:
                    self.logger.error(f"PyTorch benchmark failed for {config_key}: {e}")
                
                # ONNX benchmark with different providers
                for provider_set in [['CPUExecutionProvider'], providers]:
                    provider_key = f"{config_key}_{'_'.join(provider_set)}"
                    
                    try:
                        onnx_results = self.benchmark_onnx_model(
                            onnx_model_path,
                            providers=provider_set,
                            batch_size=batch_size,
                            input_size=input_size,
                            num_runs=self.config['num_runs'],
                            warmup_runs=self.config['warmup_runs']
                        )
                        comparison_results['onnx'][provider_key] = onnx_results
                    except Exception as e:
                        self.logger.error(f"ONNX benchmark failed for {provider_key}: {e}")
        
        return comparison_results
    
    def analyze_results(self, results: Dict) -> pd.DataFrame:
        """
        Analyze benchmark results and create summary DataFrame.
        
        Args:
            results (Dict): Benchmark results
            
        Returns:
            pd.DataFrame: Analysis summary
        """
        analysis_data = []
        
        # Process PyTorch results
        for config, result in results.get('pytorch', {}).items():
            analysis_data.append({
                'Framework': 'PyTorch',
                'Configuration': config,
                'Device': result.get('device', 'unknown'),
                'Provider': 'PyTorch',
                'Batch Size': result.get('batch_size', 0),
                'Input Size': f"{result.get('input_size', [0, 0])[0]}x{result.get('input_size', [0, 0])[1]}",
                'Mean Time (ms)': result.get('mean_time_ms', 0),
                'Std Time (ms)': result.get('std_time_ms', 0),
                'FPS': result.get('fps', 0),
                'Throughput': result.get('throughput', 0)
            })
        
        # Process ONNX results
        for config, result in results.get('onnx', {}).items():
            providers_str = '_'.join(result.get('providers', ['Unknown']))
            analysis_data.append({
                'Framework': 'ONNX',
                'Configuration': config,
                'Device': 'GPU' if 'CUDA' in providers_str else 'CPU',
                'Provider': providers_str,
                'Batch Size': result.get('batch_size', 0),
                'Input Size': f"{result.get('input_size', [0, 0])[0]}x{result.get('input_size', [0, 0])[1]}",
                'Mean Time (ms)': result.get('mean_time_ms', 0),
                'Std Time (ms)': result.get('std_time_ms', 0),
                'FPS': result.get('fps', 0),
                'Throughput': result.get('throughput', 0)
            })
        
        df = pd.DataFrame(analysis_data)
        return df
    
    def generate_performance_plots(
        self, 
        results: Dict, 
        output_dir: str = "benchmark_plots"
    ):
        """
        Generate performance visualization plots.
        
        Args:
            results (Dict): Benchmark results
            output_dir (str): Output directory for plots
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        df = self.analyze_results(results)
        
        if df.empty:
            self.logger.warning("No data to plot")
            return
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # 1. FPS comparison by batch size
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(data=df, x='Batch Size', y='FPS', hue='Framework', ax=ax)
        ax.set_title('FPS Comparison by Batch Size')
        ax.set_ylabel('Frames Per Second (FPS)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'fps_by_batch_size.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Latency comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.boxplot(data=df, x='Input Size', y='Mean Time (ms)', hue='Framework', ax=ax)
        ax.set_title('Inference Latency by Input Size')
        ax.set_ylabel('Mean Inference Time (ms)')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / 'latency_by_input_size.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Throughput comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.scatterplot(data=df, x='Batch Size', y='Throughput', 
                       hue='Framework', style='Input Size', s=100, ax=ax)
        ax.set_title('Throughput vs Batch Size')
        ax.set_ylabel('Throughput (samples/sec)')
        ax.set_xlabel('Batch Size')
        plt.tight_layout()
        plt.savefig(output_dir / 'throughput_vs_batch_size.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Performance efficiency heatmap
        pivot_df = df.pivot_table(
            values='FPS', 
            index=['Framework', 'Provider'], 
            columns='Batch Size', 
            aggfunc='mean'
        )
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(pivot_df, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax)
        ax.set_title('Performance Heatmap (FPS)')
        plt.tight_layout()
        plt.savefig(output_dir / 'performance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Performance plots saved to {output_dir}")
    
    def generate_report(
        self, 
        results: Dict, 
        output_path: str = "benchmark_report.html"
    ):
        """
        Generate comprehensive HTML benchmark report.
        
        Args:
            results (Dict): Benchmark results
            output_path (str): Output path for HTML report
        """
        df = self.analyze_results(results)
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>YOLOv8 Performance Benchmark Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1, h2 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .summary {{ background-color: #f9f9f9; padding: 20px; margin: 20px 0; }}
                .highlight {{ background-color: #fffacd; }}
            </style>
        </head>
        <body>
            <h1>YOLOv8 Performance Benchmark Report</h1>
            
            <div class="summary">
                <h2>System Information</h2>
                <p><strong>CPU:</strong> {self.system_info['cpu']['logical_cores']} cores, 
                   {self.system_info['cpu']['memory_gb']:.1f} GB RAM</p>
                <p><strong>Python:</strong> {self.system_info['python_version']}</p>
                <p><strong>PyTorch:</strong> {self.system_info['torch_version']}</p>
                <p><strong>ONNX Runtime:</strong> {self.system_info['onnxruntime_version']}</p>
                <p><strong>GPU:</strong> {self.system_info.get('gpu', 'Not available')}</p>
            </div>
            
            <h2>Performance Summary</h2>
            {df.to_html(classes='summary', table_id='results_table')}
            
            <div class="summary">
                <h2>Key Findings</h2>
                <ul>
        """
        
        if not df.empty:
            # Calculate some key insights
            pytorch_mean_fps = df[df['Framework'] == 'PyTorch']['FPS'].mean()
            onnx_mean_fps = df[df['Framework'] == 'ONNX']['FPS'].mean()
            
            if pytorch_mean_fps > 0 and onnx_mean_fps > 0:
                speedup = onnx_mean_fps / pytorch_mean_fps
                html_content += f"<li>ONNX models achieve {speedup:.2f}x average speedup over PyTorch</li>"
            
            best_config = df.loc[df['FPS'].idxmax()]
            html_content += f"<li>Best performing configuration: {best_config['Framework']} with {best_config['FPS']:.1f} FPS</li>"
        
        html_content += """
                </ul>
            </div>
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        self.logger.info(f"Benchmark report saved to {output_path}")
    
    def save_results(self, results: Dict, output_path: str):
        """Save benchmark results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        self.logger.info(f"Results saved to {output_path}")


def main():
    """Main function for command line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Performance benchmark for YOLOv8 models")
    parser.add_argument("--pytorch-model", "-p", required=True,
                       help="Path to PyTorch YOLOv8 model")
    parser.add_argument("--onnx-model", "-o", required=True,
                       help="Path to ONNX model")
    parser.add_argument("--output-dir", "-d", default="benchmark_results",
                       help="Output directory for results")
    parser.add_argument("--config", "-c",
                       help="Path to configuration file")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8],
                       help="Batch sizes to test")
    parser.add_argument("--input-sizes", nargs="+", default=["640x640", "416x416"],
                       help="Input sizes to test (format: HxW)")
    parser.add_argument("--num-runs", type=int, default=100,
                       help="Number of benchmark runs")
    
    args = parser.parse_args()
    
    # Parse input sizes
    input_sizes = []
    for size_str in args.input_sizes:
        h, w = map(int, size_str.split('x'))
        input_sizes.append((h, w))
    
    try:
        # Initialize benchmark
        benchmark = PerformanceBenchmark(args.config)
        benchmark.config['batch_sizes'] = args.batch_sizes
        benchmark.config['input_sizes'] = input_sizes
        benchmark.config['num_runs'] = args.num_runs
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run comparison
        results = benchmark.compare_models(
            args.pytorch_model,
            args.onnx_model,
            batch_sizes=args.batch_sizes,
            input_sizes=input_sizes
        )
        
        # Save results
        benchmark.save_results(results, output_dir / "benchmark_results.json")
        
        # Generate plots
        benchmark.generate_performance_plots(results, output_dir / "plots")
        
        # Generate report
        benchmark.generate_report(results, output_dir / "benchmark_report.html")
        
        print(f"\nBenchmark completed! Results saved to {output_dir}")
        
        # Print quick summary
        df = benchmark.analyze_results(results)
        if not df.empty:
            print("\nQuick Summary:")
            print(df.groupby(['Framework', 'Device'])['FPS'].agg(['mean', 'max']).round(2))
        
    except Exception as e:
        print(f"Benchmark failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()