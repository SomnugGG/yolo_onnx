"""
Configuration Management Module

This module provides functionality to load and manage configuration settings
for YOLOv8 to ONNX conversion and benchmarking.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging


class Config:
    """
    Configuration manager for YOLOv8 to ONNX project.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path (str, optional): Path to configuration file
        """
        self.logger = self._setup_logger()
        self.config = self._load_default_config()
        
        if config_path:
            self.load_config(config_path)
    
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
    
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration."""
        return {
            'conversion': {
                'input_size': [640, 640],
                'batch_sizes': [1, 4, 8, 16],
                'opset_version': 11,
                'simplify': True,
                'dynamic_axes': False,
                'half_precision': False,
                'formats': ['onnx']
            },
            'inference': {
                'confidence_threshold': 0.5,
                'nms_threshold': 0.45,
                'input_sizes': [[416, 416], [640, 640], [1024, 1024]],
                'providers': ['CPUExecutionProvider', 'CUDAExecutionProvider']
            },
            'benchmark': {
                'num_runs': 100,
                'warmup_runs': 10,
                'batch_sizes': [1, 2, 4, 8, 16, 32],
                'precisions': ['fp32', 'fp16'],
                'optimization_levels': ['basic', 'extended'],
                'collect_memory_stats': True,
                'test_threading': True,
                'thread_counts': [0, 1, 2, 4, 8]
            },
            'visualization': {
                'style': 'seaborn-v0_8',
                'palette': 'husl',
                'figure_size': [12, 8],
                'dpi': 300,
                'formats': ['png', 'pdf']
            },
            'output': {
                'base_dir': 'output',
                'directories': {
                    'models': 'models',
                    'benchmarks': 'benchmarks',
                    'plots': 'plots',
                    'reports': 'reports'
                },
                'naming': {
                    'onnx_model': 'yolov8_{input_size}_batch{batch_size}.onnx',
                    'benchmark_results': 'benchmark_{timestamp}.json',
                    'plots': '{plot_type}_{config}.png'
                }
            },
            'models': {
                'yolov8n': 'yolov8n.pt',
                'yolov8s': 'yolov8s.pt',
                'yolov8m': 'yolov8m.pt',
                'yolov8l': 'yolov8l.pt',
                'yolov8x': 'yolov8x.pt',
                'custom': None
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': None
            }
        }
    
    def load_config(self, config_path: str) -> bool:
        """
        Load configuration from YAML file.
        
        Args:
            config_path (str): Path to configuration file
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            config_path = Path(config_path)
            
            if not config_path.exists():
                self.logger.error(f"Configuration file not found: {config_path}")
                return False
            
            with open(config_path, 'r', encoding='utf-8') as f:
                file_config = yaml.safe_load(f)
            
            # Deep merge with default config
            self.config = self._deep_merge(self.config, file_config)
            
            self.logger.info(f"Configuration loaded from: {config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load configuration: {e}")
            return False
    
    def save_config(self, config_path: str) -> bool:
        """
        Save current configuration to YAML file.
        
        Args:
            config_path (str): Path to save configuration
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            config_path = Path(config_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            
            self.logger.info(f"Configuration saved to: {config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save configuration: {e}")
            return False
    
    def _deep_merge(self, base_dict: Dict, update_dict: Dict) -> Dict:
        """
        Deep merge two dictionaries.
        
        Args:
            base_dict (Dict): Base dictionary
            update_dict (Dict): Dictionary to merge
            
        Returns:
            Dict: Merged dictionary
        """
        result = base_dict.copy()
        
        for key, value in update_dict.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        
        return result
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key (str): Configuration key (e.g., 'conversion.input_size')
            default (Any): Default value if key not found
            
        Returns:
            Any: Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> bool:
        """
        Set configuration value using dot notation.
        
        Args:
            key (str): Configuration key (e.g., 'conversion.input_size')
            value (Any): Value to set
            
        Returns:
            bool: True if successful, False otherwise
        """
        keys = key.split('.')
        config_ref = self.config
        
        try:
            # Navigate to parent of target key
            for k in keys[:-1]:
                if k not in config_ref:
                    config_ref[k] = {}
                config_ref = config_ref[k]
            
            # Set the value
            config_ref[keys[-1]] = value
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to set configuration key '{key}': {e}")
            return False
    
    def get_conversion_config(self) -> Dict:
        """Get conversion-specific configuration."""
        return self.config.get('conversion', {})
    
    def get_inference_config(self) -> Dict:
        """Get inference-specific configuration."""
        return self.config.get('inference', {})
    
    def get_benchmark_config(self) -> Dict:
        """Get benchmark-specific configuration."""
        return self.config.get('benchmark', {})
    
    def get_visualization_config(self) -> Dict:
        """Get visualization-specific configuration."""
        return self.config.get('visualization', {})
    
    def get_output_config(self) -> Dict:
        """Get output-specific configuration."""
        return self.config.get('output', {})
    
    def get_model_path(self, model_name: str) -> Optional[str]:
        """
        Get model path by name.
        
        Args:
            model_name (str): Model name (e.g., 'yolov8n', 'custom')
            
        Returns:
            str: Model path if found, None otherwise
        """
        models_config = self.config.get('models', {})
        return models_config.get(model_name)
    
    def setup_output_directories(self, base_path: str = None) -> Dict[str, Path]:
        """
        Setup output directories based on configuration.
        
        Args:
            base_path (str, optional): Base path override
            
        Returns:
            Dict[str, Path]: Dictionary of directory paths
        """
        output_config = self.get_output_config()
        
        if base_path:
            base_dir = Path(base_path)
        else:
            base_dir = Path(output_config.get('base_dir', 'output'))
        
        directories = output_config.get('directories', {})
        dir_paths = {}
        
        for name, subdir in directories.items():
            dir_path = base_dir / subdir
            dir_path.mkdir(parents=True, exist_ok=True)
            dir_paths[name] = dir_path
        
        return dir_paths
    
    def get_output_filename(
        self, 
        file_type: str, 
        **kwargs
    ) -> str:
        """
        Get output filename based on configuration template.
        
        Args:
            file_type (str): Type of file ('onnx_model', 'benchmark_results', 'plots')
            **kwargs: Template variables
            
        Returns:
            str: Formatted filename
        """
        output_config = self.get_output_config()
        naming_config = output_config.get('naming', {})
        
        template = naming_config.get(file_type, f"{file_type}_{{timestamp}}")
        
        # Add timestamp if not provided
        if 'timestamp' not in kwargs:
            from datetime import datetime
            kwargs['timestamp'] = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        try:
            return template.format(**kwargs)
        except KeyError as e:
            self.logger.warning(f"Missing template variable {e}, using default")
            return f"{file_type}_{kwargs.get('timestamp', 'unknown')}"
    
    def update_from_args(self, args) -> None:
        """
        Update configuration from command line arguments.
        
        Args:
            args: Parsed command line arguments
        """
        # Update common settings
        if hasattr(args, 'batch_size') and args.batch_size:
            self.set('conversion.batch_sizes', [args.batch_size])
        
        if hasattr(args, 'input_size') and args.input_size:
            self.set('conversion.input_size', [args.input_size, args.input_size])
        
        if hasattr(args, 'opset') and args.opset:
            self.set('conversion.opset_version', args.opset)
        
        if hasattr(args, 'conf') and args.conf:
            self.set('inference.confidence_threshold', args.conf)
        
        if hasattr(args, 'nms') and args.nms:
            self.set('inference.nms_threshold', args.nms)
        
        if hasattr(args, 'num_runs') and args.num_runs:
            self.set('benchmark.num_runs', args.num_runs)
    
    def validate_config(self) -> bool:
        """
        Validate configuration settings.
        
        Returns:
            bool: True if configuration is valid, False otherwise
        """
        try:
            # Validate required sections
            required_sections = ['conversion', 'inference', 'benchmark']
            for section in required_sections:
                if section not in self.config:
                    self.logger.error(f"Missing required configuration section: {section}")
                    return False
            
            # Validate conversion settings
            conv_config = self.get_conversion_config()
            if not isinstance(conv_config.get('input_size'), list) or len(conv_config['input_size']) != 2:
                self.logger.error("Invalid input_size in conversion config")
                return False
            
            # Validate thresholds
            inf_config = self.get_inference_config()
            conf_thresh = inf_config.get('confidence_threshold', 0.5)
            nms_thresh = inf_config.get('nms_threshold', 0.45)
            
            if not (0 <= conf_thresh <= 1):
                self.logger.error("confidence_threshold must be between 0 and 1")
                return False
            
            if not (0 <= nms_thresh <= 1):
                self.logger.error("nms_threshold must be between 0 and 1")
                return False
            
            self.logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Configuration validation failed: {e}")
            return False
    
    def print_config(self) -> None:
        """Print current configuration."""
        print("Current Configuration:")
        print(yaml.dump(self.config, default_flow_style=False, indent=2))


# Global configuration instance
_global_config = None

def get_config(config_path: str = None) -> Config:
    """
    Get global configuration instance.
    
    Args:
        config_path (str, optional): Path to configuration file
        
    Returns:
        Config: Configuration instance
    """
    global _global_config
    
    if _global_config is None:
        _global_config = Config(config_path)
    elif config_path:
        _global_config.load_config(config_path)
    
    return _global_config


def load_config_from_env() -> Config:
    """
    Load configuration with environment variable overrides.
    
    Returns:
        Config: Configuration instance
    """
    config_path = os.environ.get('YOLO_ONNX_CONFIG')
    config = get_config(config_path)
    
    # Override with environment variables
    env_mappings = {
        'YOLO_ONNX_INPUT_SIZE': 'conversion.input_size',
        'YOLO_ONNX_BATCH_SIZE': 'conversion.batch_sizes',
        'YOLO_ONNX_OPSET': 'conversion.opset_version',
        'YOLO_ONNX_CONF_THRESH': 'inference.confidence_threshold',
        'YOLO_ONNX_NMS_THRESH': 'inference.nms_threshold',
        'YOLO_ONNX_NUM_RUNS': 'benchmark.num_runs',
        'YOLO_ONNX_OUTPUT_DIR': 'output.base_dir'
    }
    
    for env_var, config_key in env_mappings.items():
        value = os.environ.get(env_var)
        if value:
            try:
                # Try to parse as appropriate type
                if config_key.endswith('_size') or config_key.endswith('_sizes'):
                    value = [int(x) for x in value.split(',')]
                elif config_key.endswith('threshold') or config_key.endswith('_thresh'):
                    value = float(value)
                elif config_key.endswith('runs') or config_key.endswith('version'):
                    value = int(value)
                
                config.set(config_key, value)
            except ValueError:
                config.logger.warning(f"Invalid value for {env_var}: {value}")
    
    return config