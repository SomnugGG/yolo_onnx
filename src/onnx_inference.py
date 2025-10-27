"""
ONNX Inference Engine

This module provides functionality to load and run inference on ONNX models
with optimizations for better performance.
"""

import os
import time
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Union, Optional
import logging

try:
    import onnxruntime as ort
    import torch
    import torchvision.transforms as transforms
except ImportError as e:
    print(f"Missing required packages: {e}")
    print("Please install: pip install onnxruntime opencv-python torch torchvision")
    exit(1)


class ONNXInferenceEngine:
    """
    ONNX model inference engine with preprocessing and postprocessing.
    """
    
    def __init__(
        self, 
        model_path: str, 
        providers: Optional[List[str]] = None,
        session_options: Optional[ort.SessionOptions] = None
    ):
        """
        Initialize ONNX inference engine.
        
        Args:
            model_path (str): Path to ONNX model
            providers (List[str], optional): ONNX Runtime execution providers
            session_options (ort.SessionOptions, optional): Session configuration
        """
        self.model_path = Path(model_path)
        self.logger = self._setup_logger()
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Set default providers
        if providers is None:
            providers = self._get_available_providers()
        
        # Set default session options
        if session_options is None:
            session_options = self._create_session_options()
        
        try:
            self.session = ort.InferenceSession(
                str(self.model_path), 
                providers=providers,
                sess_options=session_options
            )
            self.logger.info(f"Model loaded successfully: {model_path}")
            self.logger.info(f"Using providers: {self.session.get_providers()}")
            
            # Get model input/output info
            self.input_details = self.session.get_inputs()
            self.output_details = self.session.get_outputs()
            
            self.input_name = self.input_details[0].name
            self.input_shape = self.input_details[0].shape
            self.output_names = [output.name for output in self.output_details]
            
            self.logger.info(f"Input shape: {self.input_shape}")
            self.logger.info(f"Output names: {self.output_names}")
            
        except Exception as e:
            self.logger.error(f"Failed to load ONNX model: {e}")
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
    
    def _get_available_providers(self) -> List[str]:
        """Get available ONNX Runtime execution providers."""
        available_providers = ort.get_available_providers()
        
        # Prefer GPU providers if available
        preferred_order = [
            'CUDAExecutionProvider',
            'TensorrtExecutionProvider', 
            'OpenVINOExecutionProvider',
            'CPUExecutionProvider'
        ]
        
        providers = []
        for provider in preferred_order:
            if provider in available_providers:
                providers.append(provider)
        
        if not providers:
            providers = ['CPUExecutionProvider']
        
        self.logger.info(f"Available providers: {available_providers}")
        return providers
    
    def _create_session_options(self) -> ort.SessionOptions:
        """Create optimized session options."""
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 0  # Use all available threads
        session_options.inter_op_num_threads = 0  # Use all available threads
        return session_options
    
    def preprocess_image(
        self, 
        image: Union[str, np.ndarray], 
        target_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float]]:
        """
        Preprocess image for YOLO inference.
        
        Args:
            image (Union[str, np.ndarray]): Input image path or array
            target_size (Tuple[int, int], optional): Target size (height, width)
            
        Returns:
            Tuple[np.ndarray, Tuple[int, int], Tuple[float, float]]: 
                Preprocessed image, original size, scale factors
        """
        # Load image if path is provided
        if isinstance(image, str):
            if not Path(image).exists():
                raise FileNotFoundError(f"Image file not found: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"Could not load image: {image}")
        else:
            img = image.copy()
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_size = img.shape[:2]  # (height, width)
        
        # Get target size from model input shape if not provided
        if target_size is None:
            target_size = (self.input_shape[2], self.input_shape[3])  # (height, width)
        
        # Resize with padding to maintain aspect ratio
        img_resized, scale_factors = self._resize_with_padding(img, target_size)
        
        # Normalize to [0, 1] and convert to CHW format
        img_normalized = img_resized.astype(np.float32) / 255.0
        img_transposed = np.transpose(img_normalized, (2, 0, 1))  # HWC to CHW
        
        # Add batch dimension
        img_batch = np.expand_dims(img_transposed, axis=0)
        
        return img_batch, original_size, scale_factors
    
    def _resize_with_padding(
        self, 
        image: np.ndarray, 
        target_size: Tuple[int, int]
    ) -> Tuple[np.ndarray, Tuple[float, float]]:
        """
        Resize image with padding to maintain aspect ratio.
        
        Args:
            image (np.ndarray): Input image
            target_size (Tuple[int, int]): Target size (height, width)
            
        Returns:
            Tuple[np.ndarray, Tuple[float, float]]: Resized image and scale factors
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate scale factor
        scale = min(target_h / h, target_w / w)
        
        # Calculate new dimensions
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create padded image
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)  # Gray padding
        
        # Calculate padding offsets
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        
        # Place resized image in center
        padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        
        scale_factors = (scale, scale)
        return padded, scale_factors
    
    def inference(self, input_data: np.ndarray) -> List[np.ndarray]:
        """
        Run inference on preprocessed input data.
        
        Args:
            input_data (np.ndarray): Preprocessed input tensor
            
        Returns:
            List[np.ndarray]: Model outputs
        """
        try:
            start_time = time.time()
            
            outputs = self.session.run(
                self.output_names,
                {self.input_name: input_data}
            )
            
            inference_time = time.time() - start_time
            self.logger.debug(f"Inference time: {inference_time:.4f}s")
            
            return outputs
            
        except Exception as e:
            self.logger.error(f"Inference failed: {e}")
            raise
    
    def postprocess_outputs(
        self,
        outputs: List[np.ndarray],
        original_size: Tuple[int, int],
        scale_factors: Tuple[float, float],
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.45
    ) -> List[dict]:
        """
        Postprocess model outputs to get detection results.
        
        Args:
            outputs (List[np.ndarray]): Model outputs
            original_size (Tuple[int, int]): Original image size (height, width)
            scale_factors (Tuple[float, float]): Scale factors used in preprocessing
            conf_threshold (float): Confidence threshold
            nms_threshold (float): NMS threshold
            
        Returns:
            List[dict]: Detection results with boxes, scores, and classes
        """
        # Assuming YOLOv8 output format: [batch_size, num_detections, 4 + num_classes]
        detections = outputs[0][0]  # Remove batch dimension
        
        # Extract boxes, scores, and class predictions
        boxes = detections[:, :4]  # x1, y1, x2, y2
        scores = detections[:, 4:]  # class scores
        
        # Get best class for each detection
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # Filter by confidence threshold
        valid_detections = confidences > conf_threshold
        boxes = boxes[valid_detections]
        confidences = confidences[valid_detections]
        class_ids = class_ids[valid_detections]
        
        if len(boxes) == 0:
            return []
        
        # Convert boxes to original image coordinates
        scale_x, scale_y = scale_factors
        original_h, original_w = original_size
        
        # Scale boxes back to original size
        boxes[:, [0, 2]] = boxes[:, [0, 2]] / scale_x  # x coordinates
        boxes[:, [1, 3]] = boxes[:, [1, 3]] / scale_y  # y coordinates
        
        # Clip boxes to image boundaries
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_h)
        
        # Apply NMS
        indices = self._nms(boxes, confidences, nms_threshold)
        
        # Format results
        results = []
        for i in indices:
            result = {
                'bbox': boxes[i].tolist(),  # [x1, y1, x2, y2]
                'confidence': float(confidences[i]),
                'class_id': int(class_ids[i])
            }
            results.append(result)
        
        return results
    
    def _nms(
        self, 
        boxes: np.ndarray, 
        scores: np.ndarray, 
        threshold: float
    ) -> List[int]:
        """
        Apply Non-Maximum Suppression.
        
        Args:
            boxes (np.ndarray): Bounding boxes
            scores (np.ndarray): Confidence scores
            threshold (float): NMS threshold
            
        Returns:
            List[int]: Indices of kept boxes
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def predict(
        self,
        image: Union[str, np.ndarray],
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.45
    ) -> Tuple[List[dict], float]:
        """
        End-to-end prediction on single image.
        
        Args:
            image (Union[str, np.ndarray]): Input image
            conf_threshold (float): Confidence threshold
            nms_threshold (float): NMS threshold
            
        Returns:
            Tuple[List[dict], float]: Detection results and inference time
        """
        start_time = time.time()
        
        # Preprocess
        input_data, original_size, scale_factors = self.preprocess_image(image)
        
        # Inference
        outputs = self.inference(input_data)
        
        # Postprocess
        results = self.postprocess_outputs(
            outputs, original_size, scale_factors, conf_threshold, nms_threshold
        )
        
        total_time = time.time() - start_time
        
        return results, total_time
    
    def batch_predict(
        self,
        images: List[Union[str, np.ndarray]],
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.45
    ) -> Tuple[List[List[dict]], float]:
        """
        Batch prediction on multiple images.
        
        Args:
            images (List[Union[str, np.ndarray]]): List of input images
            conf_threshold (float): Confidence threshold
            nms_threshold (float): NMS threshold
            
        Returns:
            Tuple[List[List[dict]], float]: List of detection results and total time
        """
        start_time = time.time()
        
        all_results = []
        for image in images:
            results, _ = self.predict(image, conf_threshold, nms_threshold)
            all_results.append(results)
        
        total_time = time.time() - start_time
        
        return all_results, total_time
    
    def benchmark(
        self, 
        input_shape: Tuple[int, int, int, int],
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> dict:
        """
        Benchmark model inference performance.
        
        Args:
            input_shape (Tuple[int, int, int, int]): Input tensor shape
            num_runs (int): Number of benchmark runs
            warmup_runs (int): Number of warmup runs
            
        Returns:
            dict: Benchmark results
        """
        self.logger.info(f"Benchmarking model with {num_runs} runs...")
        
        # Create dummy input
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        
        # Warmup runs
        for _ in range(warmup_runs):
            self.inference(dummy_input)
        
        # Benchmark runs
        times = []
        for _ in range(num_runs):
            start_time = time.time()
            self.inference(dummy_input)
            times.append(time.time() - start_time)
        
        # Calculate statistics
        times = np.array(times) * 1000  # Convert to milliseconds
        
        results = {
            'mean_time_ms': np.mean(times),
            'std_time_ms': np.std(times),
            'min_time_ms': np.min(times),
            'max_time_ms': np.max(times),
            'median_time_ms': np.median(times),
            'fps': 1000 / np.mean(times),
            'throughput_batch_per_sec': input_shape[0] * 1000 / np.mean(times)
        }
        
        return results


def main():
    """Main function for command line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="ONNX model inference")
    parser.add_argument("--model", "-m", required=True,
                       help="Path to ONNX model")
    parser.add_argument("--image", "-i", required=True,
                       help="Path to input image")
    parser.add_argument("--output", "-o", 
                       help="Path to save output image with detections")
    parser.add_argument("--conf", default=0.5, type=float,
                       help="Confidence threshold (default: 0.5)")
    parser.add_argument("--nms", default=0.45, type=float,
                       help="NMS threshold (default: 0.45)")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run benchmark test")
    
    args = parser.parse_args()
    
    try:
        # Initialize inference engine
        engine = ONNXInferenceEngine(args.model)
        
        if args.benchmark:
            # Run benchmark
            input_shape = tuple(engine.input_shape)
            results = engine.benchmark(input_shape)
            
            print("\nBenchmark Results:")
            print(f"Mean inference time: {results['mean_time_ms']:.2f} ± {results['std_time_ms']:.2f} ms")
            print(f"FPS: {results['fps']:.2f}")
            print(f"Throughput: {results['throughput_batch_per_sec']:.2f} batch/sec")
        
        # Run inference on image
        results, inference_time = engine.predict(
            args.image, 
            conf_threshold=args.conf,
            nms_threshold=args.nms
        )
        
        print(f"\nInference completed in {inference_time:.4f}s")
        print(f"Found {len(results)} detections")
        
        for i, detection in enumerate(results):
            bbox = detection['bbox']
            conf = detection['confidence']
            class_id = detection['class_id']
            print(f"Detection {i+1}: Class {class_id}, Confidence {conf:.3f}, "
                  f"BBox [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
        
        # Save output image if requested
        if args.output:
            # This would require additional visualization code
            print(f"Output image saving not implemented yet: {args.output}")
            
    except Exception as e:
        print(f"Error: {e}")
        exit(1)


if __name__ == "__main__":
    main()