# API 參考文件

本文件提供 YOLOv8 to ONNX 專案的詳細 API 參考。

## 目錄

- [YOLOv8Converter](#yolov8converter)
- [ONNXInferenceEngine](#onnxinferenceengine)
- [PerformanceBenchmark](#performancebenchmark)
- [Config](#config)

## YOLOv8Converter

YOLOv8 模型轉換為 ONNX 格式的主要類別。

### 類別初始化

```python
YOLOv8Converter(model_path: str)
```

**參數:**
- `model_path` (str): YOLOv8 模型檔案路徑 (.pt 檔案)

**範例:**
```python
from src.yolo_to_onnx import YOLOv8Converter

converter = YOLOv8Converter("yolov8n.pt")
```

### convert_to_onnx()

將 YOLOv8 模型轉換為 ONNX 格式。

```python
convert_to_onnx(
    output_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
    opset_version: int = 11,
    simplify: bool = True,
    dynamic_axes: bool = False,
    half_precision: bool = False
) -> bool
```

**參數:**
- `output_path` (str): ONNX 模型輸出路徑
- `input_shape` (Tuple): 輸入張量形狀 (batch, channels, height, width)
- `opset_version` (int): ONNX opset 版本
- `simplify` (bool): 是否簡化 ONNX 模型
- `dynamic_axes` (bool): 是否使用動態輸入形狀
- `half_precision` (bool): 是否使用半精度 (FP16)

**回傳值:**
- `bool`: 轉換成功返回 True，失敗返回 False

**範例:**
```python
success = converter.convert_to_onnx(
    output_path="yolov8n.onnx",
    input_shape=(1, 3, 640, 640),
    opset_version=11,
    simplify=True,
    half_precision=False
)
```

### convert_with_batch_sizes()

轉換多個不同批次大小的模型，用於效能測試。

```python
convert_with_batch_sizes(
    output_dir: str,
    batch_sizes: list = [1, 4, 8, 16],
    input_size: Tuple[int, int] = (640, 640)
) -> List[Tuple[int, Path]]
```

**參數:**
- `output_dir` (str): 輸出目錄
- `batch_sizes` (list): 要轉換的批次大小列表
- `input_size` (Tuple): 輸入圖像尺寸 (height, width)

**回傳值:**
- `List[Tuple[int, Path]]`: 成功轉換的 (批次大小, 模型路徑) 列表

## ONNXInferenceEngine

ONNX 模型推理引擎，提供高效能推理功能。

### 類別初始化

```python
ONNXInferenceEngine(
    model_path: str, 
    providers: Optional[List[str]] = None,
    session_options: Optional[ort.SessionOptions] = None
)
```

**參數:**
- `model_path` (str): ONNX 模型檔案路徑
- `providers` (List[str], optional): ONNX Runtime 執行提供者
- `session_options` (ort.SessionOptions, optional): 會話配置選項

**範例:**
```python
from src.onnx_inference import ONNXInferenceEngine

# 使用預設設定
engine = ONNXInferenceEngine("yolov8n.onnx")

# 指定執行提供者
engine = ONNXInferenceEngine(
    "yolov8n.onnx",
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
```

### predict()

對單張圖像進行端到端預測。

```python
predict(
    image: Union[str, np.ndarray],
    conf_threshold: float = 0.5,
    nms_threshold: float = 0.45
) -> Tuple[List[dict], float]
```

**參數:**
- `image` (Union[str, np.ndarray]): 輸入圖像路徑或陣列
- `conf_threshold` (float): 信心閾值
- `nms_threshold` (float): NMS 閾值

**回傳值:**
- `Tuple[List[dict], float]`: (檢測結果列表, 推理時間)

**檢測結果格式:**
```python
{
    'bbox': [x1, y1, x2, y2],    # 邊界框座標
    'confidence': 0.85,          # 信心度
    'class_id': 0                # 類別 ID
}
```

**範例:**
```python
results, inference_time = engine.predict(
    image="test_image.jpg",
    conf_threshold=0.5,
    nms_threshold=0.45
)

print(f"推理時間: {inference_time:.4f}s")
print(f"檢測到 {len(results)} 個物件")

for result in results:
    bbox = result['bbox']
    conf = result['confidence']
    class_id = result['class_id']
    print(f"類別 {class_id}: 信心度 {conf:.3f}, 邊界框 {bbox}")
```

### batch_predict()

批次預測多張圖像。

```python
batch_predict(
    images: List[Union[str, np.ndarray]],
    conf_threshold: float = 0.5,
    nms_threshold: float = 0.45
) -> Tuple[List[List[dict]], float]
```

**參數:**
- `images` (List): 輸入圖像列表
- `conf_threshold` (float): 信心閾值  
- `nms_threshold` (float): NMS 閾值

**回傳值:**
- `Tuple[List[List[dict]], float]`: (每張圖像的檢測結果列表, 總時間)

### benchmark()

效能基準測試。

```python
benchmark(
    input_shape: Tuple[int, int, int, int],
    num_runs: int = 100,
    warmup_runs: int = 10
) -> dict
```

**參數:**
- `input_shape` (Tuple): 輸入張量形狀
- `num_runs` (int): 基準測試次數
- `warmup_runs` (int): 預熱次數

**回傳值:**
- `dict`: 基準測試結果

**結果格式:**
```python
{
    'mean_time_ms': 15.2,        # 平均推理時間(毫秒)
    'std_time_ms': 0.8,          # 標準差
    'min_time_ms': 14.1,         # 最小時間
    'max_time_ms': 18.3,         # 最大時間
    'median_time_ms': 15.0,      # 中位數時間
    'fps': 65.8,                 # 每秒幀數
    'throughput_batch_per_sec': 65.8  # 吞吐量
}
```

## PerformanceBenchmark

綜合效能基準測試套件。

### 類別初始化

```python
PerformanceBenchmark(config_path: Optional[str] = None)
```

**參數:**
- `config_path` (str, optional): 配置檔案路徑

### compare_models()

比較 PyTorch 和 ONNX 模型效能。

```python
compare_models(
    pytorch_model_path: str,
    onnx_model_path: str,
    batch_sizes: List[int] = None,
    input_sizes: List[Tuple[int, int]] = None,
    providers: List[str] = None
) -> Dict
```

**參數:**
- `pytorch_model_path` (str): PyTorch 模型路徑
- `onnx_model_path` (str): ONNX 模型路徑
- `batch_sizes` (List[int]): 測試的批次大小
- `input_sizes` (List[Tuple]): 測試的輸入尺寸
- `providers` (List[str]): ONNX 執行提供者

**回傳值:**
- `Dict`: 比較結果

**範例:**
```python
from src.performance_benchmark import PerformanceBenchmark

benchmark = PerformanceBenchmark()
results = benchmark.compare_models(
    pytorch_model_path="yolov8n.pt",
    onnx_model_path="yolov8n.onnx",
    batch_sizes=[1, 4, 8],
    input_sizes=[(640, 640), (416, 416)]
)
```

### generate_performance_plots()

生成效能視覺化圖表。

```python
generate_performance_plots(
    results: Dict, 
    output_dir: str = "benchmark_plots"
) -> None
```

**參數:**
- `results` (Dict): 基準測試結果
- `output_dir` (str): 圖表輸出目錄

### generate_report()

生成 HTML 基準測試報告。

```python
generate_report(
    results: Dict, 
    output_path: str = "benchmark_report.html"
) -> None
```

**參數:**
- `results` (Dict): 基準測試結果  
- `output_path` (str): 報告輸出路徑

## Config

配置管理類別。

### 類別初始化

```python
Config(config_path: Optional[str] = None)
```

**參數:**
- `config_path` (str, optional): 配置檔案路徑

### get()

使用點符號獲取配置值。

```python
get(key: str, default: Any = None) -> Any
```

**參數:**
- `key` (str): 配置鍵值 (例如: 'conversion.input_size')
- `default` (Any): 預設值

**範例:**
```python
from src.config import get_config

config = get_config("config.yaml")
input_size = config.get('conversion.input_size', [640, 640])
batch_sizes = config.get('conversion.batch_sizes', [1, 4, 8])
```

### set()

使用點符號設定配置值。

```python
set(key: str, value: Any) -> bool
```

**參數:**
- `key` (str): 配置鍵值
- `value` (Any): 要設定的值

**回傳值:**
- `bool`: 設定成功返回 True

### 配置結構

```yaml
conversion:
  input_size: [640, 640]
  batch_sizes: [1, 4, 8, 16]
  opset_version: 11
  simplify: true
  half_precision: false

inference:
  confidence_threshold: 0.5
  nms_threshold: 0.45
  providers: ["CPUExecutionProvider", "CUDAExecutionProvider"]

benchmark:
  num_runs: 100
  warmup_runs: 10
  collect_memory_stats: true
```

## 使用模式

### 基本轉換流程

```python
# 1. 初始化轉換器
converter = YOLOv8Converter("yolov8n.pt")

# 2. 轉換為 ONNX
success = converter.convert_to_onnx("yolov8n.onnx")

# 3. 初始化推理引擎
engine = ONNXInferenceEngine("yolov8n.onnx")

# 4. 進行推理
results, time = engine.predict("image.jpg")
```

### 效能比較流程

```python
# 1. 初始化基準測試
benchmark = PerformanceBenchmark()

# 2. 執行比較
results = benchmark.compare_models(
    pytorch_model_path="yolov8n.pt",
    onnx_model_path="yolov8n.onnx"
)

# 3. 生成報告
benchmark.generate_report(results, "report.html")
benchmark.generate_performance_plots(results, "plots/")
```

## 錯誤處理

所有主要方法都包含適當的錯誤處理：

```python
try:
    converter = YOLOv8Converter("model.pt")
    success = converter.convert_to_onnx("model.onnx")
    if not success:
        print("轉換失敗")
except FileNotFoundError:
    print("模型檔案不存在")
except Exception as e:
    print(f"轉換錯誤: {e}")
```

## 效能調優建議

### ONNX Runtime 提供者選擇

```python
# CPU 優化
providers = ['CPUExecutionProvider']

# GPU 優化 (需要 CUDA)
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

# TensorRT 優化 (需要 TensorRT)
providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

### 會話選項優化

```python
import onnxruntime as ort

session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session_options.intra_op_num_threads = 4  # CPU 執行緒數
session_options.inter_op_num_threads = 4

engine = ONNXInferenceEngine("model.onnx", session_options=session_options)
```