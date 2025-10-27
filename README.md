# YOLOv8 to ONNX Converter

一個完整的 YOLOv8 模型轉換為 ONNX 格式的工具套件，包含效能測試和基準比較功能。

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-1.12%2B-green.svg)](https://onnx.ai/)

## 🚀 特色功能

- **快速轉換**: 一鍵將 YOLOv8 模型轉換為 ONNX 格式
- **效能優化**: 支援多種優化選項（模型簡化、半精度等）
- **基准測試**: 全面的 PyTorch vs ONNX 效能比較
- **批次處理**: 支援多種批次大小和輸入尺寸的批次轉換
- **詳細報告**: 自動生成效能分析報告和視覺化圖表
- **靈活配置**: 完整的配置檔案支援

## 📦 安裝

### 1. 克隆專案

```bash
git clone https://github.com/yourusername/yolo_onnx.git
cd yolo_onnx
```

### 2. 安裝相依套件

```bash
pip install -r requirements.txt
```

或者使用 conda：

```bash
conda env create -f environment.yml
conda activate yolo-onnx
```

### 3. 驗證安裝

```bash
python -m src.yolo_to_onnx --help
```

## 🎯 快速開始

### 基本轉換

```bash
# 轉換 YOLOv8 模型為 ONNX
python -m src.yolo_to_onnx --model yolov8n.pt --output yolov8n.onnx

# 使用自定義設定
python -m src.yolo_to_onnx \
    --model yolov8n.pt \
    --output yolov8n_optimized.onnx \
    --input-size 640 \
    --batch-size 1 \
    --opset 12 \
    --simplify \
    --half
```

### ONNX 推理

```bash
# 使用 ONNX 模型進行推理
python -m src.onnx_inference \
    --model yolov8n.onnx \
    --image path/to/image.jpg \
    --conf 0.5 \
    --nms 0.45
```

### 效能基準測試

```bash
# 比較 PyTorch 和 ONNX 模型效能
python -m src.performance_benchmark \
    --pytorch-model yolov8n.pt \
    --onnx-model yolov8n.onnx \
    --output-dir benchmark_results \
    --batch-sizes 1 4 8 \
    --input-sizes 640x640 416x416
```

## 📖 使用範例

專案包含多個詳細的使用範例：

### 1. 基本轉換範例

```bash
python examples/basic_conversion.py
```

這個範例展示：
- 下載 YOLOv8 模型
- 基本的 ONNX 轉換
- 推理測試
- 簡單的效能測試

### 2. 進階基準測試範例

```bash
python examples/advanced_benchmark.py
```

這個範例展示：
- 全面的效能比較
- 多種配置測試
- 自動生成視覺化圖表
- 詳細的 HTML 報告

### 3. 批次優化範例

```bash
python examples/batch_optimization.py
```

這個範例展示：
- 多模型批次轉換
- 不同優化配置比較
- 多批次大小優化
- 綜合效能分析

## ⚙️ 配置

專案使用 YAML 配置檔案來管理各種設定：

```yaml
# config.yaml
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

## 📊 效能比較

典型的效能提升（基於 YOLOv8n，640x640 輸入）：

| 配置 | PyTorch (FPS) | ONNX CPU (FPS) | ONNX GPU (FPS) | 加速比 |
|------|---------------|----------------|----------------|--------|
| Batch=1 | 45.2 | 52.8 | 156.3 | 3.46x |
| Batch=4 | 38.1 | 44.9 | 198.7 | 5.21x |
| Batch=8 | 35.6 | 41.2 | 224.1 | 6.29x |

*註：實際效能可能因硬體配置而異*

## 🛠️ API 參考

### YOLOv8Converter

```python
from src.yolo_to_onnx import YOLOv8Converter

converter = YOLOv8Converter("yolov8n.pt")
success = converter.convert_to_onnx(
    output_path="yolov8n.onnx",
    input_shape=(1, 3, 640, 640),
    opset_version=11,
    simplify=True,
    half_precision=False
)
```

### ONNXInferenceEngine

```python
from src.onnx_inference import ONNXInferenceEngine

engine = ONNXInferenceEngine("yolov8n.onnx")
results, inference_time = engine.predict(
    image="image.jpg",
    conf_threshold=0.5,
    nms_threshold=0.45
)
```

### PerformanceBenchmark

```python
from src.performance_benchmark import PerformanceBenchmark

benchmark = PerformanceBenchmark()
results = benchmark.compare_models(
    pytorch_model_path="yolov8n.pt",
    onnx_model_path="yolov8n.onnx",
    batch_sizes=[1, 4, 8],
    input_sizes=[(640, 640)]
)
```

## 📁 專案結構

```
yolo_onnx/
├── src/                        # 核心程式碼
│   ├── yolo_to_onnx.py        # YOLOv8 轉 ONNX 轉換器
│   ├── onnx_inference.py      # ONNX 推理引擎
│   ├── performance_benchmark.py # 效能基準測試
│   └── config.py              # 配置管理
├── examples/                   # 使用範例
│   ├── basic_conversion.py    # 基本轉換範例
│   ├── advanced_benchmark.py  # 進階基準測試
│   └── batch_optimization.py  # 批次優化範例
├── tests/                      # 單元測試
├── docs/                       # 文件
├── models/                     # 模型儲存目錄
├── output/                     # 輸出結果目錄
├── config.yaml                 # 主要配置檔案
├── requirements.txt            # Python 相依套件
└── README.md                   # 本檔案
```

## 🧪 測試

執行單元測試：

```bash
# 執行所有測試
python -m pytest tests/

# 執行特定測試
python -m pytest tests/test_conversion.py -v

# 執行測試並生成覆蓋率報告
python -m pytest tests/ --cov=src --cov-report=html
```

## 📈 基準測試結果

專案會自動生成詳細的基準測試報告，包括：

- **效能比較圖表**: FPS、延遲、吞吐量比較
- **記憶體使用統計**: GPU/CPU 記憶體使用情況
- **模型大小分析**: 不同優化選項的模型大小比較
- **最佳配置建議**: 針對不同使用情況的推薦設定

查看範例報告：[benchmark_report.html](output/benchmark_report.html)

## 🔧 進階使用

### 自定義 ONNX Runtime Providers

```python
from src.onnx_inference import ONNXInferenceEngine

# 使用 TensorRT Provider (需要安裝 TensorRT)
providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
engine = ONNXInferenceEngine("model.onnx", providers=providers)
```

### 動態輸入大小

```python
converter.convert_to_onnx(
    output_path="dynamic_model.onnx",
    input_shape=(1, 3, 640, 640),
    dynamic_axes=True  # 啟用動態輸入
)
```

### 批次轉換多個模型

```python
models = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']
for model in models:
    converter = YOLOv8Converter(model)
    converter.convert_with_batch_sizes(
        output_dir="multi_batch_models",
        batch_sizes=[1, 4, 8, 16]
    )
```

## 🐛 疑難排解

### 常見問題

1. **CUDA 記憶體不足**
   ```
   解決方案：減少批次大小或使用較小的輸入尺寸
   ```

2. **ONNX 轉換失敗**
   ```
   解決方案：檢查 PyTorch 和 ONNX 版本相容性，嘗試不同的 opset 版本
   ```

3. **推理結果不一致**
   ```
   解決方案：檢查預處理步驟，確保輸入格式一致
   ```

### 效能優化建議

- **CPU 推理**: 使用 `CPUExecutionProvider` 並調整執行緒數量
- **GPU 推理**: 使用 `CUDAExecutionProvider` 或 `TensorrtExecutionProvider`
- **記憶體優化**: 啟用 `half_precision` 模式
- **批次優化**: 根據硬體能力選擇合適的批次大小

## 🤝 貢獻

歡迎貢獻！請遵循以下步驟：

1. Fork 專案
2. 創建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交變更 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 開啟 Pull Request

## 📄 授權

本專案採用 MIT 授權 - 查看 [LICENSE](LICENSE) 檔案了解詳情。

## 🙏 致謝

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv8 實作
- [ONNX](https://onnx.ai/) - 開放式神經網路交換格式
- [ONNX Runtime](https://onnxruntime.ai/) - 高效能推理引擎

## 📞 聯絡

如有問題或建議，請：

- 開啟 [Issue](https://github.com/yourusername/yolo_onnx/issues)
- 發送郵件至：your.email@example.com
- 查看 [文件](docs/) 了解更多詳情

---

**⭐ 如果這個專案對您有幫助，請給我們一個星星！**