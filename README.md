# KAIST-OTS RGBT 模型部署

這個專案提供 KAIST → OTS 的 YOLO11 RGBT 模型、推論程式與驗證結果。

模型輸入：

- 可見光 RGB：3 通道
- 紅外線 IR：1 通道
- 合計：4 通道
- 輸入尺寸：640 × 640
- 類別：`human`、`dummy`

## 模型檔案

- `models/kaist_ots_best.pt`：原始 PyTorch 模型
- `models/kaist_ots.onnx`：ONNX 模型
- `models/kaist_ots_fp16.engine`：TensorRT FP16
- `models/kaist_ots_int8_mixed.engine`：原始 TensorRT INT8/FP16 混合精度
- `models/kaist_ots_int8_early_fp16.engine`：優化後 INT8/FP16 混合精度

## 測試環境

- Windows
- Python 3.9.13
- RTX 5070 Laptop GPU
- PyTorch 2.7.1 + CUDA 12.8
- TensorRT 10.14.1
- Batch size：1
- 驗證資料：743 張、1910 個標註

## 安裝

建立虛擬環境：

```powershell
py -3.9 -m venv .venv
```

安裝套件：

```powershell
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## EO／IR 圖片命名

可見光圖片必須以 `_EO` 結尾，紅外線圖片必須以 `_IR` 結尾。

例如：

```text
PcsPhoto-001_EO.png
PcsPhoto-001_IR.png
```

兩張圖片需放在同一資料夾。

## 執行推論

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\inference_rgbt.py" `
  --model ".\models\kaist_ots_fp16.engine" `
  --source ".\samples\input" `
  --output ".\samples\output" `
  --name "fp16"
```

推論結果會包含：

- 畫好偵測框的 EO／IR 圖片
- `detections.json`
- 類別、信心值、座標與推論時間

## 重現驗證結果

先複製資料集設定：

```powershell
Copy-Item ".\configs\dataset.example.yaml" ".\configs\dataset.local.yaml"
```

修改 `configs/dataset.local.yaml`，填入本機資料集路徑。

執行五種格式的驗證：

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\validate_models.py" `
  --data ".\configs\dataset.local.yaml" `
  --split "val"
```

## VAL 結果

所有模型使用相同的 743 張 VAL、640 × 640、batch 1 與 RTX 5070 Laptop GPU。

| 模型 | 大小 MB | mAP50 | mAP50-95 | 推論 ms | FPS |
|---|---:|---:|---:|---:|---:|
| ORIGINAL FP16 | 7.95 | 0.9190 | 0.5433 | 13.36 | 74.85 |
| ONNX | 14.70 | 0.9188 | 0.5453 | 8.88 | 112.56 |
| TensorRT FP16 | 11.96 | 0.9179 | 0.5459 | 4.53 | 220.69 |
| 原始 INT8/FP16 Mixed | 7.10 | 0.8713 | 0.5032 | 4.67 | 214.27 |
| 優化 INT8/FP16 Early Mixed | 6.90 | 0.9186 | 0.5465 | 6.11 | 163.68 |

TensorRT FP16 與優化混合精度的速度為三次驗證平均值。

### INT8／FP16 優化策略

原始混合精度模型的 mAP50 比 TensorRT FP16 低 4.66 個百分點。

逐層敏感度測試顯示，RGB 與 IR 分支的 Early Backbone 對 INT8 量化最敏感。優化版將以下區域保留 FP16：

- RGB 與 IR Input Stem
- RGB 與 IR Early Backbone
- Neck
- Detect Head

中後段穩定的 Backbone 層使用 INT8。

優化版本的模型索引配置：

```text
FP16：0～6、11～16、24～38
INT8：7～10、17～23
```

與 TensorRT FP16 相比：

- VAL mAP50 差異約 +0.07 個百分點
- VAL mAP50-95 差異約 +0.06 個百分點
- 模型大小從 11.96 MB 降至 6.90 MB
- 模型大小減少約 42.3%
- 推論速度低於 TensorRT FP16

因此 TensorRT FP16 適合追求最高速度；優化混合精度適合重視模型大小，同時要求接近 FP16 的精度。

## TEST 獨立確認

配置在 VAL 完成選擇後，使用 395 張 TEST 進行一次獨立確認，未再根據 TEST 調整模型。

| 模型 | Precision | Recall | mAP50 | mAP50-95 | 推論 ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| TensorRT FP16 | 0.9243 | 0.9021 | 0.9520 | 0.5075 | 4.18 | 239.18 |
| 優化 INT8/FP16 Early Mixed | 0.9378 | 0.8925 | 0.9526 | 0.5114 | 6.33 | 158.06 |

TEST 結果確認優化混合精度模型保留了 TensorRT FP16 的整體 mAP。

## TensorRT 注意事項

TensorRT engine 與顯卡、Windows 版本及 TensorRT 版本有關。

如果其他電腦無法載入 engine，請使用 `kaist_ots_best.pt` 或 `kaist_ots.onnx` 重新建立。

## 雲端備份

雲端下載連結：

```text
https://drive.google.com/file/d/1Ysd8KrbFML1RQ_6MWk0Wg5kvme9GCXjr/view?usp=sharing
```

## 授權

自訂 Ultralytics fork 的授權內容請參考 `LICENSE`。
## 報告用推論範例

`samples/report_inference_6sets` 收錄 6 組具有代表性的 VAL 場景。

挑選內容涵蓋：

- 0～5 個 human
- 每組包含 1 個 dummy
- 每組都有配對的 EO 可見光與 IR 熱影像
- TensorRT FP16 推論結果
- TensorRT INT8／FP16 Early Optimized 推論結果
- `detections.json` 類別、信心分數、邊界框及速度紀錄

資料夾結構：

```text
samples/report_inference_6sets/
├─ input/          原始 EO／IR 影像
├─ fp16/           TensorRT FP16 推論結果
├─ int8_optimized/  INT8／FP16 優化混合精度推論結果
├─ README.txt
└─ selection.csv
```

這些圖片用於報告中的定性結果展示；正式 mAP 與速度數據仍使用完整的 743 張 VAL 資料集。


## 推論結果圖片預覽

以下使用同一組 EO／IR 場景比較 TensorRT FP16 與 INT8／FP16 Early Optimized。點擊圖片可查看原始大小。

### TensorRT FP16

| EO 可見光 | IR 熱影像 |
| --- | --- |
| [![FP16 EO 推論結果](samples/report_inference_6sets/fp16/PcsPhoto-2026_06_24_16_14_09_EO_part1.jpg)](samples/report_inference_6sets/fp16/PcsPhoto-2026_06_24_16_14_09_EO_part1.jpg) | [![FP16 IR 推論結果](samples/report_inference_6sets/fp16/PcsPhoto-2026_06_24_16_14_09_EO_part2.jpg)](samples/report_inference_6sets/fp16/PcsPhoto-2026_06_24_16_14_09_EO_part2.jpg) |

### TensorRT INT8／FP16 Early Optimized

| EO 可見光 | IR 熱影像 |
| --- | --- |
| [![Optimized INT8 EO 推論結果](samples/report_inference_6sets/int8_optimized/PcsPhoto-2026_06_24_16_14_09_EO_part1.jpg)](samples/report_inference_6sets/int8_optimized/PcsPhoto-2026_06_24_16_14_09_EO_part1.jpg) | [![Optimized INT8 IR 推論結果](samples/report_inference_6sets/int8_optimized/PcsPhoto-2026_06_24_16_14_09_EO_part2.jpg)](samples/report_inference_6sets/int8_optimized/PcsPhoto-2026_06_24_16_14_09_EO_part2.jpg) |

[查看全部六組推論結果](samples/report_inference_6sets/)
