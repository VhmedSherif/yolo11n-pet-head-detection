# YOLO11n Object Detection: Scratch IoU/NMS & Pet Head Fine-Tuning

End-to-end Computer Vision object detection benchmark inspecting raw `YOLO11n` tensor heads, implementing **Intersection over Union (IoU)** and **Non-Maximum Suppression (NMS)** from scratch in NumPy, and fine-tuning `YOLO11n` on the **Oxford-IIIT Pet Head** dataset.

## Verified Holdout Test Benchmarks (369 Test Images)

| Input Resolution | Anchor Candidates | Precision | Recall | mAP@50 | mAP@50-95 | Avg Inference Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`320 x 320`** | `2,100` | **`96.66%`** | **`96.90%`** | **`99.12%`** | **`84.25%`** | **`45.52 ms / img`** |
| **`640 x 640`** | `8,400` | `92.52%` | `90.50%` | `95.89%` | `74.91%` | `226.84 ms / img` |

## Key Engineering Steps

1. **Zero-Shot COCO Baseline Analysis**: Evaluates pretrained `yolo11n.pt` to show why generic whole-animal bounding boxes fail tight anatomical head localization.
2. **Raw Tensor Inspection & Manual NMS**: Unpacks `[1, 4 + C, N]` prediction tensors (`2,100` anchors at `320px` vs. `8,400` anchors at `640px`) and verifies custom NumPy IoU + greedy NMS filtering.
3. **Custom Fine-Tuning & Multi-Scale Tradeoff**: Converts Oxford-IIIT XML annotations to normalized YOLO format with leakage-safe train/val/test splits and evaluates accuracy vs. latency tradeoffs.

![Sample Test Predictions](assets/yolo11n_pet_head_test_predictions.png)

## Quick Start

```bash
pip install -r requirements.txt
```
Open `notebooks/YOLO11n_Pet_Head_Detection.ipynb` in **Google Colab (T4 GPU)** or **VS Code** and execute all cells sequentially.
