# 🏎️ Stage 4 — GPU-Accelerated HybridNets Multi-Task Road Detection (ONNX)

An optimized, stabilized, and CLI-ready end-to-end computer vision pipeline designed for autonomous driving scene understanding. This flagship module performs **real-time vehicle detection, driveable road area segmentation, and lane line detection simultaneously** using HybridNets via ONNX Runtime with CUDA acceleration—extended with **optional YOLO pedestrian/crosswalk fusion**, a **4-quadrant diagnostic HUD**, and **frame-by-frame IoU validation**.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/ONNX_Runtime-1.16+-orange.svg?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/CUDA-GPU_Accelerated-76B900.svg?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/OpenCV-4.5+-red.svg?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
</p>

---

## 🎥 Real-Time Multi-Task Showcase

<div align="center">
  <table width="100%" style="max-width: 1000px; border-collapse: collapse; border: none;">
    <tr style="border: none;">
      <td width="50%" align="center" style="border: none; padding: 12px; vertical-align: top;">
        <h3>🏙️ City Driving</h3>
        <p><em>Dense Traffic &amp; Lane Shifting</em></p>
        <img src="../../assets/demos/hybridnets_city_driving.gif" width="100%" alt="City Driving Preview"/>
        <br/><br/>
        <a href="../../assets/demos/hybridnets_city_driving.gif">🎞️ Animated GIF</a> |
        <a href="../../assets/demos/hybridnets_city_driving.mp4">🎥 Play Full Video (MP4)</a>
      </td>
      <td width="50%" align="center" style="border: none; padding: 12px; vertical-align: top;">
        <h3>🌲 Forest Road</h3>
        <p><em>Curves, Shadows &amp; 4-Panel Diagnostic HUD</em></p>
        <img src="../../assets/demos/hybridnets_forest_multipanel.gif" width="100%" alt="Forest Road Multi-Panel Preview"/>
        <br/><br/>
        <a href="../../assets/demos/hybridnets_forest_multipanel.gif">🎞️ Animated GIF</a> |
        <a href="../../assets/demos/hybridnets_forest_multipanel.mp4">🎥 Play Full Video (MP4)</a>
      </td>
    </tr>
  </table>
</div>

---

## 🚀 Key Enhancements Over Upstream

1. **⚡ CUDA-Accelerated ONNX Inference**: Graph optimization (`optimized_model`) + `CUDAExecutionProvider` for 60+ FPS real-time execution (with automatic fallback or `--provider cpu`).
2. **🎛️ 4-Quadrant Multi-Panel Visualization (`adding_sub_images`)**:
   - **Top-Left (TL)**: Driveable road area (green) + lane markers (blue) + vehicle &amp; optional YOLO pedestrian/crosswalk bounding boxes.
   - **Top-Right (TR)**: Isolated lane boundary segmentation overlay.
   - **Bottom-Left (BL)**: Final fitted curved lane points overlaid on the raw frame.
   - **Bottom-Right (BR)**: Real-time lane coordinate diagnostic plot.
3. **📊 Quantitative IoU Validation**: Pass `--mask <ground_truth_mask_video>` to compute frame-by-frame and average Intersection over Union (IoU).
4. **🧠 Optional YOLO Sensor Fusion**: Pass `--yolo-person` and/or `--yolo-zebra` to overlay magenta pedestrian and cyan crosswalk detections.

---

## 📂 Directory Structure

```text
04-hybridnets-multitask-onnx/
├── hybridnets/
│   ├── __init__.py
│   ├── hybridnets.py                     # Core HybridNets ONNX wrapper
│   ├── utils.py                          # Post-processing, lane fitting & visualization
│   └── remove_unused_nodes.py            # ONNX graph optimizer
├── models/
│   └── README.md                         # Instructions to download ONNX & YOLO weights
├── doc/img/                              # BEV & example GIFs
├── test_images/                          # Sample static test frames
├── video_road_detection.py               # Main CLI video inference & 4-panel HUD
├── image_road_detection.py               # Static image multi-task detection
├── video_bird_eye_view_road_detection.py # Bird's-Eye View (BEV) projection pipeline
├── utils_object_detection.py             # Auxiliary object detection helper
└── requirements.txt
```

---

## 📦 Installation &amp; Model Setup

```bash
cd methods/04-hybridnets-multitask-onnx
pip install -r requirements.txt
```

Download the required ONNX model and optional YOLO weights following [`models/README.md`](models/README.md).

---

## 🛠️ Usage

### 1. Multi-Task Video Inference (4-Quadrant HUD)
```bash
python video_road_detection.py \
  --input ../../data/videos/city_driving.mp4 \
  --output OutputVideo/city_detected.mp4 \
  --provider cuda
```

With optional ground-truth IoU validation, headless mode, and YOLO sensor fusion:
```bash
python video_road_detection.py \
  --input ../../data/videos/city_driving.mp4 \
  --mask ../../data/videos/city_mask.mp4 \
  --output OutputVideo/city_validated.mp4 \
  --yolo-person models/PersonTrain.pt \
  --yolo-zebra models/ZebraCrossingTrain.pt \
  --no-display
```

### 2. Single Image Detection
```bash
python image_road_detection.py
```

### 3. Bird's-Eye View (BEV) Video Projection
```bash
python video_bird_eye_view_road_detection.py
```

---

## 🔗 Credits

* [datvuthanh/HybridNets](https://github.com/datvuthanh/HybridNets) (PyTorch model &amp; [arXiv:2203.09035](https://arxiv.org/abs/2203.09035))
* [ibaiGorordo/ONNX-HybridNets-Multitask-Road-Detection](https://github.com/ibaiGorordo/ONNX-HybridNets-Multitask-Road-Detection) (ONNX inference base)
* [PINTO0309 Model Zoo](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/276_HybridNets) (Converted ONNX weights)
