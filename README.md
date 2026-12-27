# 🛣️ Autonomous Road & Lane Detection — Comparative Multi-Method Suite

> **From Classical Computer Vision to Real-Time Multi-Task Deep Learning (ONNX + CUDA)**

This repository is a progressive, comparative computer vision portfolio documenting the full engineering evolution of autonomous road and lane perception—from foundational **edge & Hough-line heuristics**, through **bird's-eye-view sliding-window polynomial fitting**, to **U-Net semantic road segmentation**, culminating in a GPU-accelerated **ONNX HybridNets Multi-Task Perception Pipeline** with **YOLO pedestrian/crosswalk fusion** and **4-quadrant diagnostic visualization**.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/OpenCV-4.5+-red.svg?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/ONNX_Runtime-1.16+-orange.svg?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/CUDA-GPU_Accelerated-76B900.svg?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/Architecture-4_Progressive_Stages-blueviolet.svg?style=for-the-badge" alt="4 Progressive Stages"/>
</p>

---

## 🏆 Flagship Multi-Task Showcase (`Stage 4 — HybridNets ONNX`)

Real-time simultaneous **driveable area segmentation**, **lane line detection**, **vehicle/object tracking**, and **4-panel diagnostic telemetry** running on complex city and forest driving environments:

<div align="center">
  <table width="100%" style="max-width: 1000px; border-collapse: collapse; border: none;">
    <tr style="border: none;">
      <td width="50%" align="center" style="border: none; padding: 12px; vertical-align: top;">
        <h3>🏙️ City Driving — Dense Traffic &amp; Lane Shifts</h3>
        <a href="https://thippeswammy.github.io/LaneLinesDetection/#demos"><img src="assets/portfolio/hybridnets_city_driving.poster.webp" width="100%" alt="HybridNets City Driving Demo"/></a>
        <br/><br/>
                <a href="assets/portfolio/hybridnets_city_driving.mp4">🎥 Full HD Demo (MP4)</a> &nbsp;|&nbsp;
        <a href="methods/04-hybridnets-multitask-onnx/README.md">📖 Flagship Docs</a>
      </td>
      <td width="50%" align="center" style="border: none; padding: 12px; vertical-align: top;">
        <h3>🌲 Forest Road — 4-Quadrant Diagnostic Dashboard</h3>
        <a href="https://thippeswammy.github.io/LaneLinesDetection/#demos"><img src="assets/portfolio/hybridnets_forest_multipanel.poster.webp" width="100%" alt="HybridNets Forest Road Multi-Panel Demo"/></a>
        <br/><br/>
                <a href="assets/portfolio/hybridnets_forest_multipanel.mp4">🎥 Full HD Demo (MP4)</a> &nbsp;|&nbsp;
        <a href="methods/04-hybridnets-multitask-onnx/README.md">📖 Flagship Docs</a>
      </td>
    </tr>
  </table>
</div>

---

## 🧭 Progressive Method Gallery (Same Goal, 4 Architectural Paradigms)

Rather than hiding earlier prototypes, this repository preserves the **end-to-end learning and engineering progression** so each method's strengths, failure modes, and trade-offs can be compared side-by-side:

<div align="center">
  <table width="100%" style="max-width: 1000px; border-collapse: collapse;">
    <tr>
      <td width="50%" align="center" style="padding: 12px; vertical-align: top;">
        <h4>Stage 1 · Classical Straight Lanes (Hough)</h4>
        <img src="methods/01-straight-lane-hough/laneLines_thirdPass.jpg" width="100%" alt="Stage 1 Straight Lane Hough"/>
        <br/>
        <sub>Canny Edges + Polygon ROI + Hough Line Extrapolation</sub><br/>
        <a href="methods/01-straight-lane-hough/">📂 <code>methods/01-straight-lane-hough</code></a>
      </td>
      <td width="50%" align="center" style="padding: 12px; vertical-align: top;">
        <h4>Stage 2A · Curved Lanes (Sliding Window)</h4>
        <img src="methods/02-curved-lane-sliding-window/hls-sobel-interactive/output_images/output_sample.gif" width="100%" alt="Stage 2A Sliding Window"/>
        <br/>
        <sub>Camera Calibration + BEV + HLS/Sobel + 2nd-Order Polyfit</sub><br/>
        <a href="methods/02-curved-lane-sliding-window/hls-sobel-interactive/">📂 <code>hls-sobel-interactive</code></a>
      </td>
    </tr>
    <tr>
      <td width="50%" align="center" style="padding: 12px; vertical-align: top;">
        <h4>Stage 2B · Curved Lanes (History Search &amp; YCrCb)</h4>
        <img src="methods/02-curved-lane-sliding-window/history-search/output_images/advanced_lane_finding.gif" width="100%" alt="Stage 2B History Search"/>
        <br/>
        <sub>Prior-Frame Search Margins + Temporal Queue Smoothing</sub><br/>
        <a href="methods/02-curved-lane-sliding-window/">📂 <code>methods/02-curved-lane-sliding-window</code></a>
      </td>
      <td width="50%" align="center" style="padding: 12px; vertical-align: top;">
        <h4>Stage 4 · Multi-Task HybridNets + Bird's-Eye View</h4>
        <img src="methods/04-hybridnets-multitask-onnx/doc/img/bird_eye_view.gif" width="100%" alt="Stage 4 HybridNets BEV"/>
        <br/>
        <sub>End-to-End ONNX Road + Lane + Object Detection &amp; BEV</sub><br/>
        <a href="methods/04-hybridnets-multitask-onnx/">📂 <code>methods/04-hybridnets-multitask-onnx</code></a>
      </td>
    </tr>
  </table>
</div>

> [!NOTE]
> **Stage 3 (`methods/03-unet-road-segmentation/`)** bridges classical CV and multi-task deep learning by training a dedicated **U-Net CNN** (exported to ONNX) on South Indian dashcam footage for pixel-level driveable road segmentation. See its [dedicated README](methods/03-unet-road-segmentation/README.md) for dataset, augmentation, and ONNX conversion details.

---

## 🗺️ Architectural Evolution & Decision Flow

Each stage directly solved a bottleneck encountered in the previous generation:

```mermaid
graph LR
    A["Raw Dashcam Feed"] --> S1["Stage 1: Hough Straight Lines<br/>(Canny + ROI + Slope Avg)"]
    S1 -- "Fails on curves &amp;<br/>lens distortion" --> S2["Stage 2: Curved Sliding Window<br/>(Calibration + BEV + HLS/YCrCb + Polyfit)"]
    S2 -- "Fragile in shadows,<br/>unmarked &amp; city roads" --> S3["Stage 3: U-Net Segmentation<br/>(CNN Driveable Road Mask + ONNX)"]
    S3 -- "Road only; no lanes<br/>or dynamic objects" --> S4["Stage 4: HybridNets ONNX + YOLO<br/>(Road + Lanes + Objects + Crosswalk)"]
    S4 --> OUT["60+ FPS Multi-Panel<br/>Autonomous Perception"]
```

---

## 📊 Head-to-Head Method Comparison

| Stage &amp; Directory | Paradigm | Curve Handling | Road Segmentation | Object / Crosswalk | Typical Speed | Key Strengths | Primary Limitations |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **[01 · Straight Lane Hough](methods/01-straight-lane-hough/)** | Classical CV (Canny + Hough) | ❌ Straight Only | ❌ None | ❌ None | 🏎️ 60+ FPS (CPU) | Ultra-lightweight, zero training data, fast baseline. | Breaks on curves, shadows, and faded markings. |
| **[02A · HLS/Sobel Interactive](methods/02-curved-lane-sliding-window/hls-sobel-interactive/)** | Classical CV (BEV + Sliding Window) | ✅ Curved | ❌ None | ❌ None | 🚶 10–15 FPS (CPU) | Curvature radius &amp; center offset in meters; interactive tuning. | Sensitive to harsh shadows and asphalt texture shifts. |
| **[02B · History Search](methods/02-curved-lane-sliding-window/history-search/)** | Classical CV (Prior-Frame Search) | ✅ Curved | ❌ None | ❌ None | 🚶 12–18 FPS (CPU) | Faster search around prior-frame polynomial margin. | Frame-to-frame jitter in dynamic lighting. |
| **[02C · YCrCb Queue-Smoothed](methods/02-curved-lane-sliding-window/ycrcb-queue-smoothed/)** | Classical CV (YCrCb + HLS + Queue) | ✅ Curved | ❌ None | ❌ None | 🚶 8–12 FPS (CPU) | Shadow-resilient color space + temporal queue smoothing. | Smoothing lag during sharp turns; still heuristic-bound. |
| **[03 · U-Net Road Segmentation](methods/03-unet-road-segmentation/)** | Deep Learning (U-Net → ONNX) | ❌ Road Mask Only | ✅ Driveable Area | ❌ None | ⚡ 12 FPS CPU / 75+ GPU | Robust on unmarked South Indian roads; 100→7,000 DA pipeline. | No explicit lane lines or vehicle/pedestrian boxes. |
| **🏆 [04 · HybridNets Multi-Task ONNX](methods/04-hybridnets-multitask-onnx/)** | **Multi-Task DL (ONNX + YOLO Fusion)** | **✅ Curved** | **✅ Driveable Area** | **✅ Vehicles + Pedestrians/Zebra** | **🏎️ 60+ FPS (CUDA)** | **Unified 3-task network, 4-quadrant HUD, IoU validator, CLI.** | **Requires ONNX weights &amp; CUDA GPU for 60+ FPS.** |

---

## 📂 Stage-by-Stage Deep Dives

### Stage 1 · Classical Straight Lane Detection ([`methods/01-straight-lane-hough/`](methods/01-straight-lane-hough/))
- **Pipeline**: Grayscale → Gaussian Blur → Canny Edge Detection → Trapezoidal ROI Mask → Probabilistic Hough Transform → Left/Right slope clustering &amp; linear extrapolation.
- **Takeaway**: Ideal for understanding edge-based perception fundamentals and highway baselines, while exposing why fixed ROIs and straight-line assumptions fail in real-world driving.

### Stage 2 · Classical Curved Lane Detection ([`methods/02-curved-lane-sliding-window/`](methods/02-curved-lane-sliding-window/))
- **Pipeline**: Chessboard camera calibration → Perspective warp to Bird's-Eye View (BEV) → Combined color (HLS / YCrCb) &amp; Sobel gradient thresholding → Sliding-window histogram peak tracking → 2nd-degree polynomial fit ($x = Ay^2 + By + C$) → Inverse warp &amp; curvature/offset telemetry.
- **Variants Included**:
  - [`hls-sobel-interactive/`](methods/02-curved-lane-sliding-window/hls-sobel-interactive/) — Interactive Jupyter threshold tuning + 9-window search.
  - [`history-search/`](methods/02-curved-lane-sliding-window/history-search/) — Previous-frame polynomial margin optimization.
  - [`ycrcb-queue-smoothed/`](methods/02-curved-lane-sliding-window/ycrcb-queue-smoothed/) — YCrCb shadow suppression + moving-average queue smoother.

### Stage 3 · U-Net Semantic Road Segmentation ([`methods/03-unet-road-segmentation/`](methods/03-unet-road-segmentation/))
- **Pipeline**: Custom CVAT-annotated road masks (South Indian highways, curves, and unmarked roads) expanded from 100 to 7,000 samples via custom Data Augmentation (`DA_module.py`) → U-Net training (`model_train.py`) → TensorFlow/Keras to ONNX export (`generate_onnx.py`) reducing latency from ~300 ms to ~80 ms on CPU.
- **Takeaway**: Demonstrated that learned semantic features handle shadows, uneven lighting, and unmarked roads vastly better than hand-tuned color thresholds.

### Stage 4 · 🏆 Flagship Multi-Task HybridNets ONNX ([`methods/04-hybridnets-multitask-onnx/`](methods/04-hybridnets-multitask-onnx/))
- **Pipeline**: Single-pass **HybridNets** ONNX model (`CUDAExecutionProvider` + graph optimization) jointly predicting **driveable road area**, **lane line masks**, and **vehicle bounding boxes**, extended with:
  - **4-Quadrant Diagnostic HUD**: (TL) Road &amp; Lane Overlay + Objects, (TR) Isolated Lane Segmentation, (BL) Fitted Curved Lane Points, (BR) Real-Time Lane Coordinate Plotter.
  - **Auxiliary YOLO Sensor Fusion**: Optional pedestrian (`--yolo-person`) and crosswalk (`--yolo-zebra`) overlays for urban ADAS safety auditing.
  - **Quantitative IoU Validation**: Frame-by-frame Intersection-over-Union evaluation against ground-truth mask videos (`--mask`).

---

## 📁 Repository Layout &amp; Asset Tracking Policy

```text
LaneLinesDetection/
├── assets/
│   ├── demos/                     # Tracked: Optimized showcase GIFs & compressed MP4 demos
│   └── docs/                      # Tracked: Reference documentation (SpeedBump.pdf)
├── data/
│   └── README.md                  # Local input video & dataset guide (raw videos gitignored)
├── methods/
│   ├── 01-straight-lane-hough/    # Stage 1: Classical CV (Canny + Hough)
│   ├── 02-curved-lane-sliding-window/ # Stage 2: 3 Classical Curved-Lane Variants
│   ├── 03-unet-road-segmentation/ # Stage 3: U-Net Semantic Segmentation + ONNX
│   └── 04-hybridnets-multitask-onnx/  # Stage 4: Flagship Multi-Task ONNX + YOLO Pipeline
├── experiments/
│   └── components-analysis/       # Exploratory notebooks & color/zebra analysis scripts
└── scripts/
    ├── check_cuda.py              # Verify CUDA across PyTorch, ONNX Runtime, & TensorFlow
    └── downsample_video_fps.py    # CLI utility to downsample raw dashcam videos
```

| Asset Type | Git Policy | Location / Instructions |
| :--- | :--- | :--- |
| **Source Code, Notebooks, Docs** | ✅ Tracked in Git | `methods/`, `experiments/`, `scripts/` |
| **Web-Ready H.264 Demos &amp; WebP Posters** | ✅ Tracked in Git | `assets/portfolio/` (web-optimized, no Git LFS needed) |
| **Raw Dashcam Input Videos** | 🚫 Gitignored | Place locally in `data/videos/` (see [`data/README.md`](data/README.md)) |
| **Model Weights (`.onnx`, `.pt`, `.h5`)** | 🚫 Gitignored | Download locally per [`models/README.md`](methods/04-hybridnets-multitask-onnx/models/README.md) |
| **Generated Outputs &amp; Checkpoints** | 🚫 Gitignored | `OutputVideo/`, `FilesData/`, `.ipynb_checkpoints/` |

---

## 🚀 Quick Start

### 1. Check GPU / CUDA Environment
```bash
python scripts/check_cuda.py
```

### 2. Run the Flagship HybridNets Multi-Task Pipeline
```bash
cd methods/04-hybridnets-multitask-onnx
pip install -r requirements.txt

# Download ONNX weights per models/README.md, then run:
python video_road_detection.py \
  --input ../../data/videos/city_driving.mp4 \
  --output OutputVideo/city_detected.mp4 \
  --provider cuda
```

### 3. Run Earlier Stages for Comparison
```bash
# Stage 3: U-Net ONNX Road Segmentation
cd methods/03-unet-road-segmentation
python inference_onnx.py --src ../../data/videos/city_driving.mp4 --model models/onnx_models/road_seg_160_160.onnx

# Stage 2: Classical Curved Lane Detection
cd methods/02-curved-lane-sliding-window/hls-sobel-interactive/src
python Advanced_lane_completed2.py

# Stage 1: Classical Straight Lane Detection
cd methods/01-straight-lane-hough
python lane_lines.py -i test_images/solidWhiteCurve.jpg -o out.jpg -I
```

---

## 🔗 Upstream Research &amp; Open-Source Credits

Each stage builds upon open-source computer vision research and community implementations:

1. **HybridNets Multi-Task &amp; ONNX (`Stage 4`)**: [datvuthanh/HybridNets](https://github.com/datvuthanh/HybridNets) · [ibaiGorordo/ONNX-HybridNets-Multitask-Road-Detection](https://github.com/ibaiGorordo/ONNX-HybridNets-Multitask-Road-Detection) · [PINTO0309 Model Zoo](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/276_HybridNets) · [arXiv:2203.09035](https://arxiv.org/abs/2203.09035)
2. **U-Net Road Segmentation (`Stage 3`)**: [asujaykk/Road-segmentation-UNET-model](https://github.com/asujaykk/Road-segmentation-UNET-model) · [U-Net Paper (arXiv:1505.04597)](https://arxiv.org/abs/1505.04597)
3. **Curved Lane Classical CV (`Stage 2`)**: [udacity/CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) · [OanaGaskey/Lane-Lines-Detection](https://github.com/OanaGaskey/Lane-Lines-Detection) · [UjjwalSaxena/CarND-Advanced-Lane-Lines-master](https://github.com/UjjwalSaxena/CarND-Advanced-Lane-Lines-master)
4. **Straight Lane Hough CV (`Stage 1`)**: [udacity/CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1)
