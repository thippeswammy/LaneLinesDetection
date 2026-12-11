# Input Videos & Datasets

Large raw dashcam videos and training datasets are intentionally **excluded from Git** (see root [`.gitignore`](../.gitignore)) to keep repository clones fast and lightweight without requiring Git LFS.

## Recommended Local Directory Layout

```text
data/
├── videos/                  # Place your test dashcam .mp4 / .mov / .avi files here
│   ├── city_driving.mp4
│   └── forest_road.mp4
└── datasets/                # Optional KITTI / CVAT masks for U-Net training or IoU validation
```

## Example Usage

Pass any local video path directly to the flagship pipeline:

```bash
cd methods/04-hybridnets-multitask-onnx
python video_road_detection.py --input ../../data/videos/city_driving.mp4 --output OutputVideo/city_out.mp4
```

To downsample high-FPS raw recordings for rapid experimentation:

```bash
python scripts/downsample_video_fps.py --input data/videos/city_driving.mp4 --output data/videos/city_1fps.mp4 --fps 1
```
