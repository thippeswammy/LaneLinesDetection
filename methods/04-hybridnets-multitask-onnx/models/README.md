# Model Weights (`04-hybridnets-multitask-onnx`)

Binary model weights (`.onnx`, `.pt`, `.npy`) are excluded from Git. Download them locally into this directory before running inference.

## Required: HybridNets ONNX Model

1. Download the `hybridnets_384x512` ONNX model and anchor array from [PINTO0309's Model Zoo (`276_HybridNets`)](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/276_HybridNets).
2. Place them under:
   ```text
   models/
   └── hybridnets_384x512/
       ├── hybridnets_384x512.onnx
       └── anchors_384x512.npy
   ```

## Optional: Auxiliary YOLO Sensor Fusion Weights

To enable simultaneous pedestrian and crosswalk bounding boxes alongside HybridNets, place your trained Ultralytics YOLO weights in `models/` and pass them via CLI flags:

```bash
python video_road_detection.py \
  --input ../../data/videos/city_driving.mp4 \
  --yolo-person models/PersonTrain.pt \
  --yolo-zebra models/ZebraCrossingTrain.pt
```
