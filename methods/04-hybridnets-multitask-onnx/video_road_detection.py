import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from hybridnets import HybridNets, optimized_model


def delete_file(filename: str) -> None:
    if os.path.exists(filename):
        os.remove(filename)


def write_multi_val(filename: str, vals=None) -> None:
    if vals is None:
        vals = []
    with open(filename, "w", encoding="utf-8") as file:
        file.write(",".join(str(val) for val in vals))


def write_frame_count(filename: str, val: int = 1) -> None:
    with open(filename, "w", encoding="utf-8") as file:
        file.write(str(val))


def adding_sub_images(sub_image: np.ndarray, main_image: np.ndarray, place: str = "TL") -> np.ndarray:
    if len(sub_image.shape) == 2:
        sub_image = cv2.cvtColor(sub_image, cv2.COLOR_GRAY2BGR)

    bird_h, bird_w = sub_image.shape[:2]
    sub_image = cv2.resize(sub_image, (bird_w // 2, bird_h // 2))
    bird_h, bird_w = sub_image.shape[:2]

    x_offset, y_offset = 0, 0
    if place == "TR":
        x_offset = main_image.shape[1] // 2
    elif place == "BR":
        x_offset = main_image.shape[1] // 2
        y_offset = main_image.shape[0] // 2
    elif place == "BL":
        y_offset = main_image.shape[0] // 2

    if y_offset + bird_h > main_image.shape[0]:
        bird_h = main_image.shape[0] - y_offset
        sub_image = sub_image[:bird_h, :]
    if x_offset + bird_w > main_image.shape[1]:
        bird_w = main_image.shape[1] - x_offset
        sub_image = sub_image[:, :bird_w]

    main_image[y_offset:y_offset + bird_h, x_offset:x_offset + bird_w] = sub_image
    return main_image


def reset_runtime_state(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "pointsL.csv",
        "pointsR.csv",
        "actualPointOfLeft.csv",
        "actualPointOfRight.csv",
        "LastLeft_X_Point.txt",
        "LastLeft_Y_Point.txt",
        "LastRight_X_Point.txt",
        "LastRight_Y_Point.txt",
    ):
        delete_file(str(state_dir / fname))

    write_frame_count(str(state_dir / "LastFrameCountForLeft.txt"), 1)
    write_frame_count(str(state_dir / "LastFrameCountForRight.txt"), 1)
    zeros = [0] * 50
    write_multi_val(str(state_dir / "LeftLaneMultiPoints.txt"), zeros)
    write_multi_val(str(state_dir / "RightLaneMultiPoints.txt"), zeros)


def calculate_iou(predicted_mask: np.ndarray, ground_truth_mask: np.ndarray) -> float:
    pred = (predicted_mask > 0.5).astype(np.uint8)
    gt = (ground_truth_mask > 0.5).astype(np.uint8)
    intersection = np.logical_and(pred == 1, gt == 1).sum()
    union = np.logical_or(pred == 1, gt == 1).sum()
    return float(intersection / union) if union > 0 else 0.0


def process_frame(
    road_estimator: HybridNets,
    frame: np.ndarray,
    frame_number: int,
    person_detector=None,
    zebra_detector=None,
):
    print(f"{'=' * 30} Frame {frame_number} {'=' * 30}")
    road_estimator(frame)
    lane_seg_img, lane_det_img, final_output_img, plot_img, seg_map = road_estimator.draw_2D(frame)

    if person_detector is not None:
        results = person_detector.predict(frame, save=False, conf=0.7, stream=False)
        for x1, y1, x2, y2 in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(lane_seg_img, (x1, y1), (x2, y2), (255, 0, 255), 5)

    if zebra_detector is not None:
        results = zebra_detector.predict(frame, save=False, conf=0.7, stream=False)
        for x1, y1, x2, y2 in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(lane_seg_img, (x1, y1), (x2, y2), (255, 255, 0), 5)

    canvas = np.zeros_like(lane_seg_img)
    canvas = adding_sub_images(lane_seg_img, canvas, place="TL")
    canvas = adding_sub_images(lane_det_img, canvas, place="TR")
    canvas = adding_sub_images(final_output_img, canvas, place="BL")
    if plot_img is not None:
        canvas = adding_sub_images(plot_img, canvas, place="BR")
    return canvas, seg_map


def format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours}h {minutes}m {secs}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ONNX HybridNets Multi-Task Road, Lane, and Object Detection Pipeline"
    )
    parser.add_argument("--input", required=True, help="Path to input video file (.mp4/.avi/.mov)")
    parser.add_argument("--output", default="OutputVideo/detected_output.mp4", help="Path to output video file")
    parser.add_argument("--mask", default=None, help="Optional ground-truth mask video for frame-by-frame IoU")
    parser.add_argument(
        "--model",
        default="models/hybridnets_384x512/hybridnets_384x512.onnx",
        help="Path to HybridNets ONNX model",
    )
    parser.add_argument(
        "--anchors",
        default="models/hybridnets_384x512/anchors_384x512.npy",
        help="Path to HybridNets anchors .npy file",
    )
    parser.add_argument(
        "--provider",
        choices=["cuda", "cpu"],
        default="cuda",
        help="ONNX Runtime execution provider",
    )
    parser.add_argument("--conf-thres", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds")
    parser.add_argument("--yolo-person", default=None, help="Optional YOLO weights for pedestrian detection")
    parser.add_argument("--yolo-zebra", default=None, help="Optional YOLO weights for crosswalk detection")
    parser.add_argument("--no-display", action="store_true", help="Disable live OpenCV preview window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.provider == "cuda" else ["CPUExecutionProvider"]
    optimized_model(args.model)
    road_estimator = HybridNets(
        args.model,
        args.anchors,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        providers=providers,
    )

    person_detector = None
    zebra_detector = None
    if args.yolo_person or args.yolo_zebra:
        from ultralytics import YOLO

        if args.yolo_person:
            person_detector = YOLO(args.yolo_person)
        if args.yolo_zebra:
            zebra_detector = YOLO(args.yolo_zebra)

    reset_runtime_state(Path("FilesData"))

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open input video: {args.input}")

    mask_cap = cv2.VideoCapture(args.mask) if args.mask else None
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_sec * fps))
        if mask_cap is not None:
            mask_cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_sec * fps))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("XVID" if output_path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    if not args.no_display:
        cv2.namedWindow("Detected", cv2.WINDOW_NORMAL)

    start_time = time.time()
    frame_number = 0
    total_iou = 0.0
    valid_iou_frames = 0

    try:
        while cap.isOpened():
            if not args.no_display and cv2.waitKey(1) == ord("q"):
                break

            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1
            result, seg_map = process_frame(
                road_estimator,
                frame,
                frame_number,
                person_detector=person_detector,
                zebra_detector=zebra_detector,
            )

            if mask_cap is not None and mask_cap.isOpened():
                m_ret, gt_frame = mask_cap.read()
                if m_ret and gt_frame is not None:
                    gt_gray = cv2.cvtColor(gt_frame, cv2.COLOR_BGR2GRAY)
                    gt_binary = (gt_gray > 10).astype(np.uint8)
                    gt_resized = cv2.resize(
                        gt_binary,
                        (seg_map.shape[1], seg_map.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    total_iou += calculate_iou(seg_map, gt_resized)
                    valid_iou_frames += 1

            cv2.putText(
                result,
                str(frame_number),
                (frame_width // 2 - 25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if not args.no_display:
                cv2.imshow("Detected", result)
            writer.write(result)
    finally:
        cap.release()
        if mask_cap is not None:
            mask_cap.release()
        writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = max(time.time() - start_time, 1e-6)
    print(f"Processed {frame_number} frames in {format_duration(elapsed)} ({frame_number / elapsed:.2f} FPS)")
    if valid_iou_frames > 0:
        print(f"Average IoU over {valid_iou_frames} frames: {total_iou / valid_iou_frames:.4f}")


if __name__ == "__main__":
    main()
