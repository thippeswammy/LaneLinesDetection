"""Downsample a video file to a lower target frame rate."""

import argparse
from pathlib import Path

import cv2


def downsample_video(input_path: Path, output_path: Path, target_fps: int) -> None:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = max(int(round(cap.get(cv2.CAP_PROP_FPS))), 1)
    step = max(source_fps // max(target_fps, 1), 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, target_fps, (frame_width, frame_height))

    frame_idx = 0
    written = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                writer.write(frame)
                written += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    print(f"Saved {written}/{frame_idx} frames to {output_path} ({target_fps} FPS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Downsample a video to a target FPS.")
    parser.add_argument("--input", required=True, help="Path to source video")
    parser.add_argument("--output", required=True, help="Path to output video")
    parser.add_argument("--fps", type=int, default=1, help="Target frames per second (default: 1)")
    args = parser.parse_args()
    downsample_video(Path(args.input), Path(args.output), args.fps)


if __name__ == "__main__":
    main()
