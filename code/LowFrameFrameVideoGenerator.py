import cv2


def generate_low_frame_rate_video(input_file, output_file, target_fps):
    cap = cv2.VideoCapture(input_file)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, target_fps, (frame_width, frame_height))

    # Read and write frames with the desired frame rate
    frame_number = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames according to the target_fps
        if frame_number % (fps // target_fps) == 0:
            out.write(frame)

        frame_number += 1

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()


# Example usage:
for i in range(1, 8):
    input_file = f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4"
    output_file = f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.mp4"
    target_fps = 1  # Set your desired frame rate here
    generate_low_frame_rate_video(input_file, output_file, target_fps)
    print("-" * 150)
