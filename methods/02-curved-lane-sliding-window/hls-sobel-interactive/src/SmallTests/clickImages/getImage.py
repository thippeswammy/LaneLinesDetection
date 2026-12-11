import cv2
import os


# Function to extract frames
def extract_frames(video_path, output_folder, frames_per_second=2):
    # Open the video file
    cap = cv2.VideoCapture(video_path)

    # Get the frame rate (frames per second)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = fps / frames_per_second
    frame_count = 0
    success = True
    image_count = 0

    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    while success:
        # Set the position of the video to the next frame to extract
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count * frame_interval)

        # Read the frame
        success, frame = cap.read()

        if success:
            # Save frame as JPEG file
            frame_filename = os.path.join(output_folder, f"frame_{image_count}.jpg")
            cv2.imwrite(frame_filename, frame)
            print(f"Saved {frame_filename}")
            image_count += 1

        frame_count += 1

    # Release the video capture object
    cap.release()
    cv2.destroyAllWindows()


# Path to the video file
video_path = "F:/RunningProjects/LaneLinesDetection/InputVideo/video2.mp4"

# Output folder to save the frames
output_folder = 'extracted_frames'

# Extract frames
extract_frames(video_path, output_folder, frames_per_second=2)
