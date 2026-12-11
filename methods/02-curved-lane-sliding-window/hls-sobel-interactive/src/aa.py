import cv2
import numpy as np
import os
from moviepy.editor import VideoFileClip

# Define the initial points and mid values
points = [[560, 450], [720, 450], [1210, 700], [70, 700]]
midY = 500
midX = 640
srcPts = [[560, 450], [720, 450], [1210, 700], [70, 700]]
selected_points = []


def mouse_callback(event, x, y, flags, param):
    global srcPts, selected_points
    if event == cv2.EVENT_LBUTTONDOWN:
        if x < midX and y < midY:
            srcPts[0] = [x, y]
            print(srcPts[0], "TL")
        elif x > midX and y < midY:
            srcPts[1] = [x, y]
            print(srcPts[1], "TR")
        elif x > midX and y > midY:
            srcPts[2] = [x, y]
            print(srcPts[2], "BR")
        elif x < midX and y > midY:
            srcPts[3] = [x, y]
            print(srcPts[3], "BL")

        selected_points = srcPts.copy()
        cv2.circle(param, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow('Image', param)


def InteractiveImageSelectionShow(image):
    global selected_points, srcPts
    srcPts = points.copy()
    selected_points = srcPts.copy()
    cv2.namedWindow('Image')
    # Ensure the image is writable
    image_copy = image.copy()
    cv2.setMouseCallback('Image', mouse_callback, image_copy)

    while True:
        cv2.imshow('Image', image_copy)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key to exit
            break

    cv2.destroyAllWindows()
    return selected_points.copy()


def save_points_to_file(points_list, file_path):
    file = open(file_path, "a")  # append mode
    for _point in points_list:
        for point in _point:
            file.write(f"{point[0]}, {point[1]}\n")
    file.close()


def pipeline(img):
    _point = InteractiveImageSelectionShow(img)
    # print("=", _point, "=")
    save_points_to_file([_point], f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video__1.txt")
    return img


# Create the output directory if it doesn't exist
output_dir = "OutputVideo"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for i in range(1, 2):  # Process only one video file
    video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.mp4")
    output_clip = video_file.fl_image(pipeline)
    output_clip.write_videofile(f"{output_dir}/VideoW4LF_{i}.mp4", audio=False)
    print("-" * 150)
