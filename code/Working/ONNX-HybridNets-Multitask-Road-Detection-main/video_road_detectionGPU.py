import cv2
import os
import numpy as np
from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_frame_count_from_file(filename="./FilesData/LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def AddingSubImages(subImage, mainImage, place="TL"):
    # Ensure subImage is a 3-channel color image
    if len(subImage.shape) == 2:
        subImage = cv2.cvtColor(subImage, cv2.COLOR_GRAY2BGR)

    # Resize subImage to half its original dimensions
    bird_h, bird_w = subImage.shape[:2]
    subImage = cv2.resize(subImage, (bird_w // 2, bird_h // 2))
    bird_h, bird_w = subImage.shape[:2]

    # Define position to place bird's eye view image on the regular image
    if place == "TL":
        x_offset = 0
        y_offset = 0
    elif place == "TR":
        x_offset = mainImage.shape[1] // 2
        y_offset = 0
    elif place == "BR":
        x_offset = mainImage.shape[1] // 2
        y_offset = mainImage.shape[0] // 2
    elif place == "BL":
        x_offset = 0
        y_offset = mainImage.shape[0] // 2

    # Adjust subImage dimensions if they do not fit the target area exactly
    if y_offset + bird_h > mainImage.shape[0]:
        bird_h = mainImage.shape[0] - y_offset
        subImage = subImage[:bird_h, :]
    if x_offset + bird_w > mainImage.shape[1]:
        bird_w = mainImage.shape[1] - x_offset
        subImage = subImage[:, :bird_w]

    # Overlay the subImage onto the mainImage
    mainImage[y_offset:y_offset + bird_h, x_offset:x_offset + bird_w] = subImage

    return mainImage


# Initialize road detector
model_path = "./models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)  # Remove unused nodes

# Set ONNX runtime to use CUDA
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5, providers=providers)

for i in range(8, 9):
    if i == 7 or i == 18:
        continue
    print("-" * 75, f"video{i}", '-' * 75)
    delete_file("./FilesData/pointsL.csv")
    delete_file("./FilesData/pointsR.csv")
    delete_file("./FilesData/actualPointOfLeft.csv")
    delete_file("./FilesData/actualPointOfRight.csv")

    delete_file("LastLeft_X_Point.txt")
    delete_file("LastLeft_Y_Point.txt")
    delete_file("LastRight_X_Point.txt")
    delete_file("LastRight_Y_Point.txt")

    write_frame_count_from_file("./FilesData/LastFrameCountForLeft.txt", 1)
    write_frame_count_from_file("./FilesData/LastFrameCountForRight.txt", 1)
    if i <= 17:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
    else:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mov")
    count = 1
    start_time = 0  # skip first {start_time} seconds
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out5 = cv2.VideoWriter(f'OutputVideo/all{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    cv2.namedWindow("all", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            ret, new_frame = cap.read()
            if not ret:
                break
        except:
            continue
        # Update road detector
        count += 1

        seg_map, filtered_boxes, filtered_scores = roadEstimator(new_frame)
        combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage, NotAdded = roadEstimator.draw_2D(
            new_frame)

        mainImg = np.zeros_like(combined_img_Lane_segment)
        img = AddingSubImages(subImage=combined_img_Lane_segment, mainImage=mainImg, place="TL")
        img = AddingSubImages(subImage=combined_img_Lane_detection, mainImage=img, place="TR")
        img = AddingSubImages(subImage=NotAdded, mainImage=img, place="BR")
        img = AddingSubImages(subImage=FinaleOutputImage, mainImage=img, place="BL")

        cv2.imshow("all", img)
        out5.write(img)
    out5.release()
    print("-" * 130)
