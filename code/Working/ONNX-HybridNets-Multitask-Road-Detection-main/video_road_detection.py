import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

# from ultralytics import YOLO
from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_Multi_Val(filename="", vals=None):
    if vals is None:
        vals = []
    s = ""
    for val in vals:
        s = s + str(val) + str(",")
    s = s[:-1]
    with open(filename, 'w') as file:
        file.write(str(s))
    file.close()


def write_frame_count_from_file(filename="./FilesData/LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def AddingSubImages(subImage, mainImage, place="TL"):
    if len(subImage.shape) == 2:
        subImage = cv2.cvtColor(subImage, cv2.COLOR_GRAY2BGR)

    bird_h, bird_w = subImage.shape[:2]
    subImage = cv2.resize(subImage, (bird_w // 2, bird_h // 2))
    bird_h, bird_w = subImage.shape[:2]

    X_OffSet = 0
    Y_OffSet = 0
    if place == "TL":
        X_OffSet = 0
        Y_OffSet = 0
    elif place == "TR":
        X_OffSet = mainImage.shape[1] // 2
        Y_OffSet = 0
    elif place == "BR":
        X_OffSet = mainImage.shape[1] // 2
        Y_OffSet = mainImage.shape[0] // 2
    elif place == "BL":
        X_OffSet = 0
        Y_OffSet = mainImage.shape[0] // 2

    if Y_OffSet + bird_h > mainImage.shape[0]:
        bird_h = mainImage.shape[0] - Y_OffSet
        subImage = subImage[:bird_h, :]
    if X_OffSet + bird_w > mainImage.shape[1]:
        bird_w = mainImage.shape[1] - X_OffSet
        subImage = subImage[:, :bird_w]

    mainImage[Y_OffSet:Y_OffSet + bird_h, X_OffSet:X_OffSet + bird_w] = subImage
    return mainImage


# Initialize road detector
model_path = "models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)
providers = ['CUDAExecutionProvider']
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5, providers=providers)


# ZebraCrossingDetector = YOLO(
#     "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models"
#     "/ZebraCrossingTrain.pt")
# PersonDetector = YOLO(
#     "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models"
#     "/PersonTrain.pt")


def FileHandling():
    delete_file("./FilesData/pointsL.csv")
    delete_file("./FilesData/pointsR.csv")
    delete_file("./FilesData/actualPointOfLeft.csv")
    delete_file("./FilesData/actualPointOfRight.csv")

    delete_file("./FilesData/LastLeft_X_Point.txt")
    delete_file("./FilesData/LastLeft_Y_Point.txt")
    delete_file("./FilesData/LastRight_X_Point.txt")
    delete_file("./FilesData/LastRight_Y_Point.txt")

    write_frame_count_from_file("./FilesData/LastFrameCountForLeft.txt", 1)
    write_frame_count_from_file("./FilesData/LastFrameCountForRight.txt", 1)
    read_Multi_Val_ = [0] * 50
    write_Multi_Val("./FilesData/LeftLaneMultiPoints.txt", read_Multi_Val_)
    write_Multi_Val("./FilesData/RightLaneMultiPoints.txt", read_Multi_Val_)


def OnnxProcessing(newFrameImg, frame_number):
    print('=' * 73, 'Frame Numbers =', frame_number, '=' * 73)
    _, _, _ = roadEstimator(newFrameImg)
    Lane_segment_img, Lane_detection_img, Finale_output_img, not_added, seg_map = roadEstimator.draw_2D(newFrameImg)
    # results = PersonDetector.predict(newFrameImg, save=False, conf=0.7, stream=False)
    # for (x1, y1, x2, y2) in results[0].boxes.xyxy:
    #     x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    #     cv2.rectangle(Lane_segment_img, (x1, y1), (x2, y2), (255, 0, 255), 5)
    # results = ZebraCrossingDetector.predict(newFrameImg, save=False, conf=0.7, stream=False)
    # for (x1, y1, x2, y2) in results[0].boxes.xyxy:
    #     x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    #     cv2.rectangle(Lane_segment_img, (x1, y1), (x2, y2), (255, 255, 0), 5)
    main_img = np.zeros_like(Lane_segment_img)
    newFrameImg = AddingSubImages(subImage=Lane_segment_img, mainImage=main_img, place="TL")
    newFrameImg = AddingSubImages(subImage=Lane_detection_img, mainImage=newFrameImg, place="TR")
    newFrameImg = AddingSubImages(subImage=Finale_output_img, mainImage=newFrameImg, place="BL")
    if not_added is not None:
        newFrameImg = AddingSubImages(subImage=not_added, mainImage=newFrameImg, place="BR")
    return newFrameImg, seg_map


def calculate_iou(predicted_mask, ground_truth_mask, img, i):
    # cv2.imshow("predicted_mask", predicted_mask)
    # cv2.imshow("ground_truth_mask", ground_truth_mask)

    predicted_mask = (predicted_mask > 0.5).astype(np.uint8)
    ground_truth_mask = (ground_truth_mask > 0.5).astype(np.uint8)

    # print("calculate_iou=", np.unique(predicted_mask), np.unique(ground_truth_mask))
    # print("calculate_iou=", predicted_mask.shape, ground_truth_mask.shape, img.shape)

    overlay = img.copy()
    overlay[(predicted_mask == 1) & (ground_truth_mask == 1)] = [0, 255, 0]  # Green for true positives
    overlay[(predicted_mask == 0) & (ground_truth_mask == 1)] = [0, 0, 255]  # Red for false negatives
    overlay[(predicted_mask == 1) & (ground_truth_mask == 0)] = [255, 0, 0]  # Blue for false positives

    # cv2.imwrite(f"Outputs/images{i}.png", overlay)

    # Ensure masks are binary or contain class labels 1 and 2
    intersection = np.logical_and(predicted_mask == 1, ground_truth_mask == 1).sum()
    union = np.logical_or(predicted_mask == 1, ground_truth_mask == 1).sum()
    iou_class = intersection / union if union > 0 else 0

    return iou_class  # Average IoU over both classes


def run(count):
    FileHandling()
    if count <= 20:
        cap = cv2.VideoCapture(r"D:\downloadFiles\front_3\TestingVideo\originalVideo.mp4")
        cap2 = cv2.VideoCapture(r"D:\downloadFiles\front_3\TestingVideo\maskVideo.mp4")
    else:
        cap = cv2.VideoCapture(f"../../../InputVideo/video{count}.mov")
        cap2 = cv2.VideoCapture(f"../../../InputVideo/video{count}.mov")
    start_time = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out1 = cv2.VideoWriter(
        filename=f'OutputVideo/Detected{count}.avi',
        fourcc=cv2.VideoWriter_fourcc(*'XVID'),
        fps=20,
        frameSize=(frame_width, frame_height)
    )
    cv2.namedWindow("Detected", cv2.WINDOW_NORMAL)

    frame_number = 1
    total_iou = 0
    valid_frames = 0

    while cap.isOpened() and cap2.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            ret, new_frame = cap.read()
            ret, ground_truth = cap2.read()

            if not ret:
                break
        except:
            continue

        if frame_number >= 0:
            result, seg_map = OnnxProcessing(new_frame, frame_number)

            if (ground_truth is not None) and True:
                ground_truth = cv2.cvtColor(ground_truth, cv2.COLOR_BGRA2GRAY)
                ground_truth_binary = (ground_truth > 10).astype(np.uint8)
                ground_truth_binary_resized = cv2.resize(ground_truth_binary,
                                                         (seg_map.shape[1], seg_map.shape[0]),
                                                         interpolation=cv2.INTER_NEAREST
                                                         )
                # converted_image = np.zeros(
                #     (ground_truth_binary_resized.shape[0], ground_truth_binary_resized.shape[1], 3), dtype=np.uint8)
                # converted_image[ground_truth_binary_resized == 1] = [0, 0, 255]

                predicted_mask = seg_map.copy()

                new_frame = cv2.resize(new_frame, (seg_map.shape[1], seg_map.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)
                ground_truth = cv2.resize(ground_truth, (seg_map.shape[1], seg_map.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)

                # print(np.unique(predicted_mask), np.unique(ground_truth))
                # print(predicted_mask.shape, ground_truth.shape, new_frame.shape)

                iou = calculate_iou(predicted_mask, ground_truth, new_frame, frame_number)
                total_iou += iou
                valid_frames += 1

            cv2.putText(result, str(frame_number), (frame_width // 2 - 25, 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Detected", result)
            out1.write(result)
        frame_number += 1

    out1.release()

    # Calculate average IoU
    avg_iou = total_iou / valid_frames if valid_frames > 0 else 0
    print(f"Average IoU: {avg_iou:.4f}")
    return frame_number


def convert_seconds(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f'{int(hours)}H: {int(minutes)}Min: {int(secs)}s'


def redirect_console_output_to_file(file_name="txt"):
    # Save the original stdout so we can restore it later
    original_stdout = sys.stdout

    try:
        # Open the file in append mode
        with open(file_name, 'a') as file:
            # Redirect stdout to both the console and the file
            class Tee:
                def __init__(self, *files):
                    self.files = files

                def write(self, obj):
                    for f in self.files:
                        f.write(obj)
                        f.flush()

                def flush(self):
                    for f in self.files:
                        f.flush()

            tee = Tee(original_stdout, file)
            sys.stdout = tee
            console_input = sys.stdin.read()
            print(console_input)

    finally:
        # Restore original stdout
        sys.stdout = original_stdout


if __name__ == "__main__":
    for i in range(2, 3):
        # if 3 <= i <= 6:
        #     continue
        print("-" * 79, f"video{i}", '-' * 79)
        Start_time = time.time()
        frame_number = run(i)
        TimeSec = time.time() - Start_time
        print("<=" * 38, convert_seconds(TimeSec), "=>" * 38)
        print("<=" * 35, frame_number / TimeSec, 'Img/s', "=>" * 35)
        # redirect_console_output_to_file(file_name=f' console{i}.txt')
