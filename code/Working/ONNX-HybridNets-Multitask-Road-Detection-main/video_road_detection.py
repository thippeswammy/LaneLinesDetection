import os
import time
import cv2
import numpy as np
# import torch
# from ultralytics import YOLO
# import multiprocessing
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
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.6, iou_thres=0.6, providers=providers)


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
    print('=' * 75, 'Frame Numbers =', frame_number, '=' * 72)
    _, _, _ = roadEstimator(newFrameImg)
    Lane_segment_img, Lane_detection_img, Finale_output_img, not_added = roadEstimator.draw_2D(newFrameImg)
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
    return newFrameImg


def run(count):
    FileHandling()
    if count <= 16:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{count}.mp4")
    else:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{count}.mov")
    start_time = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out1 = cv2.VideoWriter(filename=f'OutputVideo/Detected{count}.avi', fourcc=cv2.VideoWriter_fourcc(*'XVID'), fps=20,
                           frameSize=(frame_width, frame_height))

    cv2.namedWindow("Detected", cv2.WINDOW_NORMAL)
    frame_number = 1
    while cap.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            ret, new_frame = cap.read()
            if not ret:
                break
        except:
            continue
        if frame_number >= 4:
            result = OnnxProcessing(new_frame, frame_number)
            cv2.putText(result, str(frame_number), (frame_width // 2 - 25, 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Detected", result)
            out1.write(result)
        frame_number = frame_number + 1
    out1.release()


if __name__ == "__main__":
    for i in range(7, 8):
        if 3 <= i <= 6:
            continue
        print("-" * 80, f"video{i}", '-' * 80)
        Start_time = time.time()
        run(i)
        print("<=" * 40, (time.time() - Start_time), "=>" * 40)
