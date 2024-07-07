import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import multiprocessing
from websocket import frame_buffer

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
model_path = "./models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)  # Remove unused nodes
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5,
                           providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
ZebraCrossingModel = YOLO(
    "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models"
    "/ZebraCrossingTrain.pt")
PersonModel = YOLO(
    "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models"
    "/PersonTrain.pt")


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
    read_Multi_Val_ = [0 for cc in range(50)]
    write_Multi_Val("./FilesData/LeftLaneMultiPoints.txt", read_Multi_Val_)
    write_Multi_Val("./FilesData/RightLaneMultiPoints.txt", read_Multi_Val_)


def OnnxProcessing(newFrameImg):
    _, _, _ = roadEstimator(newFrameImg)
    Lane_segment_img, Lane_detection_img, Finale_output_img, not_added = roadEstimator.draw_2D(newFrameImg)
    main_img = np.zeros_like(Lane_segment_img)
    newFrameImg = AddingSubImages(subImage=Lane_segment_img, mainImage=main_img, place="TL")
    newFrameImg = AddingSubImages(subImage=Lane_detection_img, mainImage=newFrameImg, place="TR")
    newFrameImg = AddingSubImages(subImage=Finale_output_img, mainImage=newFrameImg, place="BL")
    newFrameImg = AddingSubImages(subImage=not_added, mainImage=newFrameImg, place="BR")
    # Results_.append(newFrameImg)
    # cv2.imshow("all", newFrameImg)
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

    out4 = cv2.VideoWriter(filename=f'OutputVideo/imgY{count}.avi', fourcc=cv2.VideoWriter_fourcc(*'XVID'), fps=20,
                           frameSize=(frame_width, frame_height))
    out5 = cv2.VideoWriter(filename=f'OutputVideo/all{count}.avi', fourcc=cv2.VideoWriter_fourcc(*'XVID'), fps=20,
                           frameSize=(frame_width, frame_height))

    cv2.namedWindow("imgY", cv2.WINDOW_NORMAL)
    cv2.namedWindow("all", cv2.WINDOW_NORMAL)
    time = 0
    while cap.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            ret, new_frame = cap.read()
            if not ret:
                break
        except:
            continue
        # time += 1
        # if time < 50:
        #     continue
        imgO = OnnxProcessing(new_frame)
        imgY = YoloModelProcessing(new_frame, Models)

        cv2.imshow("all", imgO)
        # cv2.waitKey(0)
        cv2.imshow("imgY", imgY)
        print("[", time, "]")

        out5.write(imgO)
        out4.write(imgY)
    out5.release()
    out4.release()


if __name__ == "__main__":
    for i in range(7, 8):
        if 3 <= i <= 6:
            continue
        print("-" * 80, f"video{i}", '-' * 80)
        Start = time.time()
        run(i)
        print("<=" * 40, (time.time() - Start), "=>" * 40)
