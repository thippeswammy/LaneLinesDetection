import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import multiprocessing

from websocket import frame_buffer

from hybridnets import HybridNets, optimized_model

result_queue = multiprocessing.Queue()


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
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5)


def YoloModelLoading():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Load the model
    ZebraCrossingModel = YOLO(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models/ZebraCrossingTrain.pt")
    PersonModel = YOLO(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models/PersonTrain.pt")

    return ZebraCrossingModel, PersonModel


def FileHandling():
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


def YoloModelProcessing(source, models, device="cuda"):
    # global annotated_image2
    annotated_image1 = []
    results1 = models[0].predict(source, conf=0.75, device=device)
    for result in results1:
        annotated_image1 = result.plot()

    # results2 = models[1].predict(source, conf=0.75, device=device)
    # for result in results2:
    #     annotated_image2 = result.plot()
    if len(results1) > 0:
        result_queue.put(annotated_image1)
    else:
        result_queue.put(source)
    # return annotated_image1


def OnnxProcessing(newFrameImg):
    _, _, _ = roadEstimator(newFrameImg)
    Lane_segment_img, Lane_detection_img, Finale_output_img, not_added = roadEstimator.draw_2D(newFrameImg)
    main_img = np.zeros_like(Lane_segment_img)
    newFrameImg = AddingSubImages(subImage=Lane_segment_img, mainImage=main_img, place="TL")
    newFrameImg = AddingSubImages(subImage=Lane_detection_img, mainImage=newFrameImg, place="TR")
    newFrameImg = AddingSubImages(subImage=Finale_output_img, mainImage=newFrameImg, place="BL")
    newFrameImg = AddingSubImages(subImage=not_added, mainImage=newFrameImg, place="BR")
    result_queue.put(newFrameImg)
    # return newFrameImg


def run(count, Models):
    FileHandling()
    if count <= 17:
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

    while cap.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            ret, new_frame = cap.read()
            if not ret:
                break
        except:
            continue

        # imgO = OnnxProcessing(new_frame)
        # imgY = YoloModelProcessing(new_frame, Models)
        # global Results_
        # Results_=[]
        result_queue.empty()
        process1 = multiprocessing.Process(target=OnnxProcessing(new_frame))
        process2 = multiprocessing.Process(target=YoloModelProcessing(new_frame, Models))
        # Start the processes
        process1.start()
        process2.start()

        # Wait for both processes to complete
        process1.join()
        process2.join()
        #
        # imgO = Results_[0]
        # imgY = Results_[1]
        Results_ = []
        while not result_queue.empty():
            Results_.append(result_queue.get())
        cv2.imshow("all", Results_[0])
        if len(Results_) > 1:
            cv2.imshow("imgY", Results_[1])
        else:
            cv2.imshow("imgY", Results_[0])
        out4.write(Results_[0])
        out5.write(Results_[0])
    out4.release()
    out5.release()


if __name__ == "__main__":
    Model1, Model2 = YoloModelLoading()
    for i in range(1, 2):
        # print("-" * 75, f"video{count}", '-' * 75)
        Start = time.time()
        if i == 18:
            continue
        run(i, [Model1, Model2])
        print("<=" * 40, (time.time() - Start), "=>" * 40)
