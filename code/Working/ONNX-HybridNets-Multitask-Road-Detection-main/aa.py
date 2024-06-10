import os
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import threading
from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_frame_count_from_file(filename="./FilesData/LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))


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
# Set ONNX runtime to use CUDA
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5, providers=providers)

# Initialize person detector
personDetector = YOLO(
    "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\models/ZebraCrossingTrain.pt")


def RoadDetection(source):
    _, _, _ = roadEstimator(source)
    Lane_segment_img, Lane_detection_img, Finale_output_img, not_added = roadEstimator.draw_2D(source)
    main_img = np.zeros_like(Lane_segment_img)
    newFrameImg = AddingSubImages(subImage=Lane_segment_img, mainImage=main_img, place="TL")
    newFrameImg = AddingSubImages(subImage=Lane_detection_img, mainImage=newFrameImg, place="TR")
    newFrameImg = AddingSubImages(subImage=Finale_output_img, mainImage=newFrameImg, place="BL")
    newFrameImg = AddingSubImages(subImage=not_added, mainImage=newFrameImg, place="BR")
    # result_queue.put(newFrameImg)
    cv2.imshow("all", newFrameImg)


def PersonDetection(source):
    results = personDetector(source)
    annotated_image = source
    for result in results:
        annotated_image = result.plot()
        # result_queue.put(annotated_image)
    cv2.imshow("imgY", annotated_image)


def run(count):
    # result_queue_road = queue.Queue()
    # result_queue_person = queue.Queue()

    cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{count}.mov")
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # out4 = cv2.VideoWriter(filename=f'OutputVideo/imgY{count}.avi', fourcc=cv2.VideoWriter_fourcc(*'XVID'), fps=20,
    #                        frameSize=(frame_width, frame_height))
    # out5 = cv2.VideoWriter(filename=f'OutputVideo/all{count}.avi', fourcc=cv2.VideoWriter_fourcc(*'XVID'), fps=20,
    #                        frameSize=(frame_width, frame_height))

    cv2.namedWindow("imgY", cv2.WINDOW_NORMAL)
    cv2.namedWindow("all", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        if cv2.waitKey(1) == ord('q'):
            break

        ret, new_frame = cap.read()
        if not ret:
            break

        # RoadDetection(new_frame)
        # PersonDetection(new_frame)
        thread_road = threading.Thread(target=RoadDetection(new_frame))
        thread_person = threading.Thread(target=PersonDetection(new_frame))

        thread_road.start()
        thread_person.start()
        #
        thread_road.join()
        thread_person.join()
        # road_result = result_queue_road.get()
        # person_result = result_queue_person.get()

        # cv2.imshow("all", road_result)
        # cv2.imshow("imgY", person_result)
        # series=139.9257128238678s   threading=133.15686869621277s
        # out4.write(person_result)
        # out5.write(road_result)

    # out4.release()
    # out5.release()


if __name__ == "__main__":
    for i in range(19, 20):
        Start = time.time()
        if i == 18:
            continue
        run(i)
        print("<=" * 40, (time.time() - Start), "=>" * 40)
