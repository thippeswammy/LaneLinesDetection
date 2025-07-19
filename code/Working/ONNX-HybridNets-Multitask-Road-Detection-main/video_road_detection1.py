import os

import cv2

from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_frame_count_from_file(filename="LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))


# Initialize road detector
model_path = "./models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "./models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)  # Remove unused nodes
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5)
for i in range(16, 17):
    if i == 5 or i == 6:
        continue
    print("-" * 75, f"video{i}", '-' * 75)
    delete_file("pointsL.csv")
    delete_file("pointsR.csv")
    write_frame_count_from_file("LastFrameCount.txt", 1)
    # cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
    cap = cv2.VideoCapture(f"D:\downloadFiles\\front_3\\video{i}.mp4")
    start_time = 0  # skip first {start_time} seconds
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    out1 = cv2.VideoWriter(f'OutputVideo/videoNOnlyLinesConstant{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (1280, 720))
    out2 = cv2.VideoWriter(f'OutputVideo/videoNOnlyLinesNonConstant{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (1280, 720))
    cv2.namedWindow("Road Detections", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Smooth Curve Between Nearly Parallel Lines", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Road all Line Detections =", cv2.WINDOW_NORMAL)
    count = 0
    # cv2.namedWindow("Road DetectionsNonConstant", cv2.WINDOW_NORMAL)
    while cap.isOpened():
        # Press key q to stop
        if cv2.waitKey(1) == ord('q'):
            break
        try:
            # Read frame from the video
            ret, new_frame = cap.read()
            if not ret:
                break
        except:
            continue
        # count += 1
        # if count < 70:
        #     continue
        # Update road detector
        new_frame = cv2.imread(r"D:\WhatsApp\road1.png")
        seg_map, filtered_boxes, filtered_scores = roadEstimator(new_frame)
        combined_img, Img, SmoothCurveImage = roadEstimator.draw_2D(new_frame)

        cv2.imshow("Road all Line Detections =", combined_img)
        cv2.imshow("Road Detections", Img)
        cv2.imshow('Smooth Curve Between Nearly Parallel Lines', SmoothCurveImage)
        out1.write(Img)
        out2.write(SmoothCurveImage)
    out1.release()
    out2.release()
    print("-" * 130)
