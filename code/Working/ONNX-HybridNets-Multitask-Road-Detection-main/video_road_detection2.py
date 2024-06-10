import cv2
import os
from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_frame_count_from_file(filename="LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


# Initialize road detector
model_path = "./models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)  # Remove unused nodes
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5)
for i in range(5, 22):
    print("-" * 75, f"video{i}", '-' * 75)
    delete_file("PointsL.csv")
    delete_file("PointsR.csv")
    delete_file("actualPointOfLeft.csv")
    delete_file("actualPointOfLeft.csv")
    write_frame_count_from_file("LastFrameCountForLeft.txt", 1)
    write_frame_count_from_file("LastFrameCountForRight.txt", 1)
    cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
    start_time = 0  # skip first {start_time} seconds
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out1 = cv2.VideoWriter(f'OutputVideo/videoNOnlyLinesConstant{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    out2 = cv2.VideoWriter(f'OutputVideo/videoNOnlyLinesNonConstant{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    cv2.namedWindow("Road Detections", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Smooth Curve Between Nearly Parallel Lines", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Road all Line Detections =", cv2.WINDOW_NORMAL)
    # cv2.namedWindow("Road DetectionsNonConstant", cv2.WINDOW_NORMAL)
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
