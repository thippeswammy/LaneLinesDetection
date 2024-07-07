import cv2
import os
from hybridnets import HybridNets, optimized_model


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


def write_frame_count_from_file(filename="./FilesData/LastFrameCount.txt", val=1):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


# Initialize road detector
model_path = "./models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"
optimized_model(model_path)  # Remove unused nodes
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5)
for i in range(1, 20):
    if i == 4 or i == 5:
        continue
    print("-" * 75, f"video{i}", '-' * 75)
    delete_file("./FilesData/pointsL.csv")
    delete_file("./FilesData/pointsR.csv")
    delete_file("./FilesData/actualPointOfLeft.csv")
    delete_file("./FilesData/actualPointOfRight.csv")
    write_frame_count_from_file("./FilesData/LastFrameCountForLeft.txt", 1)
    write_frame_count_from_file("./FilesData/LastFrameCountForRight.txt", 1)
    if i <= 17:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
    else:
        cap = cv2.VideoCapture(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mov")

    start_time = 0  # skip first {start_time} seconds
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * 30)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out1 = cv2.VideoWriter(f'OutputVideo/videoLinesDetection{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    out2 = cv2.VideoWriter(f'OutputVideo/videoLinesRoadSegment{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    out3 = cv2.VideoWriter(f'OutputVideo/videoFinaleOutputImage{i}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20,
                           (frame_width, frame_height))
    cv2.namedWindow("Road Segmentation", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Road Lanes Detections", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Finale Output Image", cv2.WINDOW_NORMAL)
    # cv2.namedWindow("Road DetectionsNonConstant", cv2.WINDOW_NORMAL)
    count = 1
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
        if count < 45:
            continue
        seg_map, filtered_boxes, filtered_scores = roadEstimator(new_frame)
        combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage,_ = roadEstimator.draw_2D(new_frame)

        cv2.imshow("Road Segmentation", combined_img_Lane_segment)
        cv2.imshow("Road Lanes Detections", combined_img_Lane_detection)
        cv2.imshow("Finale Output Image", FinaleOutputImage)
        out1.write(combined_img_Lane_segment)
        out2.write(combined_img_Lane_detection)
        out2.write(FinaleOutputImage)
    out1.release()
    out2.release()
    out3.release()
    print("-" * 130)
