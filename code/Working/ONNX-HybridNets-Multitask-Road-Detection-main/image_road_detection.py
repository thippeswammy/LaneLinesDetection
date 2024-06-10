import cv2
from imread_from_url import imread_from_url
import os
from hybridnets import HybridNets, optimized_model

model_path = "models/hybridnets_384x512/hybridnets_384x512.onnx"
anchor_path = "models/hybridnets_384x512/anchors_384x512.npy"


def delete_file(filename):
    if os.path.exists(filename):
        os.remove(filename)


delete_file("pointsL.csv")
delete_file("pointsR.csv")
# Initialize road detector
optimized_model(model_path)  # Remove unused nodes
roadEstimator = HybridNets(model_path, anchor_path, conf_thres=0.5, iou_thres=0.5)

# img = imread_from_url(
#     "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5b/2021-02-23_Tuesday_16.02.01-16.11.18_UTC-3_Route_S-40_"
#     "%28Chile%29.webm/1920px--2021-02-23_Tuesday_16.02.01-16.11.18_UTC-3_Route_S-40_%28Chile%29.webm.jpg")


# Update road detector
for i in range(6, 7):
    img = cv2.imread(
        f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/test_images/test{i}.jpg")
    seg_map, filtered_boxes, filtered_scores = roadEstimator(img)
    combined_img, Img, curveImg = roadEstimator.draw_2D(img)
    cv2.namedWindow("Road Detections1", cv2.WINDOW_NORMAL)
    cv2.imshow("Road Detections1", combined_img)

    cv2.imshow("Road Detections2", Img)

    cv2.imshow(f"curveImg", curveImg)

    cv2.imwrite("output.jpg", combined_img)
    cv2.waitKey(0)
