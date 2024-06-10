import cv2
import numpy as np
from sympy import re
import csv
import os

# segmentation_colors = np.array([[0, 0, 0],
#                                 [255, 191, 0],
#                                 [192, 67, 251]], dtype=np.uint8)

segmentation_colors = np.array([[0, 0, 0],
                                [14, 209, 83],
                                [192, 67, 251]], dtype=np.uint8)
# print(segmentation_colors[1])
detection_color = (191, 255, 0)
label = "car"

ORIGINAL_HORIZON_POINTS = np.float32([[571, 337], [652, 337]])

num_horizon_points = 0
new_horizon_points = []


def generate_points_between(point1, point2):
    pointsY = abs(point2[0] - point1[0])
    # Extract coordinates of the two points_x_y
    x1, y1 = point1
    x2, y2 = point2
    # Calculate the step size for interpolation
    step_x = (x2 - x1) / (pointsY + 1)
    step_y = (y2 - y1) / (pointsY + 1)
    # Generate points_x_y using linear interpolation
    points_x_y = [[int(x1 + i * step_x), int(y1 + i * step_y)] for i in range(1, pointsY + 1)]
    return points_x_y


def draw_line_and_points(point1, point2, img):
    points_x_y = generate_points_between(point1, point2)
    # Draw the line
    cv2.line(img, point1, point2, (0, 204, 255), 2)
    return points_x_y, img


def checkIsRightSide(x, y, points_x_y, MinHeight, MaxHeight):
    if MinHeight < y < MaxHeight:
        for point in points_x_y:
            if point[1] == y:
                if x > point[0]:
                    return True
                else:
                    return False
        return False
    else:
        return False


def checkIsLeftSide(x, y, points_x_y, MinHeight, MaxHeight):
    if MinHeight < y < MaxHeight:
        for point in points_x_y:
            if point[1] == y:
                if x < point[0]:
                    return True
                else:
                    return False
        return False
    else:
        return False


def generate_lane_line_points(left_fit, right_fit, ploty):
    """
    returns the points of the polynomial fit of each lane
    """
    try:
        # 𝑥 = 𝐴𝑦 ** 2 + 𝐵𝑦 + 𝐶x
        left_fitx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]
        return left_fitx, right_fitx
    except TypeError:
        print('The function failed to fit a line!')


def write_points_to_file(points, filename="points.csv"):
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(points)
    print(f"Points have been written to {filename}")


def read_points_from_file(filename="points.csv"):
    points = []
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            reader = csv.reader(file)
            points = [[int(x), int(y)] for x, y in reader]
        print(f"Points have been read from {filename}")
    return points


def util_draw_seg(seg_map, image, alpha=0.5):
    color_seg_map = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))
    midPointLeft = [int(color_seg_map.shape[1] * 0.438), int(color_seg_map.shape[0] * 0.625)]
    midPointRight = [int(color_seg_map.shape[1] * 0.563), int(color_seg_map.shape[0] * 0.625)]

    _image = color_seg_map.copy()

    leftPoints = [int(color_seg_map.shape[1] * 0.04), int(color_seg_map.shape[0])]
    # cv2.circle(_image, leftPoints, 5, (0, 0, 255), 3)
    rightPoints = [int(color_seg_map.shape[1] * 0.96), int(color_seg_map.shape[0])]
    # cv2.circle(_image, rightPoints, 5, (0, 0, 255), 3)
    LeftLinePoints_x_y, _image = draw_line_and_points(leftPoints, midPointLeft, _image)
    RightLinePoints_x_y, _image = draw_line_and_points(rightPoints, midPointRight, _image)

    L_pointsXY = np.array(read_points_from_file("PointsL.csv"))
    R_pointsXY = np.array(read_points_from_file("PointsR.csv"))

    L_CombinedPointsX = []
    L_CombinedPointsY = []

    for i in LeftLinePoints_x_y:
        L_CombinedPointsX.append(i[0])
        L_CombinedPointsY.append(i[1])

    for i in range(len(L_CombinedPointsX)):
        cv2.circle(_image, (L_CombinedPointsX[i], L_CombinedPointsY[i]), 1, (72, 255, 0), 1)
    cv2.imshow("points1", _image)
    cv2.waitKey(0)
    if len(L_pointsXY) > 0:
        for i in L_pointsXY:
            L_CombinedPointsX.append(i[0])
            L_CombinedPointsY.append(i[1])
    for i in range(len(LeftLinePoints_x_y), len(L_CombinedPointsX)):
        cv2.circle(_image, (L_CombinedPointsX[i], L_CombinedPointsY[i]), 1, (72, 255, 0), 1)
    cv2.imshow("points2", _image)
    cv2.waitKey(0)

    R_CombinedPointsX = []
    R_CombinedPointsY = []

    for i in RightLinePoints_x_y:
        R_CombinedPointsX.append(i[0])
        R_CombinedPointsY.append(i[1])
    for i in range(len(R_CombinedPointsX)):
        cv2.circle(_image, (R_CombinedPointsX[i], R_CombinedPointsY[i]), 1, (72, 255, 0), 1)
    cv2.imshow("points3", _image)
    cv2.waitKey(0)
    if len(R_pointsXY) > 0:
        for i in R_pointsXY:
            R_CombinedPointsX.append(i[0])
            R_CombinedPointsY.append(i[1])
    for i in range(len(RightLinePoints_x_y), len(R_CombinedPointsX)):
        cv2.circle(_image, (R_CombinedPointsX[i], R_CombinedPointsY[i]), 1, (72, 255, 0), 1)
    cv2.imshow("points4", _image)
    cv2.waitKey(0)

    left_fit_combined = np.polyfit(L_CombinedPointsX, L_CombinedPointsY, 2)
    right_fit_combined = np.polyfit(R_CombinedPointsX, R_CombinedPointsY, 2)
    polt_y_combined = np.array([range(leftPoints[1], int(color_seg_map.shape[0] * 0.625), -1)])

    left_fitx_combined, right_fitx_combined = generate_lane_line_points(left_fit_combined, right_fit_combined,
                                                                        polt_y_combined)

    # left_lane_inds_combined = np.concatenate(left_fitx_combined)
    # right_lane_inds_combined = np.concatenate(right_fitx_combined)
    left_lane_inds_combined = left_fitx_combined
    right_lane_inds_combined = right_fitx_combined
    detectedLeftLanePointsCombined = []
    _image2 = color_seg_map.copy()
    ind = -1
    for i in left_lane_inds_combined[0]:
        ind = ind + 1
        if i > 0:
            detectedLeftLanePointsCombined.append([int(i), polt_y_combined[0][ind]])

    _image3 = color_seg_map.copy()
    for i in detectedLeftLanePointsCombined:
        cv2.circle(_image3, (i[0], i[1]), 1, (0, 100, 255), 1)
    cv2.imshow("_image31", _image3)
    cv2.waitKey(0)
    detectedRightLanePointsCombined = []
    ind = -1
    for i in right_lane_inds_combined[0]:
        ind = ind + 1
        if i > 0:
            detectedRightLanePointsCombined.append([int(i), polt_y_combined[0][ind]])

    for i in detectedRightLanePointsCombined:
        cv2.circle(_image3, (i[0], i[1]), 1, (0, 100, 255), 1)
    cv2.imshow("_image32", _image3)
    cv2.waitKey(0)
    # cv2.imshow("detectedRightLanePointsCombined", _image)
    # cv2.waitKey(0)
    # ################################################################################

    # LeftLinePoints_x_y_np = np.array(LeftLinePoints_x_y)
    # RightLinePoints_x_y_np = np.array(RightLinePoints_x_y)

    # yPoints = np.array([range(leftPoints[1], int(leftPoints[1] - midPointLeft[1]), -1)])
    # print(yPoints)

    color_seg_map = _image
    for y in range(seg_map.shape[0]):
        for x in range(seg_map.shape[1]):
            if not checkIsRightSide(x, y, LeftLinePoints_x_y, midPointLeft[1], leftPoints[1]):
                seg_map[y][x] = -1
            if not checkIsLeftSide(x, y, RightLinePoints_x_y, midPointRight[1], rightPoints[1]):
                seg_map[y][x] = -1

    # img = seg_map.copy()
    _image = color_seg_map.copy()
    LeftLinePoints_x_y_Found = []
    RightLinePoints_x_y_Found = []
    # mid = seg_map.shape[1] // 2
    mid = (leftPoints[0] + rightPoints[0] + midPointLeft[0] + midPointRight[0]) // 4
    Xrange = 3
    for y in range(seg_map.shape[0] - 1, int(seg_map.shape[0] * 0.625), -1):
        for x in range(seg_map.shape[1]):
            if x < mid:
                if seg_map[y][x] == 2:
                    if int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0] or len(LeftLinePoints_x_y_Found) == 0:
                        LeftLinePoints_x_y_Found.append([x, y])
                    elif LeftLinePoints_x_y_Found[-1][0] - Xrange < x < LeftLinePoints_x_y_Found[-1][0] + Xrange:
                        LeftLinePoints_x_y_Found.append([x, y])
                    elif len(RightLinePoints_x_y_Found) > 0 and RightLinePoints_x_y_Found[-1][0] - Xrange < x < \
                            RightLinePoints_x_y_Found[-1][0] + Xrange:
                        RightLinePoints_x_y_Found.append([x, y])
            else:
                if seg_map[y][x] == 2:
                    if int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0] or len(RightLinePoints_x_y_Found) == 0:
                        RightLinePoints_x_y_Found.append([x, y])
                    elif RightLinePoints_x_y_Found[-1][0] - Xrange < x < RightLinePoints_x_y_Found[-1][0] + Xrange:
                        RightLinePoints_x_y_Found.append([x, y])
                    elif len(LeftLinePoints_x_y_Found) > 0 and LeftLinePoints_x_y_Found[-1][0] - Xrange < x < \
                            LeftLinePoints_x_y_Found[-1][0] + Xrange:
                        LeftLinePoints_x_y_Found.append([x, y])

    # print(LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found)

    for i in LeftLinePoints_x_y_Found:
        cv2.circle(_image, i, 1, (255, 0, 0), 1)
    for i in RightLinePoints_x_y_Found:
        cv2.circle(_image, i, 1, (0, 0, 255), 2)
    # cv2.imshow("--", _image)
    # cv2.waitKey(0)
    LeftLinePoints_x_y_Found = np.array(LeftLinePoints_x_y_Found)
    RightLinePoints_x_y_Found = np.array(RightLinePoints_x_y_Found)
    try:
        left_fit = np.polyfit(LeftLinePoints_x_y_Found[:, 1], LeftLinePoints_x_y_Found[:, 0], 2)
        right_fit = np.polyfit(RightLinePoints_x_y_Found[:, 1], RightLinePoints_x_y_Found[:, 0], 2)
        # polt_y = np.array([range(leftPoints[1], int(leftPoints[1] - midPointLeft[1]), -1)])
        polt_y = np.array([range(leftPoints[1], int(color_seg_map.shape[0] * 0.625), -1)])

        left_fitx, right_fitx = generate_lane_line_points(left_fit, right_fit, polt_y)
        left_lane_inds = np.concatenate(left_fitx)
        right_lane_inds = np.concatenate(right_fitx)
        # print("==========>", left_lane_inds, right_lane_inds)
        # print("aaaaa", polt_y[0], "aaaaaaaaaaaaaaa")
        # polt_y = np.array([range(int(color_seg_map.shape[0] * 0.625), leftPoints[1], 1)])

        detectedLeftLanePoints = []
        ind = -1
        for i in left_lane_inds[:int(len(left_lane_inds) * 0.88)]:
            ind = ind + 1
            if i > 0:
                detectedLeftLanePoints.append([int(i), polt_y[0][ind]])

        for i in detectedLeftLanePoints:
            cv2.circle(_image, (i[0], i[1]), 1, (0, 0, 0), 1)
        for i in left_lane_inds[int(len(left_lane_inds) * 0.88):]:
            ind = ind + 1
            if i > 0:
                detectedLeftLanePoints.append([int(i), polt_y[0][ind]])

        detectedRightLanePoints = []
        ind = -1
        for i in right_lane_inds[:int(len(right_lane_inds) * 0.88)]:
            ind = ind + 1
            if i > 0:
                detectedRightLanePoints.append([int(i), polt_y[0][ind]])

        for i in detectedRightLanePoints:
            cv2.circle(_image, (i[0], i[1]), 1, (0, 0, 0), 1)

        for i in right_lane_inds[int(len(right_lane_inds) * 0.88):]:
            ind = ind + 1
            if i > 0:
                detectedRightLanePoints.append([int(i), polt_y[0][ind]])
        write_points_to_file(detectedLeftLanePoints, "pointsL.csv")
        write_points_to_file(detectedRightLanePoints, "pointsR.csv")
        # print("polt_y.shape", polt_y.shape)
        # print("polt_y.shape", polt_y.shape)
        # cv2.imshow("mid- output", _image)
        # cv2.imwrite("Output/test")
        # cv2.waitKey(0)

        color_seg_map[seg_map > 1] = segmentation_colors[seg_map[seg_map > 1]]
        color_seg_map = cv2.resize(color_seg_map, (image.shape[1], image.shape[0]))
        if alpha == 0:
            combined_img = np.hstack((image, color_seg_map))
        else:
            combined_img = cv2.addWeighted(image, alpha, color_seg_map, (1 - alpha), 0)
    except:
        return _image, cv2.resize(_image, (image.shape[1], image.shape[0]))

    return combined_img, cv2.resize(_image, (image.shape[1], image.shape[0]))


# Ref: https://github.com/datvuthanh/HybridNets/blob/d43b0aa8de2a1d3280084270d29cf4c7abf640ae/utils/plot.py#L52
def util_draw_detections(boxes, scores, image, text=True):
    tl = int(round(0.0015 * max(image.shape[0:2])))  # line thickness
    tf = max(tl, 1)  # font thickness
    for box, score in zip(boxes, scores):
        c1, c2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(image, c1, c2, detection_color, thickness=tl)
        if text:
            s_size = cv2.getTextSize(str('{:.0%}'.format(score)), 0, fontScale=float(tl) / 3, thickness=tf)[0]
            t_size = cv2.getTextSize(label, 0, fontScale=float(tl) / 3, thickness=tf)[0]
            c2 = c1[0] + t_size[0] + s_size[0] + 15, c1[1] - t_size[1] - 3
            cv2.rectangle(image, c1, c2, detection_color, -1)  # filled
            cv2.putText(image, '{}: {:.0%}'.format(label, score), (c1[0], c1[1] - 2), 0, float(tl) / 3,
                        [0, 0, 0],
                        thickness=tf, lineType=cv2.FONT_HERSHEY_SIMPLEX)
    return image


def util_draw_bird_eye_view(seg_map, hoizon_points=ORIGINAL_HORIZON_POINTS):
    img_h, img_w = seg_map.shape[:2]
    bird_eye_view_w, bird_eye_view_h = (img_h, img_h)
    offset = bird_eye_view_w / 2.5
    bird_eye_view_points = np.float32([[offset, bird_eye_view_h], [bird_eye_view_w - offset, bird_eye_view_h],
                                       [offset, 0], [bird_eye_view_w - offset, 0]])

    image_points = np.vstack((np.float32([[0, img_h], [img_w, img_h]]), hoizon_points))
    M = cv2.getPerspectiveTransform(image_points, bird_eye_view_points)
    bird_eye_seg_map = cv2.warpPerspective(seg_map, M, (bird_eye_view_w, bird_eye_view_h))
    return bird_eye_seg_map


# Ref: https://github.com/datvuthanh/HybridNets/blob/d43b0aa8de2a1d3280084270d29cf4c7abf640ae/utils/utils.py#L615
def transform_boxes(boxes, anchors):
    y_centers_a = (anchors[:, 0] + anchors[:, 2]) / 2
    x_centers_a = (anchors[:, 1] + anchors[:, 3]) / 2
    ha = anchors[:, 2] - anchors[:, 0]
    wa = anchors[:, 3] - anchors[:, 1]

    w = np.exp(boxes[:, 3]) * wa
    h = np.exp(boxes[:, 2]) * ha

    y_centers = boxes[:, 0] * ha + y_centers_a
    x_centers = boxes[:, 1] * wa + x_centers_a

    ymin = y_centers - h / 2.
    xmin = x_centers - w / 2.
    ymax = y_centers + h / 2.
    xmax = x_centers + w / 2.

    return np.vstack((xmin, ymin, xmax, ymax)).T


# Ref: https://python-ai-learn.com/2021/02/14/nmsfast/
def iou_np(box, boxes, area, areas):
    x_min = np.maximum(box[0], boxes[:, 0])
    y_min = np.maximum(box[1], boxes[:, 1])
    x_max = np.minimum(box[2], boxes[:, 2])
    y_max = np.minimum(box[3], boxes[:, 3])

    w = np.maximum(0, x_max - x_min + 1)
    h = np.maximum(0, y_max - y_min + 1)
    intersect = w * h

    iou_np = intersect / (area + areas - intersect)
    return iou_np


# Ref: https://python-ai-learn.com/2021/02/14/nmsfast/
def nms_fast(bboxes, scores, iou_threshold=0.5):
    areas = (bboxes[:, 2] - bboxes[:, 0] + 1) \
            * (bboxes[:, 3] - bboxes[:, 1] + 1)

    sort_index = np.argsort(scores)

    i = -1
    while len(sort_index) >= 1 - i:
        max_scr_ind = sort_index[i]
        ind_list = sort_index[:i]

        iou = iou_np(bboxes[max_scr_ind], bboxes[ind_list], \
                     areas[max_scr_ind], areas[ind_list])

        del_index = np.where(iou >= iou_threshold)
        sort_index = np.delete(sort_index, del_index)
        i -= 1

    bboxes = bboxes[sort_index]
    scores = scores[sort_index]

    return bboxes, scores


def get_horizon_points(image):
    cv2.namedWindow("Get horizon points", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Get horizon points", get_horizon_point)

    # Draw horizontal line
    image = cv2.line(image, (0, image.shape[0] // 2),
                     (image.shape[1], image.shape[0] // 2),
                     (0, 0, 251), 1)

    cv2.imshow("Get horizon points", image)

    num_lines = 0
    while True:

        if (num_lines == 0) and (num_horizon_points == 1):

            image = cv2.line(image, (0, image.shape[0]),
                             (new_horizon_points[0][0], new_horizon_points[0][1]),
                             (192, 67, 251), 3)

            image = cv2.circle(image, (new_horizon_points[0][0], new_horizon_points[0][1]),
                               5, (251, 191, 67), -1)

            cv2.imshow("Get horizon points", image)
            num_lines += 1

        elif (num_lines == 1) and (num_horizon_points == 2):

            image = cv2.line(image, (image.shape[1], image.shape[0]),
                             (new_horizon_points[1][0], new_horizon_points[1][1]),
                             (192, 67, 251), 3)

            image = cv2.circle(image, (new_horizon_points[1][0], new_horizon_points[1][1]),
                               5, (251, 191, 67), -1)

            cv2.imshow("Get horizon points", image)
            num_lines += 1
            break

        cv2.waitKey(100)

    cv2.waitKey(1000)
    cv2.destroyWindow("Get horizon points")

    horizon_points = np.float32(new_horizon_points)
    # print(f"horizon_points = np.{repr(horizon_points)}")

    return horizon_points


def get_horizon_point(event, x, y, flags, param):
    global num_horizon_points, new_horizon_points

    if event == cv2.EVENT_LBUTTONDBLCLK:
        new_horizon_points.append([x, y])
        num_horizon_points += 1
