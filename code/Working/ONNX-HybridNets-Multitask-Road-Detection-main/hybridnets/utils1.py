import cv2
import numpy as np
from sympy import re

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
    points_x_y = [(int(x1 + i * step_x), int(y1 + i * step_y)) for i in range(1, pointsY + 1)]
    return points_x_y


def draw_line_and_points(point1, point2, img):
    points_x_y = generate_points_between(point1, point2)
    # Draw the line
    cv2.line(img, point1, point2, (255, 174, 0), 2)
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
    mid = seg_map.shape[1] // 2
    histogram = np.sum(seg_map[int(seg_map.shape[0] * 0.9):int(seg_map.shape[0] * 0.94),
                       int(seg_map.shape[1] * 0.05):int(seg_map.shape[1] * 0.95)], axis=0)
    print(int(seg_map.shape[1] * 0.05), "==", histogram, "==", int(seg_map.shape[1] * 0.05))

    midpoint = (leftPoints[0] + rightPoints[0]) // 2
    leftx_base = np.argmax(histogram[:midpoint - int(seg_map.shape[1] * 0.05)]) + int(seg_map.shape[1] * 0.05)
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    nWindows = 20
    margin = 20
    minPix = 30
    window_height = int((seg_map.shape[0] * 0.65) // nWindows)
    nonzero = []
    for y in range(int(seg_map.shape[0] * 0.625), seg_map.shape[0]):
        for x in range(seg_map.shape[1]):
            if seg_map[y][x] == 1:
                nonzero.append([x, y])
    nonzero = np.array(nonzero)
    nonZeroY = np.array(nonzero[:, 1])
    nonZeroX = np.array(nonzero[:, 0])
    nonzero = np.array((nonzero[:, 0], nonzero[:, 1]))
    leftx_current = leftx_base
    rightx_current = rightx_base
    left_lane_inds = []
    right_lane_inds = []
    # for y in range(int(seg_map.shape[0] * 0.625), seg_map.shape[0]):
    #     for x in range(seg_map.shape[1]):
    #         if x < mid:
    #             if seg_map[y][x] == 2:
    #                 LeftLinePoints_x_y_Found.append([x, y])
    #         else:
    #             if seg_map[y][x] == 2:
    #                 RightLinePoints_x_y_Found.append([x, y])

    # ##########################################################################
    _image1 = color_seg_map.copy()
    for window in range(nWindows):
        # Identify window boundaries in x and y (and right and left)
        win_y_low = seg_map.shape[0] - (window + 1) * window_height
        win_y_high = seg_map.shape[0] - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        # Draw the windows on the visualization image
        cv2.rectangle(_image1, (win_xleft_low, win_y_low),
                      (win_xleft_high, win_y_high), (0, 0, 255), 2)
        cv2.rectangle(_image1, (win_xright_low, win_y_low),
                      (win_xright_high, win_y_high), (255, 0, 0), 2)
        show = False
        if show:
            cv2.imshow("windows visualization for Land Line", _image1)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        good_left_inds = ((nonZeroY >= win_y_low) & (nonZeroY < win_y_high) &
                          (nonZeroX >= win_xleft_low) & (nonZeroX < win_xleft_high)).nonzero()[0]
        #           if window == nWindows-1 : print("window == nWindows-1")
        good_right_inds = ((nonZeroY >= win_y_low) & (nonZeroY < win_y_high) &
                           (nonZeroX >= win_xright_low) & (nonZeroX < win_xright_high)).nonzero()[0]
        # Append these indices to the lists
        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        # If you found > minPix pixels, recenter next window ###
        # (`right` or `leftx_current`) on their mean position ###
        if len(good_left_inds) > minPix:
            leftx_current = int(np.mean(nonZeroX[good_left_inds]))
        if len(good_right_inds) > minPix:
            rightx_current = int(np.mean(nonZeroX[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    leftx = nonZeroX[left_lane_inds]
    lefty = nonZeroY[left_lane_inds]
    rightx = nonZeroX[right_lane_inds]
    righty = nonZeroY[right_lane_inds]
    left_lane_inds = np.column_stack((leftx, lefty))
    right_lane_inds = np.column_stack((rightx, righty))
    # ##########################################################################

    # print(LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found)
    LeftLinePoints_x_y_Found = left_lane_inds.tolist()
    RightLinePoints_x_y_Found = right_lane_inds.tolist()
    for i in LeftLinePoints_x_y_Found:
        cv2.circle(_image, i, 1, (255, 0, 0), 1)
    for i in RightLinePoints_x_y_Found:
        cv2.circle(_image, i, 1, (0, 0, 255), 2)
    cv2.imshow("--", _image)
    cv2.waitKey(0)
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
        for i in left_lane_inds:
            ind = ind + 1
            if i > 0:
                detectedLeftLanePoints.append([int(i), polt_y[0][ind]])

        detectedRightLanePoints = []
        ind = -1
        for i in right_lane_inds:
            ind = ind + 1
            if i > 0:
                detectedLeftLanePoints.append([int(i), polt_y[0][ind]])

        for i in detectedLeftLanePoints:
            cv2.circle(_image, (i[0], i[1]), 1, (0, 0, 0), 1)
        for i in detectedRightLanePoints:
            cv2.circle(_image, (i[0], i[1]), 1, (255, 0, 217), 2)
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
