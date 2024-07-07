import os
import cv2
import csv
import copy
import time
import random
import itertools
import numpy as np
from sympy import re
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev

segmentation_colors = np.array([[0, 0, 0],
                                [14, 209, 83],
                                [192, 67, 251]], dtype=np.uint8)

detection_color = (191, 255, 0)
num_horizon_points = 0
new_horizon_points = []
label = "car"

ORIGINAL_HORIZON_POINTS = np.float32([[571, 337], [652, 337]])


def generate_points_between(point1, point2):
    pointsY = abs(point2[0] - point1[0])
    x1, y1 = point1
    x2, y2 = point2
    step_x = (x2 - x1) / (pointsY + 1)
    step_y = (y2 - y1) / (pointsY + 1)
    points_x_y = [[int(x1 + i * step_x), int(y1 + i * step_y)] for i in range(1, pointsY + 1)]
    return points_x_y


def draw_line_and_points(point1, point2, img):
    points_x_y = generate_points_between(point1, point2)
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


def generate_lane_line_points(left_fit, right_fit, LeftPloty, RightPloty=None):
    try:
        left_fitx = left_fit[0] * LeftPloty ** 2 + left_fit[1] * LeftPloty + left_fit[2]
        if not RightPloty is None:
            right_fitx = right_fit[0] * RightPloty ** 2 + right_fit[1] * RightPloty + right_fit[2]
            return left_fitx, right_fitx
        else:
            return left_fitx
    except TypeError:
        print('The function failed to fit a line!')


def write_points_to_file(points, filename=""):
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(points)
    file.close()


def read_points_from_file(filename=""):
    points = []
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            reader = csv.reader(file)
            points = [[int(x), int(y)] for x, y in reader]
        file.close()
    return points


def read_frame_count_from_file(filename=""):
    val = 1
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            val = file.read()
        file.close()
    return int(val)


def read_val(filename=""):
    val = -1
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            val = file.read()
        file.close()
    return int(val)


def write_frame_count_from_file(filename="", val=""):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def write_val(filename="", val=""):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def read_Multi_Val(filename=""):
    vals = []
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            vals = file.read()
        file.close()
        vals = vals.split(",")
        for i in range(len(vals)):
            vals[i] = int(vals[i])
    return vals


def write_Multi_Val(filename="", val=[]):
    s = ""
    for i in val:
        s = s + str(i) + str(",")
    s = s[:-1]
    with open(filename, 'w') as file:
        file.write(str(s))
    file.close()


def isAroundCircle(x1, y1, x2, y2, Min_x=0, Mid_y=0, radius=3, CenterCheck=True):
    if x1 == -1 or x2 == -1 or y1 == -1 or y2 == -1:
        return False
    if CenterCheck:
        val = ((x1 - Min_x) ** 2 + (y1 - Mid_y) ** 2) ** 0.5
        if val <= 2:
            return False
    else:
        # print(radius)
        pass
    result = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    return result <= radius


def checkAbove(seg_map, y, x, position="mid"):
    if x > 0 and position == "Left" and (
            seg_map[y - 1][x - 1] == 1 or seg_map[y - 2][x - 1] == 1 or seg_map[y - 3][x - 1] == 1):
        return False
    if seg_map[y - 1][x] == 1 or seg_map[y - 2][x] == 1 or seg_map[y - 3][x] == 1 or seg_map[y - 4][x] == 1:
        return False
    if x + 1 < seg_map.shape[1] and position == "Right" and (
            seg_map[y - 1][x + 1] == 1 or seg_map[y - 2][x + 1] == 1 or seg_map[y - 3][x + 1] == 1):
        return False


def check_sudden_change(current_points, last_points, threshold=10):
    current_length = len(current_points)
    last_length = len(last_points)
    if last_length > 0:
        change_percentage = abs(current_length - last_length) / last_length * 100
        if change_percentage > threshold:
            return True
        else:
            return False
    else:
        return False
        print("Error: Last frame length is zero, cannot calculate percentage change.")


def check_sudden_change_distance(p1, p2, p3, p4, percentage_threshold=15):
    distance1 = abs(p1 - p2)
    distance2 = abs(p3 - p4)
    if distance1 == 0:
        return distance2 > 0
    percentage_change = abs(distance1 - distance2) / distance1 * 100
    return percentage_change > percentage_threshold


def LaneEq(LanePoints_x_y, bottomPoints, midPoint):
    LanePoints_x_y = np.array(LanePoints_x_y)
    LaneLine_fit = np.polyfit(LanePoints_x_y[:, 1], LanePoints_x_y[:, 0], 2)
    lane_polt_y = np.array([range(bottomPoints[1], midPoint[1] + 30, -1)])
    lane_fitx = generate_lane_line_points(LaneLine_fit, None, lane_polt_y, None, )
    lane_inds = np.concatenate(lane_fitx)
    slope = 2 * LaneLine_fit[0] * midPoint[1] + LaneLine_fit[1]
    return slope


def componentAnalys(img, leftPoints, midPointLeft, min_area=75):
    AllLanesPoints = []
    Slope = []
    analysis = cv2.connectedComponentsWithStats(img, 4, cv2.CV_32S)
    (totalLabels, label_ids, values, centroids) = analysis
    output = np.zeros((img.shape[0], img.shape[1]), dtype="uint8")
    for label in range(1, totalLabels):
        area = values[label, cv2.CC_STAT_AREA]
        if min_area <= area:
            mask = (label_ids == label)
            output[mask] = 255
            indices = np.nonzero(mask)
            AllLanesPoints.append(np.column_stack(indices).tolist())
    for LanePoints in AllLanesPoints:
        try:
            Slope.append(LaneEq(LanePoints, leftPoints, midPointLeft))
        except Exception as e:
            print('An error occurred at : componentAnalys2', e)
    return output.astype('uint8'), AllLanesPoints, Slope


def calculate_distance_x(points1, points2):
    distances = []
    for point1 in points1:
        min_dist = np.min(np.abs(np.array(points2)[:, 1] - point1[1]))  # Calculate x-axis distances
        distances.append(min_dist)
    return np.mean(distances)


def calculate_all_distances(AllLanesPoints):
    num_lines = len(AllLanesPoints)
    distance_matrix = np.zeros((num_lines, num_lines))
    for i, j in itertools.combinations(range(num_lines), 2):
        dist = calculate_distance_x(AllLanesPoints[i], AllLanesPoints[j])
        distance_matrix[i, j] = dist
        distance_matrix[j, i] = dist
    return distance_matrix


def plot_with_opencv1(LaneNames=[""], vals=[0]):
    colors = [(255, 0, 0), (0, 0, 255)]  # Define colors for different lines
    plot_height = 400
    plot_width = 600
    margin = 50
    line_thickness = 2
    font_scale = 1
    font_thickness = 2
    small_font_scale = 0.5
    small_font_thickness = 1

    plot_image = np.zeros((plot_height, plot_width, 3), dtype=np.uint8)
    try:
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(plot_image, 'L-R', (10, plot_image.shape[0] // 2), font, font_scale, (255, 255, 255),
                    font_thickness,
                    cv2.LINE_AA)
        plot_origin = (margin, plot_image.shape[0] - margin)
        cv2.line(plot_image, plot_origin, (plot_origin[0], plot_origin[1] - (plot_image.shape[0] - 2 * margin)),
                 (255, 255, 255), line_thickness)
        cv2.line(plot_image, plot_origin, (plot_origin[0] + (plot_image.shape[1] - 2 * margin), plot_origin[1]),
                 (255, 255, 255), line_thickness)

        for idx, (LaneName, val) in enumerate(zip(LaneNames, vals)):
            read_Multi_Vals_ = read_Multi_Val(
                f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt")
            read_Multi_Vals_ = read_Multi_Vals_[1:]
            read_Multi_Vals_.append(val)
            write_Multi_Val(
                f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt",
                read_Multi_Vals_)

            num_segments = len(read_Multi_Vals_)
            min_val = min(read_Multi_Vals_)
            max_val = max(read_Multi_Vals_)
            normalized_vals = [int(v / max_val * (plot_image.shape[0] - 2 * margin)) for v in read_Multi_Vals_]

            # Scale left lane's max_val to match right lane's max_val
            if idx == 0:  # Assuming left lane is the first in the list
                max_val *= vals[1] / vals[0]

            for i in range(1, len(normalized_vals)):
                cv2.line(plot_image,
                         (plot_origin[0] + (i - 1) * (plot_image.shape[1] - 2 * margin) // num_segments,
                          plot_origin[1] - normalized_vals[i - 1]),
                         (plot_origin[0] + i * (plot_image.shape[1] - 2 * margin) // num_segments,
                          plot_origin[1] - normalized_vals[i]),
                         colors[idx % len(colors)], line_thickness)

            cv2.putText(plot_image, LaneName, (plot_image.shape[1] // 2 - 80, 30 + idx * 30), font, font_scale,
                        colors[idx % len(colors)], font_thickness)
            cv2.putText(plot_image, f"{str(min_val)} L" if idx == 0 else f"{str(min_val)} R",
                        (10, plot_origin[1] - idx * 20), font, small_font_scale,
                        colors[idx % len(colors)], small_font_thickness)
            cv2.putText(plot_image, f"{str(max_val)} R" if idx == 0 else f"{str(max_val)} L",
                        (10, margin + idx * 20), font, small_font_scale,
                        colors[idx % len(colors)], small_font_thickness)

            # Calculate and plot slopes for the last 20 points
            if len(read_Multi_Vals_) > 1:
                slopes = []
                for i in range(max(1, len(read_Multi_Vals_) - 20), len(read_Multi_Vals_)):
                    x1 = (i - 1) * (plot_image.shape[1] - 2 * margin) // num_segments
                    y1 = normalized_vals[i - 1]
                    x2 = i * (plot_image.shape[1] - 2 * margin) // num_segments
                    y2 = normalized_vals[i]
                    slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
                    slopes.append(slope)

                slope_str = ", ".join(f"{slope:.2f}" for slope in slopes)
                cv2.putText(plot_image, f'Slopes: {slope_str}', (10, plot_image.shape[0] - 10 - idx * 20), font,
                            small_font_scale, colors[idx % len(colors)], small_font_thickness)
    except Exception as a:
        pass
        # cv2.imshow(f'Histogram Plot', plot_image)
    return plot_image


def plot_with_opencv2(LaneNames=[""], vals=[0], width=50):
    colors = [(255, 0, 0), (0, 0, 255)]  # Define colors for different lines
    plot_height = width
    plot_width = 100
    margin = 50
    line_thickness = 2
    font_scale = 1
    font_thickness = 2
    small_font_scale = 0.5
    small_font_thickness = 1

    plot_image = np.zeros((plot_height, plot_width, 3), dtype=np.uint8)
    try:
        font = cv2.FONT_HERSHEY_SIMPLEX
        # cv2.putText(plot_image, 'L-R', (plot_image.shape[1] // 2 - 50, 30), font, font_scale, (255, 255, 255),
        #             font_thickness, cv2.LINE_AA)
        plot_origin = (margin, plot_image.shape[0] - margin)

        cv2.line(plot_image, plot_origin, (plot_origin[0], margin), (255, 255, 255), line_thickness)
        cv2.line(plot_image, plot_origin, (plot_image.shape[1] - margin, plot_origin[1]), (255, 255, 255),
                 line_thickness)

        left_max_val = None
        right_max_val = None

        for idx, (LaneName, val) in enumerate(zip(LaneNames, vals)):
            read_Multi_Vals_ = read_Multi_Val(
                f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt")
            read_Multi_Vals_ = read_Multi_Vals_[1:]
            read_Multi_Vals_.append(val)
            write_Multi_Val(
                f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt",
                read_Multi_Vals_)

            num_segments = len(read_Multi_Vals_)
            min_val = min(read_Multi_Vals_)
            max_val = max(read_Multi_Vals_)

            if idx == 0:
                left_max_val = max_val
            elif idx == 1:
                right_max_val = max_val

            if left_max_val and right_max_val and idx == 0:
                # Scale left lane's max_val to match right lane's max_val
                scale_factor = right_max_val / left_max_val
                normalized_vals = [int(v * scale_factor / right_max_val * (plot_image.shape[0] - 2 * margin)) for v in
                                   read_Multi_Vals_]
            else:
                normalized_vals = [int(v / max_val * (plot_image.shape[0] - 2 * margin)) for v in read_Multi_Vals_]

            for i in range(1, len(normalized_vals)):
                cv2.line(plot_image,
                         (plot_origin[0] + (plot_image.shape[1] - 2 * margin) * idx // len(LaneNames),
                          plot_origin[1] - normalized_vals[i - 1]),
                         (plot_origin[0] + (plot_image.shape[1] - 2 * margin) * idx // len(LaneNames),
                          plot_origin[1] - normalized_vals[i]),
                         colors[idx % len(colors)], line_thickness)

            cv2.putText(plot_image, LaneName, (10, plot_image.shape[1] // 2 - 80 + idx * 30), font, font_scale,
                        colors[idx % len(colors)], font_thickness)
            cv2.putText(plot_image, f"{str(min_val)} L" if idx == 0 else f"{str(min_val)} R",
                        (plot_origin[0] + idx * 20, plot_image.shape[0] - 20), font, small_font_scale,
                        colors[idx % len(colors)], small_font_thickness)
            cv2.putText(plot_image, f"{str(max_val)} R" if idx == 0 else f"{str(max_val)} L",
                        (plot_origin[0] + idx * 20, margin), font, small_font_scale, colors[idx % len(colors)],
                        small_font_thickness)

            # Calculate and plot slopes for the last 20 points
            if len(read_Multi_Vals_) > 1:
                slopes = []
                for i in range(max(1, len(read_Multi_Vals_) - 20), len(read_Multi_Vals_)):
                    y1 = (i - 1) * (plot_image.shape[0] - 2 * margin) // num_segments
                    x1 = normalized_vals[i - 1]
                    y2 = i * (plot_image.shape[0] - 2 * margin) // num_segments
                    x2 = normalized_vals[i]
                    slope = (x2 - x1) / (y2 - y1) if (y2 - y1) != 0 else 0
                    slopes.append(slope)

                slope_str = ", ".join(f"{slope:.2f}" for slope in slopes)
                cv2.putText(plot_image, f'Slopes: {slope_str}',
                            (plot_image.shape[1] - 10 - idx * 20, plot_image.shape[0] - 10), font, small_font_scale,
                            colors[idx % len(colors)], small_font_thickness)
    except Exception as e:
        print(f"An error occurred: {e}")
        pass

    return plot_image


def plot_with_opencv3(LaneName="", val=0):
    read_Multi_Vals_ = read_Multi_Val(
        f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt")
    read_Multi_Vals_ = read_Multi_Vals_[1:]
    read_Multi_Vals_.append(val)
    write_Multi_Val(
        f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt",
        read_Multi_Vals_)

    num_segments = len(read_Multi_Vals_)
    plot_height = 400
    plot_width = 600
    margin = 50
    line_thickness = 2
    font_scale = 1
    font_thickness = 2
    small_font_scale = 0.5
    small_font_thickness = 1

    plot_image = np.zeros((plot_height, plot_width, 3), dtype=np.uint8)
    min_val = min(read_Multi_Vals_)
    max_val = max(read_Multi_Vals_)
    normalized_vals = [int(v / max_val * (plot_image.shape[0] - 2 * margin)) for v in read_Multi_Vals_]

    plot_origin = (margin, plot_image.shape[0] - margin)
    plot_width = plot_image.shape[1] - 2 * margin
    plot_height = plot_image.shape[0] - 2 * margin

    for i in range(1, len(normalized_vals)):
        cv2.line(plot_image,
                 (plot_origin[0] + (i - 1) * plot_width // num_segments, plot_origin[1] - normalized_vals[i - 1]),
                 (plot_origin[0] + i * plot_width // num_segments, plot_origin[1] - normalized_vals[i]),
                 (255, 255, 255), line_thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(plot_image, LaneName, (plot_image.shape[1] // 2 - 80, 30), font, font_scale, (255, 255, 255),
                font_thickness)
    cv2.putText(plot_image, 'L-R', (10, plot_image.shape[0] // 2), font, font_scale, (255, 255, 255), font_thickness,
                cv2.LINE_AA)
    cv2.line(plot_image, plot_origin, (plot_origin[0], plot_origin[1] - plot_height), (255, 255, 255), line_thickness)
    cv2.line(plot_image, plot_origin, (plot_origin[0] + plot_width, plot_origin[1]), (255, 255, 255), line_thickness)
    cv2.putText(plot_image, str(min_val) + " L", (10, plot_origin[1]), font, small_font_scale, (255, 255, 255),
                small_font_thickness)
    cv2.putText(plot_image, str(max_val) + " R", (10, plot_origin[1] - plot_height), font, small_font_scale,
                (255, 255, 255), small_font_thickness)

    # Calculate and plot slopes for the last 20 points
    if len(read_Multi_Vals_) > 1:
        slopes = []
        for i in range(max(1, len(read_Multi_Vals_) - 20), len(read_Multi_Vals_)):
            x1 = (i - 1) * plot_width // num_segments
            y1 = normalized_vals[i - 1]
            x2 = i * plot_width // num_segments
            y2 = normalized_vals[i]
            slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
            slopes.append(slope)

        slope_str = ", ".join(f"{slope:.2f}" for slope in slopes)
        cv2.putText(plot_image, f'Slopes: {slope_str}', (10, plot_image.shape[0] - 10), font, small_font_scale,
                    (255, 255, 255), small_font_thickness)

    cv2.imshow(f'Histogram Plot {LaneName}', plot_image)


def plot_with_opencv(shape, LaneNames=[""], vals=[0]):
    colors = [[255, 0, 0], [0, 0, 255]]
    plot_height = 50
    plot_width = shape[1]
    line_thickness = 2
    plot_image = np.zeros((plot_height, plot_width, 3), dtype=np.uint8)
    try:
        font = cv2.FONT_HERSHEY_SIMPLEX
        for idx, (LaneName, val) in enumerate(zip(LaneNames, vals)):
            read_Multi_Vals_ = read_Multi_Val(f"./FilesData/{LaneName}MultiPoints.txt")
            read_Multi_Vals_ = read_Multi_Vals_[1:]
            read_Multi_Vals_.append(val)
            write_Multi_Val(f"./FilesData/{LaneName}MultiPoints.txt", read_Multi_Vals_)
            for i in range(1, len(read_Multi_Vals_)):
                if read_Multi_Vals_[i] != 0:
                    cv2.circle(plot_image, (read_Multi_Vals_[i], len(read_Multi_Vals_) - i), 2, color=colors[idx],
                               thickness=2)
    except Exception as e:
        print(f"An error occurred plot_with_opencv: {e}")
        pass
    return plot_image


def process_points(seg_map, y, StartingLeftX, StartingRightX, FirstLeft_X, FirstRight_X, mid_X, mid_Y,
                   LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, LongLeft_X, LongLeft_Y,
                   LongRight_X, LongRight_Y, density, Thickness, LLPXYFL, RLPXYFL):
    Yrange = seg_map.shape[0] - len(LeftLastDetectedLinePoints_X_Y)
    indL, indR = seg_map.shape[0] - y, seg_map.shape[0] - y
    LeftCount = 0
    RightCount = 0
    for x in range(StartingLeftX - 1, -1, -1):
        if seg_map[y][x] == 2:
            if ((len(LeftLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.5) < y < seg_map.shape[0]) or
                    (len(LeftLinePoints_x_y_Found) == 0) and checkAbove(seg_map, y, x, "Left")):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or
                  isAroundCircle(x, y, LongLeft_X, LongLeft_Y, mid_X, mid_Y)):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or
                  isAroundCircle(x, y, LongRight_X, LongRight_Y, mid_X, mid_Y)):
                if FirstRight_X == -1:
                    LongRight_X = x
                ind = len(RightLinePoints_x_y_Found) - 1
                while ind >= 0 and RightLinePoints_x_y_Found[ind][1] == y and RightLinePoints_x_y_Found[ind][0] > x:
                    ind -= 1
                ind += 1
                if ind != len(RightLinePoints_x_y_Found):
                    RightLinePoints_x_y_Found.pop()
                FirstRight_X = LongRight_X = x
                LongRight_Y = y
                RightCount += 1
                RightLinePoints_x_y_Found.insert(ind, [x, y])
            elif (indL < len(LeftLastDetectedLinePoints_X_Y) and
                  isAroundCircle(x, y, LeftLastDetectedLinePoints_X_Y[indL][0],
                                 LeftLastDetectedLinePoints_X_Y[indL][1], radius=3)):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
            else:
                LLPXYFL.append([x, y])

    for x in range(StartingRightX, seg_map.shape[1]):
        if seg_map[y][x] == 2:
            if (len(RightLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.5) < y < seg_map.shape[0]) or (
                    len(RightLinePoints_x_y_Found) == 0) and checkAbove(seg_map, y, x, "Right"):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or
                  isAroundCircle(x, y, LongRight_X, LongRight_Y, mid_X, mid_Y)):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or
                  isAroundCircle(x, y, LongLeft_X, LongLeft_Y, mid_X, mid_Y)):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                ind = len(LeftLinePoints_x_y_Found) - 1
                while ind >= 0 and LeftLinePoints_x_y_Found[ind][1] == y and LeftLinePoints_x_y_Found[ind][0] < x:
                    ind -= 1
                ind += 1
                if ind != len(LeftLinePoints_x_y_Found):
                    LeftLinePoints_x_y_Found.pop()
                FirstLeft_X = LongLeft_X = x
                LongLeft_Y = y
                LeftCount += 1
                LeftLinePoints_x_y_Found.insert(ind, [x, y])
            elif (indR < len(RightLastDetectedLinePoints_X_Y) and
                  isAroundCircle(x, y, RightLastDetectedLinePoints_X_Y[indR][0],
                                 RightLastDetectedLinePoints_X_Y[indR][1], radius=3)):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
            else:
                RLPXYFL.append([x, y])
    return LongLeft_X, LongLeft_Y, FirstLeft_X, LongRight_X, LongRight_Y, FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map, LLPXYFL, RLPXYFL


def util_draw_seg(seg_map, image, alpha=0.5):
    global LeftLastDetectedLinePoints_X_Y, RightLastDetectedLinePoints_X_Y, LastLeft_X_POINT, LastLeft_Y_POINT
    global LastRight_X_POINT, LastRight_Y_POINT
    color_seg_map = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))

    midPointRight = [int(color_seg_map.shape[1] * 0.563), int(color_seg_map.shape[0] * 0.625)]
    midPointLeft = [int(color_seg_map.shape[1] * 0.438), int(color_seg_map.shape[0] * 0.625)]
    rightPoints = [int(color_seg_map.shape[1] * 0.96), int(color_seg_map.shape[0])]
    leftPoints = [int(color_seg_map.shape[1] * 0.04), int(color_seg_map.shape[0])]

    FinaleOutputImage = color_seg_map.copy()

    LeftConstantLinePoints_x_yT, _FinaleOutputImage = draw_line_and_points(leftPoints, midPointLeft, FinaleOutputImage)
    RightConstantLinePoints_x_yT, _FinaleOutputImage = draw_line_and_points(rightPoints, midPointRight,
                                                                            FinaleOutputImage)

    LeftConstantLinePoints_x_y = LeftConstantLinePoints_x_yT
    RightConstantLinePoints_x_y = RightConstantLinePoints_x_yT

    LeftConstantLinePoints_x_y = [LeftConstantLinePoints_x_y[0]] + [point for i, point in
                                                                    enumerate(LeftConstantLinePoints_x_y[1:], start=1)
                                                                    if
                                                                    point[1] != LeftConstantLinePoints_x_y[i - 1][1]]

    RightConstantLinePoints_x_y = [RightConstantLinePoints_x_y[0]] + [point for i, point in
                                                                      enumerate(RightConstantLinePoints_x_y[1:],
                                                                                start=1)
                                                                      if
                                                                      point[1] != RightConstantLinePoints_x_y[i - 1][1]]

    LeftConstantLinePoints_x_y = np.array(LeftConstantLinePoints_x_y)
    RightConstantLinePoints_x_y = np.array(RightConstantLinePoints_x_y)

    LeftLastDetectedLinePoints_X_Y = np.array(read_points_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.csv"))
    RightLastDetectedLinePoints_X_Y = np.array(read_points_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.csv"))
    FinaleOutputImage = color_seg_map.copy()
    for y in range(int(seg_map.shape[0] * 0.95), seg_map.shape[0]):
        for x in range(seg_map.shape[1]):
            if not checkIsRightSide(x, y, LeftConstantLinePoints_x_yT, midPointLeft[1], leftPoints[1]):
                if not seg_map[y][x] == 1:
                    seg_map[y][x] = -1
            if not checkIsLeftSide(x, y, RightConstantLinePoints_x_yT, midPointRight[1], rightPoints[1]):
                if not seg_map[y][x] == 1:
                    seg_map[y][x] = -1
    LLPXYFL = []
    RLPXYFL = []
    density = 30
    Thickness = 5
    LongLeft_X = -1
    LongLeft_Y = -1
    LongRight_X = -1
    LongRight_Y = -1
    LeftLinePoints_x_y_Found = []
    RightLinePoints_x_y_Found = []
    mid_Y = seg_map.shape[0] * 0.65
    DownMid = (leftPoints[0] + rightPoints[0]) // 2
    LastLeft_X_POINT = read_val("./FilesData/LastLeft_X_Point.txt")
    LastLeft_Y_POINT = read_val("./FilesData/LastLeft_Y_Point.txt")
    LastRight_X_POINT = read_val("./FilesData/LastRight_X_Point.txt")
    LastRight_Y_POINT = read_val("./FilesData/LastRight_Y_Point.txt")
    mid_X = (leftPoints[0] + rightPoints[0] + midPointLeft[0] + midPointRight[0]) // 4
    for y in range(seg_map.shape[0] - 1, int(seg_map.shape[0] * 0.55), -1):
        StartingLeftX_ = StartingRightX_ = mid_X
        if LastLeft_X_POINT == -1 or LastLeft_Y_POINT == -1 or LastRight_X_POINT == -1 or LastRight_Y_POINT == -1:
            StartingLeftX_ = StartingRightX_ = mid_X
        elif int(seg_map.shape[0] * 0.88) < y < seg_map.shape[0]:
            StartingLeftX_ = LastLeft_X_POINT + int(abs(leftPoints[0] - LastLeft_X_POINT) * 1.3)
            StartingRightX_ = LastRight_X_POINT - int(abs(rightPoints[0] - LastRight_X_POINT) * 0.94)
            if StartingLeftX_ >= seg_map.shape[1] or StartingLeftX_ < 0 or StartingRightX_ < 0 or StartingRightX_ >= \
                    seg_map.shape[1]:
                continue
        (_LongLeft_X, _LongLeft_Y, _FirstLeft_X, _LongRight_X, _LongRight_Y, _FirstRight_X, _LeftLinePoints_x_y_Found,
         _RightLinePoints_x_y_Found, _seg_map, _LLPXYFL, _RLPXYFL) = process_points(
            seg_map=seg_map, y=y, StartingLeftX=StartingLeftX_, StartingRightX=StartingRightX_,
            FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X, mid_Y=mid_Y,
            LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
            RightLinePoints_x_y_Found=RightLinePoints_x_y_Found, LongLeft_X=LongLeft_X,
            LongLeft_Y=LongLeft_Y, LongRight_X=LongRight_X, LongRight_Y=LongRight_Y, density=density,
            Thickness=Thickness, LLPXYFL=LLPXYFL, RLPXYFL=RLPXYFL)
        (LongLeft_X, LongLeft_Y, _FirstLeft_X, LongRight_X, LongRight_Y,
         _FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map, LLPXYFL, RLPXYFL) = \
            (_LongLeft_X, _LongLeft_Y, _FirstLeft_X, _LongRight_X, _LongRight_Y,
             _FirstRight_X, _LeftLinePoints_x_y_Found, _RightLinePoints_x_y_Found,
             _seg_map, _LLPXYFL, _RLPXYFL)

    imgg2 = np.zeros_like(seg_map)

    for i in LeftLinePoints_x_y_Found:
        imgg2[i[1], i[0]] = 255

    # imgg2 = errorRemoving(imgg2.astype('uint8'))
    imgg2, AllLeftLanesPoints, LeftSlope = componentAnalys(imgg2.astype('uint8'), leftPoints, midPointLeft)

    LeftLinePoints_x_y_Found = []
    for i in range(imgg2.shape[0]):
        for n in range(imgg2.shape[1]):
            if imgg2[i][n] == 255:
                LeftLinePoints_x_y_Found.append([n, i])

    imgg2 = np.zeros_like(seg_map)
    for i in RightLinePoints_x_y_Found:
        imgg2[i[1], i[0]] = 255

    # imgg2 = errorRemoving(imgg2.astype('uint8'))
    imgg2, AllRightLanesPoints, RightSlope = componentAnalys(imgg2.astype('uint8'), leftPoints, midPointLeft)

    RightLinePoints_x_y_Found = []
    for i in range(imgg2.shape[0]):
        for n in range(imgg2.shape[1]):
            if imgg2[i][n] == 255:
                RightLinePoints_x_y_Found.append([n, i])

    AllLanesPoints = copy.deepcopy(AllLeftLanesPoints)
    Slopes = copy.deepcopy(LeftSlope)
    for i in AllRightLanesPoints:
        AllLanesPoints.append(i)
    for i in RightSlope:
        Slopes.append(i)
    distance_matrix = calculate_all_distances(AllLanesPoints)
    # print('-' * 100)
    print(
        f"Distance Matrix len={len(distance_matrix)} | LeftLane={len(AllLeftLanesPoints)} | RightLane={len(AllRightLanesPoints)}:")
    for i, val in enumerate(AllLanesPoints):
        if i < len(Slopes):
            print(f'Area of {i + 1}={len(val)} | slope={Slopes[i]}, ', end='')
        else:
            print(f'Area of {i + 1} = {len(val)}, ', end='')
    print("")
    print(distance_matrix)
    # print('-' * 100)

    _ReadLeftLinePoints_x_y_Found = read_points_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfLeft.csv")
    if len(LeftLinePoints_x_y_Found) > 250 or not check_sudden_change(LeftLinePoints_x_y_Found,
                                                                      _ReadLeftLinePoints_x_y_Found):
        write_points_to_file(LeftLinePoints_x_y_Found,
                             "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfLeft.csv")
    NumberOfLeftFrames = read_frame_count_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForLeft.txt")
    if NumberOfLeftFrames < 15 and len(LeftLinePoints_x_y_Found) <= 100:
        if NumberOfLeftFrames >= 10:
            for i in _ReadLeftLinePoints_x_y_Found:
                LeftLinePoints_x_y_Found.append(i)
        else:
            LeftLinePoints_x_y_Found = _ReadLeftLinePoints_x_y_Found
        write_frame_count_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForLeft.txt",
            NumberOfLeftFrames + 1)
    else:
        write_frame_count_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForLeft.txt",
            1)

    _ReadRightLinePoints_x_y_Found = read_points_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfRight.csv")

    if len(RightLinePoints_x_y_Found) > 250 or not check_sudden_change(RightLinePoints_x_y_Found,
                                                                       _ReadRightLinePoints_x_y_Found):
        write_points_to_file(RightLinePoints_x_y_Found,
                             "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfRight.csv")
    NumberOfRightFrames = read_frame_count_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForRight.txt")
    if NumberOfRightFrames < 15 and len(RightLinePoints_x_y_Found) <= 100:
        if NumberOfRightFrames >= 10:
            for i in _ReadRightLinePoints_x_y_Found:
                RightLinePoints_x_y_Found.append(i)
        else:
            RightLinePoints_x_y_Found = _ReadRightLinePoints_x_y_Found
        write_frame_count_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForRight.txt",
            NumberOfRightFrames + 1)
    else:
        write_frame_count_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForRight.txt",
            1)

    for i in LeftLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (255, 0, 0), 2)
        for n in range(0, i[0] - 7):
            if seg_map[i[1] - 1][n] == 1:
                seg_map[i[1] - 1][n] = -11
            elif seg_map[i[1] - 1][n] == 2:
                seg_map[i[1] - 1][n] = -22

    for i in RightLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (0, 0, 255), 2)
        for n in range(i[0] + 7, seg_map.shape[1]):
            if seg_map[i[1] - 1][n] == 1:
                seg_map[i[1] - 1][n] = -11
            elif seg_map[i[1] - 1][n] == 2:
                seg_map[i[1] - 1][n] = -22

    for y in range(int(seg_map.shape[0] * 0.66)):
        for x in range(seg_map.shape[1]):
            if seg_map[y][x] == 1:
                seg_map[y][x] = -11
            elif seg_map[y][x] == 2:
                seg_map[y][x] = -22

    LeftLinePoints_x_y_Found = np.array(LeftLinePoints_x_y_Found)
    RightLinePoints_x_y_Found = np.array(RightLinePoints_x_y_Found)
    Ly = midPointLeft[1] + 20
    try:
        LeftLinePoints_x_y_Found_Below = LeftLinePoints_x_y_Found[LeftLinePoints_x_y_Found[:, 1] >= Ly]
        RightLinePoints_x_y_Found_Below = RightLinePoints_x_y_Found[RightLinePoints_x_y_Found[:, 1] >= Ly]
    except Exception as e:
        print(f"An error occurred Found_Below: {e}")
    try:
        left_fit = np.polyfit(LeftLinePoints_x_y_Found_Below[:, 1], LeftLinePoints_x_y_Found_Below[:, 0], 2)
        right_fit = np.polyfit(RightLinePoints_x_y_Found_Below[:, 1], RightLinePoints_x_y_Found_Below[:, 0], 2)

        Left_polt_y = np.array([range(leftPoints[1], midPointLeft[1] + 30, -1)])
        Right_polt_y = np.array([range(rightPoints[1], midPointRight[1] + 30, -1)])

        left_fitx, right_fitx = generate_lane_line_points(left_fit, right_fit, Left_polt_y, Right_polt_y)

        left_lane_inds = np.concatenate(left_fitx)
        right_lane_inds = np.concatenate(right_fitx)

        detectedLeftLanePoints = []
        ind = -1
        for i in left_lane_inds:
            ind = ind + 1
            if i > 0:
                detectedLeftLanePoints.append([int(i), Left_polt_y[0][ind]])
        for i in detectedLeftLanePoints:
            cv2.circle(FinaleOutputImage, (i[0], i[1]), 1, (0, 0, 0), 1)
            if int(seg_map.shape[0] * 0.85) <= i[1]:
                for n in range(0, i[0] - 7):
                    if seg_map[i[1] - 1][n] == 1:
                        seg_map[i[1] - 1][n] = -11
                    elif seg_map[i[1] - 1][n] == 2:
                        seg_map[i[1] - 1][n] = -22
        detectedRightLanePoints = []
        ind = -1
        for i in right_lane_inds:
            ind = ind + 1
            if i > 0:
                detectedRightLanePoints.append([int(i), Right_polt_y[0][ind]])
        for i in detectedRightLanePoints:
            cv2.circle(FinaleOutputImage, (i[0], i[1]), 1, (0, 0, 0), 1)
            if int(seg_map.shape[0] * 0.85) <= i[1]:
                for n in range(i[0] + 7, seg_map.shape[1]):
                    if seg_map[i[1] - 1][n] == 1:
                        seg_map[i[1] - 1][n] = -11
                    elif seg_map[i[1] - 1][n] == 2:
                        seg_map[i[1] - 1][n] = -22

        if len(LeftLinePoints_x_y_Found) > 0:
            write_val("./FilesData/LastLeft_X_Point.txt", detectedLeftLanePoints[0][0])
            write_val("./FilesData/LastLeft_Y_Point.txt", detectedLeftLanePoints[0][1])
        if len(RightLinePoints_x_y_Found) > 0:
            write_val("./FilesData/LastRight_X_Point.txt", detectedRightLanePoints[0][0])
            write_val("./FilesData/LastRight_Y_Point.txt", detectedRightLanePoints[0][1])

        laneSlopeImage = plot_with_opencv(seg_map.shape[:2], LaneNames=["LeftLane", "RightLane"],
                                          vals=[detectedLeftLanePoints[0][0], detectedRightLanePoints[0][0]])

        if len(LeftLinePoints_x_y_Found_Below) > 100:
            write_points_to_file(detectedLeftLanePoints,
                                 "./FilesData/PointsL.csv")
        if len(RightLinePoints_x_y_Found_Below) > 100:
            write_points_to_file(detectedRightLanePoints,
                                 "./FilesData/PointsR.csv")
        FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))
    except Exception as e:
        FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))
        laneSlopeImage = plot_image = np.zeros((400, 400, 3), dtype=np.uint8)
        print(f"An error occurred fit: {e}")
    try:
        color_seg_map_Lane_Segment = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))

        color_seg_map_Lane_Segment[seg_map > 0] = segmentation_colors[seg_map[seg_map > 0]]
        color_seg_map_Lane_Detection[seg_map > 1] = segmentation_colors[seg_map[seg_map > 1]]

        color_seg_map_Lane_Segment = cv2.resize(color_seg_map_Lane_Segment, (image.shape[1], image.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(color_seg_map_Lane_Detection, (image.shape[1], image.shape[0]))
        laneSlopeImage = cv2.resize(laneSlopeImage, (image.shape[1], image.shape[0]))
        if alpha == 0:
            combined_img_Lane_segment = np.hstack((image, color_seg_map_Lane_Segment))
            combined_img_Lane_detection = np.hstack((image, color_seg_map_Lane_Detection))
        else:
            combined_img_Lane_segment = cv2.addWeighted(image, alpha, color_seg_map_Lane_Segment, (1 - alpha), 0)
            combined_img_Lane_detection = cv2.addWeighted(image, alpha, color_seg_map_Lane_Detection, (1 - alpha),
                                                          0)
        return combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage, laneSlopeImage
    except Exception as e:
        print(f"An error occurred in segment: {e}")
        return combined_img_Lane_segment, combined_img_Lane_detection, image, laneSlopeImage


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


def nms_fast(bboxes, scores, iou_threshold=0.6):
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
