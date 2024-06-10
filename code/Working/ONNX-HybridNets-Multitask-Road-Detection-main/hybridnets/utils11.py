import cv2
import numpy as np
from sympy import re
import csv
import os
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
from PIL import Image
from scipy import ndimage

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


def generate_lane_line_points(left_fit, right_fit, LeftPloty, RightPloty):
    try:
        left_fitx = left_fit[0] * LeftPloty ** 2 + left_fit[1] * LeftPloty + left_fit[2]
        right_fitx = right_fit[0] * RightPloty ** 2 + right_fit[1] * RightPloty + right_fit[2]
        return left_fitx, right_fitx
    except TypeError:
        print('The function failed to fit a line!')


def write_points_to_file(points, filename="../FilesData/points.csv"):
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(points)
    file.close()


def read_points_from_file(filename="../FilesData/points.csv"):
    points = []
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            reader = csv.reader(file)
            points = [[int(x), int(y)] for x, y in reader]
        file.close()
    return points


def read_frame_count_from_file(filename="../FilesData/LastFrameCount.txt"):
    val = 1
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            val = file.read()
        file.close()
    return int(val)


def write_frame_count_from_file(filename="../FilesData/LastFrameCount.txt", val=""):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def DrawingLineCurveLine(point1, point2, background_image, angle=180):
    average_points = (point1 + point2) / 2

    # Fit a curve through the average points
    coefficients = np.polyfit(average_points[:, 0], average_points[:, 1], deg=2)  # Quadratic fit
    x_values = np.linspace(min(average_points[:, 0]), max(average_points[:, 0]), 100)
    y_values = np.polyval(coefficients, x_values)

    # Rotate the background image
    rotated_background = ndimage.rotate(background_image, angle)  # Specify the angle of rotation

    # Plotting with rotated background image
    fig, ax = plt.subplots()
    ax.imshow(rotated_background,
              extent=[0, rotated_background.shape[1], 0,
                      rotated_background.shape[0]])  # Adjust extent based on image size
    ax.plot(point1[:, 0], point1[:, 1], '-o', label='Line 1')
    ax.plot(point2[:, 0], point2[:, 1], '-o', label='Line 2')
    ax.plot(average_points[:, 0], average_points[:, 1], '-o', label='Average Points')
    ax.plot(x_values, y_values, label='Smooth Curve')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Smooth Curve Between Nearly Parallel Lines')
    ax.legend()
    ax.grid(True)
    ax.invert_yaxis()  # To match the image coordinate system
    plt.show()
    return x_values, y_values, background_image


def interpolate_points(Point1, Point2):
    y_coordinate1 = Point1[:, 1]
    y_coordinate2 = Point2[:, 1]
    common_y_coordinate = np.intersect1d(y_coordinate1, y_coordinate2)
    x_coordinate1 = np.interp(common_y_coordinate, Point1[:, 1][::-1], Point1[:, 0][::-1])
    x_coordinate2 = np.interp(common_y_coordinate, Point2[:, 1][::-1], Point2[:, 0][::-1])
    return np.column_stack((x_coordinate1, common_y_coordinate)), np.column_stack((x_coordinate2, common_y_coordinate))


def isAroundCircle(x1, y1, x2, y2, Min_x, Mid_y, radius=3, CenterCheck=True):
    if x1 == -1 or x2 == -1 or y1 == -1 or y2 == -1:
        return False
    if CenterCheck:
        val = ((x1 - Min_x) ** 2 + (y1 - Mid_y) ** 2) ** 0.5
        if val <= 2:
            return False
    result = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    return result <= radius


def DrawingLineCurveLineCV(LeftPoint1, LeftPoint2, RightPoint1, RightPoint2, background_image, angle=0):
    LeftPoint1, LeftPoint2 = interpolate_points(LeftPoint1, LeftPoint2)
    RightPoint1, RightPoint2 = interpolate_points(RightPoint1, RightPoint2)

    LeftAverage_points = np.mean([LeftPoint1, LeftPoint2], axis=0)
    RightAverage_points = np.mean([RightPoint1, RightPoint2], axis=0)

    # Fit a curve through the average points
    LeftCoefficients = np.polyfit(LeftAverage_points[:, 0], LeftAverage_points[:, 1], deg=2)  # Quadratic fit
    RightCoefficients = np.polyfit(RightAverage_points[:, 0], RightAverage_points[:, 1], deg=2)  # Quadratic fit
    L_x_values = np.linspace(min(LeftAverage_points[:, 0]), max(LeftAverage_points[:, 0]), 100)
    R_x_values = np.linspace(min(RightAverage_points[:, 0]), max(RightAverage_points[:, 0]), 100)
    L_y_values = np.polyval(LeftCoefficients, L_x_values)
    R_y_values = np.polyval(RightCoefficients, R_x_values)

    # # Rotate the background image
    # Center = (background_image.shape[1] // 2, background_image.shape[0] // 2)  # Calculate Center of image
    # rotation_matrix = cv2.getRotationMatrix2D(Center, angle, 1.0)
    # rotated_background = cv2.warpAffine(background_image, rotation_matrix,
    #                                     (background_image.shape[1], background_image.shape[0]))

    # Convert background image to RGB format (for compatibility with cv2)
    # background_image_rgb = cv2.cvtColor(background_image, cv2.COLOR_BGR2RGB)

    # Create an empty background_image for plotting

    # Plot lines and curve on the background_image
    cv2.polylines(background_image, [LeftPoint1.astype(int)], isClosed=False, color=(255, 0, 0), thickness=1)
    cv2.polylines(background_image, [RightPoint1.astype(int)], isClosed=False, color=(255, 0, 0), thickness=1)
    cv2.polylines(background_image, [LeftPoint2.astype(int)], isClosed=False, color=(0, 255, 0), thickness=1)
    cv2.polylines(background_image, [RightPoint2.astype(int)], isClosed=False, color=(0, 255, 0), thickness=1)
    cv2.polylines(background_image, [LeftAverage_points.astype(int)], isClosed=False, color=(0, 0, 255), thickness=1)
    cv2.polylines(background_image, [RightAverage_points.astype(int)], isClosed=False, color=(0, 0, 255), thickness=1)

    # Plot curve
    # Left_curve_points = np.column_stack((L_x_values.astype(int), L_y_values.astype(int)))
    # Right_curve_points = np.column_stack((R_x_values.astype(int), R_y_values.astype(int)))
    # for i in range(len(Left_curve_points) - 1):
    #     cv2.line(background_image, tuple(Left_curve_points[i]), tuple(Left_curve_points[i + 1]), (255, 255, 255),
    #              thickness=2)
    # for i in range(len(Right_curve_points) - 1):
    #     cv2.line(background_image, tuple(Right_curve_points[i]), tuple(Right_curve_points[i + 1]), (255, 255, 255),
    #              thickness=2)

    LeftRegion_X_Y = []
    RightRegion_X_Y = []
    for i in range(len(L_y_values)):
        LeftRegion_X_Y.append([L_x_values[i], L_y_values[i]])
    for i in range(len(R_y_values)):
        RightRegion_X_Y.append([R_x_values[i], R_y_values[i]])
    return LeftRegion_X_Y, RightRegion_X_Y, background_image


# def process_points(seg_map, y, StartingLeftX, StartingRightX, FirstLeft_X, FirstRight_X, mid_X, mid_Y,
#                    LeftLinePoints_x_y_Found,
#                    RightLinePoints_x_y_Found, LongLeft_X, LongLeft_Y, LongRight_X, LongRight_Y, density, Thickness):
#     # Iterate from mid_X-1 to 0
#     LeftCount = 0
#     RightCount = 0
#     for x in range(StartingLeftX - 1, -1, -1):
#         if seg_map[y][x] == 2:
#             if (len(LeftLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0]) or (
#                     len(LeftLinePoints_x_y_Found) == 0):
#                 if FirstLeft_X == -1:
#                     LongLeft_X = x
#                 if LeftCount < Thickness:
#                     FirstLeft_X = x
#                     LongLeft_Y = y
#                     LeftCount += 1
#                     LeftLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#             elif isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongLeft_X,
#                                                                                                LongLeft_Y, mid_X,
#                                                                                                mid_Y):
#                 if FirstLeft_X == -1:
#                     LongLeft_X = x
#                 if LeftCount < Thickness:
#                     FirstLeft_X = x
#                     LongLeft_Y = y
#                     LeftCount += 1
#                     LeftLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#             elif len(RightLinePoints_x_y_Found) > 0 and (
#                     isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongRight_X,
#                                                                                                     LongRight_Y, mid_X,
#                                                                                                     mid_Y)):
#                 if FirstRight_X == -1:
#                     LongRight_X = x
#                 if x - LongRight_X < Thickness:
#                     FirstRight_X = x
#                     LongRight_Y = y
#                     # LongRight_X = x
#                     RightCount += 1
#                     RightLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#
#     # Iterate from mid_X to the end of the row
#     for x in range(StartingRightX, seg_map.shape[1]):
#         if seg_map[y][x] == 2:
#             if (len(RightLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0]) or (
#                     len(RightLinePoints_x_y_Found) == 0):
#                 if FirstRight_X == -1:
#                     LongRight_X = x
#                 if RightCount < Thickness:
#                     FirstRight_X = x
#                     LongRight_Y = y
#                     RightCount += 1
#                     RightLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#             elif isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongRight_X,
#                                                                                                  LongRight_Y, mid_X,
#                                                                                                  mid_Y):
#                 if FirstRight_X == -1:
#                     LongRight_X = x
#                 if RightCount < Thickness:
#                     FirstRight_X = x
#                     LongRight_Y = y
#                     RightCount += 1
#                     RightLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#             elif len(LeftLinePoints_x_y_Found) > 0 and (
#                     isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongLeft_X,
#                                                                                                   LongLeft_Y, mid_X,
#                                                                                                   mid_Y)):
#                 if FirstLeft_X == -1:
#                     LongLeft_X = x
#                 if x - LongLeft_X < Thickness:
#                     FirstLeft_X = x
#                     LongLeft_Y = y
#                     # LongLeft_X = x
#                     LeftCount += 1
#                     LeftLinePoints_x_y_Found.append([x, y])
#                 else:
#                     break
#
#     if LeftCount > Thickness:
#         print(LeftLinePoints_x_y_Found, LongLeft_X, "L")
#         cv2.waitKey(0)
#     if RightCount > Thickness:
#         print(RightLinePoints_x_y_Found, LongRight_X, "R")
#         cv2.waitKey(0)
#     # If the circle condition is not met, modify LeftLinePoints_x_y_Found and seg_map
#     if 1 == 0 and seg_map.shape[0] < y < seg_map.shape[0] * 0.72 and isAroundCircle(LongLeft_X, LongLeft_Y, LongRight_X,
#                                                                                     LongRight_Y, mid_X, mid_Y,
#                                                                                     radius=(y / seg_map.shape[
#                                                                                         0] * 0.65) * 10,
#                                                                                     CenterCheck=False):
#
#         LastLeftX_value = -1
#         while True:
#             if LeftLinePoints_x_y_Found[-1][1] == y:
#                 [x, y] = LeftLinePoints_x_y_Found.pop()
#                 if LastLeftX_value == -1:
#                     LastLeftX_value = x
#                 seg_map[y][x] = 1
#             else:
#                 LongLeft_X = LeftLinePoints_x_y_Found[-1][0]
#                 break
#
#         LastRightX_value = -1
#         while True:
#             if RightLinePoints_x_y_Found[-1][1] == y:
#                 [x, y] = RightLinePoints_x_y_Found.pop()
#                 if LastRightX_value == -1:
#                     LastRightX_value = x
#                 seg_map[y][x] = 1
#             else:
#                 LongRight_X = RightLinePoints_x_y_Found[-1][0]
#                 break
#         return process_points(seg_map=seg_map, y=y, StartingLeftX=LastLeftX_value, StartingRightX=LastRightX_value,
#                               FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X, mid_Y=mid_Y,
#                               LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
#                               RightLinePoints_x_y_Found=RightLinePoints_x_y_Found, LongLeft_X=LongLeft_X,
#                               LongLeft_Y=LongLeft_Y, LongRight_X=LongRight_X, LongRight_Y=LongRight_Y, density=density,
#                               Thickness=Thickness)
#
#     return LongLeft_X, LongLeft_Y, FirstLeft_X, LongRight_X, LongRight_Y, FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map

def process_points(seg_map, y, StartingLeftX, StartingRightX, FirstLeft_X, FirstRight_X, mid_X, mid_Y,
                   LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, LongLeft_X, LongLeft_Y,
                   LongRight_X, LongRight_Y, density, Thickness):
    # Iterate from mid_X-1 to 0
    LeftCount = 0
    RightCount = 0
    for x in range(StartingLeftX - 1, -1, -1):
        if seg_map[y][x] == 2:
            if (int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0]) or len(LeftLinePoints_x_y_Found) == 0:
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongLeft_X,
                                                                                               LongLeft_Y, mid_X,
                                                                                               mid_Y):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or isAroundCircle(x, y,
                                                                                                  LongRight_X,
                                                                                                  LongRight_Y,
                                                                                                  mid_X,
                                                                                                  mid_Y)):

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

    # Iterate from mid_X to the end of the row
    for x in range(StartingRightX, seg_map.shape[1]):
        if seg_map[y][x] == 2:
            if (len(RightLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.83) < y < seg_map.shape[0]) or (
                    len(RightLinePoints_x_y_Found) == 0):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif isAroundCircle(x, y, FirstRight_X, LongRight_Y, mid_X, mid_Y) or isAroundCircle(x, y, LongRight_X,
                                                                                                 LongRight_Y, mid_X,
                                                                                                 mid_Y):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
                else:
                    break
            elif (isAroundCircle(x, y, FirstLeft_X, LongLeft_Y, mid_X, mid_Y) or isAroundCircle(x, y,
                                                                                                LongLeft_X,
                                                                                                LongLeft_Y,
                                                                                                mid_X,
                                                                                                mid_Y)):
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

    # if LeftCount > Thickness:
    #     print(LeftLinePoints_x_y_Found, LongLeft_X, "L")
    #     cv2.waitKey(0)
    # if RightCount > Thickness:
    #     print(RightLinePoints_x_y_Found, LongRight_X, "R")
    #     cv2.waitKey(0)
    # If the circle condition is not met, modify LeftLinePoints_x_y_Found and seg_map
    if 1 == 0 and seg_map.shape[0] * 0.85 < y < seg_map.shape[0]:
        if isAroundCircle(LongLeft_X, LongLeft_Y, LongRight_X, LongRight_Y, mid_X, mid_Y,
                          radius=int((y / seg_map.shape[0] * 0.85) * 100), CenterCheck=False):
            LastLeftX_value = -1
            while True:
                if len(LeftLinePoints_x_y_Found) > 0 and LeftLinePoints_x_y_Found[-1][1] == y:
                    [x, y] = LeftLinePoints_x_y_Found.pop()
                    if LastLeftX_value == -1:
                        LastLeftX_value = x
                    # seg_map[y][x] = 1
                else:
                    if len(LeftLinePoints_x_y_Found) == 0:
                        LongLeft_X = -1
                    else:
                        LongLeft_X = LeftLinePoints_x_y_Found[-1][0]
                    break
            LastRightX_value = -1
            while True:
                if len(RightLinePoints_x_y_Found) > 0 and RightLinePoints_x_y_Found[-1][1] == y:
                    [x, y] = RightLinePoints_x_y_Found.pop()
                    if LastRightX_value == -1:
                        LastRightX_value = x
                    # seg_map[y][x] = 1
                else:
                    if len(RightLinePoints_x_y_Found) == 0:
                        LongRight_X = -1;
                    else:
                        LongRight_X = RightLinePoints_x_y_Found[-1][0]
                    break
            return process_points(seg_map=seg_map, y=y, StartingLeftX=LastLeftX_value,
                                  StartingRightX=LastRightX_value + 1,
                                  FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X, mid_Y=mid_Y,
                                  LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
                                  RightLinePoints_x_y_Found=RightLinePoints_x_y_Found, LongLeft_X=LongLeft_X,
                                  LongLeft_Y=LongLeft_Y, LongRight_X=LongRight_X, LongRight_Y=LongRight_Y,
                                  density=density,
                                  Thickness=Thickness)

    return LongLeft_X, LongLeft_Y, FirstLeft_X, LongRight_X, LongRight_Y, FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map


def check_sudden_change(current_points, last_points, threshold=20):
    """
    Check for a sudden change in the length of points.

    Parameters:
    current_points (list): List of points for the current frame.
    last_points (list): List of points for the last frame.
    threshold (float): Percentage change threshold to trigger an error.

    Returns:
    None
    """
    current_length = len(current_points)
    last_length = len(last_points)

    # Check if the last length is not zero to avoid division by zero
    if last_length > 0:
        # Calculate the percentage change
        change_percentage = abs(current_length - last_length) / last_length * 100

        # Print an error message if the change exceeds the threshold
        if change_percentage > threshold:
            print(f"Error: Sudden change in the length of points detected. Change: {change_percentage:.2f}%")
        else:
            print(f"Length change is within acceptable limits. Change: {change_percentage:.2f}%")
    else:
        print("Error: Last frame length is zero, cannot calculate percentage change.")


def util_draw_seg(seg_map, image, alpha=0.5):
    color_seg_map = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))

    midPointLeft = [int(color_seg_map.shape[1] * 0.438), int(color_seg_map.shape[0] * 0.625)]
    midPointRight = [int(color_seg_map.shape[1] * 0.563), int(color_seg_map.shape[0] * 0.625)]
    leftPoints = [int(color_seg_map.shape[1] * 0.04), int(color_seg_map.shape[0])]
    rightPoints = [int(color_seg_map.shape[1] * 0.96), int(color_seg_map.shape[0])]

    FinaleOutputImage = color_seg_map.copy()

    LeftConstantLinePoints_x_yT, FinaleOutputImage = draw_line_and_points(leftPoints, midPointLeft, FinaleOutputImage)
    RightConstantLinePoints_x_yT, FinaleOutputImage = draw_line_and_points(rightPoints, midPointRight,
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

    LeftLastDetectedLinePoints_X_Y = np.array(read_points_from_file("../FilesData/PointsL.csv"))
    RightLastDetectedLinePoints_X_Y = np.array(read_points_from_file("PointsR.csv"))

    if len(LeftLastDetectedLinePoints_X_Y) == 0:
        LeftLastDetectedLinePoints_X_Y = LeftConstantLinePoints_x_y
    if len(RightLastDetectedLinePoints_X_Y) == 0:
        RightLastDetectedLinePoints_X_Y = RightConstantLinePoints_x_y

    LeftRegion_X_Y, RightRegion_X_Y, SmoothCurveImage = DrawingLineCurveLineCV(LeftConstantLinePoints_x_y,
                                                                               LeftLastDetectedLinePoints_X_Y,
                                                                               RightConstantLinePoints_x_y,
                                                                               RightLastDetectedLinePoints_X_Y,
                                                                               color_seg_map.copy())

    color_seg_map = FinaleOutputImage
    for y in range(int(seg_map.shape[0] * 0.85), seg_map.shape[0]):
        for x in range(seg_map.shape[1]):
            if not checkIsRightSide(x, y, LeftConstantLinePoints_x_yT, midPointLeft[1], leftPoints[1]):
                seg_map[y][x] = -1
            if not checkIsLeftSide(x, y, RightConstantLinePoints_x_yT, midPointRight[1], rightPoints[1]):
                seg_map[y][x] = -1

    # for y in range(seg_map.shape[0]):
    #     for x in range(seg_map.shape[1]):
    #         if not checkIsRightSide(x, y, LeftRegion_X_Y, midPointLeft[1], leftPoints[1]):
    #             seg_map[y][x] = -1
    #         if not checkIsLeftSide(x, y, RightRegion_X_Y, midPointRight[1], rightPoints[1]):
    #             seg_map[y][x] = -1

    density = 30
    Thickness = 3
    LongLeft_X = -1
    LongRight_X = -1
    LongLeft_Y = -1
    LongRight_Y = -1
    FinaleOutputImage = color_seg_map.copy()
    LeftLinePoints_x_y_Found = []
    RightLinePoints_x_y_Found = []
    mid_X = (leftPoints[0] + rightPoints[0] + midPointLeft[0] + midPointRight[0]) // 4
    mid_Y = seg_map.shape[0] * 0.65
    DownMid = (leftPoints[0] + rightPoints[0]) // 2
    for y in range(seg_map.shape[0] - 1, int(seg_map.shape[0] * 0.625), -1):
        LongLeft_X, LongLeft_Y, _, LongRight_X, LongRight_Y, _, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map = process_points(
            seg_map=seg_map, y=y, StartingLeftX=mid_X, StartingRightX=mid_X,
            FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X, mid_Y=mid_Y,
            LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
            RightLinePoints_x_y_Found=RightLinePoints_x_y_Found, LongLeft_X=LongLeft_X,
            LongLeft_Y=LongLeft_Y, LongRight_X=LongRight_X, LongRight_Y=LongRight_Y, density=density,
            Thickness=Thickness)

    # NumberOfLeftFrames = read_frame_count_from_file("LastFrameCountForLeft.txt")
    # if NumberOfLeftFrames < 20 and (
    #         len(LeftLinePoints_x_y_Found) <= 65 or len(set(LeftLinePoints_x_y_Found[:][1])) <= 45):
    #     _LeftLinePoints_x_y_Found = read_points_from_file("actualPointOfLeft.csv")
    #     # LeftLinePoints_x = LeftLinePoints_x_y_Found[:, 0] - NumberOfLeftFrames * 3
    #     # LeftLinePoints_y = LeftLinePoints_x_y_Found[:, 1] - NumberOfLeftFrames * 2
    #     # LeftLinePoints_x_y_Found = np.column_stack((LeftLinePoints_x, LeftLinePoints_y))
    #     # LeftLinePoints_x_y_Found = LeftLinePoints_x_y_Found.tolist()
    #     write_frame_count_from_file("LastFrameCountForLeft.txt", NumberOfLeftFrames + 1)
    # else:
    #     write_frame_count_from_file("LastFrameCountForLeft.txt", 1)
    # if (len(set(LeftLinePoints_x_y_Found[:][1])) <= 30 and len(LeftLinePoints_x_y_Found) > 70 and len(
    #         LeftLinePoints_x_y_Found) < 120):
    #     for i in _LeftLinePoints_x_y_Found:
    #         LeftLinePoints_x_y_Found.append(i)
    # elif len(LeftLinePoints_x_y_Found) > 120:
    #     write_points_to_file(LeftLinePoints_x_y_Found, "actualPointOfLeft.csv")

    # NumberOfRightFrames = read_frame_count_from_file("LastFrameCountForRightt.txt")
    # if NumberOfLeftFrames < 20 and (
    #         len(RightLinePoints_x_y_Found) <= 65 or len(set(RightLinePoints_x_y_Found[:][1])) <= 45):
    #     _RightLinePoints_x_y_Found = read_points_from_file("actualPointOfRight.csv")
    #     # RightLinePoints_x = RightLinePoints_x_y_Found[:, 0] - NumberOfRightFrames * 3
    #     # RightLinePoints_y = RightLinePoints_x_y_Found[:, 1] - NumberOfRightFrames * 2
    #     # RightLinePoints_x_y_Found = np.column_stack((RightLinePoints_x, RightLinePoints_y))
    #     # RightLinePoints_x_y_Found = RightLinePoints_x_y_Found.tolist()
    #     write_frame_count_from_file("LastFrameCountForRight.txt", NumberOfRightFrames + 1)
    # else:
    #     write_frame_count_from_file("LastFrameCountForRight.txt", 1)
    # if (len(set(RightLinePoints_x_y_Found[:][1])) <= 30 and len(RightLinePoints_x_y_Found) > 70 and len(
    #         RightLinePoints_x_y_Found) < 120):
    #     for i in _RightLinePoints_x_y_Found:
    #         RightLinePoints_x_y_Found.append(i)
    # elif len(RightLinePoints_x_y_Found) > 120:
    #     write_points_to_file(RightLinePoints_x_y_Found, "actualPointOfRight.csv")

    NumberOfLeftFrames = read_frame_count_from_file("../FilesData/LastFrameCountForLeft.txt")
    # LeftLinePoints_x_y_Found = read_points_from_file("actualPointOfLeft.csv")
    if NumberOfLeftFrames < 20 and len(LeftLinePoints_x_y_Found) <= 50:
        if NumberOfLeftFrames >= 15:
            LeftLinePoints_x_y_Found = LeftLinePoints_x_y_Found + read_points_from_file(
                "../FilesData/actualPointOfLeft.csv")
        LeftLinePoints_x_y_Found = read_points_from_file("../FilesData/actualPointOfLeft.csv")
        # LeftLinePoints_x = LeftLinePoints_x_y_Found[:, 0] - NumberOfLeftFrames * 3
        # LeftLinePoints_y = LeftLinePoints_x_y_Found[:, 1] - NumberOfLeftFrames * 2
        # LeftLinePoints_x_y_Found = np.column_stack((LeftLinePoints_x, LeftLinePoints_y))
        # LeftLinePoints_x_y_Found = LeftLinePoints_x_y_Found.tolist()
        write_frame_count_from_file("./FilesData/LastFrameCountForLeft.txt", NumberOfLeftFrames + 1)
    else:
        write_frame_count_from_file("./FilesData/LastFrameCountForLeft.txt", 1)
    if len(LeftLinePoints_x_y_Found) > 100:
        write_points_to_file(LeftLinePoints_x_y_Found, "./FilesData/actualPointOfLeft.csv")

    NumberOfRightFrames = read_frame_count_from_file("./FilesData/LastFrameCountForRight.txt")
    # RightLinePoints_x_y_Found = read_points_from_file("actualPointOfRight.csv")
    if NumberOfRightFrames < 20 and len(RightLinePoints_x_y_Found) <= 50:
        if NumberOfRightFrames >= 15:
            RightLinePoints_x_y_Found = RightLinePoints_x_y_Found + read_points_from_file(
                "./FilesData/actualPointOfRight.csv")
        else:
            RightLinePoints_x_y_Found = read_points_from_file("./FilesData/actualPointOfRight.csv")
        # RightLinePoints_x = RightLinePoints_x_y_Found[:, 0] - NumberOfLeftFrames * 3
        # RightLinePoints_y = RightLinePoints_x_y_Found[:, 1] - NumberOfLeftFrames * 2
        # RightLinePoints_x_y_Found = np.column_stack((RightLinePoints_x, RightLinePoints_y))
        # RightLinePoints_x_y_Found = RightLinePoints_x_y_Found.tolist()
        write_frame_count_from_file("./FilesData/LastFrameCountForRight.txt", NumberOfRightFrames + 1)
    else:
        write_frame_count_from_file("./FilesData/LastFrameCountForRight.txt", 1)
    if len(RightLinePoints_x_y_Found) > 100:
        write_points_to_file(RightLinePoints_x_y_Found, "./FilesData/actualPointOfRight.csv")

    # left_X_point = read_frame_count_from_file("./FilesData/LastLeftXPoint.txt")
    # if NumberOfLeftFrames <= 2:
    #     if NumberOfRightFrames <= 7:
    #         _RightLanePoinst = RightLinePoints_x_y_Found[:, y > int(seg_map[0] * 0.82)]
    #         LeftLinePoints_x_y_Found = LeftLinePoints_x_y_Found + _RightLanePoinst
    #         pass
    # right_X_point = read_frame_count_from_file("./FilesData/LastRightXPoint.txt")
    # if NumberOfRightFrames <= 2:
    #     if NumberOfLeftFrames <= 7:
    #         _LeftLanePoinst = LeftLinePoints_x_y_Found[:, y > int(seg_map[0] * 0.82)]
    #         RightLinePoints_x_y_Found = LeftLinePoints_x_y_Found + _LeftLanePoinst
    #         pass

    # if NumberOrFrames < 10 and not (_RightPointDensity - int(
    #         _RightPointDensity * (0.17)) < len(RightLinePoints_x_y_Found) < _RightPointDensity + int(
    #     _RightPointDensity * (0.17))):
    #     RightLinePoints_x_y_Found = RightLastDetectedLinePoints_X_Y
    #     write_frame_count_from_file("LastFrameCount.txt", NumberOrFrames + 1)
    # else:
    #     if NumberOrFrames != 1:
    #         write_frame_count_from_file("LastFrameCount.txt", 1)

    for i in LeftLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (255, 0, 0), 2)
    for i in RightLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (0, 0, 255), 1)
    # cv2.imshow("poinst =", FinaleOutputImage)
    # cv2.waitKey(0)
    # if len(LeftLinePoints_x_y_Found) < 40:
    #     LeftLinePoints_x_y_Found = read_points_from_file("LeftLastDectedePoints.csv")
    # if len(RightLinePoints_x_y_Found) < 40:
    #     RightLinePoints_x_y_Found = read_points_from_file("RightLastDectedePoints.csv")
    # write_points_to_file(LeftLinePoints_x_y_Found, "LeftLastDectedePoints.csv")
    # write_points_to_file(RightLinePoints_x_y_Found, "RightLastDectedePoints.csv")

    LeftLinePoints_x_y_Found = np.array(LeftLinePoints_x_y_Found)
    RightLinePoints_x_y_Found = np.array(RightLinePoints_x_y_Found)
    Ly = midPointLeft[1] + 30
    try:
        LeftLinePoints_x_y_Found_Below = LeftLinePoints_x_y_Found[LeftLinePoints_x_y_Found[:, 1] >= Ly - 7]
        RightLinePoints_x_y_Found_Below = RightLinePoints_x_y_Found[RightLinePoints_x_y_Found[:, 1] >= Ly - 7]
    except Exception as e:
        print(e)
    # print(LeftLinePoints_x_y_Found_Below)
    try:


        left_fit = np.polyfit(LeftLinePoints_x_y_Found_Below[:, 1], LeftLinePoints_x_y_Found_Below[:, 0], 2)
        right_fit = np.polyfit(RightLinePoints_x_y_Found_Below[:, 1], RightLinePoints_x_y_Found_Below[:, 0], 2)

        # Left_polt_y = np.array([range(leftPoints[1], int(leftPoints[1] - midPointLeft[1]), -1)])
        #
        # polt_y = np.array([range(leftPoints[1], int(leftPoints[1] - midPointLeft[1]), -1)])
        # Left_polt_y = np.array(
        #     [range(leftPoints[1], int(midPointLeft[1]*1.3), -1)])
        # Right_polt_y = np.array(
        #     [range(rightPoints[1], int(midPointLeft[1]*1.3), -1)])
        #
        # Left_polt_y = np.array(
        #     [range(leftPoints[1], max(int(np.min(LeftLinePoints_x_y_Found[:, 1]) * 1.2), leftPoints[1] * 0.7), -1)])
        # Right_polt_y = np.array(
        #     [range(rightPoints[1], max(int(np.min(RightLinePoints_x_y_Found[:, 1]) * 1.2),rightPoints[1] * 0.7), -1)])
        #
        # Left_polt_y = np.array(
        #     [range(np.max(LeftLinePoints_x_y_Found[:, 1]), np.min(LeftLinePoints_x_y_Found[:, 1]), -1)])
        # Right_polt_y = np.array(
        #     [range(np.max(RightLinePoints_x_y_Found[:, 1]), np.min(RightLinePoints_x_y_Found[:, 1]), -1)])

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

        # for i in left_lane_inds[int(len(left_lane_inds) * 0.88):]:
        #     ind = ind + 1
        #     if i > 0:
        #         detectedLeftLanePoints.append([int(i), Left_polt_y[0][ind]])

        # _LeftPointDensity = LeftLastDetectedLinePoints_X_Y.shape[0]
        # NumberOrFrames = read_frame_count_from_file("LastFrameCount.txt")
        # if NumberOrFrames < 10 and not (len(detectedLeftLanePoints) < _LeftPointDensity + int(
        #     _LeftPointDensity * (0.1) / NumberOrFrames)):
        #     detectedLeftLanePoints = LeftLastDetectedLinePoints_X_Y.tolist()
        #     write_frame_count_from_file("LastFrameCount.txt", NumberOrFrames + 1)
        # else:
        #     if NumberOrFrames != 1:
        #         write_frame_count_from_file("LastFrameCount.txt", 1)

        for i in detectedLeftLanePoints:
            cv2.circle(FinaleOutputImage, (i[0], i[1]), 1, (0, 0, 0), 1)

        detectedRightLanePoints = []
        ind = -1
        for i in right_lane_inds:
            ind = ind + 1
            if i > 0:
                detectedRightLanePoints.append([int(i), Right_polt_y[0][ind]])

        # for i in right_lane_inds[int(len(right_lane_inds) * 0.88):]:
        #     ind = ind + 1
        #     if i > 0:
        #         detectedRightLanePoints.append([int(i), Left_polt_y[0][ind]])

        # _RightPointDensity = RightLastDetectedLinePoints_X_Y.shape[0]
        # NumberOrFrames = read_frame_count_from_file("LastFrameCount.txt")
        # if NumberOrFrames < 10 and not (len(detectedLeftLanePoints) < _RightPointDensity + int(
        #         _RightPointDensity * (0.1) / NumberOrFrames)):
        #     detectedRightLanePoints = RightLastDetectedLinePoints_X_Y.tolist()
        #     write_frame_count_from_file("LastFrameCount.txt", NumberOrFrames + 1)
        # else:
        #     if NumberOrFrames != 1:
        #         write_frame_count_from_file("LastFrameCount.txt", 1)
        for i in detectedRightLanePoints:
            cv2.circle(FinaleOutputImage, (i[0], i[1]), 1, (0, 0, 0), 1)

        count = 0
        cv2.circle(FinaleOutputImage, (seg_map.shape[1] - 5, int(seg_map.shape[0] * 0.85)), 1, (0, 196, 255), 2)
        for i in range(int(seg_map.shape[0] * 0.85), seg_map.shape[0]):
            count += 1
            if count % 50 == 0:
                cv2.circle(FinaleOutputImage, (seg_map.shape[1] - 5, i), 1, (0, 196, 255), 2)

        write_points_to_file(detectedLeftLanePoints, "./FilesData/PointsL.csv")
        write_points_to_file(detectedRightLanePoints, "./FilesData/PointsR.csv")

        color_seg_map_Lane_Segment = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))
        FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))

        color_seg_map_Lane_Segment[seg_map > 0] = segmentation_colors[seg_map[seg_map > 0]]
        color_seg_map_Lane_Detection[seg_map > 1] = segmentation_colors[seg_map[seg_map > 1]]

        color_seg_map_Lane_Segment = cv2.resize(color_seg_map_Lane_Segment, (image.shape[1], image.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(color_seg_map_Lane_Detection, (image.shape[1], image.shape[0]))

        if alpha == 0:
            combined_img_Lane_segment = np.hstack((image, color_seg_map_Lane_Segment))
            combined_img_Lane_detection = np.hstack((image, color_seg_map_Lane_Detection))
        else:
            combined_img_Lane_segment = cv2.addWeighted(image, alpha, color_seg_map_Lane_Segment, (1 - alpha), 0)
            combined_img_Lane_detection = cv2.addWeighted(image, alpha, color_seg_map_Lane_Detection, (1 - alpha), 0)
    except Exception as e:
        if len(RightLinePoints_x_y_Found) > 0:
            # Extract x and y coordinates from the found points
            RightLinePoints_x = len(set(point[0] for point in RightLinePoints_x_y_Found))
            RightLinePoints_y = len(set(point[1] for point in RightLinePoints_x_y_Found))
            print("RightLinePoints_x =", RightLinePoints_x, "RightLinePoints_y =", RightLinePoints_y,
                  "RightLinePoints_x_y_Found =", len(RightLinePoints_x_y_Found))
            # cv2.waitKey(0)
        if len(LeftLinePoints_x_y_Found) > 0:
            LeftLinePoints_x = len(set(point[0] for point in LeftLinePoints_x_y_Found))
            LeftLinePoints_y = len(set(point[1] for point in LeftLinePoints_x_y_Found))
            print("LeftLinePoints_x =", LeftLinePoints_x, "LeftLinePoints_y =", LeftLinePoints_y,
                  "LeftLinePoints_x_y_Found =", len(LeftLinePoints_x_y_Found))
        return combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage
    FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))
    return combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage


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
