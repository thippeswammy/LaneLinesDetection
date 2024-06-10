import os
import cv2
import csv
import time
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


def generate_lane_line_points(left_fit, right_fit, LeftPloty, RightPloty):
    try:
        left_fitx = left_fit[0] * LeftPloty ** 2 + left_fit[1] * LeftPloty + left_fit[2]
        right_fitx = right_fit[0] * RightPloty ** 2 + right_fit[1] * RightPloty + right_fit[2]
        return left_fitx, right_fitx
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


def write_frame_count_from_file(filename="", val=""):
    with open(filename, 'w') as file:
        file.write(str(val))
    file.close()


def write_val(filename="", val=""):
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

    # Check if the last length is not zero to avoid division by zero
    if last_length > 0:
        # Calculate the percentage change
        change_percentage = abs(current_length - last_length) / last_length * 100
        # Print an error message if the change exceeds the threshold
        if change_percentage > threshold:
            # print(f"Error: Sudden change in the length of points detected. Change: {change_percentage:.2f}%")
            return True
        else:
            # print(f"Length change is within acceptable limits. Change: {change_percentage:.2f}%")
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


def plot_with_opencv(LaneName="", val=0):
    # Create a blank image
    read_Multi_Vals_ = read_Multi_Val(
        f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt")

    read_Multi_Vals_ = read_Multi_Vals_[1:]
    read_Multi_Vals_.append(val)

    write_Multi_Val(
        f"F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/{LaneName}MultiPoints.txt",
        read_Multi_Vals_)

    plot_image = np.zeros((400, 600, 3), dtype=np.uint8)

    # min_val = min(read_Multi_Vals_)
    # for i in range(len(read_Multi_Vals_)):
    #     read_Multi_Vals_[i]=read_Multi_Vals_[i]-min_val+1

    min_val = min(read_Multi_Vals_)
    max_val = max(read_Multi_Vals_)
    normalized_vals = [int(val / max_val * (plot_image.shape[0] - 100)) for val in read_Multi_Vals_]

    plot_origin = (50, plot_image.shape[0] - 50)
    plot_width = 500
    plot_height = plot_image.shape[0] - 100

    for i in range(1, len(normalized_vals)):
        cv2.line(plot_image,
                 (plot_origin[0] + (i - 1) * plot_width // 50, plot_origin[1] - normalized_vals[i - 1]),
                 (plot_origin[0] + i * plot_width // 50, plot_origin[1] - normalized_vals[i]),
                 (255, 255, 255), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(plot_image, LaneName, (plot_image.shape[1] // 2 - 80, 30), font, 1, (255, 255, 255), 2)
    # cv2.putText(plot_image, 'Value', (plot_image.shape[1] // 2 - 50, plot_image.shape[0] - 10), font, 1,
    #             (255, 255, 255), 2)
    cv2.putText(plot_image, 'L-R', (10, plot_image.shape[0] // 2), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.line(plot_image, plot_origin, (plot_origin[0], plot_origin[1] - plot_height), (255, 255, 255), 2)
    cv2.line(plot_image, plot_origin, (plot_origin[0] + plot_width, plot_origin[1]), (255, 255, 255), 2)

    cv2.putText(plot_image, str(min_val) + " L", (10, plot_origin[1]), font, 0.5, (255, 255, 255), 1)
    cv2.putText(plot_image, str(max_val) + " R", (10, plot_origin[1] - plot_height), font, 0.5, (255, 255, 255), 1)

    cv2.imshow(f'Histogram Plot {LaneName}', plot_image)



def process_points(seg_map, y, StartingLeftX, StartingRightX, FirstLeft_X, FirstRight_X, mid_X, mid_Y,
                   LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, LongLeft_X, LongLeft_Y,
                   LongRight_X, LongRight_Y, density, Thickness, LLPXYFL, RLPXYFL):
    Yrange = seg_map.shape[0] - len(LeftLastTimeDetectedLinePoints_X_Y)
    indL, indR = seg_map.shape[0] - y, seg_map.shape[0] - y
    LeftCount = RightCount = 0
    for x in range(StartingLeftX - 1, -1, -1):
        if seg_map[y][x] == 2:
            if ((len(LeftLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.85) < y < seg_map.shape[0]) or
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
            elif (indL < len(LeftLastTimeDetectedLinePoints_X_Y) and
                  isAroundCircle(x, y, LeftLastTimeDetectedLinePoints_X_Y[indL][0],
                                 LeftLastTimeDetectedLinePoints_X_Y[indL][1], radius=3)):
                if FirstLeft_X == -1:
                    LongLeft_X = x
                if LeftCount < Thickness:
                    FirstLeft_X = x
                    LongLeft_Y = y
                    LeftCount += 1
                    LeftLinePoints_x_y_Found.append([x, y])
            else:
                LLPXYFL.append([x, y])
        # Iterate from mid_X to the end of the row

    for x in range(StartingRightX, seg_map.shape[1]):
        if seg_map[y][x] == 2:
            if (len(RightLinePoints_x_y_Found) < density and int(seg_map.shape[0] * 0.85) < y < seg_map.shape[0]) or (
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
            elif (indR < len(RightLastTimeDetectedLinePoints_X_Y) and
                  isAroundCircle(x, y, RightLastTimeDetectedLinePoints_X_Y[indR][0],
                                 RightLastTimeDetectedLinePoints_X_Y[indR][1], radius=3)):
                if FirstRight_X == -1:
                    LongRight_X = x
                if RightCount < Thickness:
                    FirstRight_X = x
                    LongRight_Y = y
                    RightCount += 1
                    RightLinePoints_x_y_Found.append([x, y])
            else:
                RLPXYFL.append([x, y])

        # LLP, RLP = [], []
        # for i in LeftLinePoints_x_y_Found[-1::-1]:
        #     if i[1] == y:
        #         LLP.append(i[0])
        #     else:
        #         break
        # for i in RightLinePoints_x_y_Found[-1::-1]:
        #     if i[1] == y:
        #         RLP.append(i[0])
        #     else:
        #         break
        # if check_sudden_change_distance(LLP[0],y,RLP[0],y,percentage_threshold=10):
        #     for i in range(len(LeftLinePoints_x_y_Found),len(LLP)):
        #         if i[1]==y:

        # LastRight_X_POINT
        pass
    # if LeftCount > Thickness:
    #     print(LeftLinePoints_x_y_Found, LongLeft_X, "L")
    #     cv2.waitKey(0)
    # if RightCount > Thickness:
    #     print(RightLinePoints_x_y_Found, LongRight_X, "R")
    #     cv2.waitKey(0)
    # If the circle condition is not met, modify LeftLinePoints_x_y_Found and seg_map

    if 1 == 0 and isAroundCircle(LongLeft_X, LongLeft_Y, LongRight_X, LongRight_Y, mid_X, mid_Y,
                                 radius=int((y / seg_map.shape[0] * 0.85) * 100), CenterCheck=False):
        return (process_points(seg_map=seg_map, y=y, StartingLeftX=FirstLeft_X,
                               StartingRightX=StartingRightX,
                               FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X, mid_Y=mid_Y,
                               LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
                               RightLinePoints_x_y_Found=RightLinePoints_x_y_Found, LongLeft_X=LongLeft_X - 1,
                               LongLeft_Y=FirstLeft_X - 1, LongRight_X=LongRight_X, LongRight_Y=LongRight_Y,
                               density=density,
                               Thickness=Thickness) or process_points(seg_map=seg_map, y=y,
                                                                      StartingLeftX=StartingLeftX,
                                                                      StartingRightX=FirstRight_X,
                                                                      FirstLeft_X=-1, FirstRight_X=-1, mid_X=mid_X,
                                                                      mid_Y=mid_Y,
                                                                      LeftLinePoints_x_y_Found=LeftLinePoints_x_y_Found,
                                                                      RightLinePoints_x_y_Found=RightLinePoints_x_y_Found,
                                                                      LongLeft_X=LongLeft_X,
                                                                      LongLeft_Y=LongLeft_Y,
                                                                      LongRight_X=FirstRight_X + 1,
                                                                      LongRight_Y=LongRight_Y,
                                                                      density=density,
                                                                      Thickness=Thickness))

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

    return LongLeft_X, LongLeft_Y, FirstLeft_X, LongRight_X, LongRight_Y, FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map, LLPXYFL, RLPXYFL


def util_draw_seg(seg_map, image, alpha=0.5):
    global LeftLastTimeDetectedLinePoints_X_Y, RightLastTimeDetectedLinePoints_X_Y, LastLeft_X_POINT, LastLeft_Y_POINT
    global LastRight_X_POINT, LastRight_Y_POINT
    global IsShiftingLeft, IsShiftingRight

    IsShiftingLeft = IsShiftingRight = False

    color_seg_map = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))

    midPointRight = [int(color_seg_map.shape[1] * 0.563), int(color_seg_map.shape[0] * 0.625)]
    midPointLeft = [int(color_seg_map.shape[1] * 0.438), int(color_seg_map.shape[0] * 0.625)]
    rightPoints = [int(color_seg_map.shape[1] * 0.96), int(color_seg_map.shape[0])]
    leftPoints = [int(color_seg_map.shape[1] * 0.04), int(color_seg_map.shape[0])]

    FinaleOutputImage = color_seg_map.copy()

    LeftLaneEdgePonitsGeneratedXY, _FinaleOutputImage = draw_line_and_points(leftPoints, midPointLeft,
                                                                             FinaleOutputImage)
    RightLaneEdgePointsGeneratedXY, _FinaleOutputImage = draw_line_and_points(rightPoints, midPointRight,
                                                                              FinaleOutputImage)

    for y in range(int(seg_map.shape[0] * 0.95), seg_map.shape[0]):
        for x in range(seg_map.shape[1]):
            if not checkIsRightSide(x, y, LeftLaneEdgePonitsGeneratedXY, midPointLeft[1], leftPoints[1]):
                if not seg_map[y][x] == 1:
                    seg_map[y][x] = -1
            if not checkIsLeftSide(x, y, RightLaneEdgePointsGeneratedXY, midPointRight[1], rightPoints[1]):
                if not seg_map[y][x] == 1:
                    seg_map[y][x] = -1

    # LeftConstantLinePoints_x_y = np.array(LeftLaneEdgePonitsGeneratedXY)
    # RightConstantLinePoints_x_y = np.array(RightLaneEdgePointsGeneratedXY)

    LeftLastTimeDetectedLinePoints_X_Y = np.array([])
    RightLastTimeDetectedLinePoints_X_Y = np.array([])
    val1 = read_val(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.txt")
    val2 = read_val(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.txt")
    if val1 < 4:
        LeftLastTimeDetectedLinePoints_X_Y = np.array(read_points_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.csv"))
        write_val(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.txt",
            val1 + 1)
    if val2 < 4:
        RightLastTimeDetectedLinePoints_X_Y = np.array(read_points_from_file(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.csv"))
        write_val(
            "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.txt",
            val2 + 1)

    # print(LeftLastDetectedLinePoints_X_Y)
    # print(RightLastDetectedLinePoints_X_Y)
    # if len(LeftLastTimeDetectedLinePoints_X_Y) == 0:
    #     LeftLastDetectedLinePoints_X_Y = LeftConstantLinePoints_x_y
    #     pass
    # if len(RightLastTimeDetectedLinePoints_X_Y) == 0:
    #     RightLastDetectedLinePoints_X_Y = RightConstantLinePoints_x_y
    #     pass
    # LeftRegion_X_Y, RightRegion_X_Y, SmoothCurveImage = DrawingLineCurveLineCV(LeftConstantLinePoints_x_y,
    #                                                                            LeftLastDetectedLinePoints_X_Y,
    #                                                                            RightConstantLinePoints_x_y,
    #                                                                            RightLastDetectedLinePoints_X_Y,
    #                                                                            color_seg_map.copy())

    LLPXYFL = []
    RLPXYFL = []
    density = 30
    Thickness = 3
    LongLeft_X = -1
    LongLeft_Y = -1
    LongRight_X = -1
    LongRight_Y = -1
    LeftLinePoints_x_y_Found = []
    RightLinePoints_x_y_Found = []
    mid_Y = seg_map.shape[0] * 0.65
    DownMid = (leftPoints[0] + rightPoints[0]) // 2
    LastLeft_X_POINT = read_val(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_X_Point.txt")
    LastLeft_Y_POINT = read_val(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_Y_Point.txt")
    LastRight_X_POINT = read_val(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_X_Point.txt")
    LastRight_Y_POINT = read_val(
        "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_Y_Point.txt")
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

        # if False and int(seg_map.shape[0] * 0.89) < y < seg_map.shape[0] and (check_sudden_change_distance(
        #         LastLeft_X_POINT, LastRight_X_POINT, _LongLeft_X, _LongRight_X)):
        #     AnyOne = False
        #     if not isAroundCircle(LastLeft_X_POINT, LastLeft_Y_POINT, _LongLeft_X, _LongLeft_Y, radius=40,
        #                           CenterCheck=False):
        #         for i in range(_FirstLeft_X, _LongRight_X):
        #             seg_map[y][i] = 1
        #         AnyOne = True
        #         pass
        #     if not isAroundCircle(LastRight_X_POINT, LastRight_Y_POINT, _LongRight_X, _LongRight_Y, radius=40,
        #                           CenterCheck=False):
        #         for i in range(_LongLeft_X, _FirstRight_X):
        #             seg_map[y][i] = 1
        #         AnyOne = True
        #         pass
        #     elif AnyOne:
        #         y += 1
        #         continue
        (LongLeft_X, LongLeft_Y, _FirstLeft_X, LongRight_X, LongRight_Y,
         _FirstRight_X, LeftLinePoints_x_y_Found, RightLinePoints_x_y_Found, seg_map, LLPXYFL, RLPXYFL) = \
            (_LongLeft_X, _LongLeft_Y, _FirstLeft_X, _LongRight_X, _LongRight_Y,
             _FirstRight_X, _LeftLinePoints_x_y_Found, _RightLinePoints_x_y_Found,
             _seg_map, _LLPXYFL, _RLPXYFL)

    imgg = np.zeros_like(seg_map)
    for i in LLPXYFL:
        imgg[i[1], i[0]] = 1
    for i in RLPXYFL:
        imgg[i[1], i[0]] = 1
    imgg = (imgg * 255).astype("uint8")
    imgg = cv2.resize(imgg, (image.shape[1], image.shape[0]))

    _ReadLeftLinePoints_x_y_Found = read_points_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfLeft.csv")
    if len(LeftLinePoints_x_y_Found) > 250 or not check_sudden_change(LeftLinePoints_x_y_Found,
                                                                      _ReadLeftLinePoints_x_y_Found):
        write_points_to_file(LeftLinePoints_x_y_Found,
                             "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/actualPointOfLeft.csv")
    NumberOfLeftFrames = read_frame_count_from_file(
        "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/LastFrameCountForLeft.txt")
    if NumberOfLeftFrames < 10 and len(LeftLinePoints_x_y_Found) <= 100:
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
    if NumberOfRightFrames < 10 and len(RightLinePoints_x_y_Found) <= 100:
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

    # FinaleOutputImage1 = FinaleOutputImage.copy()
    # FinaleOutputImage2 = FinaleOutputImage.copy()

    for i in LeftLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (255, 0, 0), 2)
        for n in range(0, i[0] - 7):
            if seg_map[i[1] - 1][n] == 1:
                seg_map[i[1] - 1][n] = -11
            elif seg_map[i[1] - 1][n] == 2:
                seg_map[i[1] - 1][n] = -22
    # cv2.imshow("FinaleOutputImage1", FinaleOutputImage1)
    # cv2.waitKey(0)
    for i in RightLinePoints_x_y_Found:
        cv2.circle(FinaleOutputImage, i, 1, (0, 0, 255), 2)
        for n in range(i[0] + 7, seg_map.shape[1]):
            if seg_map[i[1] - 1][n] == 1:
                seg_map[i[1] - 1][n] = -11
            elif seg_map[i[1] - 1][n] == 2:
                seg_map[i[1] - 1][n] = -22
    # cv2.imshow("FinaleOutputImage2", FinaleOutputImage2)
    # cv2.waitKey(0)
    for y in range(int(seg_map.shape[0] * 0.66)):
        for x in range(seg_map.shape[1]):
            if seg_map[y][x] == 1:
                seg_map[y][x] = -11
            elif seg_map[y][x] == 2:
                seg_map[y][x] = -22

    if len(LeftLinePoints_x_y_Found) > 0:
        write_val(
            "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_X_Point.txt",
            LeftLinePoints_x_y_Found[0][0])
        write_val(
            "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_Y_Point.txt",
            LeftLinePoints_x_y_Found[0][1])
    if len(RightLinePoints_x_y_Found) > 0:
        write_val(
            "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_X_Point.txt",
            RightLinePoints_x_y_Found[0][0])
        write_val(
            "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_Y_Point.txt",
            RightLinePoints_x_y_Found[0][1])

    LeftLinePoints_x_y_Found = np.array(LeftLinePoints_x_y_Found)
    RightLinePoints_x_y_Found = np.array(RightLinePoints_x_y_Found)
    Ly = midPointLeft[1] + 20

    try:
        LeftLinePoints_x_y_Found_Below = LeftLinePoints_x_y_Found[LeftLinePoints_x_y_Found[:, 1] >= Ly]
        RightLinePoints_x_y_Found_Below = RightLinePoints_x_y_Found[RightLinePoints_x_y_Found[:, 1] >= Ly]
    except Exception as e:
        print(e)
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
            write_val(
                "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_X_Point.txt",
                detectedLeftLanePoints[0][0])
            write_val(
                "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastLeft_Y_Point.txt",
                detectedLeftLanePoints[0][1])
        if len(RightLinePoints_x_y_Found) > 0:
            write_val(
                "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_X_Point.txt",
                detectedRightLanePoints[0][0])
            write_val(
                "F:\RunningProjects\LaneLinesDetection\code\Working\ONNX-HybridNets-Multitask-Road-Detection-main\FilesData/LastRight_Y_Point.txt",
                detectedRightLanePoints[0][1])

        # if len(detectedLeftLanePoints) > 0 and len(detectedRightLanePoints) > 0:
        #     Distance = []
        #     for i in range(len(detectedLeftLanePoints)):
        #         Distance.append(
        #             [(detectedRightLanePoints[i][0] - detectedLeftLanePoints[i][0]), detectedRightLanePoints[i][1]])
        #     write_points_to_file(Distance, "Distance.csv")

        print("Left_x =", detectedLeftLanePoints[0][0], "Right_x =", detectedRightLanePoints[0][0],
              "Distance =", (detectedRightLanePoints[0][0] - detectedLeftLanePoints[0][0]))

        plot_with_opencv("LeftLane", detectedLeftLanePoints[0][0])
        plot_with_opencv("RightLane", detectedRightLanePoints[0][0])

        count = 0
        cv2.circle(FinaleOutputImage, (seg_map.shape[1] - 5, int(seg_map.shape[0] * 0.95)), 1, (0, 196, 255), 2)
        for i in range(int(seg_map.shape[0] * 0.95), seg_map.shape[0]):
            count += 1
            if count % 50 == 0:
                cv2.circle(FinaleOutputImage, (seg_map.shape[1] - 5, i), 1, (0, 196, 255), 2)

        if len(LeftLinePoints_x_y_Found_Below) > 100:
            write_points_to_file(detectedLeftLanePoints,
                                 "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.csv")
            write_val(
                "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsL.txt",
                0)
        if len(RightLinePoints_x_y_Found_Below) > 100:
            write_points_to_file(detectedRightLanePoints,
                                 "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.csv")
            write_val(
                "F:/RunningProjects/LaneLinesDetection/code/Working/ONNX-HybridNets-Multitask-Road-Detection-main/FilesData/PointsR.txt",
                0)

        FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))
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
        FinaleOutputImage = cv2.resize(FinaleOutputImage, (image.shape[1], image.shape[0]))
        print(e)
    try:
        color_seg_map_Lane_Segment = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(image, (seg_map.shape[1], seg_map.shape[0]))

        color_seg_map_Lane_Segment[seg_map > 0] = segmentation_colors[seg_map[seg_map > 0]]
        color_seg_map_Lane_Detection[seg_map > 1] = segmentation_colors[seg_map[seg_map > 1]]

        color_seg_map_Lane_Segment = cv2.resize(color_seg_map_Lane_Segment, (image.shape[1], image.shape[0]))
        color_seg_map_Lane_Detection = cv2.resize(color_seg_map_Lane_Detection, (image.shape[1], image.shape[0]))

        if alpha == 0:
            combined_img_Lane_segment = np.hstack((image, color_seg_map_Lane_Segment))
            combined_img_Lane_detection = np.hstack((image, color_seg_map_Lane_Detection))
        else:
            combined_img_Lane_segment = cv2.addWeighted(image, alpha, color_seg_map_Lane_Segment, (1 - alpha), 0)
            combined_img_Lane_detection = cv2.addWeighted(image, alpha, color_seg_map_Lane_Detection, (1 - alpha),
                                                          0)
        return combined_img_Lane_segment, combined_img_Lane_detection, FinaleOutputImage, imgg
    except Exception as e:
        return combined_img_Lane_segment, combined_img_Lane_detection, image, imgg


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
