import math

import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt
import os
import pickle
import InteractiveImageSelection as InteractiveImage
from moviepy.editor import VideoFileClip

# chessboard photos calibration constants
NX, NY = (9, 6)
CALIBRATION_IMAGES_PATH = '../camera_cal/'
MARGIN_X_OF_OBJECT_IMAGE, MARGIN_Y_OF_OBJECT_IMAGE = 136, 100


def get_camera_matrices():
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((NX * NY, 3), np.float32)
    objp[:, :2] = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2)
    # Arrays to store object points and image points from all the images.
    objPoints = []  # 3d points in real world space
    imgPoints = []  # 2d points in image plane.
    # Make a list of calibration images
    path_pattern = CALIBRATION_IMAGES_PATH + 'calibration*.jpg'
    images = glob.glob(path_pattern)

    # Step through the list and search for chessboard corners
    img_size = tuple()
    for idx, fName in enumerate(images):
        curr_image = cv2.imread(fName)
        gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)
        plt.imshow(gray, cmap='gray')
        plt.title(f"Input image {fName}")
        plt.show()
        # Find the chessboard corners
        # Assuming gray is your grayscale image and NX, NY are the number of inner corners in the chessboard pattern

        ret, corners = cv2.findChessboardCorners(gray, (NX, NY), None)
        # If found, add object points, image points
        if ret:  # The ret variable will indicate whether corners are found (True) or not (False)
            objPoints.append(objp)
            imgPoints.append(corners)
            # Optionally, display the image with corners
            # cv2.drawChessboardCorners(curr_image, (NX, NY), corners, ret)
            # cv2.imshow('Chessboard Corners', curr_image)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
        img_size = (gray.shape[1], gray.shape[0])
    # Do camera calibration given object points and image points

    # ret: the return value indicating if the calibration was successful
    # mtx: the camera matrix containing intrinsic parameters
    # dist: the distortion coefficients
    # rVecs: the rotation vectors
    # tVecs: the translation vectors
    ret, mtx, dist, rVecs, tVecs = cv2.calibrateCamera(objPoints, imgPoints, img_size, None, None)

    if ret:
        data_camera = {'mtx': mtx, 'dist': dist}
        with open('camera_matrices.p', 'wb') as f:
            pickle.dump(data_camera, f)
        print('created the camera matrices => done')
        return mtx, dist, rVecs, tVecs
    else:
        raise "ERROR while calibration"


# Loading and saving the Camera_Matrices;
def loadCamera_Matrices(camera_file_path='camera_matrices.p'):
    if camera_file_path not in os.listdir('.'):
        mtx, dist, _, _ = get_camera_matrices()
    else:
        camera_file = open(camera_file_path, 'rb')
        Camera_Matrices = pickle.load(camera_file)
        mtx, dist = Camera_Matrices['mtx'], Camera_Matrices['dist']
    return mtx, dist


Mtx, Dist = loadCamera_Matrices()


# undistort the given img with the help of camera intrinsic properties
def undistort(img):
    undistorted = cv2.undistort(img, Mtx, Dist, None, Mtx)
    return undistorted


def hls_select(img, thresh=(80, 255), selected_channel='s'):
    hls = cv2.cvtColor(img, cv2.COLOR_RGB2HLS)
    h = hls[:, :, 0]
    l = hls[:, :, 1]
    s = hls[:, :, 2]
    mask = np.zeros_like(s)  # setting all to LOW (0)
    channels = {'h': h, 'l': l, 's': s}
    mask[(channels.get(selected_channel) <= thresh[1]) & (
            channels.get(selected_channel) > thresh[0])] = 1  # setting to HIGH
    # binary_output = np.zCopy(mask)
    return mask


def rgb_select(img, thresh=(80, 255), selected_channel='r'):
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]
    mask = np.zeros_like(r)  # setting all to LOW
    channels = {'r': r, 'g': g, 'b': b}
    mask[(channels.get(selected_channel) <= thresh[1]) & (
            channels.get(selected_channel) > thresh[0])] = 1  # setting to HIGH
    return mask


def abs_sobel_thresh(img, orient='x', thresh=(0, 255)):
    thresh_min, thresh_max = thresh
    # Converting to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # taking the derivative in x or y given orient = 'x' or 'y'
    derivative = cv2.Sobel(gray, cv2.CV_64F, 1, 0) if orient == "x" else cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    # taking the absolute value of the derivative or gradient
    absolute_sobel = np.absolute(derivative)
    # Scaling to 8-bit (0 - 255) then convert to type = np.uint8
    scaled_sobel = np.uint8(255 * absolute_sobel / np.max(absolute_sobel))
    # Creating a mask of 1's where the scaled gradient magnitude
    # is > thresh_min and < thresh_max
    mask = np.zeros_like(scaled_sobel)
    mask[(thresh_min <= scaled_sobel) & (scaled_sobel <= thresh_max)] = 1
    # Return this mask as your binary_output image
    return mask


def mag_thresh(img, sobel_kernel=3, thresh=(0, 255)):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    xSobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    ySobel = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    mag_sobel = np.sqrt(np.absolute(xSobel) ** 2 + np.absolute(ySobel) ** 2)
    scaled_sobel = np.uint8(255 * mag_sobel / np.max(mag_sobel))
    mask = np.zeros_like(scaled_sobel)
    mask[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 1
    return mask


def dir_threshold(img, sobel_kernel=15, thresh=(0.7, 1.3)):
    # Apply the following steps to img
    # (1) Convert to grayscale
    # (2) Take the gradient in x and y separately
    # (3) Take the absolute value of the x and y gradients
    # (4) Use np.arc tan2(abs_sobel y, abs_sobel x) to calculate the direction of the gradient
    # (5) Create a binary mask where direction thresholds are met
    # (6) Return this mask as your binary_output image
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    xSobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    ySobel = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    dir_sobel = np.arctan2(np.absolute(ySobel), np.absolute(xSobel))
    # scaled_sobel = np.uint8(255 * dir_sobel / np.max(dir_sobel))
    scaled_sobel = np.copy(dir_sobel)
    mask = np.zeros_like(scaled_sobel)
    mask[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 1
    return mask


pointsList = []


def visualize_points(points, img, show=False):
    """
    Visualizes the given points in the given image
    """
    visualize_points_image = np.copy(img)
    pointsList.append(points)
    for point in points:
        cv2.circle(visualize_points_image, point, radius=10, color=(0, 0, 255), thickness=-10)
    if show:
        bgr_image = visualize_points_image.copy()
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        # Create a Matplotlib plot
        plt.imshow(rgb_image)
        # Optional axis labels and title
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Image with Axes (Matplotlib)')
        plt.show()
    return visualize_points_image


def plotSingleImage(name, img):
    f, ax = plt.subplots(1, 1, figsize=(8, 3))
    ax.imshow(img, cmap='gray')
    ax.set_title(name)


trap_bottom_width = 0.85  # width of bottom edge of trapezoid, expressed as percentage of image width
trap_top_width = 0.07  # ditto for top edge of trapezoid
trap_height = 0.4  # height of the trapezoid expressed as percentage of image height

PointsPosition = [[0.438, 0.625],
                  [0.563, 0.625],
                  [0.946, 0.973],
                  [0.055, 0.973]]


def get_bird_eyes_view(img, show=False):
    undistorted_road_image = undistort(img)
    # Here, a zCopy of the undistorted image is made using np.zCopy and assigned to points_debug_img.
    # This zCopy is used for visualizing points and polygons without altering the original undistorted image.
    points_debug_img = np.copy(undistorted_road_image)
    h, w = img.shape[:2]
    # ##################################################################################################################

    # The source points srcPts are defined as a list of four points representing a polygon.
    # These points define the region of interest in the undistorted image where the lane lines are expected to appear
    srcPts = [[int(w * 0.438), int(h * 0.625)], [int(w * 0.563), int(h * 0.625)],
              [int(w * 0.946), int(h * 0.973)], [int(w * 0.055), int(h * 0.973)]]  # points that form a polygon
    # srcPts = [[int(w * 0.430), int(h * 0.625)], [int(w * 0.571), int(h * 0.625)],
    #           [int(w * 0.946), int(h * 0.973)], [int(w * 0.055), int(h * 0.973)]]
    # srcPts = [[int(w * PointsPosition[0][0]), int(h * PointsPosition[0][1])],
    #           [int(w * PointsPosition[1][0]), int(h * PointsPosition[1][1])],
    #           [int(w * PointsPosition[2][0]), int(h * PointsPosition[2][1])],
    #           [int(w * PointsPosition[3][0]), int(h * PointsPosition[3][1])]]
    # _imShape = img.shape[:2]
    # srcPts = [
    #     [int((_imShape[1] * (1 - trap_top_width)) // 2), int(_imShape[0] - _imShape[0] * trap_height)],
    #     [int(_imShape[1] - (_imShape[1] * (1 - trap_top_width)) // 2), int(_imShape[0] - _imShape[0] * trap_height)],
    #     [int(_imShape[1] - (_imShape[1] * (1 - trap_bottom_width)) // 2), int(_imShape[0] - 10)],
    #     [int(_imShape[1] * (1 - trap_bottom_width)) // 2, _imShape[0] - 10], ]
    # print(count)
    # print(pointsList)
    # srcPts = pointsList[count]  # points that form a polygon

    # srcPts = InteractiveImage.InteractiveImageSelectionShow(undistorted_road_image)
    # print(srcPts, "-" * 50)
    visualize_points_image = visualize_points([(point[0], point[1]) for point in srcPts], points_debug_img,
                                              show)
    points_x_y = np.array(srcPts).reshape((-1, 1, 2))

    # ##################################################################################################################
    #                                                      Important                                                   #
    # ##################################################################################################################
    poly = cv2.polylines(points_debug_img, [points_x_y], True, (255, 0, 0), thickness=1)  # view polygon
    poly = cv2.fillPoly(poly, pts=[points_x_y], color=(0, 255, 200))  # poly fill
    if show:
        cv2.imshow("poly=", poly)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # ##################################################################################################################
    dst_points = [[0, 0], [w, 0],
                  [w, h - 20], [0, h - 20]]
    M = cv2.getPerspectiveTransform(np.float32([srcPts]), np.float32([dst_points]))
    M_Inv = cv2.getPerspectiveTransform(np.float32([dst_points]), np.float32([srcPts]))

    bird_eye_view = cv2.warpPerspective(undistorted_road_image, M, (w, h))
    output_mode1 = hls_select(undistorted_road_image, thresh=(180, 255), selected_channel="s")
    output_mode2 = abs_sobel_thresh(undistorted_road_image, thresh=(20, 100))
    output_mode3 = rgb_select(undistorted_road_image, thresh=(225, 255))
    combined = np.zeros_like(output_mode1)
    combined[(output_mode1 == 1) | (output_mode2 == 1) | (output_mode3 == 1)] = 1
    Binary_bird_eye_view = cv2.warpPerspective(combined, M, (w, h))
    if show:
        f, axes = plt.subplots(3, 3, figsize=(24, 9))
        axes[0][0].imshow(undistorted_road_image, cmap='gray')
        axes[0][0].set_title("original image")

        axes[0][1].imshow(bird_eye_view, cmap='gray')
        axes[0][1].set_title("bird_eye_view")

        axes[0][2].imshow(Binary_bird_eye_view, cmap='gray')
        axes[0][2].set_title("Binary_bird_eye_view")

        axes[1][0].imshow(output_mode1, cmap='gray')
        axes[1][0].set_title("hls_detections")

        axes[1][1].imshow(output_mode2, cmap='gray')
        axes[1][1].set_title("Sobel_detections")

        axes[1][2].imshow(output_mode3, cmap='gray')
        axes[1][2].set_title("rgb_detections")

        axes[2][0].imshow(combined, cmap='gray')
        axes[2][0].set_title("combined | Binary original image")
        axes.show()
    return bird_eye_view, Binary_bird_eye_view, M_Inv, combined, visualize_points_image


def reduce_resolution(image, block_size=7):
    height, width = image.shape[:2]
    # Calculate number of blocks
    num_blocks_h = height // block_size
    num_blocks_w = width // block_size

    # Reshape into blocks and calculate averages
    downSampledBlock = np.mean(image[:num_blocks_h * block_size, :num_blocks_w * block_size].reshape(
        num_blocks_h, block_size, num_blocks_w, block_size), axis=(1, 3))

    return downSampledBlock.astype(image.dtype)


def finding_lane_lines_points_pixels(binary_warped, show=False):
    # Find our lane pixels first by using windows search techniques
    # Take a histogram of the bottom half of the image
    if show:
        downSampledImages = reduce_resolution(image=binary_warped)
        cv2.imshow(f"DownSampled (block size 7)", downSampledImages)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
    # print(histogram)
    # Create an output image to draw on and visualize the result
    '''
    out_img = np.dstack((binary_warped, binary_warped, binary_warped)) takes a binary image (binary_warped) 
    and replicates it three times along the color channel axis, 
    effectively creating a three-channel color image from a single-channel grayscale image.

    This operation is typically done to prepare an image for visualization, 
    where each channel can represent different information (such as red for one feature, 
    green for another, and blue for another). In this case, 
    it seems like it's being done to prepare out_img for visualization, 
    possibly by overlaying detected lane lines or drawing sliding windows on it.

    Replication: The code replicates the binary_warped image three times.
    Color Image: By stacking these replicated arrays along a new axis (typically the last axis for images),
         a new 3D array is created. This represents a three-channel color image where each channel 
         holds the same bi  nary data from the original binary_warped image.
    '''
    out_img = np.dstack((binary_warped, binary_warped, binary_warped))
    # Find the peak of the left and right halves of the histogram
    # These will be the starting point for the left and right lines
    midpoint = int(histogram.shape[0] // 2)
    '''
    np.argmax() :
        is a NumPy function used to find the indices of the maximum element along a specified axis.
        When called without arguments, it returns the index of the maximum value in the flattened array.

    arr = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])

        max_index = np.argmax(arr)  # Returns 8, the index of the maximum value in the flattened array

    np.argmax(histogram[:midpoint]): 
        This finds the "index of the maximum value" in the left half of the histogram.
        It searches for the peak representing the left lane

    p.argmax(histogram[midpoint:]): 
        This finds the index of the maximum value in the right half of the histogram.
        Since we're only looking at the right half, 
        the index returned by argmax represents the position of the peak relative to the start of the right half, 
        not the entire histogram.

    + midpoint: 
        Since the index returned by argmax is relative to the right half of the histogram, 
        we add midpoint to get the index relative to the entire histogram. 
        This gives us the correct position of the peak for the right lane. 
    '''
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    # HYPERPARAMETERS
    #  the number of sliding windows
    nWindows = 9
    #  the width of the windows +/- margin
    margin = 80
    #  minimum number of pixels found to recenter window
    minPix = 45
    '''
     minPix = 45:
        This variable might represent a minimum number of pixels required to consider a 
            window as containing a potential lane line.
        If the number of lane pixels found within a window is less than minPix, 
            the window will not be recentered for the next iteration. 
            This parameter helps filter out noise or false detections, 
            ensuring that only significant lane pixels contribute to updating the window position.
    '''
    # Set height of windows - based on nWindows above and image shape
    window_height = int(binary_warped.shape[0] // nWindows)
    # Identify the x and y positions of all nonzero pixels in the image
    '''
    ==>>binary_warped.nonzero() returns a tuple containing the row indices and column indices of all non-zero 
            elements in the binary warped image.

    By assigning this tuple to the variable nonzero, you effectively extract the indices of all non-zero pixels,
        which correspond to the locations of lane pixels in the image.

    After this operation, you can access the row indices using nonzero[0] and the column indices using nonzero[1]. 
        These indices can be used to locate the positions of lane pixels within the image for further processing, \
        such as lane detection and tracking algorithms.

    Example:
    binary_warped = np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0],
                          [0, 0, 0, 1, 1, 1, 0, 0, 0],
                          [0, 0, 0, 1, 1, 1, 0, 0, 0],
                          [0, 0, 0, 1, 1, 1, 0, 0, 0],
                          [0, 0, 0, 1, 0, 1, 0, 0, 0],
                          [0, 0, 0, 1, 1, 1, 0, 0, 0]])
    nonzero = binary_warped.nonzero()
    print(nonzero) =>
        (array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5], dtype=int64),
        array([3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 5, 3, 4, 5], dtype=int64))

    The line nonzero = binary_warped.nonzero() 
        extracts the indices of all non-zero (i.e., lane) pixels in the binary warped image. 
        Let me explain:

    "nonzero()" returns:

    The nonzero function returns a tuple of two arrays with the same shape.
    The first array contains the row indices of the non-zero elements.
    The second array contains the column indices of the non-zero elements.
    '''
    nonzero = binary_warped.nonzero()
    nonZeroY = np.array(nonzero[0])
    nonZeroX = np.array(nonzero[1])
    # Current positions to be updated later for each window in nWindows
    leftx_current = leftx_base
    rightx_current = rightx_base

    # Create empty lists to receive left and right lane pixel indices
    left_lane_inds = []
    right_lane_inds = []
    # Step through the windows one by one
    for window in range(nWindows):
        # Identify window boundaries in x and y (and right and left)
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        # Draw the windows on the visualization image
        cv2.rectangle(out_img, (win_xleft_low, win_y_low),
                      (win_xleft_high, win_y_high), (0, 0, 255), 2)
        cv2.rectangle(out_img, (win_xright_low, win_y_low),
                      (win_xright_high, win_y_high), (255, 0, 0), 2)
        if show:
            cv2.imshow("windows visualization for Land Line", out_img * 255)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        '''
        ().nonzero()[0]: 
            This part extracts only the actual indices of the elements in nonZeroY and nonZeroX
             that satisfied all the conditions in the previous step. 
             The [0] at the end selects the first element of the returned tuple,
             which contains the desired indices.
        '''
        # Identify the nonzero pixels in x and y within the window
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
        # print(len(good_left_inds))
        # print(len(good_right_inds))
        if minPix < len(good_left_inds) < 600:
            _leftx_current = int(np.mean(nonZeroX[good_left_inds]))
            if _leftx_current > leftx_current:
                leftx_current = _leftx_current + int(margin / 1.6)
            else:
                leftx_current = _leftx_current - int(margin / 1.6)
        if minPix < len(good_right_inds) < 600:
            _rightx_current = int(np.mean(nonZeroX[good_right_inds]))
            if _rightx_current > rightx_current:
                rightx_current = _rightx_current + int(margin / 1.6)
            else:
                rightx_current = _rightx_current - int(margin / 1.6)
        # Remove this when you add your function

    # Concatenate the arrays of indices (previously was a list of lists of pixels)
    try:
        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)
    except ValueError:
        # Avoids an error if the above is not implemented fully
        pass

    # Extract left and right line pixel positions
    leftx = nonZeroX[left_lane_inds]
    lefty = nonZeroY[left_lane_inds]
    rightx = nonZeroX[right_lane_inds]
    righty = nonZeroY[right_lane_inds]

    return leftx, lefty, rightx, righty, out_img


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
        # Avoids an error if `left` and `right_fit` are still none or incorrect
        print('The function failed to fit a line!')
        # left_fitx = 1 * ploty ** 2 + 1 * ploty
        # right_fitx = 1 * ploty ** 2 + 1 * ploty


def processing_land_line_of_bird_view_img(binary_warped, real=False, show=False):
    leftx, lefty, rightx, righty, out_img = finding_lane_lines_points_pixels(binary_warped, show=show)

    # Fit a second order polynomial to each using `np.polyfit` ###
    '''
    Understanding np.polyfit
        np.polyfit is a NumPy function used to fit a polynomial of a specified degree 
            to a set of data points. In this case, we are fitting a second-order polynomial (quadratic) 
            to the detected lane pixels. The function returns the coefficients of the polynomial.

        The syntax for np.polyfit is:
        np.polyfit(x, y, deg)
        x: The x-coordinates of the data points.
        y: The y-coordinates of the data points.
        deg: The degree of the polynomial to fit (2 for quadratic).

        Explanation with an Example:
        Suppose we have the following example data points for the left lane pixels:
        leftx = np.array([200, 210, 220, 230, 240])  # x-coordinates of left lane pixels
        lefty = np.array([700, 710, 720, 730, 740])  # y-coordinates of left lane pixels

        left_fit = np.polyfit(lefty, leftx, 2)

        What Happens Here:
            Input Data: 
                The function takes the y-coordinates (lefty) and x-coordinates (leftx) of the detected left lane pixels.

            Polynomial Fitting: np.polyfit(lefty, leftx, 2) fits a quadratic polynomial to these points. 
                The result is a set of coefficients [A, B, C] for the polynomial equation:

                𝑥=𝐴𝑦**2+𝐵𝑦+𝐶x

            This equation represents the curve that best fits the provided data points.

            Output Coefficients: The coefficients "[A, B, C]" describe the quadratic polynomial. 
                These coefficients can be used to plot the curve or calculate the x-values for 
                given y-values along the lane.

        Practical Use:
            In the context of lane detection:

            leftx and lefty are the pixel coordinates of the detected lane markers in the binary warped image.
            Fitting a polynomial to these points helps us model the lane line as a smooth curve.
            This curve can then be used to determine the lane boundaries accurately.

            left_fit = Output Coefficients: The coefficients [A, B, C] describe the quadratic polynomial. 
                These coefficients can be used to plot the curve or calculate the x-values 
                    for given y-values along the lane.
    '''
    if leftx.size == 0:
        leftx = rightx
        lefty = righty
    if rightx.size == 0:
        rightx = leftx
        righty = lefty
    if leftx.size == rightx.size == 0:
        leftx = rightx = [100 for ii in range(lefty.size)]
    left_fit = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)
    # Generate x and y values for plotting
    '''
    Explanation
        np.linspace(start, stop, num) is a NumPy function that returns num evenly spaced samples, 
            calculated over the interval [start, stop].
    Components of the Function Call:
        start = 0: The starting value of the sequence.
        stop = binary_warped.shape[0] - 1: The ending value of the sequence. 
            binary_warped.shape[0] gives the height of the image, 
                so binary_warped.shape[0] - 1 is the index of the last row.
        num = binary_warped.shape[0]: The number of samples to generate. 
            This matches the number of rows in the image.
    Purpose:
        The generated ploty array contains y-coordinates ranging from the top to the bottom of the image. 
        This array is useful for plotting the fitted polynomial over the entire height of the image.
    Overall => generates the the number from 0 to (height of binary_warped) or (len of y axis) to number of samples
    '''
    # ploty is number for o -> binary_warped.shape[0] - 1
    ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
    left_fitx, right_fitx = generate_lane_line_points(left_fit, right_fit, ploty)

    # Visualization
    # Colors in the left and right lane regions
    out_img[lefty, leftx] = [255, 0, 0]  # red dots for detected right pixels
    out_img[righty, rightx] = [0, 0, 255]  # blue dots for detected left pixels
    # show = True
    if show:
        # Plots the left and right polynomials on the lane lines
        plt.plot(left_fitx, ploty, color='red')
        plt.plot(right_fitx, ploty, color='blue')
        out_img = adding_sub_image(subImage=binary_warped, mainImage=out_img, place="TM")
        plt.imshow(out_img)
        cv2.imshow("out_img", out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    if real:
        # print("returning real values")
        h = binary_warped.shape[0]
        ym_per_pix = 30 / h  # meters per pixel in y dimension
        xm_per_pix = 3.7 / 950  # meters per pixel in x dimension  ---->road width in pixels:  (1200-250)
        left_fit = np.polyfit(lefty * ym_per_pix, leftx * xm_per_pix, 2)
        right_fit = np.polyfit(righty * ym_per_pix, rightx * xm_per_pix, 2)

    return left_fitx, right_fitx, left_fit, right_fit, ploty, out_img


def measure_curvature_real(left_fit, right_fit, ploty, bird_eye_img_binary, show=False):
    """
    Calculates the curvature of polynomial functions in meters.
    """
    h = bird_eye_img_binary.shape[0]
    ym_per_pix = 30 / h  # meters per pixel in y dimension
    # xm_per_pix = 3.7 / 950  # meters per pixel in x dimension ---->road width in pixels:  (1200-250)

    # Define y-value where we want radius of curvature
    # We'll choose the maximum y-value, corresponding to the bottom of the image
    y_eval = np.max(ploty) * ym_per_pix

    # Calculation of R_curve (radius of curvature)
    left_curve_rad = ((1 + (2 * left_fit[0] * y_eval + left_fit[1]) ** 2) ** 1.5) / np.absolute(2 * left_fit[0])
    right_curve_rad = ((1 + (2 * right_fit[0] * y_eval + right_fit[1]) ** 2) ** 1.5) / np.absolute(2 * right_fit[0])
    curvature = (left_curve_rad + right_curve_rad) / 2
    if show:
        pass
    return left_curve_rad, right_curve_rad, curvature


def distance_to_center(left_fit, right_fit, bird_eye_img_binary, show=False):
    """
    Computes the real distance between the car and the center of the road in meters
    """
    bird_w = bird_eye_img_binary.shape[1]
    bird_h = bird_eye_img_binary.shape[0]
    # then we calculate the position of the starting point of each lane
    left_x_start = left_fit[0] * bird_h ** 2 + left_fit[1] * bird_h + left_fit[2]
    right_x_start = right_fit[0] * bird_h ** 2 + right_fit[1] * bird_h + right_fit[2]
    # then we compute the midpoint between the two lanes at the
    # bottom of the frame
    left_x_start = math.floor(left_x_start)
    right_x_start = math.floor(right_x_start)
    if show:
        temp_img = bird_eye_img_binary * 255
        temp_img = np.dstack((temp_img, temp_img, temp_img))
        cv2.circle(img=temp_img, center=(left_x_start, bird_h - 5), radius=5, color=(0, 0, 255),
                   thickness=5)
        cv2.circle(img=temp_img, center=(right_x_start, bird_h - 5), radius=5, color=(155, 0, 0),
                   thickness=5)
        cv2.imshow("temp_img", temp_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    lanes_midpoint_x = (left_x_start + right_x_start) // 2
    frame_midpoint_x = bird_w // 2
    # conversion to meter step
    # xm_per_pix = 3.7 / 950
    # finally return the deviation of the car position
    # deviation_from_mid = (frame_midpoint_x - lanes_midpoint_x) * xm_per_pix
    deviation_from_mid = lanes_midpoint_x - frame_midpoint_x
    return deviation_from_mid


def adding_sub_image(subImage, mainImage, place="RT"):
    # Load images
    if len(subImage.shape) <= 2:
        subImage = subImage * 255
        subImage = np.dstack((subImage, subImage, subImage))
    bird_h, bird_w = subImage.shape[:2]
    # Get dimensions of bird's eye view image
    subImage = cv2.resize(subImage, (bird_w // 4, bird_h // 4))
    # Get dimensions of bird's eye view image
    bird_h, bird_w = subImage.shape[:2]
    subImage = cv2.rectangle(subImage, (0, 0), (bird_w, bird_h), color=(0, 255, 255), thickness=2)
    # Define position to place bird's eye view image on the regular image
    if place == "TL":
        x_offset = 3
        y_offset = 3
    elif place == "TM":
        x_offset = mainImage.shape[1] // 2 - bird_w // 2 - 3
        y_offset = 3
    elif place == "TR":
        x_offset = mainImage.shape[1] - bird_w - 3
        y_offset = 3
    elif place == "MR":
        x_offset = mainImage.shape[1] - bird_w - 3
        y_offset = mainImage.shape[0] // 2 - bird_h // 2 - 3
    elif place == "ML":
        x_offset = 3
        y_offset = mainImage.shape[0] // 2 - bird_h // 2 - 3
    else:
        x_offset = mainImage.shape[1] - bird_w - 3
        y_offset = mainImage.shape[0] - bird_h - 3

    # Resize bird's eye view image to match target area
    subImage = cv2.resize(subImage, (bird_w, bird_h))

    # Overlay bird's eye view image
    mainImage[y_offset:y_offset + bird_h, x_offset:x_offset + bird_w] = subImage

    return mainImage


def inverse_wrap(img=None, show=False, add_info=False, OnlyBirdImage=False, BirdImageAlso=False,
                 showAll=False):
    if img is None:
        return img
    bird_eye_img, binary_bird_eye_img, M_Inv, binary_undistorted_road_image, visualize_points_image = (
        get_bird_eyes_view(img, show=show))

    (left_fitx, right_fitx, left_fit,
     right_fit, ploty, bird_view_line_detected) = processing_land_line_of_bird_view_img(binary_bird_eye_img,
                                                                                        show=False)

    # creating a mask image to hold the polygon of the road ROI boundaries
    channel_template = np.zeros_like(binary_bird_eye_img).astype(np.uint8)
    output_colored = np.dstack((channel_template, channel_template, channel_template))
    '''
        left_pts = np.array([np.vstack([left_fitx, ploty]).T])

        Explanation:
            np.vstack([left_fitx, ploty]):  
                left_fitx and ploty are arrays of x and y coordinates for the left lane line.
                np.vstack stacks these arrays vertically (row-wise), 
                    resulting in a 2D array where the first row is left_fitx and the second row is ploty.
            .T:
                .T is the transpose operation, which swaps the rows and columns of the array. 
                    After transposing, each row contains a pair of x and y coordinates (i.e., each row is a point).

            np.array([ ... ]):
                Wrapping the transposed array in np.array([...]) adds an extra dimension, 
                    making left_pts a 3D array with shape (1, n, 2), where n is the number of points. 
                    This extra dimension is often required for certain OpenCV functions.

        np.vstack([left_fitx, ploty]): This part uses np.vstack (vertical stacking) to combine left_fitx and 
            ploty into a single 2D array.
    '''
    '''
        Reversing the Order ([::-1, ...]):
            [::-1, ...] : This slicing syntax reverses the order of the elements in the array along the specified axis.

            [::-1] : This reverses the order of elements along the first (default) axis, 
                which is vertical in this case (rows). So, if the original array has image_height rows, 
                this will reverse the order of the rows.

            ... : This represents the remaining axes (columns in this case). 
                Since no specific operation is mentioned here, it means "keep the order along those axes" (columns).
    '''
    left_pts = np.array([np.vstack([left_fitx, ploty]).T])
    right_pts = np.array([np.vstack([right_fitx, ploty]).T[::-1, ...]])
    '''
        np.hstack((left_pts, right_pts)): 
        This line uses np.hstack (horizontal stack) to combine left_pts and right_pts into a single array
    '''
    pts = np.hstack((left_pts, right_pts))
    polygon_mask = cv2.fillPoly(output_colored, np.int_([pts]), (155, 255, 0))
    inverse_warp = polygon_mask
    inverse_warp = cv2.warpPerspective(polygon_mask, M_Inv, (img.shape[1], img.shape[0]))
    # Combine the result with the original image
    result_image = cv2.addWeighted(img, 1, inverse_warp, 0.5, 0)
    if show:
        cv2.imshow("polygon_mask", polygon_mask)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        cv2.imshow("inverse_warp", inverse_warp)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        cv2.imshow("final result", result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    if add_info:
        deviation = distance_to_center(left_fit=left_fit, right_fit=right_fit, bird_eye_img_binary=binary_bird_eye_img,
                                       show=show)
        deviation_text = f"Deviation: {round(deviation, 2)}"

        left_curved_rad, right_curved_rad, curvature = measure_curvature_real(left_fit=left_fit, right_fit=right_fit,
                                                                              ploty=ploty,
                                                                              bird_eye_img_binary=binary_bird_eye_img,
                                                                              show=True)
        Radius_text = f'Road Curve Radius: {round(curvature, 2)} m'
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(result_image, deviation_text, (10, 50), font, 2, (255, 255, 255), 3)
        cv2.putText(result_image, Radius_text, (10, 100), font, 2, (255, 255, 255), 3)

    binary_undistorted_road_image = binary_undistorted_road_image * 255
    binary_undistorted_road_image = np.dstack(
        (binary_undistorted_road_image, binary_undistorted_road_image, binary_undistorted_road_image))
    binary_bird_eye_img = binary_bird_eye_img * 255
    binary_bird_eye_img = np.dstack(
        (binary_bird_eye_img, binary_bird_eye_img, binary_bird_eye_img))
    if showAll:
        result_image = adding_sub_image(subImage=binary_undistorted_road_image, mainImage=result_image, place="TL")
        result_image = adding_sub_image(subImage=binary_bird_eye_img, mainImage=result_image, place="TM")
        result_image = adding_sub_image(subImage=bird_view_line_detected, mainImage=result_image, place="TR")
        result_image = adding_sub_image(subImage=polygon_mask, mainImage=result_image, place="MR")
        result_image = adding_sub_image(subImage=visualize_points_image, mainImage=result_image, place="ML")
        return adding_sub_image(subImage=bird_eye_img, mainImage=result_image, place="BR")
    elif BirdImageAlso:
        return adding_sub_image(bird_eye_img, result_image, place="TR")
    if OnlyBirdImage:
        return bird_eye_img
    else:
        return result_image


count = -1


# Define a function to process each frame
def pipeline(frame):
    global count
    count += 1
    return inverse_wrap(img=frame, show=False, OnlyBirdImage=False, BirdImageAlso=True, showAll=True)


def save_points_to_file(points_list, file_path):
    with open(file_path, 'w') as file:
        for points in points_list:
            for point in points:
                file.write(f"{point[0]}, {point[1]}\n")


def read_points_from_file(file_path):
    points_list = []
    with open(file_path, 'r') as file:
        points = []
        for line in file:
            x, y = map(int, line.split(','))
            points.append([x, y])
            if len(points) == 4:  # Assuming each set of points contains four points
                points_list.append(points)
                points = []
    return points_list


if __name__ == '__main__':
    HighFrames = True
    if HighFrames:
        for i in range(9, 18):
            try:
                # Load the video file
                video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
                # Apply the pipeline function to each frame
                output_clip = video_file.fl_image(pipeline)
                output_clip.write_videofile(f"OutputVideo/VideoB{i}.mp4", audio=False)
            except:
                pass
            print("-" * 150)
    else:
        for i in range(12, 18):
            video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.mp4")
            try:
                pointsList = read_points_from_file(
                    f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video_{i}.txt")
            except:
                pass
            output_clip = video_file.fl_image(pipeline)
            output_clip.write_videofile(f"OutputVideo/VideoW4LFL_{i}.mp4", audio=False)
            # save_points_to_file(pointsList, f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.txt")
            print("-" * 150)
