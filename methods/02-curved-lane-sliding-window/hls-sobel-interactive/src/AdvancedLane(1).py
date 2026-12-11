import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt

# import matplotlib.image as mpimg
import os
import pickle
from moviepy.editor import VideoFileClip

# chessboard photos calibration constants
NX, NY = (9, 6)
CALIBRATION_IMAGES_PATH = '../camera_cal/'
MARGIN_X_OF_OBJECT_IMAGE, MARGIN_Y_OF_OBJECT_IMAGE = 136, 100


# print(MARGIN_X_OF_OBJECT_IMAGE,MARGIN_Y_OF_OBJECT_IMAGE,NX, NY)

def get_camera_matrices():
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((NX * NY, 3), np.float32)
    # print(objp)
    objp[:, :2] = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2)
    # print(objp)
    # Arrays to store object points and image points from all the images.
    objPoints = []  # 3d points in real world space
    imgPoints = []  # 2d points in image plane.
    # Make a list of calibration images
    path_pattern = CALIBRATION_IMAGES_PATH + 'calibration*.jpg'
    # print(path_pattern)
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
        # print(ret, corners)
        if ret:  # The ret variable will indicate whether corners are found (True) or not (False)
            objPoints.append(objp)
            imgPoints.append(corners)
            # Optionally, display the image with corners
            # cv2.drawChessboardCorners(curr_image, (NX, NY), corners, ret)
            # cv2.imshow('Chessboard Corners', curr_image)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
        img_size = (gray.shape[1], gray.shape[0])
    # print("size = ",img_size)
    # print(objPoints,"\n------------------- \n", imgPoints)
    # Do camera calibration given object points and image points

    # ret: the return value indicating if the calibration was successful
    # mtx: the camera matrix containing intrinsic parameters
    # dist: the distortion coefficients
    # rVecs: the rotation vectors
    # tVecs: the translation vectors
    ret, mtx, dist, rVecs, tVecs = cv2.calibrateCamera(objPoints, imgPoints, img_size, None, None)

    # print("\n\n", ret, "====\n\n", mtx, "====\n\n", dist, "====\n\n", rVecs, "====\n\n", tVecs)

    if ret:
        data_camera = {'mtx': mtx, 'dist': dist}
        with open('camera_matrices.p', 'wb') as f:
            pickle.dump(data_camera, f)
        print('done')
        return mtx, dist, rVecs, tVecs
    else:
        raise "ERROR while calibration"


def undistort(img, camera_file_path='camera_matrices.p'):
    """
    undistort the given img with the help of camera intrinsic properties
    """
    if camera_file_path not in os.listdir('.'):
        print("writing new camera file")
        mtx, dist, _, _ = get_camera_matrices()
    else:
        camera_file = open(camera_file_path, 'rb')
        camera_matrices = pickle.load(camera_file)
        mtx, dist = camera_matrices['mtx'], camera_matrices['dist']
        # print(mtx, dist)
    # mtx,dist,_,_ = get_camera_matrices()
    undistorted = cv2.undistort(img, mtx, dist, None, mtx)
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
    binary_output = np.copy(mask)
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
    # 6) Return this mask as your binary_output image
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
    scaled_sobel = np.uint8(255 * dir_sobel / np.max(dir_sobel))
    scaled_sobel = np.copy(dir_sobel)
    mask = np.zeros_like(scaled_sobel)
    mask[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 1
    return mask


# not using
def visualize_points(points, img):
    """
    Visualizes the given points in the given image
    """
    image_copy = np.copy(img)
    cv2.imshow("image_copy", image_copy)
    cv2.waitKey(0)
    # print("-" * 50, image_copy, "-" * 50)
    for point in points:
        cv2.circle(image_copy, point, radius=7, color=(0, 0, 255), thickness=-20)
    cv2.imshow("points", image_copy)
    cv2.waitKey(0)
    fig, ax = plt.subplots(1, 1, figsize=(24, 9))
    ax.imshow(image_copy)


def view_bird_eyes(img, show=False):
    undistorted_road_image = undistort(img)
    if show:
        cv2.imshow("undistorted_road_image", undistorted_road_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # Here, a zCopy of the undistorted image is made using np.zCopy and assigned to points_debug_img.
    # This zCopy is used for visualizing points and polygons without altering the original undistorted image.
    points_debug_img = np.copy(undistorted_road_image)
    h, w = img.shape[:2]
    midLanePoint = 650
    # The source points srcPts are defined as a list of four points representing a polygon.
    # These points define the region of interest in the undistorted image where the lane lines are expected to appear
    srcPts = [[midLanePoint - 80, 450], [midLanePoint + 70, 450],
              [w - 80, h - 20], [70, h - 20]]  # points that form a polygon
    # /////////////////////////////////////////////////////////////////////////////////////
    # Create a zCopy of the image to draw on
    # image_with_points = img.zCopy()
    #
    # # Mark each point with a circle
    # for point in srcPts:
    #     cv2.circle(image_with_points, tuple(point), 5, (0, 0, 255), -1)
    #
    # # Optionally, draw lines connecting the points to form a quadrilateral
    # cv2.polylines(image_with_points, [srcPts], isClosed=True, color=(0, 255, 0), thickness=2)
    #
    # ///////////////////////////////////////////////////////////////////////////////////
    tuple_pts = [(point[0], point[1]) for point in srcPts]
    src_pts_arr = np.array(srcPts).reshape((-1, 1, 2))
    # visualize_points(tuple_pts,points_debug_img) #view points
    #                                                       Important
    # ##############################################################################################################################
    poly = cv2.polylines(points_debug_img, [src_pts_arr], True, (255, 0, 0), thickness=5)  # view polygon
    if show:  # ////////////////////////
        cv2.imshow("poly1", poly)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # ##############################################################################################################################
    poly = cv2.fillPoly(points_debug_img, pts=[src_pts_arr], color=(0, 255, 200))  # poly fill
    # plt.imshow(poly)
    # if show:
    #     cv2.imshow("poly2", poly)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()
    # ##############################################################################################################################

    dst_points = [[0, 0], [w, 0],
                  [w, h - 20], [0, h - 20]]
    M = cv2.getPerspectiveTransform(np.float32([srcPts]), np.float32([dst_points]))
    M_Inv = cv2.getPerspectiveTransform(np.float32([dst_points]), np.float32([srcPts]))
    img_size = (undistorted_road_image.shape[1], undistorted_road_image.shape[0])
    warped = cv2.warpPerspective(undistorted_road_image, M, (w, h))

    output_mode1 = hls_select(undistorted_road_image, thresh=(180, 255), selected_channel="s")
    output_mode2 = abs_sobel_thresh(undistorted_road_image, thresh=(20, 100))
    output_mode3 = rgb_select(undistorted_road_image, thresh=(225, 255))
    combined = np.zeros_like(output_mode1)
    combined[(output_mode1 == 1) | (output_mode2 == 1) | (output_mode3 == 1)] = 1
    thresholdWarped = cv2.warpPerspective(combined, M, (w, h))

    if show:
        f, axes = plt.subplots(1, 3, figsize=(24, 9))
        axes[0].imshow(undistorted_road_image, cmap='gray')
        axes[0].set_title("original image")

        axes[1].imshow(warped, cmap='gray')
        axes[1].set_title("bird-eye view")

        axes[2].imshow(thresholdWarped, cmap='gray')
        axes[2].set_title("Binary bird-eye view ")
    return warped, thresholdWarped, M_Inv


# IMAGE_PATH = '../test_images/test3.jpg'
# # IMAGE_PATH = '../test_images/straight_lines1.jpg'
# cv2.imshow("img", cv2.imread(IMAGE_PATH))
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# TARGET_IMAGE = mpimg.imread(IMAGE_PATH)
# # print (TARGET_IMAGE)
# bird_eye_img, bird_eye_img_binary, M_Inv = view_bird_eyes(TARGET_IMAGE, show=True)

def find_lane_pixels(binary_warped):
    # Take a histogram of the bottom half of the image
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
    # print(histogram)
    # Create an output image to draw on and visualize the result
    out_img = np.dstack((binary_warped, binary_warped, binary_warped))
    # Find the peak of the left and right halves of the histogram
    # These will be the starting point for the left and right lines
    midpoint = int(histogram.shape[0] // 2)
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    # HYPERPARAMETERS
    #  the number of sliding windows
    nWindows = 9
    #  the width of the windows +/- margin
    margin = 80
    #  minimum number of pixels found to recenter window
    minPix = 45

    # Set height of windows - based on nWindows above and image shape
    window_height = int(binary_warped.shape[0] // nWindows)
    # Identify the x and y positions of all nonzero pixels in the image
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
                      (win_xleft_high, win_y_high), (0, 255, 0), 2)

        cv2.rectangle(out_img, (win_xright_low, win_y_low),
                      (win_xright_high, win_y_high), (0, 255, 0), 2)

        # Identify the nonzero pixels in x and y within the window
        good_left_inds = ((nonZeroY >= win_y_low) & (nonZeroY < win_y_high) &
                          (nonZeroX >= win_xleft_low) & (nonZeroX < win_xleft_high)).nonzero()[0]
        #         if window == nWindows-1 : print("window == nWindows-1")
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


def lanes_fit_points(left_fit, right_fit, ploty):
    """
    returns the points of the polynomial fit of each lane
    """
    try:
        left_fitx = left_fit[0] * ploty ** 2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty ** 2 + right_fit[1] * ploty + right_fit[2]
        return left_fitx, right_fitx
    except TypeError:
        # Avoids an error if `left` and `right_fit` are still none or incorrect
        print('The function failed to fit a line!')
        left_fitx = 1 * ploty ** 2 + 1 * ploty
        right_fitx = 1 * ploty ** 2 + 1 * ploty


def fit_polynomial(binary_warped, real=False, show=False):
    # Find our lane pixels first
    leftx, lefty, rightx, righty, out_img = find_lane_pixels(binary_warped)

    # Fit a second order polynomial to each using `np.polyfit` ###
    left_fit = np.polyfit(lefty, leftx, 2)
    right_fit = np.polyfit(righty, rightx, 2)

    # Generate x and y values for plotting
    ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
    left_fitx, right_fitx = lanes_fit_points(left_fit, right_fit, ploty)
    if show:
        # Visualization ##
        # Colors in the left and right lane regions
        out_img[lefty, leftx] = [255, 0, 0]  # red dots for detected right pixels
        out_img[righty, rightx] = [0, 0, 255]  # blue dots for detected left pixels

        # Plots the left and right polynomials on the lane lines
        plt.plot(left_fitx, ploty, color='yellow')
        plt.plot(right_fitx, ploty, color='yellow')
        plt.imshow(out_img)
    if real:
        #         print("returning real values")
        h = binary_warped.shape[0]
        ym_per_pix = 30 / h  # meters per pixel in y dimension
        xm_per_pix = 3.7 / 950  # meters per pixel in x dimension  ---->road width in pixels:  (1200-250)
        left_fit = np.polyfit(lefty * ym_per_pix, leftx * xm_per_pix, 2)
        right_fit = np.polyfit(righty * ym_per_pix, rightx * xm_per_pix, 2)

    return left_fit, right_fit, ploty


def measure_curvature_real(binary_warped):
    """
    Calculates the curvature of polynomial functions in meters.
    """
    h = binary_warped.shape[0]
    ym_per_pix = 30 / h  # meters per pixel in y dimension
    xm_per_pix = 3.7 / 950  # meters per pixel in x dimension ---->road width in pixels:  (1200-250)
    left_fit, right_fit, ploty = fit_polynomial(binary_warped, real=True)

    # Define y-value where we want radius of curvature
    # We'll choose the maximum y-value, corresponding to the bottom of the image
    y_eval = np.max(ploty) * ym_per_pix

    # Calculation of R_curve (radius of curvature)
    left_curve_rad = ((1 + (2 * left_fit[0] * y_eval + left_fit[1]) ** 2) ** 1.5) / np.absolute(2 * left_fit[0])
    right_curve_rad = ((1 + (2 * right_fit[0] * y_eval + right_fit[1]) ** 2) ** 1.5) / np.absolute(2 * right_fit[0])
    curvature = (left_curve_rad + right_curve_rad) / 2

    return left_curve_rad, right_curve_rad, curvature


def distance_to_center(bird_eye_img_binary):
    """
    Computes the real distance between the car and the center of the road in meters
    """
    left_fit, right_fit, ploty = fit_polynomial(bird_eye_img_binary)
    left_fitx, right_fitx = lanes_fit_points(left_fit, right_fit, ploty)
    # get the height,width of the frame
    w = bird_eye_img_binary.shape[1]
    h = bird_eye_img_binary.shape[0]
    # then we calculate the position of the starting point of each lane
    left_x_start = left_fit[0] * h ** 2 + left_fit[1] * h + left_fit[2]
    right_x_start = right_fit[0] * h ** 2 + right_fit[1] * h + right_fit[2]
    # then we compute the midpoint between the two lanes at the
    # bottom of the frame
    lanes_midpoint_x = (left_x_start + right_x_start) // 2
    frame_midpoint_x = w // 2
    # conversion to meter step
    xm_per_pix = 3.7 / 950
    # finally return the deviation of the car position
    deviation_from_mid = (frame_midpoint_x - lanes_midpoint_x) * xm_per_pix
    return deviation_from_mid


def inverse_wrap(img=None, show=False, add_info=True):
    if img is None:
        return
    bird_eye_img, bird_eye_img_binary, M_Inv = view_bird_eyes(img, show=show)
    left_fit, right_fit, ploty = fit_polynomial(bird_eye_img_binary)
    left_fitx, right_fitx = lanes_fit_points(left_fit, right_fit, ploty)
    # creating a mask image to hold the polygon of the road ROI boundaries
    channel_template = np.zeros_like(bird_eye_img_binary).astype(np.uint8)
    output_colored = np.dstack((channel_template, channel_template, channel_template))
    left_pts = np.array([np.vstack([left_fitx, ploty]).T])
    right_pts = np.array([np.vstack([right_fitx, ploty]).T[::-1, ...]])
    pts = np.hstack((left_pts, right_pts))
    polygon_mask = cv2.fillPoly(output_colored, np.int_([pts]), (155, 255, 0))
    inverse_warp = cv2.warpPerspective(polygon_mask, M_Inv, (img.shape[1], img.shape[0]))
    # Combine the result with the original image
    out_image = cv2.addWeighted(img, 1, inverse_warp, 0.5, 0)
    if add_info:
        deviation_text = f"Deviation: {round(distance_to_center(bird_eye_img_binary), 2)} m "
        left_curved_rad, right_curved_rad, curvature = measure_curvature_real(bird_eye_img_binary)
        Radius_text = f'Road Curve Radius: {round(curvature, 2)} m'
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(out_image, deviation_text, (10, 50), font, 2, (255, 255, 255), 3)
        cv2.putText(out_image, Radius_text, (10, 100), font, 2, (255, 255, 255), 3)
    if show:
        plt.imshow(out_image)
    #         cv2.imwrite("../output_images/annotatedOutput.png",cv2.cvtColor(out_image,cv2.COLOR_BGR2RGB))
    return out_image


# Define a function to process each frame
def pipeline(frame):
    return inverse_wrap(img=frame, show=False)


for i in range(1, 2):
    # Load the video file
    video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")

    # Apply the pipeline function to each frame
    output_clip = video_file.fl_image(pipeline)
    output_clip.write_videofile(f"OutputVideo/Video_{i}.mp4", audio=False)
    print("-" * 100)
