import numpy as np
import cv2
from matplotlib import pyplot as plt
from moviepy.editor import VideoFileClip
import math


def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def canny(img, low_threshold, high_threshold):
    """Applies the Canny transform"""
    return cv2.Canny(img, low_threshold, high_threshold)


def gaussian_blur(img, kernel_size):
    """Applies a Gaussian Noise kernel"""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def region_of_interest(img, vertices):
    """
    Applies an image mask.

    Only keeps the region of the image defined by the polygon
    formed from `vertices`. The rest of the image is set to black.
    """
    # defining a blank mask to start with
    mask = np.zeros_like(img)

    # defining a 3 channel or 1 channel color to fill the mask with depending on the input image
    if len(img.shape) > 2:
        channel_count = img.shape[2]  # i.e. 3 or 4 depending on your image
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255

    # filling pixels inside the polygon defined by "vertices" with the fill color
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    # cv2.imshow("mask", mask)
    # returning the image only where mask pixels are nonzero
    masked_image = cv2.bitwise_and(img, mask)
    # cv2.imshow("masked_image", masked_image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    return masked_image


def draw_lines(img, lines, color=[255, 0, 0], thickness=10):
    """
    NOTE: this is the function you might want to use as a starting point once you want to
    average/extrapolate the line segments you detect to map out the full
    extent of the lane (going from the result shown in raw-lines-example.mp4
    to that shown in P1_example.mp4).

    Think about things like separating line segments by their
    slope ((y2-y1)/(x2-x1)) to decide which segments are part of the left
    line vs. the right line.  Then, you can average the position of each of
    the lines and extrapolate to the top and bottom of the lane.

    This function draws `lines` with `color` and `thickness`.
    Lines are drawn on the image inplace (mutates the image).
    If you want to make the lines semi-transparent, think about combining
    this function with the weighted_img() function below
    """
    # In case of error, don't draw the line
    draw_right = True
    draw_left = True

    # Find slopes of all lines
    # But only care about lines where abs(slope) > slope_threshold
    slope_threshold = 0.5
    slopes = []
    new_lines = []
    try:
        for line in lines:
            x1, y1, x2, y2 = line[0]  # line = [[x1, y1, x2, y2]]

            # Calculate slope
            if x2 - x1 == 0.:  # corner case, avoiding division by 0
                slope = 999.  # practically infinite slope
            else:
                slope = (y2 - y1) / (x2 - x1)

            # Filter lines based on slope
            if abs(slope) > slope_threshold:
                slopes.append(slope)
                new_lines.append(line)
    except Exception as a:
        pass
    lines = new_lines

    # Split lines into right_lines and left_lines, representing the right and left lane lines
    # Right/left lane lines must have positive/negative slope, and be on the right/left half of the image
    right_lines = []
    left_lines = []
    try:
        for i, line in enumerate(lines):
            x1, y1, x2, y2 = line[0]
            img_x_center = img.shape[1] / 2  # x coordinate of center of image
            if slopes[i] > 0 and x1 > img_x_center and x2 > img_x_center:
                right_lines.append(line)
            elif slopes[i] < 0 and x1 < img_x_center and x2 < img_x_center:
                left_lines.append(line)
    except Exception as a:
        pass
    # Run linear regression to find best fit line for right and left lane lines
    # Right lane lines
    right_lines_x = []
    right_lines_y = []

    for line in right_lines:
        x1, y1, x2, y2 = line[0]

        right_lines_x.append(x1)
        right_lines_x.append(x2)

        right_lines_y.append(y1)
        right_lines_y.append(y2)

    if len(right_lines_x) > 0:
        right_m, right_b = np.polyfit(right_lines_x, right_lines_y, 1)  # y = m*x + b
    else:
        right_m, right_b = 1, 1
        draw_right = False

    # Left lane lines
    left_lines_x = []
    left_lines_y = []

    for line in left_lines:
        x1, y1, x2, y2 = line[0]

        left_lines_x.append(x1)
        left_lines_x.append(x2)

        left_lines_y.append(y1)
        left_lines_y.append(y2)

    if len(left_lines_x) > 0:
        left_m, left_b = np.polyfit(left_lines_x, left_lines_y, 1)  # y = m*x + b
    else:
        left_m, left_b = 1, 1
        draw_left = False

    # Find 2 end points for right and left lines, used for drawing the line
    # y = m*x + b --> x = (y - b)/m
    y1 = img.shape[0]
    y2 = img.shape[0] * (1 - trap_height)

    right_x1 = (y1 - right_b) / right_m
    right_x2 = (y2 - right_b) / right_m

    left_x1 = (y1 - left_b) / left_m
    left_x2 = (y2 - left_b) / left_m

    # Convert calculated end points from float to int
    y1 = int(y1)
    y2 = int(y2)
    right_x1 = int(right_x1)
    right_x2 = int(right_x2)
    left_x1 = int(left_x1)
    left_x2 = int(left_x2)

    # Draw the right and left lines on image
    if draw_right:
        cv2.line(img, (right_x1, y1), (right_x2, y2), color, thickness)
    if draw_left:
        cv2.line(img, (left_x1, y1), (left_x2, y2), color, thickness)


def hough_lines(img, rho, theta, threshold, min_line_len, max_line_gap):
    """
    `img` should be the output of a Canny transform.
    Returns an image with hough lines drawn.
    """
    lines = cv2.HoughLinesP(img, rho, theta, threshold, np.array([]), minLineLength=min_line_len,
                            maxLineGap=max_line_gap)
    # line_img = np.zeros(img.shape, dtype=np.uint8)  # this produces single-channel (grayscale) image
    line_img = np.zeros((*img.shape, 3), dtype=np.uint8)  # 3-channel RGB image
    draw_lines(line_img, lines)
    # draw_lines_debug2(line_img, lines)
    return line_img


# Python 3 has support for cool math symbols.
def weighted_img(img, initial_img, α=0.8, β=1., λ=0.):
    """
    `img` is the output of the hough_lines(), An image with lines drawn on it.
    Should be a blank image (all black) with lines drawn on it.

    `initial_img` should be the image before any processing.

    The result image is computed as follows:

    initial_img * α + img * β + λ
    NOTE: initial_img and img must be the same shape!
    """
    return cv2.addWeighted(initial_img, α, img, β, λ)


def filter_colors(image):
    """
    Filter the image to include only yellow and white pixels
    """
    # Filter white pixels
    white_mask = cv2.inRange(image, np.array([200, 200, 200]), np.array([255, 255, 255]))
    white_image = cv2.bitwise_and(image, image, mask=white_mask)
    # Filter yellow pixels
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, np.array([90, 100, 100]), np.array([110, 255, 255]))
    yellow_image = cv2.bitwise_and(image, image, mask=yellow_mask)
    # Combine the two above images
    image2 = cv2.addWeighted(white_image, 1., yellow_image, 1., 0.)
    show = False
    if show:
        f, axes = plt.subplots(2, 4, figsize=(24, 9))
        axes[0][0].imshow(image)
        axes[0][0].set_title("image")
        axes[0][1].imshow(white_mask)
        axes[0][1].set_title("white_mask")
        cv2.imshow("white_mask", white_mask)
        axes[0][2].imshow(white_image)
        axes[0][2].set_title("white_image")
        axes[0][3].imshow(hsv)
        axes[0][3].set_title("hsv")
        cv2.imshow("hsv", hsv)
        axes[1][0].imshow(yellow_mask)
        axes[1][0].set_title("yellow_mask")
        axes[1][1].imshow(yellow_image)
        axes[1][1].set_title("yellow_image")
        axes[1][2].imshow(image2)
        axes[1][2].set_title("image2")

    return image2


# #################################################################


# Global parameters

# Gaussian smoothing
kernel_size = 3

# Canny Edge Detector
low_threshold = 50
high_threshold = 150

# Region-of-interest vertices
# We want a trapezoid shape, with bottom edge at the bottom of the image
trap_bottom_width = 0.85  # width of bottom edge of trapezoid, expressed as percentage of image width
trap_top_width = 0.07  # ditto for top edge of trapezoid
trap_height = 0.4  # height of the trapezoid expressed as percentage of image height

# Hough Transform
rho = 2  # distance resolution in pixels of the Hough grid
theta = 1 * np.pi / 180  # angular resolution in radians of the Hough grid
threshold = 15  # minimum number of votes (intersections in Hough grid cell)
min_line_length = 10  # minimum number of pixels making up a line
max_line_gap = 20  # maximum gap in pixels between connectable line segments


# ############################################################
def visualize_points(points, img, show=False):
    """
    Visualizes the given points in the given image
    """
    visualize_points_image = np.copy(img)
    for point in points:
        cv2.circle(visualize_points_image, point, radius=15, color=(0, 0, 255), thickness=-5)
    if show:
        cv2.imshow("points", visualize_points_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return visualize_points_image


def annotate_image(image_in):
    """ Given an image Numpy array, return the annotated image as a Numpy array """
    # Only keep white and yellow pixels in the image, all other pixels become black
    image = filter_colors(image_in)
    # Read in and grayscale the image = (image*255).astype('uint8')  # this step is unnecessary now
    gray = grayscale(image)
    # Apply Gaussian smoothing
    blur_gray = gaussian_blur(gray, kernel_size)
    # Apply Canny Edge Detector
    edges = canny(blur_gray, low_threshold, high_threshold)
    show = False
    if show:
        cv2.imshow("gray", gray)
        cv2.imshow("blur_gray", blur_gray)
        cv2.imshow("edges", edges)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    # Create masked edges using trapezoid-shaped region-of-interest
    _imShape = image.shape
    vertices = np.array([[
        ((_imShape[1] * (1 - trap_bottom_width)) // 2, _imShape[0]),
        ((_imShape[1] * (1 - trap_top_width)) // 2, _imShape[0] - _imShape[0] * trap_height),
        (_imShape[1] - (_imShape[1] * (1 - trap_top_width)) // 2, _imShape[0] - _imShape[0] * trap_height),
        (_imShape[1] - (_imShape[1] * (1 - trap_bottom_width)) // 2, _imShape[0])]]
        , dtype=np.int32)
    srcPts = [
        [(_imShape[1] * (1 - trap_bottom_width)) // 2, _imShape[0]],
        [(_imShape[1] * (1 - trap_top_width)) // 2, _imShape[0] - _imShape[0] * trap_height],
        [_imShape[1] - (_imShape[1] * (1 - trap_top_width)) // 2, _imShape[0] - _imShape[0] * trap_height],
        [_imShape[1] - (_imShape[1] * (1 - trap_bottom_width)) // 2, _imShape[0]]]

    visual = visualize_points([(int(point[0]), int(point[1])) for point in srcPts], image_in)
    masked_edges = region_of_interest(edges, vertices)

    # Run Hough on edge detected image
    line_image = hough_lines(masked_edges, rho, theta, threshold, min_line_length, max_line_gap)

    # Draw lane lines on the original image
    initial_image = image_in.astype('uint8')
    annotated_image = weighted_img(line_image, initial_image)
    output_img = add_bird_view_image(subImage=visual, mainImage=annotated_image, place="ML")
    edges = np.dstack((edges, edges, edges))
    output_img = add_bird_view_image(subImage=edges, mainImage=output_img, place="TL")
    masked_edges = np.dstack((masked_edges, masked_edges, masked_edges))
    output_img = add_bird_view_image(subImage=masked_edges, mainImage=output_img, place="TM")
    output_img = add_bird_view_image(subImage=line_image, mainImage=output_img, place="TR")
    # output_img = add_bird_view_image(subImage=edges, mainImage=output_img, place="ML")
    return output_img


def add_bird_view_image(subImage, mainImage, place="RT"):
    # Load images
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


def process_image(image):
    # NOTE: The output you return should be a color image (3 channel) for processing video below
    # TODO: put your pipeline here,
    # you should return the final output (image with lines are drawn on lanes)
    result = annotate_image(image)
    return result


for i in range(9, 18):
    try:
        video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/video{i}.mp4")
        output_clip = video_file.fl_image(process_image)
        output_clip.write_videofile(f"OutputVideo/VideoNBN{i}.mp4", audio=False)
    except:
        pass
    print("_" * 150)
