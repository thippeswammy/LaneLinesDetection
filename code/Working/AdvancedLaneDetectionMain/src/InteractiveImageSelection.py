import matplotlib.pyplot as plt
# import Advanced_lane_working4 as AdvanceLane

from moviepy.editor import VideoFileClip
#
# points = [[560, 450],
#           [720, 450],
#           [1210, 700],
#           [70, 700]]
#
# midY = 500
# midX = 640
#
# fig, ax = None, None  # Initialize as None initially
# srcPts = [[560, 450],
#           [720, 450],
#           [1210, 700],
#           [70, 700]]
#
#
# def update_mouse_coordinates(event):
#     global ax
#     if event.inaxes:
#         x, y = event.xdata, event.ydata
#         ax.set_title(f'X: {int(x)}, Y: {int(y)}')
#         plt.gcf().canvas.draw_idle()
#
#
# def onclick(event):
#     global ax
#     if event.inaxes:
#         x, y = event.xdata, event.ydata
#         x = int(x)
#         y = int(y)
#         if x < midX and y < midY:
#             srcPts[0] = [x, y]
#             print(srcPts[0], "TL")
#         elif x > midX and y < midY:
#             srcPts[1] = [x, y]
#             print(srcPts[1], "TR")
#         elif x > midX and y > midY:
#             srcPts[2] = [x, y]
#             print(srcPts[2], "BR")
#         elif x < midX and y > midY:
#             srcPts[3] = [x, y]
#             print(srcPts[3], "BL")
#         print(srcPts)
#         circ = plt.Circle((x, y), radius=5, color='red', fill=False)
#         ax.add_patch(circ)  # Use global ax here
#         plt.gcf().canvas.draw_idle()
#
#
# def InteractiveImageSelectionShow(image):
#     global fig, ax
#     fig, ax = plt.subplots(figsize=(10, 10))
#     ax.imshow(image)
#     ax.set_title('input points =')
#     ax.set_xlabel('X-axis')
#     ax.set_ylabel('Y-axis')
#     fig.canvas.mpl_connect('button_press_event', onclick)
#     fig.canvas.mpl_connect('motion_notify_event', update_mouse_coordinates)
#     plt.show()

import matplotlib.pyplot as plt

points = [[560, 450],
          [720, 450],
          [1210, 700],
          [70, 700]]

midY = 500
midX = 640

fig, ax = None, None  # Initialize as None initially
srcPts = [[560, 450],
          [720, 450],
          [1210, 700],
          [70, 700]]


def update_mouse_coordinates(event):
    global ax
    if event.inaxes:
        x, y = event.xdata, event.ydata
        ax.set_title(f'X: {int(x)}, Y: {int(y)}')
        plt.gcf().canvas.draw_idle()


def onclick(event):
    global ax
    if event.inaxes:
        x, y = event.xdata, event.ydata
        x = int(x)
        y = int(y)
        if x < midX and y < midY:
            srcPts[0] = [x, y]
            print(srcPts[0], "TL")
        elif x > midX and y < midY:
            srcPts[1] = [x, y]
            print(srcPts[1], "TR")
        elif x > midX and y > midY:
            srcPts[2] = [x, y]
            print(srcPts[2], "BR")
        elif x < midX and y > midY:
            srcPts[3] = [x, y]
            print(srcPts[3], "BL")
        circ = plt.Circle((x, y), radius=5, color='red', fill=False)
        ax.add_patch(circ)  # Use global ax here
        plt.gcf().canvas.draw_idle()


def InteractiveImageSelectionShow(image):
    global fig, ax
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)
    ax.set_title('input points =')
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    fig.canvas.mpl_connect('button_press_event', onclick)
    fig.canvas.mpl_connect('motion_notify_event', update_mouse_coordinates)
    plt.show()
    return srcPts


def save_points_to_file(points_list, file_path):
    with open(file_path, 'w') as file:
        val = read_points_from_file(file_path)
        file.write(val + "")
        file.write('\n')
        for points in points_list:
            for point in points:
                file.write(f"{point[0]}, {point[1]}\n")


def read_points_from_file(file_path):
    with open(file_path, 'r') as file:
        return file.read()


pointsList = []


def pipeline(img):
    _point = InteractiveImageSelectionShow(img)
    # save_points_to_file([_point], f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video__{i}.txt")
    return img


if __name__ == "__main__":
    for i in range(1, 2):  # Process only one video file
        # Load the video file
        video_file = VideoFileClip(f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.mp4")
        # try:
        #     # pointsList = read_points_from_file(
        #     #     f"F:/RunningProjects/LaneLinesDetection/InputVideo/LowFrame/video{i}.txt")
        # except:
        #     pass
        # Apply the pipeline function to each frame
        output_clip = video_file.fl_image(pipeline)
        output_clip.write_videofile(f"OutputVideo/VideoW4LF_{i}.mp4", audio=False)
        print("-" * 150)
