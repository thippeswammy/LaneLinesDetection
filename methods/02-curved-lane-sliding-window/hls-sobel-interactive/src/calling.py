import cv2
import InteractiveImageSelection as InteractiveImage

img = cv2.imread(
    "/code/Working/AdvancedLaneDetectionMain1/src/SmallTests/clickImages/extracted_frames/frame_0.jpg")
InteractiveImage.InteractiveImageSelectionShow(img)
