import cv2

# Create a blank image
image = cv2.imread(
    'F:\RunningProjects\LaneLinesDetection\code\Working\AdvancedLaneDetectionMain1\src\chessOutput\calibration1.jpg')

# Display the image
cv2.imshow('Test Image', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
