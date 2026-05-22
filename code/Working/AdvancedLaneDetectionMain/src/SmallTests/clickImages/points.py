import numpy as np
import cv2

# Define a dummy perspective transformation matrix
M = np.array([[0.907, 0.258, -182],
              [-0.153, 1.44, 58],
              [0.000306, 0.000731, 1]])

# Define 6 points (x, y)
points = np.array([[[10, 10]],
                   [[200, 50]],
                   [[300, 100]],
                   [[500, 200]],
                   [[600, 300]],
                   [[700, 400]]], dtype=np.float32)

# Apply perspective transformation
transformed_points = cv2.perspectiveTransform(points, M)

# Print original and transformed points
print("Original Points:\n", points)
print("Transformed Points:\n", transformed_points)
