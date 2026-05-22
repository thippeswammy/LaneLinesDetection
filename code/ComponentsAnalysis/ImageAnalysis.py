import cv2
import numpy as np
import matplotlib.pyplot as plt


def Load_Numpy_Image(fileName="seg_map.npy"):
    loaded_array = np.load(fileName)
    for i in range(loaded_array.shape[0]):
        for n in range(loaded_array.shape[1]):
            if loaded_array[i][n] == 1 or loaded_array[i][n] == 0:
                loaded_array[i][n] = 0
            else:
                loaded_array[i][n] = 1
    return loaded_array


img = Load_Numpy_Image()
binaryImage = img.copy()
img = (img * 255).astype(np.uint8)
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].imshow(img)
ax[0].set_axis_off()
kernel = np.ones((5, 5), np.uint8)
eroded_img = cv2.erode(img, kernel, iterations=1)
ax[1].imshow(eroded_img)
ax[1].set_axis_off()
plt.show()
cv2.waitKey(0)
# fig, ax = plt.subplots(1, 2, figsize=(8, 3))
analysis = cv2.connectedComponentsWithStats(eroded_img, 4, cv2.CV_32S)
(totalLabels, label_ids, values, centroid) = analysis
print(totalLabels)
connectedComponents = np.zeros(eroded_img.shape, dtype="uint8")
#
_, ax = plt.subplots(1, 2, figsize=(8, 3))
for i in range(1, totalLabels):
    # area = values[i, cv2.CC_STAT_AREA]
    componentMask = (label_ids == i)
    componentMask = (label_ids == i).astype("uint8")

    # connectedComponents = cv2.bitwise_or(connectedComponents, componentMask)
    # cv2.imshow("Image", img)
    # cv2.imshow("Filtered Components", connectedComponents)
    # cv2.waitKey(0)
ax[0].imshow(connectedComponents)
ax[0].set_axis_off()
ax[1].imshow(eroded_img)
ax[1].set_axis_off()
plt.show()
cv2.waitKey(0)
