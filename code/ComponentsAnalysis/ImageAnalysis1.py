import cv2
import numpy as np
import matplotlib.pyplot as plt


def Load_Numpy_Image(fileName="seg_map.npy"):
    loaded_array = np.load(fileName)
    for _i in range(loaded_array.shape[0]):
        for n in range(loaded_array.shape[1]):
            if loaded_array[_i][n] == 1 or loaded_array[_i][n] == 0:
                loaded_array[_i][n] = 0
            else:
                loaded_array[_i][n] = 1
    return loaded_array


def Load_Numpy_Image_color(fileName="image.npy"):
    imgColor = np.load(fileName)
    imgGray = cv2.cvtColor(imgColor, cv2.COLOR_BGR2GRAY)
    return imgGray


img = Load_Numpy_Image()
binaryImage = img.copy()
img = (img * 255).astype(np.uint8)

fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].imshow(img, cmap='gray')
ax[0].set_axis_off()

kernel = np.ones((5, 5), np.uint8)
eroded_img = cv2.erode(img, kernel, iterations=1)
ax[1].imshow(eroded_img, cmap='gray')
ax[1].set_axis_off()

analysis = cv2.connectedComponentsWithStats(eroded_img, 4, cv2.CV_32S)
(totalLabels, label_ids, values, centroid) = analysis

connectedComponents = np.zeros(eroded_img.shape, dtype="uint8")


def column_wise_sum(nested_list):
    colum_sum = np.sum(nested_list, axis=0)
    return colum_sum.tolist()


# Assuming column_wise_sum and label_ids are already defined
f, axes = plt.subplots(28, 3, figsize=(24, 48))  # Adjusted to handle up to 84 components
Count = 0
comp = 0
for i in range(1, totalLabels):  # Adjust range as needed
    componentMask = (label_ids == i).astype("uint8")
    col_sum = column_wise_sum(componentMask)
    col_sum_ = np.array(col_sum)
    comp += 1
    max_index = col_sum_.argmax() + 1  # Adding 1 to convert from 0-based to 1-based index
    if 170 < max_index < 340:
        continue
    print(max_index)
    Count += 1
    axes[(Count - 1) // 3, ((Count - 1) % 3)].plot(range(1, len(col_sum) + 1), col_sum)
    axes[(Count - 1) // 3, ((Count - 1) % 3)].axvline(x=max_index, color='r',
                                                      linestyle='--')  # Marking the max index with a red dashed line
    axes[(Count - 1) // 3, ((Count - 1) % 3)].set_title('Component ' + str(i) + ' Max Index: ' + str(max_index))

plt.tight_layout()
plt.show()
