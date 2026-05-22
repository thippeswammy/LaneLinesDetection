import cv2
# 1,590,591,65
img = cv2.imread(r"D:\downloadFiles\front_3\TestingVideo\TempMasks - Copy\road3_00065.png")
resi = cv2.resize(img, (106, 81))
cv2.imwrite("file.png", resi)
