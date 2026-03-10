#Human face detect eyes 
import cv2
import numpy as np

image=cv2.imread("eye.webp")
params=cv2.SimpleBlobDetector_Params()
params.filterByArea=True
params.minArea=100

params.filterByCircularity=True
params.minCircularity=0.5

params.filterByConvexity=True
params.minConvexity=0.5

params.filterByInertia=True
params.minInertiaRatio=0.3

detector=cv2.SimpleBlobDetector_create(params)

keypoint=detector.detect(image)

print(keypoint)

numberOfBlob=len(keypoint)
print(numberOfBlob)

blank=np.zeros((1,1))
blob=cv2.drawKeypoints(image,keypoint,blank,(255,0,0),cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


cv2.imshow("Output",blob)


cv2.waitKey(0)
cv2.destroyAllWindows()