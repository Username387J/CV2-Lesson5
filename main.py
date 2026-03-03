import cv2
import numpy as np


image=cv2.imread("image.jpg",1)
greyImg=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

greyblurred=cv2.blur(greyImg,(3,3))


detectedCircles=cv2.HoughCircles(greyblurred,cv2.HOUGH_GRADIENT,1,20,param1=50, param2=30,minRadius=1,maxRadius=40)
print(detectedCircles)

if detectedCircles is not None:
    detectedCircles=np.uint16(np.around(detectedCircles))
    print(detectedCircles)
    for i in detectedCircles[0,:]:
        x,y,r=i[0],i[1],i[2]
        cv2.circle(image,(x,y),r,(0,255,0),2)
        cv2.circle(image,(x,y),1,(255,0,0),2)
    cv2.imshow("Detected Circles",image)
    cv2.waitKey(0)
cv2.destroyAllWindows()


