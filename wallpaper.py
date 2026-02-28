import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camara")
    exit()

resized = False
img = cv.imread('Wallpaper.jpg')


past = None
final = None

while True:
    ret, now = cap.read()
    
    if not resized:
        img = cv.resize(img, (now.shape[1], now.shape[0]))
    
    now = cv.cvtColor(now, cv.COLOR_BGR2GRAY)
    now = cv.GaussianBlur(now, (5,5), 0)
    ret, now = cv.threshold(now, 60, 255, cv.THRESH_BINARY)
    
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    
    if past is not None:
        change = now - past
        change = cv.cvtColor(change, cv.COLOR_GRAY2BGR)
        final = cv.bitwise_and(change, img)
        cv.imshow('Wallpaper', final)
    key = cv.waitKey(1)
    if key == ord('x'):
        break
    
    past = now
    
cap.release()
cv.destroyAllWindows()