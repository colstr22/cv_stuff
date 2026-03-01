import cv2 as cv
import numpy as np
from classifier import classify

WINDOW_NAME = "Dumb Detector 2.0"
cv.namedWindow(WINDOW_NAME, cv.WINDOW_NORMAL)
cv.setWindowProperty(WINDOW_NAME, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

def non_max_suppression(boxes, probs=None, overlapThresh=0.3):
	if len(boxes) == 0:
		return []
	if boxes.dtype.kind == "i":
		boxes = boxes.astype("float")
	pick = []
	x1 = boxes[:, 0]
	y1 = boxes[:, 1]
	x2 = boxes[:, 2]
	y2 = boxes[:, 3]
	area = (x2 - x1 + 1) * (y2 - y1 + 1)
	idxs = y2
	if probs is not None:
		idxs = probs
	idxs = np.argsort(idxs)
	while len(idxs) > 0:
		last = len(idxs) - 1
		i = idxs[last]
		pick.append(i)
		xx1 = np.maximum(x1[i], x1[idxs[:last]])
		yy1 = np.maximum(y1[i], y1[idxs[:last]])
		xx2 = np.minimum(x2[i], x2[idxs[:last]])
		yy2 = np.minimum(y2[i], y2[idxs[:last]])
		w = np.maximum(0, xx2 - xx1 + 1)
		h = np.maximum(0, yy2 - yy1 + 1)
		overlap = (w * h) / area[idxs[:last]]
		idxs = np.delete(idxs, np.concatenate(([last],
			np.where(overlap > overlapThresh)[0])))
	return boxes[pick].astype("int")


def selective_search(image):
	ss = cv.ximgproc.segmentation.createSelectiveSearchSegmentation()
	ss.setBaseImage(image)
	ss.switchToSelectiveSearchFast()
	rects = ss.process()
	return rects


def main():
	image = cv.imread('images/crosswalk.jpg')
	MIN_CONF = 0.8
	TOL = 0.1
	rects = selective_search(image)
	proposals = []
	boxes = []
	for (x, y, w, h) in rects:
		if w / float(image.shape[0]) < TOL or h / float(image.shape[1]) < TOL:
			continue
		roi = image[y:y + h, x:x + w]
		roi = cv.cvtColor(roi, cv.COLOR_BGR2RGB)
		roi = cv.resize(roi, (224, 224))
		proposals.append(roi)
		boxes.append((x, y, w, h))

	preds = [classify(roi) for roi in proposals]
	labels = {}

	for (i, p) in enumerate(preds):
		(label, prob) = p
		if prob >= MIN_CONF:
			(x, y, w, h) = boxes[i]
			box = (x, y, x + w, y + h)
			L = labels.get(label, [])
			L.append((box, prob))
			labels[label] = L

	# loop over the labels for each of detected objects in the image
	for label in labels.keys():
		# clone the original image so that we can draw on it
		print("[INFO] showing results for '{}'".format(label))
		clone = image.copy()
		# loop over all bounding boxes for the current label
		for (box, prob) in labels[label]:
			# draw the bounding box on the image
			(startX, startY, endX, endY) = box
			cv.rectangle(clone, (startX, startY), (endX, endY),
				(0, 255, 0), 2)
		cv.imshow(WINDOW_NAME, clone)
		cv.waitKey(0)
		clone = image.copy()
		boxes = np.array([p[0] for p in labels[label]])
		proba = np.array([p[1] for p in labels[label]])
		boxes = non_max_suppression(boxes, proba)
		for (startX, startY, endX, endY) in boxes:
			cv.rectangle(clone, (startX, startY), (endX, endY), (0, 255, 0), 2)
			y = startY - 10 if startY - 10 > 10 else startY + 10
			cv.putText(clone, label, (startX, y), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)
		# show the output after apply non-maxima suppression
		cv.imshow(WINDOW_NAME, clone)
		cv.waitKey(0)

if __name__ == '__main__':
    main()