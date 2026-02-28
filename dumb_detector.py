import cv2 as cv
import numpy as np
from classifier import classify

# Image Pyramid
def image_pyramid(image, scale=1.5, minSize=(224, 224)):
	# yield the original image
	yield image
	# keep looping over the image pyramid
	while True:
		# compute the dimensions of the next image in the pyramid
		w = int(image.shape[1] / scale)
		h = int(image.shape[0] / scale)
		image = cv.resize(image, (w, h))
		# if the resized image does not meet the supplied minimum
		# size, then stop constructing the pyramid
		if image.shape[0] < minSize[1] or image.shape[1] < minSize[0]:
			break
		# yield the next image in the pyramid
		yield image

# Sliding Window
def sliding_window(image, step, ws):
	for y in range(0, image.shape[0] - ws[1], step):
		for x in range(0, image.shape[1] - ws[0], step):
			yield (x, y, image[y:y + ws[1], x:x + ws[0]])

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

# Non-Maxima Supression
image = cv.imread('images/crosswalk.jpg')
pyramid = image_pyramid(image, scale=2)
rois = []
locs = []
ROI_SIZE = (100, 100)
WIN_STEP = 64
MIN_CONF = 0.8

window_name = "Dumb Detector 1.0"
cv.namedWindow(window_name, cv.WINDOW_NORMAL)
cv.setWindowProperty(window_name, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

# loop over the image pyramid
for i in pyramid:
	# determine the scale factor between the *original* image
	# dimensions and the *current* layer of the pyramid
	scale = image.shape[1] / float(i.shape[1])
	# for each layer of the image pyramid, loop over the sliding
	# window locations
	for (x, y, roiOrig) in sliding_window(image, WIN_STEP, ROI_SIZE):
		# scale the (x, y)-coordinates of the ROI with respect to the
		# *original* image dimensions
		x = int(x * scale)
		y = int(y * scale)
		w = int(ROI_SIZE[0] * scale)
		h = int(ROI_SIZE[1] * scale)
		# take the ROI and preprocess it so we can later classify
		# the region using Keras/TensorFlow
		roi = cv.resize(roiOrig, (224, 224))
		#roi = img_to_array(roi)
		#roi = preprocess_input(roi)
		# update our list of ROIs and associated coordinates
		rois.append(roi)
		locs.append((x, y, x + w, y + h))

preds = [classify(roi) for roi in rois]
labels = {}

# loop over the predictions
for (i, tup) in enumerate(preds):
	(p, c) = tup
	# filter out weak detections by ensuring the predicted probability
	# is greater than the minimum probability
	if c >= MIN_CONF:
		# grab the bounding box associated with the prediction and
		# convert the coordinates
		box = locs[i]
		# grab the list of predictions for the label and add the
		# bounding box and probability to the list
		L = labels.get(p, [])
		L.append((box, c))
		labels[p] = L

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
	cv.imshow("Before", clone)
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
	cv.imshow("After", clone)
	cv.waitKey(0)
