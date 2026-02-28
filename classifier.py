import cv2 as cv
import numpy as np

model_path = 'resnet50-v2-7.onnx'
net = cv.dnn.readNet(model_path)

def classify(image):
    # Create the blob (mean values and scale factor depend on specific training)
    blob = cv.dnn.blobFromImage(
        image,
        scalefactor=0.01,
        size=(224, 224),
        mean=(104, 117, 123),
        swapRB=True
    )

    # Set the input to the network
    net.setInput(blob)

    # Run the forward pass to get the output predictions
    predictions = net.forward()
    probs = np.exp(predictions) / np.sum(np.exp(predictions))

    # Load ImageNet class labels (ensure you have this file)
    with open('imagenet_classes.txt', 'r') as f:
        classes = [line.strip() for line in f.readlines()]

    # Find the class with the highest probability
    class_id = probs.argmax()
    confidence = probs[0][class_id]
    predicted_class = classes[class_id]
    return (predicted_class, confidence)

def main():
    # Load the image
    image = cv.imread('images/cat.jpg')
    p, c = classify(image)
    print(f"Prediction: {p} with confidence {100*c:.2f}%")

if __name__ == "__main__":
    main()