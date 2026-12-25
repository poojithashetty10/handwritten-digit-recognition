import cv2
import numpy as np

def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        print("Image not found!")
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(gray, (28, 28))

    _, processed = cv2.threshold(
        resized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return processed