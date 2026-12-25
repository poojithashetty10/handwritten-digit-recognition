import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

model = tf.keras.models.load_model("results/digit_model.keras")

img = Image.open("my_images/eight.png").convert("L")
img = ImageOps.invert(img)

img = ImageOps.autocontrast(img)

bbox = img.getbbox()
if bbox:
    img = img.crop(bbox)

img.thumbnail((20, 20))

canvas = Image.new("L", (28, 28), 0)
x = (28 - img.width) // 2
y = (28 - img.height) // 2
canvas.paste(img, (x, y))

img_array = np.array(canvas) / 255.0
img_array = img_array.reshape(1, 28, 28)

prediction = model.predict(img_array)
digit = np.argmax(prediction)

print("Predicted Digit:", digit)
plt.imshow(canvas, cmap="gray")
plt.title(f"Predicted Digit: {digit}")
plt.axis("off")
plt.show()