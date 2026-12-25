import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_test = x_test / 255.0

model = tf.keras.models.load_model("results/digit_model.keras")

loss, accuracy = model.evaluate(x_test, y_test)

print("Test Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

plt.figure(figsize=(12, 5))

for digit in range(10):
    index = np.where(y_test == digit)[0][0]

    image = x_test[index]
    prediction = model.predict(image.reshape(1, 28, 28), verbose=0)
    predicted_digit = np.argmax(prediction)

    plt.subplot(2, 5, digit + 1)
    plt.imshow(image, cmap="gray")
    plt.title(f"Actual: {digit}\nPredicted: {predicted_digit}")
    plt.axis("off")

plt.tight_layout()
plt.show()