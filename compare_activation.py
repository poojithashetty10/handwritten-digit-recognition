import tensorflow as tf
from tensorflow.keras import layers, models

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

def create_model(activation):
    model = models.Sequential([
        layers.Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation=activation),
        layers.Dropout(0.2),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

for activation in ['relu', 'sigmoid']:
    print("\nTraining with", activation, "activation")

    model = create_model(activation)

    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=32,
        verbose=1
    )

    loss, accuracy = model.evaluate(x_test, y_test)

    print(activation, "Test Accuracy:", accuracy * 100, "%")