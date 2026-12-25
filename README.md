# Handwritten Digit Recognition

A Python-based Deep Learning project that recognizes handwritten digits (0–9) using the MNIST dataset and a trained neural network.

## 🌐 Live Demo

Try the Handwritten Digit Recognition website here:

[Click here to test the project]https://handwritten-digit-recognition-jutugqopycs5jyskzabqrq.streamlit.app/

## Features
- Recognizes handwritten digits from 0 to 9.
- Trains a model using the MNIST dataset.
- Compares ReLU and Sigmoid activation functions.
- Predicts digits from custom uploaded images.
- Displays actual and predicted digits.

## Technologies Used
- Python
- TensorFlow
- NumPy
- Matplotlib
- OpenCV
- Pillow
- MNIST Dataset

## Model Accuracy
- ReLU: 97.75%
- Sigmoid: 96.91%

## Project Structure
- `main.py` – Main project file
- `preprocessing.py` – Image preprocessing
- `model.py` – Neural network model
- `train.py` – Model training
- `evaluate.py` – Model evaluation
- `compare_activation.py` – Activation function comparison
- `predict.py` – Custom image prediction
- `results/` – Saved trained model
- `my_images/` – Custom handwritten digit images

## Installation and Execution

1. Clone the repository:
   `git clone YOUR_REPOSITORY_URL`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Train the model:
   `python train.py`

4. Run predictions:
   `python predict.py`

