# Handwritten Character Recognition using CNN and Streamlit

## Author

**Kuna Sujitha**

---

# Project Overview

This project implements a Deep Learning-based Handwritten Character Recognition system using a Convolutional Neural Network (CNN) trained on the EMNIST Letters dataset.

A Streamlit web application is integrated with the trained model, allowing users to upload handwritten character images and receive real-time predictions.

The project demonstrates the complete machine learning workflow, including data preprocessing, model training, evaluation, model saving, and deployment through an interactive web interface.

---

# Features

* Handwritten character recognition (A–Z)
* CNN-based image classification
* Data augmentation for improved generalization
* Model evaluation and testing
* Real-time prediction using Streamlit
* User-friendly web interface
* Upload handwritten images for instant classification

---

# Dataset

## EMNIST Letters Dataset

The model is trained on the EMNIST Letters dataset provided through TensorFlow Datasets.

### Dataset Information

* 26 English alphabet classes
* Grayscale images
* Image size: 28 × 28 pixels
* Thousands of handwritten samples
* Labels converted from 1–26 to 0–25

---

# Technologies Used

* Python
* TensorFlow
* Keras
* TensorFlow Datasets
* NumPy
* Matplotlib
* Streamlit
* Pillow

---

# Project Workflow

## 1. Data Loading

Load the EMNIST Letters dataset using TensorFlow Datasets.

## 2. Data Preprocessing

* Convert images to float32
* Normalize pixel values (0–255 → 0–1)
* Convert labels from 1–26 to 0–25
* Shuffle and batch data

## 3. Data Augmentation

The model uses:

* Random Rotation
* Random Zoom
* Random Translation
* Random Brightness
* Random Contrast
* Gaussian Noise

These augmentations help the model generalize to different handwriting styles.

## 4. CNN Model Training

The CNN learns important image features and classifies handwritten alphabet characters.

## 5. Model Evaluation

The model is evaluated on unseen test samples to measure prediction accuracy.

## 6. Model Deployment

The trained model is deployed using Streamlit, enabling users to upload images and obtain predictions through a web interface.

---

# CNN Architecture

```
Input Layer (28×28×1)

↓ Data Augmentation Layers

↓ Conv2D (32 Filters)

↓ MaxPooling2D

↓ Conv2D (64 Filters)

↓ MaxPooling2D

↓ Flatten

↓ Dense (128 Units)

↓ Dropout (0.3)

↓ Dense (26 Units - Softmax)
```

---

# Streamlit Application

The Streamlit application provides:

### Image Upload

Users can upload handwritten character images.

### Automatic Preprocessing

Uploaded images are:

* Converted to grayscale
* Resized to 28×28
* Normalized

### Prediction

The trained CNN model predicts the handwritten character and displays the result instantly.

---

# Project Structure

```
handwritten_character_recognition/
│
├── dl_handwritten_character_recognition_cnn.py
├── app.py
├── handwritten_character_cnn.keras
├── requirements.txt
├── README.md

```

---

# Installation

## Clone Repository

```
git clone https://github.com/your-username/handwritten-character-recognition.git
```

## Navigate to Project Folder

```
cd handwritten-character-recognition
```

## Install Dependencies

```
pip install -r requirements.txt
```

---

# Run Model Training

```
python dl_handwritten_character_recognition_cnn.py
```

---

# Launch Streamlit Application

```
streamlit run app.py
```

---

# Results

* Successfully trained a CNN model on the EMNIST Letters dataset.
* Achieved accurate handwritten character classification.
* Built an interactive Streamlit application for real-time predictions.
* Demonstrated end-to-end machine learning deployment.

---

# Future Improvements

* Support lowercase and uppercase letters
* Add digit recognition
* Real-time webcam recognition
* CRNN-based word recognition
* Full handwritten sentence recognition
* Cloud deployment

---

# Conclusion

This project demonstrates how Convolutional Neural Networks can be used to recognize handwritten English alphabet characters. By integrating the trained model with a Streamlit web application, the system provides a complete end-to-end solution for real-time handwritten character recognition.
