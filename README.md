# Indian Sign Language Alphabet Recognition

A deep learning-based application for recognising Indian Sign Language (ISL) alphabet signs using Convolutional Neural Networks (CNN).

## Overview

This project aims to recognise static Indian Sign Language alphabets (A–Z) from hand gesture images. A CNN model is trained on labelled hand sign images and used to predict the corresponding alphabet.

The application provides an interactive interface where users can upload an image, use a webcam, or record a video to obtain alphabet predictions.

## Features

- Recognition of 26 Indian Sign Language alphabets (A–Z).
- Image upload for alphabet prediction.
- Webcam support for capturing hand signs.
- Video recording and frame-by-frame alphabet predictions.
- Displays the top five predicted classes with confidence scores.

## Tech Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Numerical Computing:** NumPy
- **Image Processing:** OpenCV, Pillow
- **Interface:** Gradio
- **Development Environment:** Google Colab, VS Code

## Project Structure

```text
Indian-Sign-Language-Recognition/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    ├── sign_language_model.keras
    └── class_names.json
```

## Dataset

The dataset consists of labelled images representing the 26 Indian Sign Language alphabet classes (A–Z), organised into training, validation and testing sets.

## Model

A Convolutional Neural Network (CNN) was developed using TensorFlow and Keras to classify hand gesture images into their corresponding alphabet categories.

The trained model is saved in `.keras` format and loaded by the application for predictions.

## Run Locally

### Prerequisites

- Python 3.10 or compatible version supported by the dependencies.

### Installation

1. Clone the repository:

```bash
git clone https://github.com/AkshitaHans/Sign-Language-Alphabet-Recognition.git
cd Indian-Sign-Language-Recognition
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment.

**Windows:**

```powershell
.\.venv\Scripts\activate
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Start the application:

```bash
python app.py
```

6. Open the local URL displayed in the terminal, usually:

```text
http://127.0.0.1:7860
```

## Future Enhancements

- Improve prediction accuracy across different lighting conditions and backgrounds.
- Extend recognition to dynamic signs and continuous sign language.
- Explore real-time sign language recognition.
