# Indian Sign Language Alphabet Recognition

A CNN-based project for recognising **static Indian Sign Language alphabet signs (A–Z)**.

## Project structure

```text
Indian-Sign-Language-Recognition/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    ├── sign_language_model.keras
    └── class_names.json
```

## Important: add your trained model files

The trained model is not included in this starter folder because it is saved in your Google Drive.

Copy these two files from:

`SignLanguageRecognition/models/`

into this project's `models/` folder:

- `sign_language_model.keras`
- `class_names.json`

The app expects the following exact paths:

- `models/sign_language_model.keras`
- `models/class_names.json`

You do not need to copy the dataset to run the app.

## Run in VS Code (Windows)

1. Extract this folder.
2. Open the `Indian-Sign-Language-Recognition` folder in VS Code.
3. Copy the two model files into the `models` folder.
4. Open the VS Code terminal in the project folder.
5. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

6. Activate it in PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt instead:

   ```cmd
   .venv\Scripts\activate.bat
   ```

7. Install the dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

8. Start the app:

   ```powershell
   python app.py
   ```

9. Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Features

- Upload an image and view the top five alphabet predictions.
- Capture a still image using the webcam.
- Record or upload a video and classify selected frames.

## Scope and limitations

The model was trained for static alphabet classification. Video mode samples frames and predicts each frame independently. It does **not** recognise motion-based signs, continuous signing, words, or full sentences.

## Windows note

If TensorFlow or one of its compiled libraries is blocked by Windows Smart App Control / an Application Control policy, installing the requirements may not resolve that policy restriction. The same trained model can still be used in Google Colab. Do not retrain the model just to run this app.
