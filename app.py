from pathlib import Path
import json

import gradio as gr
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image

# Keep the trained model and class_names.json inside the models folder.
ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "sign_language_model.keras"
LABEL_PATH = MODEL_DIR / "class_names.json"

IMAGE_SIZE = (128, 128)


def load_resources():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Copy sign_language_model.keras into the project's models folder."
        )
    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Class labels not found: {LABEL_PATH}\n"
            "Copy class_names.json into the project's models folder."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    return model, class_names


model, class_names = load_resources()


def predict_image(image):
    """Predict the top five alphabet classes from one image."""
    if image is None:
        return {}

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    image = image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[-5:][::-1]

    return {
        str(class_names[int(index)]): float(probabilities[index])
        for index in top_indices
    }


def predict_video(video_path):
    """
    Analyse selected frames from a recorded video.
    This classifies individual frames; it does not translate continuous
    sign-language sentences or recognise motion-based signs.
    """
    if video_path is None:
        return "Record or upload a video first."

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return "Could not open the video. Try recording or uploading it again."

    frame_number = 0
    analysed_frames = 0
    results = []
    frame_step = 10  # Analyse every 10th frame.

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if frame_number % frame_step == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                prediction = predict_image(pil_image)

                if prediction:
                    best_label = max(prediction, key=prediction.get)
                    confidence = prediction[best_label] * 100
                    results.append(
                        f"Frame {frame_number}: {best_label} "
                        f"({confidence:.2f}%)"
                    )
                    analysed_frames += 1

            frame_number += 1
    finally:
        capture.release()

    if not results:
        return "No frames could be analysed."

    summary = [
        f"Frames analysed: {analysed_frames}",
        "",
        "Frame-by-frame predictions:",
        *results
    ]
    return "\n".join(summary)


with gr.Blocks(title="Indian Sign Language Alphabet Recognition") as demo:
    gr.Markdown(
        """
        # Indian Sign Language Alphabet Recognition
        A CNN-based demo for static Indian Sign Language alphabet recognition (A–Z).

        Upload an image or use the webcam for a single-frame prediction.
        You can also record/upload a video to classify selected frames.
        """
    )

    with gr.Tab("Image / Webcam"):
        image_input = gr.Image(
            sources=["upload", "webcam"],
            type="pil",
            label="Upload an image or capture a hand sign"
        )
        image_output = gr.Label(
            num_top_classes=5,
            label="Top predictions"
        )
        image_button = gr.Button("Predict")
        image_button.click(
            fn=predict_image,
            inputs=image_input,
            outputs=image_output
        )

    with gr.Tab("Record / Upload Video"):
        video_input = gr.Video(
            sources=["upload", "webcam"],
            label="Record or upload a sign-language video"
        )
        video_output = gr.Textbox(
            label="Frame predictions",
            lines=15
        )
        video_button = gr.Button("Analyse video")
        video_button.click(
            fn=predict_video,
            inputs=video_input,
            outputs=video_output
        )

    gr.Markdown(
        """
        **Project limitation:** The model was trained on static alphabet images.
        Video mode classifies sampled frames independently; it does not perform
        continuous sign-language or sentence translation.
        """
    )


if __name__ == "__main__":
    demo.launch()
