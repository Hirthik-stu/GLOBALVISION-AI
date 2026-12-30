
import os
import numpy as np
import gradio as gr
from deepface import DeepFace

EMBEDDINGS_DIR = "embeddings"

reference_embeddings = {}

for filename in os.listdir(EMBEDDINGS_DIR):
    if filename.endswith(".npy"):
        group = filename.replace(".npy", "")
        reference_embeddings[group] = np.load(
            os.path.join(EMBEDDINGS_DIR, filename)
        )

def analyze_face(image):
    if image is None:
        return "Please capture a face image."

    try:
        result = DeepFace.represent(
            img_path=image,
            model_name="Facenet512",
            detector_backend="opencv",
            enforce_detection=True,
            align=True
        )

        query = np.array(
            result[0]["embedding"], dtype=np.float32
        )
        query /= max(np.linalg.norm(query), 1e-12)

        scores = {
            group: float(np.dot(query, centroid))
            for group, centroid in reference_embeddings.items()
        }

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        report = "GLOBALVISION AI - FACE ANALYSIS\n"
        report += "=" * 35 + "\n\n"
        report += "Closest reference demographic group: "
        report += ranked[0][0].replace("_", " ") + "\n\n"
        report += "REFERENCE SIMILARITY SCORES\n"

        for group, score in ranked:
            report += f"{group}: {score:.4f}\n"

        report += (
            "\nNote: These are demographic reference similarities, "
            "not nationality predictions or probabilities."
        )

        return report

    except Exception as e:
        return f"Analysis error: {str(e)}"


demo = gr.Interface(
    fn=analyze_face,
    inputs=gr.Image(
        sources=["webcam"],
        type="filepath",
        label="Capture Face"
    ),
    outputs=gr.Textbox(
        label="Analysis Report",
        lines=15
    ),
    title="🌍 GLOBALVISION AI",
    description="Live Facial Feature Extraction and Reference Similarity Analysis",
    submit_btn="ANALYZE FACE"
)

demo.launch(server_name="0.0.0.0", server_port=7860)
