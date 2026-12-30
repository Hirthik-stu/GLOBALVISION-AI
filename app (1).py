
import os
import io
import zipfile
import numpy as np
import gradio as gr

from huggingface_hub import hf_hub_download
from deepface import DeepFace

# Configuration
HF_TOKEN = os.environ.get("HF_TOKEN")
REPO_ID = "Hirthik-18/globalvision-reference-data"
ZIP_NAME = "GLOBALVISION_embeddings.zip"

if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN environment variable is missing.")

# Download private reference data
zip_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=ZIP_NAME,
    repo_type="dataset",
    token=HF_TOKEN
)

# Load reference embeddings
reference_embeddings = {}

with zipfile.ZipFile(zip_path, "r") as archive:
    for filename in archive.namelist():
        if filename.endswith(".npy"):
            group = os.path.basename(filename).replace(".npy", "")
            centroid = np.load(
                io.BytesIO(archive.read(filename))
            ).astype(np.float32)

            centroid /= max(np.linalg.norm(centroid), 1e-12)
            reference_embeddings[group] = centroid

if len(reference_embeddings) != 7:
    raise RuntimeError(
        f"Expected 7 reference groups, found {len(reference_embeddings)}"
    )

def analyze_face(image):

    if image is None:
        return "Please capture or upload a face image."

    try:
        result = DeepFace.represent(
            img_path=image,
            model_name="Facenet512",
            detector_backend="opencv",
            enforce_detection=True,
            align=True
        )

        query = np.array(
            result[0]["embedding"],
            dtype=np.float32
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

        report = "GLOBALVISION AI\n"
        report += "LIVE FACE ANALYSIS\n"
        report += "=" * 35 + "\n\n"

        report += "FACE DETECTION: SUCCESSFUL\n\n"
        report += "CLOSEST REFERENCE GROUP:\n"
        report += ranked[0][0].replace("_", " ").upper()
        report += "\n\nSIMILARITY COMPARISON\n"

        for group, score in ranked:
            report += f"\n{group.replace('_', ' ')}: {score:.4f}"

        report += """

NOTE:
These values represent similarity to the
available demographic reference groups.
They are not nationality predictions or
calibrated probabilities.
"""

        return report

    except Exception as error:
        return f"Analysis failed: {str(error)}"


demo = gr.Interface(
    fn=analyze_face,
    inputs=gr.Image(
        sources=["webcam", "upload"],
        type="filepath",
        label="Capture or Upload Face"
    ),
    outputs=gr.Textbox(
        label="GLOBALVISION AI Analysis",
        lines=18
    ),
    title="🌍 GLOBALVISION AI",
    description="Live Facial Feature Extraction and Reference Similarity Analysis",
    submit_btn="ANALYZE FACE"
)

PORT = int(os.environ.get("PORT", 7860))

demo.launch(
    server_name="0.0.0.0",
    server_port=PORT,
    share=False
)
