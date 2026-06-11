import os
import io
import torch
import numpy as np
import torch.nn as nn
import torchxrayvision as xrv
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import pydicom

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from openai import AzureOpenAI
import uvicorn

# -------------------------
# Load Environment
# -------------------------

load_dotenv()

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

print("Azure Key Loaded:", bool(AZURE_OPENAI_KEY))
print("Azure Endpoint:", AZURE_OPENAI_ENDPOINT)
print("Azure API Version:", AZURE_OPENAI_API_VERSION)
print("Azure Deployment:", AZURE_OPENAI_DEPLOYMENT)

# -------------------------
# Azure Client (Correct Way)
# -------------------------

client = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION,
)

# -------------------------
# FastAPI App
# -------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Load Model Once
# -------------------------

print("Loading TorchXRayVision model...")
chest_model = xrv.models.DenseNet(weights="densenet121-res224-chex")
chest_model.eval()
print("Chest model loaded.")

MURA_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "mura_model.pth")
)

print("Loading MURA model...")
mura_model = models.densenet121(weights=None)
mura_model.classifier = nn.Linear(mura_model.classifier.in_features, 1)
mura_state = torch.load(MURA_MODEL_PATH, map_location="cpu")
mura_model.load_state_dict(mura_state)
mura_model.eval()
print("MURA model loaded.")

# -------------------------
# Image Preprocessing
# -------------------------

def preprocess_image(file_bytes, filename):
    if filename.lower().endswith(".dcm"):
        dicom = pydicom.dcmread(io.BytesIO(file_bytes))
        img = dicom.pixel_array
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("L")
        img = np.array(img)

    img = xrv.datasets.normalize(img, 255)
    img = img[None, :, :]

    transform = transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])

    img = transform(img)
    img = torch.from_numpy(img).unsqueeze(0)

    return img


def preprocess_mura_image(file_bytes, filename):
    if filename.lower().endswith(".dcm"):
        dicom = pydicom.dcmread(io.BytesIO(file_bytes))
        img = Image.fromarray(dicom.pixel_array).convert("L")
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("L")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    img = transform(img)
    img = img.unsqueeze(0)

    return img


def is_chest_body_part(body_part: str) -> bool:
    if not body_part:
        return False
    normalized = body_part.strip().upper()
    return "CHEST" in normalized

# -------------------------
# GPT Interpretation
# -------------------------

def generate_interpretation(gpt_payload):
    try:
        system_prompt = """
You are an AI clinical reasoning assistant supporting licensed physicians.

You will receive:
1) Structured patient context including vitals and medical history.
2) Ranked imaging model activations with logit scores.

Your responsibilities:
- Explicitly reference the patient’s age, gender, blood pressure, and blood sugar.
- Explicitly reference relevant statements from the patient history.
- Comment on the relative magnitude of the top logits.
- Explain whether the strongest activations appear clinically meaningful.
- Correlate imaging activations with vitals and history where appropriate.
- If the top finding is 'Healthy (No Significant Findings)', clearly state that imaging does not strongly suggest abnormality.
- Do NOT provide diagnosis.
- Do NOT provide probability percentages.
- Avoid generic radiology disclaimers.
- Be concise but clinically analytical.
"""

        user_prompt = f"""
Patient Context:
Name: {gpt_payload['patient_context']['name']}
Age: {gpt_payload['patient_context']['age']}
Gender: {gpt_payload['patient_context']['gender']}
Body Part: {gpt_payload['patient_context']['body_part']}
Blood Pressure: {gpt_payload['patient_context']['blood_pressure']}
Blood Sugar: {gpt_payload['patient_context']['blood_sugar']}

Patient History:
{gpt_payload['patient_context']['history_text']}

Ranked Model Findings (logits represent activation strength):
{gpt_payload['model_output']['top_ranked_findings']}

Provide a clinically reasoned interpretation.
"""

        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=500,
        )

        return response.choices[0].message.content

    except Exception as e:
        print("GPT FULL ERROR:", e)
        return "AI interpretation could not be generated."


def generate_mura_interpretation(abnormal_prob: float) -> str:
    if abnormal_prob >= 0.75:
        return (
            "Model signal strongly leans abnormal. "
            "Consider prioritizing clinical review."
        )
    if abnormal_prob >= 0.6:
        return (
            "Model signal leans abnormal. "
            "Correlate with symptoms and history."
        )
    if abnormal_prob <= 0.25:
        return (
            "Model signal strongly leans normal. "
            "Continue with standard clinical correlation."
        )
    if abnormal_prob <= 0.4:
        return (
            "Model signal leans normal. "
            "Findings may be subtle or absent."
        )
    return (
        "Model signal is indeterminate. "
        "Recommend careful clinical correlation."
    )

# -------------------------
# Predict Endpoint
# -------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    name: str = Form(...),
    age: int = Form(...),
    gender: str = Form(...),
    bodyPart: str = Form(...),
    bloodPressure: str = Form(None),
    bloodSugar: str = Form(None),
    patientHistory: UploadFile = File(None),
):

    # -------------------------
    # Read Image
    # -------------------------

    file_bytes = await file.read()
    use_chest_model = is_chest_body_part(bodyPart)

    if use_chest_model:
        image_tensor = preprocess_image(file_bytes, file.filename)

        with torch.no_grad():
            outputs = chest_model(image_tensor)

        logits = outputs[0].cpu().numpy()

        results = dict(zip(chest_model.pathologies, logits))

        cleaned_results = {}
        for pathology, score in results.items():
            if pathology.strip() == "":
                cleaned_results["Healthy (No Significant Findings)"] = score
            else:
                cleaned_results[pathology] = score

        sorted_results = sorted(
            cleaned_results.items(),
            key=lambda x: x[1],
            reverse=True
        )

        top_findings = [
            {
                "finding": pathology,
                "logit_score": float(score)
            }
            for pathology, score in sorted_results[:5]
        ]

        model_name = "densenet121-res224-chex"
        interpretation = None
    else:
        image_tensor = preprocess_mura_image(file_bytes, file.filename)

        with torch.no_grad():
            outputs = mura_model(image_tensor)

        logit = float(outputs[0].cpu().item())
        abnormal_prob = 1 / (1 + np.exp(-logit))

        top_findings = [
            {
                "finding": "Abnormal (MURA)",
                "logit_score": logit,
            },
            {
                "finding": "Normal (MURA)",
                "logit_score": -logit,
            },
        ]

        model_name = "mura-densenet121"
        interpretation = generate_mura_interpretation(abnormal_prob)

    # -------------------------
    # Read Patient History Text
    # -------------------------

    history_text = "No history provided."

    if patientHistory:
        history_bytes = await patientHistory.read()
        history_text = history_bytes.decode("utf-8", errors="ignore")

    # -------------------------
    # GPT Payload
    # -------------------------

    gpt_ready_payload = {
        "patient_context": {
            "name": name,
            "age": age,
            "gender": gender,
            "body_part": bodyPart,
            "blood_pressure": bloodPressure,
            "blood_sugar": bloodSugar,
            "history_text": history_text,
        },
        "model_output": {
            "model_name": model_name,
            "top_ranked_findings": top_findings,
        },
        "note": "Logit scores represent relative activation strength, not calibrated probabilities.",
    }

    if use_chest_model:
        interpretation = generate_interpretation(gpt_ready_payload)

    return {
        "status": "success",
        "gpt_ready_payload": gpt_ready_payload,
        "interpretation": interpretation,
    }

# -------------------------
# Run Server
# -------------------------

if __name__ == "__main__":
    uvicorn.run("run:app", host="0.0.0.0", port=8000, reload=True)