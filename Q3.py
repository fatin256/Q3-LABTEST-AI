import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import requests

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Q3: Webcam Image Classification (ResNet-18)",
    page_icon="📷",
    layout="centered",
)

st.title("Q3: Real-time Webcam Image Classification")
st.write("Using **ResNet-18 pretrained on ImageNet** with Streamlit webcam input.")

# -----------------------------
# Step 2: Load ImageNet labels (from given link)
# -----------------------------
@st.cache_data
def load_imagenet_labels():
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    response = requests.get(url)
    labels = response.text.strip().split("\n")
    return labels

IMAGENET_LABELS = load_imagenet_labels()

# -----------------------------
# Step 1: Load pretrained model
# -----------------------------
@st.cache_resource
def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    return model

model = load_model()

# -----------------------------
# Image preprocessing
# -----------------------------
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# -----------------------------
# Webcam input
# -----------------------------
st.subheader("Capture Image from Webcam")
st.info("Click **Take photo** to capture an image.")

img_data = st.camera_input("Take a photo")

if img_data is not None:
    image = Image.open(img_data).convert("RGB")

    st.subheader("Captured Image")
    st.image(image, caption="Captured Image", use_container_width=True)

    # Preprocess image
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)

    # -----------------------------
    # Step 3: Model inference
    # -----------------------------
    with torch.no_grad():
        outputs = model(input_batch)
        probs = F.softmax(outputs[0], dim=0)

    # -----------------------------
    # Step 4: Top-5 predictions
    # -----------------------------
    top5_prob, top5_ids = torch.topk(probs, 5)

    results = []
    for i in range(5):
        idx = int(top5_ids[i])
        results.append({
            "Rank": i + 1,
            "Class Label": IMAGENET_LABELS[idx],
            "Probability": float(top5_prob[i])
        })

    st.subheader("Top-5 Predictions")
    df = pd.DataFrame(results)
    st.dataframe(df, use_container_width=True)

    st.markdown("### Prediction Summary")
    for r in results:
        st.write(f"{r['Rank']}. **{r['Class Label']}** — {r['Probability']:.4f}")

else:
    st.warning("No image captured yet. Click **Take photo**.")
