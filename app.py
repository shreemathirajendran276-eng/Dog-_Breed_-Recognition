import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# ------------------- PAGE CONFIG -------------------
st.set_page_config(
    page_title="🐶 Dog Breed Recognition",
    page_icon="🐾",
    layout="wide"
)

# ------------------- CUSTOM CSS -------------------
st.markdown("""
<style>
/* Background */
.stApp {
    background: linear-gradient(135deg, #ffecd2, #fcb69f);
}

/* Title */
.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 800;
    color: #3b2f2f;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 20px;
    color: #5a4a42;
    margin-bottom: 30px;
}

/* Card */
.card {
    background-color: white;
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.15);
    margin-top: 20px;
}

/* Prediction text */
.prediction {
    font-size: 28px;
    font-weight: 700;
    color: #ff6f61;
    text-align: center;
}

/* Confidence */
.confidence {
    font-size: 20px;
    color: #444;
    text-align: center;
}

/* Footer */
.footer {
    text-align: center;
    font-size: 14px;
    color: #555;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ------------------- LOAD MODEL & CLASSES -------------------
@st.cache_resource
def load_model_and_classes():
    model = load_model("dog_breed_model_adam.h5")
    class_indices = np.load("class_indices.npy", allow_pickle=True).item()
    class_names = {v: k.split("-", 1)[1].replace("_", " ").title()
                   for k, v in class_indices.items()}
    return model, class_names

model, class_names = load_model_and_classes()

# ------------------- HEADER -------------------
st.markdown("<div class='main-title'>🐶 Dog Breed Recognition</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Upload a dog image and let AI identify its breed instantly</div>",
    unsafe_allow_html=True
)

# ------------------- MAIN LAYOUT -------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "📤 Upload a Dog Image",
        type=["jpg", "jpeg", "png"]
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Preprocess image
        img = img.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # Predict
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        confidence = predictions[0][predicted_index] * 100
        breed_name = class_names[predicted_index]

        # Display result
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='prediction'>🐕 Predicted Breed: {breed_name}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='confidence'>Confidence: {confidence:.2f}%</div>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ------------------- FOOTER -------------------
st.markdown("""
<div class="footer">
Developed using Deep Learning & Streamlit <br>
Dog Breed Recognition System © 2026
</div>
""", unsafe_allow_html=True)