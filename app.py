
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Fashion Classification",
    page_icon="👗",
    layout="centered"
)

# Load model and class names
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_model.keras")

@st.cache_data
def load_classes():
    with open("class_names.json", "r") as file:
        return json.load(file)

model = load_model()
class_names = load_classes()

# Application title
st.title("👗 Fashion Classification System")
st.write(
    "Upload a fashion image and let the AI model "
    "predict its clothing category."
)

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Upload a fashion image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fashion Image",
        use_container_width=True
    )

    if st.button("Predict Fashion Category"):

        # Preprocess image
        resized_image = image.resize((96, 96))

        img_array = np.array(resized_image).astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Model prediction
        predictions = model.predict(img_array)[0]

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index]) * 100

        predicted_category = class_names[predicted_index]

        # Display result
        st.success("Prediction Completed!")

        st.subheader("Predicted Fashion Category")
        st.markdown(f"## 👚 {predicted_category}")

        st.write(f"Confidence: {confidence:.2f}%")

        # Top 5 predictions
        st.subheader("Top 5 Predictions")

        top_5 = np.argsort(predictions)[-5:][::-1]

        for index in top_5:
            category = class_names[int(index)]
            score = float(predictions[index]) * 100

            st.write(f"**{category}** — {score:.2f}%")
            st.progress(float(predictions[index]))

st.divider()
st.caption("AI-Based Fashion Classification Project")
