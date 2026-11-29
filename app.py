
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from urllib.parse import quote_plus

st.set_page_config(
    page_title="AI Fashion Recommendation",
    page_icon="👗",
    layout="wide"
)


# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_model.keras")


@st.cache_data
def load_classes():
    with open("class_names.json", "r") as f:
        return json.load(f)


model = load_model()
class_names = load_classes()


# Complementary clothing recommendations
def get_matching_clothes(category):

    category = category.lower()

    if any(word in category for word in ["shirt", "tshirt", "t-shirt", "top", "blouse"]):
        return "women pants jeans skirts"

    elif any(word in category for word in ["pant", "jean", "trouser"]):
        return "women tops shirts kurtis"

    elif "dress" in category:
        return "women matching footwear handbags jewellery"

    elif "saree" in category:
        return "matching saree blouses jewellery"

    elif "skirt" in category:
        return "women tops shirts blouses"

    elif "kurti" in category or "tunic" in category:
        return "women leggings palazzo pants"

    elif "handbag" in category or "bag" in category:
        return "women dresses tops footwear"

    elif "shoe" in category or "footwear" in category:
        return "women dresses jeans skirts"

    else:
        return "women fashion outfits"


# Header
st.title("👗 AI Fashion Recommendation System")

st.write(
    "Upload your fashion image and discover complementary fashion products."
)

st.divider()


# Image upload
uploaded = st.file_uploader(
    "Upload your fashion image",
    type=["jpg", "jpeg", "png"]
)


if uploaded:

    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Your Uploaded Outfit",
            use_container_width=True
        )

    # AI Fashion Analysis
    resized = image.resize((96, 96))

    img_array = np.array(resized).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    detected_category = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    # Top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    with col2:

        st.subheader("✨ AI Fashion Analysis")

        st.success(f"Detected Category: {detected_category}")

        st.write(f"Analysis Confidence: {confidence:.2f}%")

        st.write("Other possible categories:")

        for index in top_indices[1:]:
            st.write(
                f"- {class_names[index]}: {predictions[index] * 100:.2f}%"
            )

    st.divider()

    # Recommendation preferences
    st.subheader("🛍️ What would you like recommendations for?")

    clothing = st.checkbox("Clothing", value=True)

    footwear = st.checkbox("Footwear")

    accessories = st.checkbox("Accessories")

    count = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=12,
        value=6
    )

    if st.button(
        "✨ Generate Recommendations",
        use_container_width=True
    ):

        selected = []

        if clothing:
            selected.append("clothing")

        if footwear:
            selected.append("footwear")

        if accessories:
            selected.append("accessories")

        if not selected:

            st.warning("Please select at least one category.")

        else:

            st.subheader("Your Fashion Recommendations")

            matching_clothes = get_matching_clothes(
                detected_category
            )

            search_terms = {
                "clothing": matching_clothes,
                "footwear": "women matching footwear",
                "accessories": "women matching fashion accessories"
            }

            links = {
                "Myntra": "https://www.myntra.com/",
                "Amazon India": "https://www.amazon.in/s?k=",
                "Flipkart": "https://www.flipkart.com/search?q="
            }

            for category in selected:

                st.markdown(f"### {category.title()}")

                search_query = search_terms[category]

                st.write(
                    f"Suggested products: {search_query}"
                )

                for platform, base_url in links.items():

                    url = base_url + quote_plus(search_query)

                    st.markdown(
                        f"- [{platform} – Explore matching products]({url})"
                    )

            st.caption(
                "Shopping links open live retailer search results. "
                "Prices and availability are shown by the retailers."
            )


st.divider()

st.caption("AI-Based Fashion Recommendation System")
