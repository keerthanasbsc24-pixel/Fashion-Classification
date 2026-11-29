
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


# Improved dominant colour detection
def detect_color(image):

    hsv_image = image.convert("HSV")

    # Convert pixels to float32 to prevent overflow
    pixels = np.array(hsv_image).reshape(-1, 3).astype(np.float32)

    hue = pixels[:, 0] * 360.0 / 255.0
    saturation = pixels[:, 1]
    brightness = pixels[:, 2]

    # Filter out bright, low-saturation background pixels
    foreground = (brightness < 210) | (saturation > 55)

    foreground_brightness = brightness[foreground]
    foreground_saturation = saturation[foreground]

    if len(foreground_brightness) == 0:
        return "White"

    # Detect black
    median_brightness = np.median(foreground_brightness)
    median_saturation = np.median(foreground_saturation)

    if median_brightness < 65:
        return "Black"

    # Detect grey and white
    if median_saturation < 35:

        if median_brightness < 150:
            return "Grey"
        else:
            return "White"

    # Select colourful pixels
    colour_mask = foreground & (saturation > 55)

    selected_hues = hue[colour_mask]
    selected_saturation = saturation[colour_mask]

    if len(selected_hues) == 0:
        return "Grey"

    # Find dominant colour
    histogram, bins = np.histogram(
        selected_hues,
        bins=36,
        range=(0, 360),
        weights=selected_saturation
    )

    dominant_index = np.argmax(histogram)

    dominant_hue = (
        bins[dominant_index] + bins[dominant_index + 1]
    ) / 2

    # Identify colour
    if dominant_hue < 15 or dominant_hue >= 345:
        return "Red"

    elif dominant_hue < 45:
        return "Orange"

    elif dominant_hue < 70:
        return "Yellow"

    elif dominant_hue < 165:
        return "Green"

    elif dominant_hue < 200:
        return "Cyan"

    elif dominant_hue < 260:
        return "Blue"

    elif dominant_hue < 300:
        return "Purple"

    else:
        return "Pink"


# Complementary clothing recommendations
def get_matching_clothes(category):

    category = category.lower()

    if "top" in category or "shirt" in category or "blouse" in category:
        return "women pants jeans skirts"

    elif "pant" in category or "jean" in category or "trouser" in category:
        return "women tops shirts kurtis"

    elif "dress" in category:
        return "women matching footwear handbags jewellery"

    elif "saree" in category:
        return "matching saree blouses jewellery"

    elif "skirt" in category:
        return "women tops shirts blouses"

    elif "kurti" in category or "tunic" in category:
        return "women leggings palazzo pants"

    else:
        return "women fashion outfits"


# Header
st.title("👗 AI Fashion Recommendation System")

st.write(
    "Upload your outfit and discover matching fashion products."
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

    # AI clothing analysis
    resized = image.resize((96, 96))

    img_array = np.array(resized).astype("float32") / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    predicted_category = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    # Detect clothing colour
    color = detect_color(image)

    with col2:

        st.subheader("✨ AI Analysis Results")

        st.success(f"Category: {predicted_category}")

        st.info(f"Detected colour: {color}")

        st.write(f"Confidence: {confidence:.2f}%")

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
                predicted_category
            )

            search_terms = {

                "clothing": f"{color} {matching_clothes}",

                "footwear": f"{color} matching women footwear",

                "accessories": f"{color} matching fashion accessories"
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
