
import streamlit as st
import numpy as np
import joblib

from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("models/best_svm_model.pkl")

model = load_model()

st.title("Handwritten Digit Recognition")
st.write("Draw a digit from 0 to 9 and let our SVM model predict it.")

canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 0)",
    stroke_width=20,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    update_streamlit=True,
    return_image_data=True,
    key="digit_canvas"
)


if st.button("Predict Digit", use_container_width=True):

    if canvas_result.image_data is not None:

        img = canvas_result.image_data.astype("uint8")

        img = Image.fromarray(img).convert("RGBA")

        background = Image.new("RGBA", img.size, (0, 0, 0, 255))
        background.alpha_composite(img)

        img = background.convert("RGB").convert("L")

        img_array = np.array(img)

        coords = np.argwhere(img_array > 30)

        if len(coords) == 0:
            st.warning("Please draw a digit first.")

        else:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)

            cropped = img_array[
                y_min:y_max + 1,
                x_min:x_max + 1
            ]

            digit = Image.fromarray(cropped)

            width, height = digit.size
            size = max(width, height)

            padded = Image.new("L", (size, size), 0)

            padded.paste(
                digit,
                ((size - width) // 2,
                 (size - height) // 2)
            )

            digit = padded.resize(
                (8, 8),
                Image.Resampling.LANCZOS
            )

            digit_array = np.array(digit)
            st.write("Pixel values:")
            st.write(digit_array)

            st.write("Pixel range:")
            st.write(digit_array.min(), digit_array.max())
            digit_array = 16 - (
                digit_array.astype(float) / 255 * 16
            )

            digit_array = np.clip(digit_array, 0, 16)

            digit_array = digit_array.reshape(1, 64)

            prediction = model.predict(digit_array)[0]

            st.success(f"Predicted Digit: {prediction}")

            st.image(digit, width=200)
