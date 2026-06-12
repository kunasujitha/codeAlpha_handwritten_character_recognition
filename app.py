import streamlit as st
from PIL import Image,ImageOps
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model(
    "handwritten_character_cnn.keras"
)

print(model.summary())


#1. Upload an Image
uploaded_file = st.file_uploader(
    "Upload a handwritten character image",
    type=["png", "jpg", "jpeg"]
)

#3. Add the Preprocessing Function
def preprocess_image(image):

    # Convert to grayscale
    image = image.convert("L")
    st.image(image, caption="Grayscale Image")

    # Check background color
    img = np.array(image)

    border_pixels = np.concatenate([
        img[0, :],
        img[-1, :],
        img[:, 0],
        img[:, -1]
    ])

    border_mean = np.mean(border_pixels)

    # Invert if background is light
    if border_mean > 127:
        image = ImageOps.invert(image)
        st.image(image, caption="Inverted Image")

    # Convert to numpy
    image = np.array(image)

    # Threshold
    image = (image > 128).astype(np.uint8) * 255
    st.image(image, caption="Thresholded Image")

    # Find character bounding box
    rows, cols = np.where(image > 0)

    if len(rows) > 0 and len(cols) > 0:

        top = rows.min()
        bottom = rows.max()

        left = cols.min()
        right = cols.max()

        image = image[
            top:bottom + 1,
            left:right + 1
        ]

    st.image(image, caption="Cropped Character")

    # Convert back to PIL
    image = Image.fromarray(image.astype(np.uint8))

    # Resize to EMNIST size
    image = image.resize((28, 28))

    st.image(image, caption="Cropped + Resized Image")

    # Convert to model input
    image = np.array(image).astype(np.float32)

    image = image / 255.0

    # Same transformation used during training
    #image = np.transpose(image)

    image = np.expand_dims(image, axis=-1)
    image = np.expand_dims(image, axis=0)

    return image

#2. Display the Uploaded Image


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image"
    )


    #4. Check the Shape
    processed_image = preprocess_image(image)

    st.write(
         "Input Shape:",
          processed_image.shape
           )
    st.write("Min Value:", processed_image.min())
    st.write("Max Value:", processed_image.max())

    #Visualize the processed image
    st.subheader("Processed Image")

    st.image(
            processed_image[0, :, :, 0],
            width=200
            )

    #5. Make the First Prediction
    prediction = model.predict(
           processed_image,
           verbose=0
           )

    st.write(prediction.shape)

    #6. Get the Predicted Class
    predicted_class = np.argmax(
        prediction
    )

    st.write(
        "Predicted Class:",
        predicted_class
    )

    predicted_letter = chr(predicted_class + 65)

    st.success(
        f"Predicted Character: {predicted_letter}"
    )


    top3 = np.argsort(prediction[0])[-3:][::-1]

    for idx in top3:
        st.write(
            f"{chr(idx + 65)} : {prediction[0][idx]:.4f}"
        )