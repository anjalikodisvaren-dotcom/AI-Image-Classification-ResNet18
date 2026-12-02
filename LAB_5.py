# LAB REPORT 5 - COMPUTER VISION
# BSD3513: INTRODUCTION TO ARTIFICIAL INTELLIGENCE
# Image Classification using PyTorch ResNet18 and Streamlit

# Step 1: Create a new Streamlit application using Python and configure an appropriate page title and layout.

import streamlit as st

st.set_page_config(
    page_title="AI Image Classification",
    page_icon="🖼️",
    layout="centered"
)
st.title("AI Image Classification System")
st.write("Using PyTorch ResNet18 and Streamlit")

# Step 2: Import the required libraries including Streamlit, PyTorch, Torchvision, PIL, and Pandas.

import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# Step 3: Configure the application to run only on CPU settings.

device = torch.device("cpu")

# Step 4: Load a pre-trained ResNet18 model from torchvision.models and set the model to evaluation mode.

@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model, weights
model, weights = load_model()

# Load ImageNet class labels
labels = weights.meta["categories"]

#Step 5: Apply the recommended image preprocessing transformations associated with the ResNet18 pre-trained weights.

preprocess = weights.transforms()

#Step 6: Design a user interface that allows users to upload an image file (e.g., JPG or PNG).

uploaded_file = st.file_uploader(
    "Upload an image (JPG or PNG)",
    type=["jpg", "jpeg", "png"]
)

# Step 7: Convert the uploaded image into a tensor and perform model inference using PyTorch without gradient computation.

if uploaded_file is not None:
    try:

        # Open uploaded image and convert to RGB
        image = Image.open(uploaded_file).convert("RGB")

        # Display uploaded image
        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

        # Apply image preprocessing
        input_tensor = preprocess(image)

        # Add batch dimension
        input_batch = input_tensor.unsqueeze(0)

        # Perform inference without gradient computation
        with st.spinner("Classifying image..."):

            with torch.no_grad():

                outputs = model(input_batch)


#Step 8: Apply the softmax function to the model output and display the top-5 predicted classes along with their probabilities.

                probabilities = F.softmax(
                    outputs[0],
                    dim=0
                )

                # Obtain the five highest probabilities
                top5_prob, top5_catid = torch.topk(
                    probabilities,
                    5
                )

        # Display Top-5 Predictions
        st.subheader("Top-5 Predictions")

        results = []

        for i in range(5):

            label = labels[top5_catid[i].item()]

            probability = top5_prob[i].item()

            results.append({
                "Rank": i + 1,
                "Class": label,
                "Probability": probability
            })

            st.write(
                f"**{i + 1}. {label}** - "
                f"{probability:.2%}"
            )

#Step 9: Visualize the prediction probabilities using a bar chart in Streamlit.

        # Create Pandas DataFrame
        df = pd.DataFrame(results)
        st.subheader("Prediction Results")
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # Create Prediction Probability Bar Chart
        st.subheader("Prediction Probability Chart")
        chart_df = df.set_index("Class")[["Probability"]]
        st.bar_chart(chart_df)

        # Display classification information
        st.success("Image classification completed!")
        st.write("**Device Used:** CPU")
        st.write("**Model Used:** ResNet18")
        st.write("**Number of Predictions:** 5")


    except Exception as e:
        st.error(f"Unable to process image: {e}")

else:

    st.info("Please upload an image to start classification.")