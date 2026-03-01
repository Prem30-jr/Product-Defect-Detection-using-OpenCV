import streamlit as st
import cv2
import numpy as np
from PIL import Image
from detector import detect_defects as process

# Page Configuration
st.set_page_config(page_title="Product Defect Detection AI", page_icon="🔍", layout="wide")

# Custom Styling (Glassmorphism inspired)
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: white; }
    .stHeader { font-family: 'Inter', sans-serif; text-align: center; color: #4facfe; font-size: 3rem; font-weight: 700; }
    .stMetric { background: rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 15px; border-left: 5px solid #00f2fe; }
    </style>
""", unsafe_allow_html=True)

st.title("🔍 Product Defect Detection AI")
st.write("Upload an image to identify and highlight surface defects automatically.")

# Sidebar for controls
with st.sidebar:
    st.header("Settings")
    st.info("Using standard threshold settings for high precision.")
    if st.button("Refresh App"):
        st.rerun()

# Layout
col1, col2 = st.columns(2)

uploaded_file = st.file_uploader("Drop a product image here...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Run detection
    processed_img, count, stack = process(image)

    with col1:
        st.subheader("Original Image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)

    with col2:
        st.subheader("Detection Result")
        st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), use_column_width=True)
        
    st.divider()
    
    # Statistics
    st.subheader("Summary")
    st.metric(label="Status", value="DEFECTIVE" if count > 0 else "NORMAL")
    st.metric(label="Total Defects Detected", value=str(count))

    # Processing Pipeline (Debug View)
    with st.expander("🔬 View Image Processing Pipeline (Step-by-Step)"):
        st.image(cv2.cvtColor(stack, cv2.COLOR_BGR2RGB), caption="Gray -> Threshold -> Erosion -> Inverse -> Edges", use_column_width=True)

else:
    st.warning("Please upload an image to start detection.")
