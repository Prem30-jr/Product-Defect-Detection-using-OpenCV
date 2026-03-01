# Product Defect Detection AI (OpenCV)

An advanced Surface Defect Detection system designed for industrial quality control. This project targets defects like holes, tears, and punctures on product surfaces (optimized for gloves) using Computer Vision.

## 🚀 Key Features
*   **Web Interface:** Drag-and-drop image upload with real-time detection feedback.
*   **Live Video Support:** Real-time webcam feed integration for conveyor-belt style inspection.
*   **Image Processing Pipeline:** Visualizes 5 distinct transformation steps (Gray -> Threshold -> Erosion -> Inverse -> Canny).
*   **Modular Detector:** Unified core engine that powers CLI, Web, and Live modes.

## 🛠️ Tech Stack
*   **Python 3**
*   **OpenCV:** Core computer vision operations.
*   **NumPy:** High-performance array and matrix processing.
*   **Streamlit:** For the modern web dashboard.

## 📂 Project Structure
*   `app.py`: The Steamlit web application.
*   `realtime_video.py`: Live webcam inspection script.
*   `detector.py`: Shared core detection logic.
*   `OMR_Main.py`: Original CLI-based detection script.

## ⚙️ Installation

1.  **Clone the repository:**
    ```sh
    git clone <repository_url>
    cd defect-detection-opencv-python
    ```

2.  **Install dependencies:**
    ```sh
    pip install opencv-python numpy streamlit
    ```

## 🏃 How to Run

### 🖥️ 1. Web Interface (Recommended)
Launch the modern dashboard for easy file uploads:
```sh
streamlit run app.py
```

### 🎥 2. Real-Time Inspection
Enable your webcam for live surface inspection:
```sh
python realtime_video.py
```

### ⌨️ 3. Original CLI
Process images from the `images/` directory via terminal:
```sh
python OMR_Main.py
```

## 🔬 Processing Methodology
The system follows a 4-layer methodology:
1.  **Preprocessing:** Gray hashing, Resizing, and Gaussian smoothing.
2.  **Isolation:** Binary & Inverse Thresholding to isolate surface markings.
3.  **Refinement:** Morphological Erosion to eliminate imaging noise.
4.  **Extraction:** Contour discovery to identify the defect shape and count.

---
© 2026 AI Quality Control Systems
