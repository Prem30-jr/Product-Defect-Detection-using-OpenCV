import cv2
import numpy as np
import os

# --- Default Variables ---
IMAGE_SIZE = (500, 500)
THRESHOLD_VALUE = 110
MAX_VALUE = 255
INV_THRESHOLD_VALUE = 50
INV_MAX_VALUE = 255
THRESHOLD1 = 100
THRESHOLD2 = 70
CON_COLOR = (0, 0, 255) # Red
CON_THICKNESS = 2
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

def detect_defects(image_input):
    """
    Detects defects in the given image.
    Returns: (highlighted_img, num_defects, debugging_stack)
    """
    # 1. Preprocessing
    image_ori = cv2.resize(image_input, IMAGE_SIZE)
    gray = cv2.cvtColor(image_ori, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # 2. Thresholding
    ret, thresh_basic = cv2.threshold(blurred, THRESHOLD_VALUE, MAX_VALUE, cv2.THRESH_BINARY)

    # 3. Morphological Operations
    kernel = np.ones((5, 5), np.uint8)
    img_erosion = cv2.erode(thresh_basic, kernel, iterations=1)

    # 4. Inverse Thresholding
    ret, thresh_inv = cv2.threshold(img_erosion, INV_THRESHOLD_VALUE, INV_MAX_VALUE, cv2.THRESH_BINARY_INV)

    # 5. Canny Edge Detection
    edged = cv2.Canny(img_erosion, THRESHOLD1, THRESHOLD2)

    # 6. Find Contours
    # findContours alters the image
    contours, _ = cv2.findContours(thresh_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    # Filter Contours (Eliminate Noise and Image Border)
    filtered_contours = []
    MIN_DEFECT_AREA = 10    # Ignore tiny noise dots
    MAX_DEFECT_AREA = (IMAGE_SIZE[0] * IMAGE_SIZE[1]) * 0.5  # Ignore large shapes like frame border

    for con in contours:
        area = cv2.contourArea(con)
        if MIN_DEFECT_AREA < area < MAX_DEFECT_AREA:
            filtered_contours.append(con)

    num_of_con = len(filtered_contours)
    
    # 7. Visualization
    highlighted_img = image_ori.copy()
    if num_of_con > 0:
        cv2.drawContours(highlighted_img, filtered_contours, -1, CON_COLOR, CON_THICKNESS)
        cv2.putText(highlighted_img, f'Approximately {num_of_con} defect(s) detected', 
                    (10, 30), FONT, 0.7, GREEN, 2, cv2.LINE_AA)
    else:
        cv2.putText(highlighted_img, 'No defects detected!', 
                    (10, 30), FONT, 0.7, RED, 2, cv2.LINE_AA)

    # 8. Create Debugging Stack
    stack_size = (200, 200)
    gray_rz = cv2.resize(gray, stack_size)
    thresh_rz = cv2.resize(thresh_basic, stack_size)
    erosion_rz = cv2.resize(img_erosion, stack_size)
    inv_rz = cv2.resize(thresh_inv, stack_size)
    edged_rz = cv2.resize(edged, stack_size)

    # Convert grayscale to BGR for stacking if needed
    def to_bgr(img): return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    stack = np.concatenate((
        to_bgr(gray_rz), 
        to_bgr(thresh_rz), 
        to_bgr(erosion_rz), 
        to_bgr(inv_rz), 
        to_bgr(edged_rz)
    ), axis=1)

    return highlighted_img, num_of_con, stack
