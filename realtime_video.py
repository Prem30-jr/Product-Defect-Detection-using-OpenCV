import cv2
import numpy as np
from detector import detect_defects as process

# Use webcam (0 is default, changes to 1 if you have external camera)
cap = cv2.VideoCapture(0)

# Set common resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\n======================================")
print("=     Live Defect Detection Mode     =")
print("======================================")
print("Press 'q' at any time to exit live feed.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame from webcam. Exiting...")
        break

    # Process each frame through the detector
    highlighted_img, count, stack = process(frame)

    # Display the result
    cv2.imshow('Live Defect Detection (Product Quality Control)', highlighted_img)
    
    # Optional: Display processing step stack as well
    cv2.imshow('Live Processing Pipeline', stack)

    # Controls
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Live session ended.")
