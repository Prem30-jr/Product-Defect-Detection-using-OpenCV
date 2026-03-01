import os
import cv2
from detector import detect_defects

OUTPUT_DIR = 'Output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("\n======================================")
print("=     Product Defect Detection       =")
print("======================================\n")

while True:
    files = [f for f in os.listdir('images') if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print("Available Images:")
    for f in files:
        print(f"-> {f}")

    file_name = input("\nSelect a file (q to quit): ").strip()
    if file_name.lower() == 'q':
        break

    path = os.path.join('images', file_name)
    image = cv2.imread(path)
    
    if image is None:
        print(f"Error: Could not read {file_name}. Please check name/extension.")
        continue

    # Process using shared detector
    processed_img, count, stack = detect_defects(image)

    print(f"Number of Defects detected = {count}")

    # Show results
    cv2.imshow('Detection Result', processed_img)
    cv2.imshow('Processing Pipeline', stack)

    # Save to Output
    out_path = os.path.join(OUTPUT_DIR, f"{file_name.split('.')[0]}_RESULT.jpg")
    cv2.imwrite(out_path, processed_img)
    print(f"Result saved to: {out_path}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
