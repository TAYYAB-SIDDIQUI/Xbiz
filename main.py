from paddleocr import PaddleOCR
import cv2
import numpy as np

# Initialize PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang="en")  # can change lang if needed

def enhance_image(image_path):
    """
    Enhance the image to improve OCR detection:
    - Convert to grayscale
    - Apply bilateral filter to reduce noise
    - Apply adaptive threshold
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image {image_path}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Reduce noise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    return thresh

def paddle_ocr_full(image_path, output_path="annotated.jpg"):
    img = enhance_image(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)  # PaddleOCR expects RGB

    # OCR
    results = ocr.ocr(img_rgb)

    extracted_text = []
    annotated_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for line_group in results:
        for line in line_group:
            box = line[0]
            text_info = line[1]

            # Extract text
            if isinstance(text_info, (list, tuple)) and len(text_info) == 2:
                text, score = text_info
            else:
                text = text_info
            extracted_text.append(text)

            # Convert box coordinates
            try:
                if len(box) == 8:
                    pts = np.array([
                        [int(box[0]), int(box[1])],
                        [int(box[2]), int(box[3])],
                        [int(box[4]), int(box[5])],
                        [int(box[6]), int(box[7])]
                    ], dtype=np.int32)
                else:
                    pts = np.array([[int(x), int(y)] for x, y in box], dtype=np.int32)
            except:
                continue

            # Draw bounding box and text
            cv2.polylines(annotated_image, [pts], isClosed=True, color=(0,255,0), thickness=2)
            cv2.putText(annotated_image, text, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imwrite(output_path, annotated_image)
    return extracted_text, output_path

if __name__ == "__main__":
    img_path = "images/images.jpg"
    text, annotated = paddle_ocr_full(img_path)

    print("🔍 OCR Result:\n")
    print("\n".join(text))
    print(f"\n✅ Annotated image saved as {annotated}")
