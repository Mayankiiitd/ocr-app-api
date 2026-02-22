import cv2
import numpy as np
import easyocr
import pytesseract
import re
import requests
from typing import Dict, Optional, Tuple, List
from collections import defaultdict
from ultralytics import YOLO
from io import BytesIO
from PIL import Image


class EnhancedWeighingReader:

    def __init__(self, model_path: str, gpu: bool = False):
        self.yolo = YOLO(model_path)
        self.ocr = easyocr.Reader(['en'], gpu=gpu, verbose=False)

    # ---------------- CLEAN TEXT ----------------
    def clean_text(self, text: str) -> str:
        text = text.strip().upper()
        text = text.replace(' ', '').replace(',', '.').replace(':', '.')
        text = text.replace('_', '').replace('-', '').replace('/', '')

        fixes = {
            'O': '0', 'Q': '0', 'D': '0', 'U': '0',
            'I': '1', 'L': '1', '|': '1', 'J': '1',
            'S': '5', 'B': '8', 'Z': '2',
            'G': '6', 'T': '7', 'A': '4', 'E': '8'
        }

        for old, new in fixes.items():
            text = text.replace(old, new)

        return text

    # ---------------- EXTRACT READING ----------------
    def extract_reading(self, text: str) -> Optional[str]:
        text = self.clean_text(text)

        decimal_patterns = [
            r'(\d{1,3}\.\d{3})',
            r'(\d{1,2}\.\d{2,4})',
            r'(\d+\.\d+)'
        ]

        for pattern in decimal_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                try:
                    val = float(match)
                    if 0.001 <= val <= 500:
                        parts = match.split('.')
                        decimal = parts[1][:3].ljust(3, '0')
                        return f"{parts[0]}.{decimal}"
                except:
                    pass

        digits = ''.join(c for c in text if c.isdigit())
        if not digits or len(digits) < 2:
            return None

        n = len(digits)

        if n == 5:
            return f"{digits[:2]}.{digits[2:]}"
        elif n == 4:
            return f"{digits[0]}.{digits[1:]}"
        elif n == 6:
            return f"{digits[:3]}.{digits[3:]}"
        elif n == 3:
            return f"{digits[0]}.{digits[1:]}0"
        elif n == 2:
            return f"{digits[0]}.{digits[1]}00"
        elif n >= 7:
            return f"{digits[:3]}.{digits[3:6]}"

        return None

    def is_valid_reading(self, reading: str) -> bool:
        try:
            value = float(reading)
            return 0.05 <= value <= 500
        except:
            return False

    # ---------------- PREPROCESS ----------------
    def preprocess_display(self, crop: np.ndarray):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        images = [('gray', gray)]

        _, otsu = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        images.append(('otsu', otsu))
        images.append(('otsu_inv', cv2.bitwise_not(otsu)))

        return images

    # ---------------- OCR ----------------
    def run_ocr_methods(self, image: np.ndarray, method_name: str):
        results = []

        try:
            ocr_results = self.ocr.readtext(image)
            for _, text, conf in ocr_results:
                reading = self.extract_reading(text)
                if reading and self.is_valid_reading(reading):
                    results.append((reading, conf, 'easy'))
        except:
            pass

        try:
            config = '--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.'
            text = pytesseract.image_to_string(image, config=config)
            reading = self.extract_reading(text)
            if reading and self.is_valid_reading(reading):
                results.append((reading, 0.6, 'tess'))
        except:
            pass

        return results

    # ---------------- SMART VOTING ----------------
    def smart_voting(self, all_readings):
        if not all_readings:
            return None, 0.0

        votes = defaultdict(lambda: {'count': 0, 'total_conf': 0})

        for reading, conf, _ in all_readings:
            votes[reading]['count'] += 1
            votes[reading]['total_conf'] += conf

        best_reading = None
        best_score = 0

        for reading, stats in votes.items():
            score = stats['count'] * stats['total_conf']
            if score > best_score:
                best_score = score
                best_reading = reading

        if best_reading:
            avg_conf = votes[best_reading]['total_conf'] / votes[best_reading]['count']
            return best_reading, avg_conf

        return None, 0.0

    # ---------------- CORE PIPELINE ----------------
    def process_array(self, img: np.ndarray):

        results = self.yolo.predict(img, conf=0.20, verbose=False)

        if not results or len(results[0].boxes) == 0:
            return {"status": "failed", "error": "No display detected"}

        box = results[0].boxes[0]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        yolo_conf = float(box.conf[0])

        crop = img[y1:y2, x1:x2]

        preprocessed_images = self.preprocess_display(crop)

        all_readings = []

        for method_name, processed_img in preprocessed_images:
            readings = self.run_ocr_methods(processed_img, method_name)
            all_readings.extend(readings)

        reading, ocr_conf = self.smart_voting(all_readings)

        if reading:
            return {
                "status": "success",
                "reading": reading,
                "unit": "kg",
                "yolo_conf": yolo_conf,
                "ocr_conf": ocr_conf
            }

        return {"status": "failed", "error": "OCR failed"}

    # ---------------- URL SUPPORT ----------------
    def process_url(self, image_url: str):

        try:
            response = requests.get(image_url, timeout=10)
            image = Image.open(BytesIO(response.content)).convert("RGB")
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except:
            return {"status": "failed", "error": "Image download failed"}

        return self.process_array(img)