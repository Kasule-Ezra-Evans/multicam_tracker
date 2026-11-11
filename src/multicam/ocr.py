"""Plate text recognition (OCR) engines behind one interface.

  paddleocr - PP-OCR mobile models via RapidOCR / ONNX Runtime (real OCR).
  seg_cnn   - classical segmentation + template matching (no training; a
              baseline whose weakness is poor segmentation).
  crnn      - a CNN+RNN+CTC model; weights must be trained with train_crnn.py
              on a torch machine. Shipped as weights_missing here.
  stub      - self-test only.

Each engine returns (text, confidence) with confidence in [0, 1].
"""

import cv2
import numpy as np

from .plates import normalize_text
from .onnx_backend import physical_cpu_cores


class RapidOcrEngine:
    """PP-OCR mobile recognition through RapidOCR (ONNX Runtime, CPU)."""

    def __init__(self, mode="rec_only", threads=0, **kwargs):
        from rapidocr_onnxruntime import RapidOCR
        thread_count = int(threads or 0)
        if thread_count <= 0:
            # RapidOCR owns three ONNX sessions; keep each one deliberately
            # small so they do not each claim the whole CPU by default.
            thread_count = max(1, physical_cpu_cores() // 8)
        self.engine = RapidOCR(
            use_det=mode == "det_rec",
            use_cls=False,
            use_rec=True,
            intra_op_num_threads=thread_count,
            inter_op_num_threads=1,
            det_use_cuda=False, det_use_dml=False,
            cls_use_cuda=False, cls_use_dml=False,
            rec_use_cuda=False, rec_use_dml=False,
        )
        self.mode = mode
        self.name = "paddleocr"

    def read(self, plate_bgr):
        """Recognise text on a plate crop; returns (text, confidence)."""
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        # PP-OCR expects a minimum height; upscale tiny plates.
        height = plate_bgr.shape[0]
        image = plate_bgr
        if height < 48:
            scale = 48.0 / max(height, 1)
            image = cv2.resize(plate_bgr, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)
        result, _ = self.engine(image)
        if not result:
            return "", 0.0
        texts, scores = [], []
        for line in result:
            if len(line) >= 3:  # detection + recognition returns box, text, score
                text, score = line[1], float(line[2])
            elif len(line) >= 2:  # recognition-only returns text, score
                text, score = line[0], float(line[1])
            else:
                continue
            if text:
                texts.append(text)
                scores.append(score)
        if not texts:
            return "", 0.0
        joined = normalize_text("".join(texts))
        confidence = float(np.mean(scores)) if scores else 0.0
        return joined, confidence


class SegCnnEngine:
    """Classical OCR: segment characters, match each to a font template.

    No learned weights. Renders A-Z/0-9 templates from a bundled font and
    scores each segmented character by normalised correlation. Logs how many
    segments were found versus expected by the caller.
    """

    CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(self, char_height=40, **kwargs):
        self.char_height = char_height
        self.name = "seg_cnn"
        self.templates = self._render_templates()

    def _render_templates(self):
        """Render one binary template per character using a system font."""
        from PIL import Image, ImageDraw, ImageFont
        import matplotlib.font_manager as font_manager
        font_path = font_manager.findfont("DejaVu Sans")
        font = ImageFont.truetype(font_path, self.char_height)
        templates = {}
        for char in self.CHARSET:
            image = Image.new("L", (self.char_height, self.char_height), 0)
            draw = ImageDraw.Draw(image)
            box = draw.textbbox((0, 0), char, font=font)
            x = (self.char_height - (box[2] - box[0])) // 2 - box[0]
            y = (self.char_height - (box[3] - box[1])) // 2 - box[1]
            draw.text((x, y), char, fill=255, font=font)
            templates[char] = np.array(image, dtype=np.float32) / 255.0
        return templates

    def _segment(self, plate_bgr):
        """Threshold and find character contours left-to-right."""
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 31, 10)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = binary.shape
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h > height * 0.35 and w > 3 and h > w * 0.8:
                boxes.append((x, y, w, h))
        boxes.sort(key=lambda b: b[0])
        segments = [binary[y:y + h, x:x + w] for (x, y, w, h) in boxes]
        return segments, len(boxes)

    def read(self, plate_bgr, expected=None):
        """Recognise text; returns (text, confidence). Also sets segments_found."""
        self.segments_found = 0
        self.segments_expected = expected
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        segments, count = self._segment(plate_bgr)
        self.segments_found = count
        text, scores = [], []
        for segment in segments:
            resized = cv2.resize(segment, (self.char_height, self.char_height)).astype(np.float32) / 255.0
            best_char, best_score = "", -1.0
            for char, template in self.templates.items():
                score = float(np.corrcoef(resized.flatten(), template.flatten())[0, 1])
                if score > best_score:
                    best_char, best_score = char, score
            if best_score > 0.2:
                text.append(best_char)
                scores.append(best_score)
        confidence = float(np.mean(scores)) if scores else 0.0
        return "".join(text), confidence


class StubOCR:
    """Self-test OCR: returns text from a resolver callable (no weights)."""

    def __init__(self, resolver=None, **kwargs):
        self.resolver = resolver or (lambda crop: ("TEST123", 0.99))
        self.name = "stub"
        self.segments_found = 0
        self.segments_expected = None

    def read(self, plate_bgr, expected=None):
        """Return scripted (text, confidence)."""
        self.segments_found = len("TEST123")
        self.segments_expected = expected
        return self.resolver(plate_bgr)


def build_ocr(entry, config):
    """Create an OCR engine from a registry entry."""
    engine = entry.get("engine", entry["name"])
    if engine == "paddleocr":
        try:
            return RapidOcrEngine(mode=config.get("paddleocr_mode", "rec_only"),
                                  threads=config.get("ocr_threads", config.get("threads", 0)))
        except ImportError:
            raise ImportError(
                "PaddleOCR ONNX engine unavailable. Install: pip install rapidocr_onnxruntime"
            )
    if engine == "seg_cnn":
        return SegCnnEngine()
    if engine == "stub":
        return StubOCR()
    raise ValueError(
        f"OCR engine '{engine}' has no runnable weights here. "
        f"Train it with train_crnn.py on a torch machine, then: "
        f"python manage_models.py add --type ocr --name {entry['name']} --engine {engine} --weights <file>"
    )
