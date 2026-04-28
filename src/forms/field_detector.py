"""Form field and checkbox detection in document images.

Detects form elements including text fields, checkboxes, radio buttons,
and signature regions using morphological analysis and a learned classifier.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


class FieldType(str, Enum):
    """Types of form fields."""

    TEXT_FIELD = "text_field"
    CHECKBOX = "checkbox"
    RADIO_BUTTON = "radio_button"
    SIGNATURE = "signature"
    DATE_FIELD = "date_field"
    DROPDOWN = "dropdown"


@dataclass
class FormField:
    """A detected form field."""

    field_id: int
    field_type: FieldType
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    is_filled: bool = False
    value: str = ""


@dataclass
class FieldDetectionResult:
    """Result of form field detection."""

    fields: list[FormField] = field(default_factory=list)
    image_size: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "image_size": {"height": self.image_size[0], "width": self.image_size[1]},
            "fields": [
                {
                    "field_id": f.field_id,
                    "field_type": f.field_type.value,
                    "bbox": list(f.bbox),
                    "confidence": round(f.confidence, 4),
                    "is_filled": f.is_filled,
                    "value": f.value,
                }
                for f in self.fields
            ],
        }

    def get_fields_by_type(self, field_type: FieldType) -> list[FormField]:
        """Filter fields by type."""
        return [f for f in self.fields if f.field_type == field_type]


class FieldClassifierNet(nn.Module):
    """Classify candidate regions into form field types."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify a candidate field region."""
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)


class FormFieldDetector:
    """Detect form fields in document images.

    Uses morphological analysis to find rectangular regions that look
    like form fields, then classifies each candidate with a CNN.

    Args:
        min_field_area: Minimum area in pixels for a valid field.
        confidence_threshold: Minimum classification confidence.
        device: Torch device.
    """

    def __init__(
        self,
        min_field_area: int = 200,
        confidence_threshold: float = 0.4,
        device: Optional[str] = None,
    ) -> None:
        self.min_field_area = min_field_area
        self.confidence_threshold = confidence_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classifier = FieldClassifierNet().to(self.device)
        self.classifier.eval()
        self.resize = transforms.Resize((32, 32))
        self.field_types = list(FieldType)

    def detect(self, image: Image.Image) -> FieldDetectionResult:
        """Detect form fields in a document image.

        Args:
            image: PIL Image of a form document.

        Returns:
            FieldDetectionResult with detected fields.
        """
        img_array = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        candidates = self._find_candidates(gray)
        checkboxes = self._detect_checkboxes(gray)
        all_fields = candidates + checkboxes
        classified = self._classify_fields(gray, all_fields)
        filtered = [f for f in classified if f.confidence >= self.confidence_threshold]
        for i, fld in enumerate(filtered):
            fld.field_id = i
        return FieldDetectionResult(
            fields=filtered,
            image_size=(gray.shape[0], gray.shape[1]),
        )

    def _find_candidates(self, gray: np.ndarray) -> list[FormField]:
        """Find rectangular candidate regions using morphological operations."""
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5
        )
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_v)
        combined = cv2.add(horizontal, vertical)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        fields: list[FormField] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < self.min_field_area:
                continue
            aspect = w / max(h, 1)
            if aspect < 1.5 or aspect > 30:
                continue
            if h > gray.shape[0] * 0.15:
                continue
            fields.append(FormField(
                field_id=0,
                field_type=FieldType.TEXT_FIELD,
                bbox=(x, y, x + w, y + h),
                confidence=0.6,
            ))
        return fields

    def _detect_checkboxes(self, gray: np.ndarray) -> list[FormField]:
        """Detect checkbox-like square regions."""
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 3
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        checkboxes: list[FormField] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 10 or h < 10 or w > 50 or h > 50:
                continue
            aspect = w / max(h, 1)
            if 0.7 < aspect < 1.3:
                roi = gray[y:y + h, x:x + w]
                fill_ratio = np.sum(roi < 128) / max(roi.size, 1)
                is_filled = fill_ratio > 0.4
                checkboxes.append(FormField(
                    field_id=0,
                    field_type=FieldType.CHECKBOX,
                    bbox=(x, y, x + w, y + h),
                    confidence=0.7,
                    is_filled=is_filled,
                ))
        return checkboxes

    @torch.no_grad()
    def _classify_fields(
        self, gray: np.ndarray, fields: list[FormField]
    ) -> list[FormField]:
        """Classify candidate fields using the CNN."""
        if not fields:
            return []
        crops: list[torch.Tensor] = []
        for fld in fields:
            x1, y1, x2, y2 = fld.bbox
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                crops.append(torch.zeros(1, 32, 32))
                continue
            pil_crop = Image.fromarray(crop)
            tensor = transforms.ToTensor()(self.resize(pil_crop))
            crops.append(tensor)

        batch = torch.stack(crops).to(self.device)
        logits = self.classifier(batch)
        probs = torch.softmax(logits, dim=1)
        max_probs, max_classes = probs.max(dim=1)

        for i, fld in enumerate(fields):
            if fld.field_type == FieldType.CHECKBOX:
                continue
            cls_idx = max_classes[i].item()
            fld.field_type = self.field_types[cls_idx % len(self.field_types)]
            fld.confidence = max_probs[i].item()
        return fields


def main() -> None:
    """CLI entrypoint for form field detection."""
    parser = argparse.ArgumentParser(description="Detect form fields in a document image")
    parser.add_argument("--image", type=str, required=True, help="Path to form image")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    image = Image.open(args.image)
    detector = FormFieldDetector()
    result = detector.detect(image)
    output = result.to_dict()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Field detection results saved to {args.output}")
    else:
        print(json.dumps(output, indent=2))
    print(f"Detected {len(result.fields)} form fields")


if __name__ == "__main__":
    main()
