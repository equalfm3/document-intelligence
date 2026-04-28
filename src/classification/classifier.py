"""Multi-modal document type classifier.

Classifies documents into categories (invoice, receipt, contract, etc.)
by fusing visual and textual features through a learned classification head.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .features import FeatureExtractor


DEFAULT_CLASSES = [
    "invoice", "receipt", "contract", "letter",
    "report", "form", "resume", "scientific_paper",
    "tax_form", "medical_record",
]


@dataclass
class ClassificationResult:
    """Document classification output."""

    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "class_probabilities": {
                k: round(v, 4) for k, v in self.class_probabilities.items()
            },
        }


class ClassificationHead(nn.Module):
    """MLP classification head for fused document features."""

    def __init__(self, input_dim: int = 512, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict class logits from fused features."""
        return self.net(x)


class DocumentClassifier:
    """Classify documents by type using multi-modal features.

    Combines visual features from a ViT encoder and textual features
    from OCR output to predict document category.

    Args:
        class_names: List of document class names.
        embed_dim: Feature embedding dimension.
        image_size: Input image size.
        device: Torch device.
    """

    def __init__(
        self,
        class_names: Optional[list[str]] = None,
        embed_dim: int = 256,
        image_size: int = 224,
        device: Optional[str] = None,
    ) -> None:
        self.class_names = class_names or DEFAULT_CLASSES
        self.num_classes = len(self.class_names)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.feature_extractor = FeatureExtractor(
            image_size=image_size, embed_dim=embed_dim, device=str(self.device)
        )
        self.head = ClassificationHead(
            input_dim=embed_dim * 2, num_classes=self.num_classes
        ).to(self.device)
        self.head.eval()
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def classify(
        self, image: Image.Image, ocr_text: str = ""
    ) -> ClassificationResult:
        """Classify a document image.

        Args:
            image: PIL Image of the document.
            ocr_text: Optional OCR-extracted text.

        Returns:
            ClassificationResult with predicted class and probabilities.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0)
        features = self.feature_extractor.extract(image_tensor, ocr_text)
        return self._classify_features(features.fused_features)

    @torch.no_grad()
    def _classify_features(self, fused_features: np.ndarray) -> ClassificationResult:
        """Run classification head on fused features."""
        tensor = torch.tensor(fused_features, dtype=torch.float32).unsqueeze(0).to(self.device)
        logits = self.head(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        class_probs = {
            name: float(probs[i]) for i, name in enumerate(self.class_names)
        }
        return ClassificationResult(
            predicted_class=self.class_names[pred_idx],
            confidence=float(probs[pred_idx]),
            class_probabilities=class_probs,
        )

    def classify_batch(
        self, images: list[Image.Image], ocr_texts: Optional[list[str]] = None
    ) -> list[ClassificationResult]:
        """Classify multiple documents.

        Args:
            images: List of PIL Images.
            ocr_texts: Optional list of OCR texts (one per image).

        Returns:
            List of ClassificationResult objects.
        """
        if ocr_texts is None:
            ocr_texts = [""] * len(images)
        return [
            self.classify(img, text)
            for img, text in zip(images, ocr_texts)
        ]

    def classify_with_threshold(
        self,
        image: Image.Image,
        ocr_text: str = "",
        threshold: float = 0.7,
    ) -> tuple[ClassificationResult, bool]:
        """Classify with a confidence threshold for human review routing.

        Args:
            image: PIL Image of the document.
            ocr_text: Optional OCR text.
            threshold: Confidence threshold for automatic acceptance.

        Returns:
            Tuple of (ClassificationResult, needs_review).
        """
        result = self.classify(image, ocr_text)
        needs_review = result.confidence < threshold
        return result, needs_review


def main() -> None:
    """CLI entrypoint for document classification."""
    parser = argparse.ArgumentParser(description="Classify document type")
    parser.add_argument("--image", type=str, required=True, help="Path to document image")
    parser.add_argument("--classes", type=str, default=None,
                        help="Comma-separated class names")
    parser.add_argument("--ocr-text", type=str, default="", help="OCR text for the document")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    class_names = args.classes.split(",") if args.classes else None
    image = Image.open(args.image)
    classifier = DocumentClassifier(class_names=class_names)
    result = classifier.classify(image, args.ocr_text)
    output = result.to_dict()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Classification results saved to {args.output}")
    else:
        print(json.dumps(output, indent=2))
    print(f"Predicted: {result.predicted_class} (confidence: {result.confidence:.4f})")


if __name__ == "__main__":
    main()
