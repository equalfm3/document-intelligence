"""Layout detection using object detection for document region segmentation.

Detects semantic regions (text, table, figure, header, footer, page number)
in document images using a Faster R-CNN style architecture with a ResNet
backbone and Feature Pyramid Network.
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
import torchvision.ops as ops
from PIL import Image
from torchvision import transforms


REGION_CLASSES = [
    "text", "title", "list", "table", "figure",
    "header", "footer", "page_number", "caption",
]


@dataclass
class DetectedRegion:
    """A detected layout region with bounding box and class label."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    label: str
    confidence: float
    region_id: int = 0


@dataclass
class LayoutResult:
    """Full layout detection result for a document page."""

    regions: list[DetectedRegion] = field(default_factory=list)
    image_size: tuple[int, int] = (0, 0)  # (height, width)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "image_size": {"height": self.image_size[0], "width": self.image_size[1]},
            "regions": [
                {
                    "region_id": r.region_id,
                    "bbox": list(r.bbox),
                    "label": r.label,
                    "confidence": round(r.confidence, 4),
                }
                for r in self.regions
            ],
        }


class ResNetBackbone(nn.Module):
    """Simplified ResNet backbone for feature extraction."""

    def __init__(self, in_channels: int = 3, base_filters: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_filters, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(base_filters, base_filters, blocks=2)
        self.layer2 = self._make_layer(base_filters, base_filters * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(base_filters * 2, base_filters * 4, blocks=2, stride=2)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """Build a residual layer block."""
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        for _ in range(blocks - 1):
            layers.extend([
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract multi-scale features."""
        c1 = self.stem(x)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        return [c2, c3, c4]


class FPN(nn.Module):
    """Feature Pyramid Network for multi-scale detection."""

    def __init__(self, in_channels_list: list[int], out_channels: int = 256) -> None:
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels_list
        ])
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels_list
        ])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Build top-down feature pyramid."""
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]
        for i in range(len(laterals) - 2, -1, -1):
            upsampled = nn.functional.interpolate(
                laterals[i + 1], size=laterals[i].shape[2:], mode="nearest"
            )
            laterals[i] = laterals[i] + upsampled
        return [conv(lat) for conv, lat in zip(self.output_convs, laterals)]


class RegionProposalHead(nn.Module):
    """Detection head that predicts boxes and class labels."""

    def __init__(self, in_channels: int = 256, num_classes: int = 9) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Conv2d(in_channels, num_classes, 1)
        self.box_head = nn.Conv2d(in_channels, 4, 1)

    def forward(self, feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict class scores and box offsets."""
        shared = self.shared(feature)
        cls_scores = self.cls_head(shared)
        box_offsets = self.box_head(shared)
        return cls_scores, box_offsets


class LayoutDetector:
    """Detect layout regions in document images.

    Args:
        confidence_threshold: Minimum confidence for keeping detections.
        nms_threshold: IoU threshold for non-maximum suppression.
        device: Torch device for inference.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_classes = len(REGION_CLASSES)
        self.backbone = ResNetBackbone().to(self.device)
        self.fpn = FPN([64, 128, 256]).to(self.device)
        self.head = RegionProposalHead(num_classes=self.num_classes).to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize((800, 800)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a PIL image for the detector."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def detect(self, image: Image.Image) -> LayoutResult:
        """Detect layout regions in a document image.

        Args:
            image: PIL Image of a document page.

        Returns:
            LayoutResult with detected regions.
        """
        orig_h, orig_w = image.height, image.width
        tensor = self.preprocess(image)
        features = self.backbone(tensor)
        pyramid = self.fpn(features)
        all_regions: list[DetectedRegion] = []
        for feat in pyramid:
            cls_scores, box_offsets = self.head(feat)
            regions = self._decode_predictions(cls_scores, box_offsets, orig_h, orig_w)
            all_regions.extend(regions)
        filtered = self._apply_nms(all_regions)
        for i, region in enumerate(filtered):
            region.region_id = i
        return LayoutResult(regions=filtered, image_size=(orig_h, orig_w))

    def _decode_predictions(
        self,
        cls_scores: torch.Tensor,
        box_offsets: torch.Tensor,
        orig_h: int,
        orig_w: int,
    ) -> list[DetectedRegion]:
        """Decode raw predictions into DetectedRegion objects."""
        batch_cls = cls_scores[0]  # (num_classes, H, W)
        batch_box = box_offsets[0]  # (4, H, W)
        feat_h, feat_w = batch_cls.shape[1], batch_cls.shape[2]
        probs = torch.softmax(batch_cls, dim=0)
        max_probs, max_classes = probs.max(dim=0)
        mask = max_probs > self.confidence_threshold
        indices = mask.nonzero(as_tuple=False)
        regions: list[DetectedRegion] = []
        for idx in indices:
            fy, fx = idx[0].item(), idx[1].item()
            conf = max_probs[fy, fx].item()
            cls_idx = max_classes[fy, fx].item()
            dx, dy, dw, dh = [batch_box[c, fy, fx].item() for c in range(4)]
            cx = (fx + 0.5 + dx) / feat_w * orig_w
            cy = (fy + 0.5 + dy) / feat_h * orig_h
            w = max(abs(dw) * orig_w * 0.3, 20.0)
            h = max(abs(dh) * orig_h * 0.3, 20.0)
            x1 = max(0.0, cx - w / 2)
            y1 = max(0.0, cy - h / 2)
            x2 = min(float(orig_w), cx + w / 2)
            y2 = min(float(orig_h), cy + h / 2)
            regions.append(DetectedRegion(
                bbox=(x1, y1, x2, y2),
                label=REGION_CLASSES[cls_idx % self.num_classes],
                confidence=conf,
            ))
        return regions

    def _apply_nms(self, regions: list[DetectedRegion]) -> list[DetectedRegion]:
        """Apply non-maximum suppression to remove overlapping detections."""
        if not regions:
            return []
        boxes = torch.tensor([r.bbox for r in regions], dtype=torch.float32)
        scores = torch.tensor([r.confidence for r in regions], dtype=torch.float32)
        keep = ops.nms(boxes, scores, self.nms_threshold)
        return [regions[i] for i in keep.tolist()]


def main() -> None:
    """CLI entrypoint for layout detection."""
    parser = argparse.ArgumentParser(description="Detect layout regions in a document image")
    parser.add_argument("--image", type=str, required=True, help="Path to document image")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    image = Image.open(args.image)
    detector = LayoutDetector(confidence_threshold=args.threshold)
    result = detector.detect(image)
    output = result.to_dict()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Layout results saved to {args.output}")
    else:
        print(json.dumps(output, indent=2))
    print(f"Detected {len(result.regions)} regions")


if __name__ == "__main__":
    main()
