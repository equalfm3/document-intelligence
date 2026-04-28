"""Pixel-level layout segmentation for document images.

Assigns a semantic label to every pixel in the document image, producing
a segmentation mask that distinguishes text, table, figure, and background
regions at pixel granularity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


SEGMENT_CLASSES = ["background", "text", "title", "table", "figure", "header", "footer"]


@dataclass
class SegmentationResult:
    """Pixel-level segmentation output."""

    mask: np.ndarray  # (H, W) with class indices
    class_names: list[str]
    probabilities: np.ndarray  # (num_classes, H, W)

    def get_region_mask(self, class_name: str) -> np.ndarray:
        """Get binary mask for a specific class.

        Args:
            class_name: Name of the class to extract.

        Returns:
            Binary mask of shape (H, W).
        """
        if class_name not in self.class_names:
            raise ValueError(f"Unknown class: {class_name}. Available: {self.class_names}")
        idx = self.class_names.index(class_name)
        return (self.mask == idx).astype(np.uint8)

    def region_areas(self) -> dict[str, int]:
        """Compute pixel area for each detected class."""
        areas: dict[str, int] = {}
        for i, name in enumerate(self.class_names):
            count = int(np.sum(self.mask == i))
            if count > 0:
                areas[name] = count
        return areas


class EncoderBlock(nn.Module):
    """Downsampling encoder block with two convolutions and max pooling."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning features before and after pooling."""
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class DecoderBlock(nn.Module):
    """Upsampling decoder block with skip connection."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample and concatenate with skip connection."""
        up = self.up(x)
        if up.shape[2:] != skip.shape[2:]:
            up = F.interpolate(up, size=skip.shape[2:], mode="bilinear", align_corners=False)
        cat = torch.cat([up, skip], dim=1)
        return self.conv(cat)


class UNetSegmenter(nn.Module):
    """U-Net architecture for document layout segmentation."""

    def __init__(self, in_channels: int = 3, num_classes: int = 7) -> None:
        super().__init__()
        self.enc1 = EncoderBlock(in_channels, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.dec3 = DecoderBlock(512, 256, 256)
        self.dec2 = DecoderBlock(256, 128, 128)
        self.dec1 = DecoderBlock(128, 64, 64)
        self.classifier = nn.Conv2d(64, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass producing per-pixel class logits."""
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        b = self.bottleneck(p3)
        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.classifier(d1)


class LayoutSegmenter:
    """Segment document images into semantic regions at pixel level.

    Args:
        num_classes: Number of segmentation classes.
        input_size: Resize input to this square size.
        device: Torch device for inference.
    """

    def __init__(
        self,
        num_classes: int = 7,
        input_size: int = 512,
        device: Optional[str] = None,
    ) -> None:
        self.num_classes = num_classes
        self.input_size = input_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = UNetSegmenter(num_classes=num_classes).to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Convert PIL image to model input tensor."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def segment(self, image: Image.Image) -> SegmentationResult:
        """Segment a document image into semantic regions.

        Args:
            image: PIL Image of a document page.

        Returns:
            SegmentationResult with pixel-level class assignments.
        """
        orig_h, orig_w = image.height, image.width
        tensor = self.preprocess(image)
        logits = self.model(tensor)
        logits_resized = F.interpolate(
            logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        probs = F.softmax(logits_resized, dim=1)[0].cpu().numpy()
        mask = np.argmax(probs, axis=0).astype(np.int32)
        return SegmentationResult(
            mask=mask,
            class_names=SEGMENT_CLASSES[:self.num_classes],
            probabilities=probs,
        )

    def segment_with_overlay(
        self, image: Image.Image, alpha: float = 0.4
    ) -> tuple[SegmentationResult, np.ndarray]:
        """Segment and produce a color overlay visualization.

        Args:
            image: PIL Image of a document page.
            alpha: Overlay transparency.

        Returns:
            Tuple of (SegmentationResult, overlay_image as numpy array).
        """
        result = self.segment(image)
        colormap = np.array([
            [0, 0, 0],        # background
            [255, 0, 0],      # text
            [0, 255, 0],      # title
            [0, 0, 255],      # table
            [255, 255, 0],    # figure
            [255, 0, 255],    # header
            [0, 255, 255],    # footer
        ], dtype=np.uint8)
        color_mask = colormap[result.mask % len(colormap)]
        img_array = np.array(image.convert("RGB"))
        overlay = (img_array * (1 - alpha) + color_mask * alpha).astype(np.uint8)
        return result, overlay


def main() -> None:
    """CLI entrypoint for layout segmentation."""
    parser = argparse.ArgumentParser(description="Segment document layout at pixel level")
    parser.add_argument("--image", type=str, required=True, help="Path to document image")
    parser.add_argument("--output", type=str, default=None, help="Output mask image path")
    args = parser.parse_args()

    image = Image.open(args.image)
    segmenter = LayoutSegmenter()
    result = segmenter.segment(image)
    areas = result.region_areas()

    print("Region areas (pixels):")
    for name, area in sorted(areas.items(), key=lambda x: -x[1]):
        pct = area / (result.mask.shape[0] * result.mask.shape[1]) * 100
        print(f"  {name}: {area:,} ({pct:.1f}%)")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        mask_img = Image.fromarray(result.mask.astype(np.uint8) * 30)
        mask_img.save(args.output)
        print(f"Segmentation mask saved to {args.output}")


if __name__ == "__main__":
    main()
