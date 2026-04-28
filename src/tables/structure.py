"""Table structure recognition — row, column, and cell extraction.

Given a detected table region, recovers the internal structure: row
separators, column separators, cell boundaries, and spanning cells.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


@dataclass
class Cell:
    """A single table cell."""

    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    text: str = ""


@dataclass
class TableStructure:
    """Recognized table structure with rows, columns, and cells."""

    num_rows: int
    num_cols: int
    row_separators: list[int] = field(default_factory=list)
    col_separators: list[int] = field(default_factory=list)
    cells: list[Cell] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "row_separators": self.row_separators,
            "col_separators": self.col_separators,
            "cells": [
                {
                    "row": c.row, "col": c.col,
                    "row_span": c.row_span, "col_span": c.col_span,
                    "bbox": list(c.bbox), "text": c.text,
                }
                for c in self.cells
            ],
        }


class SeparatorPredictor(nn.Module):
    """Predict row and column separator positions from a table image.

    Uses a CNN to produce 1D probability maps for horizontal and
    vertical separator locations.
    """

    def __init__(self, input_size: int = 256) -> None:
        super().__init__()
        self.input_size = input_size
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        reduced = input_size // 4
        self.row_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((reduced, 1)),
            nn.Flatten(),
            nn.Linear(128 * reduced, reduced),
            nn.Sigmoid(),
        )
        self.col_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, reduced)),
            nn.Flatten(),
            nn.Linear(128 * reduced, reduced),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict separator probabilities.

        Returns:
            Tuple of (row_probs, col_probs) each of shape (batch, reduced_size).
        """
        feat = self.encoder(x)
        row_probs = self.row_head(feat)
        col_probs = self.col_head(feat)
        return row_probs, col_probs


class TableStructureRecognizer:
    """Recognize internal structure of detected tables.

    Combines projection-based analysis with a learned separator predictor
    to find row and column boundaries within a table region.

    Args:
        input_size: Size to resize table crops for the model.
        separator_threshold: Threshold for separator detection.
        device: Torch device.
    """

    def __init__(
        self,
        input_size: int = 256,
        separator_threshold: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        self.input_size = input_size
        self.separator_threshold = separator_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SeparatorPredictor(input_size).to(self.device)
        self.model.eval()

    def recognize(
        self,
        image: Image.Image,
        bbox: tuple[int, int, int, int],
    ) -> TableStructure:
        """Recognize structure within a table region.

        Args:
            image: Full document page image.
            bbox: Table bounding box (x1, y1, x2, y2).

        Returns:
            TableStructure with rows, columns, and cells.
        """
        x1, y1, x2, y2 = bbox
        crop = image.crop((x1, y1, x2, y2)).convert("L")
        crop_w, crop_h = crop.size
        row_seps = self._find_separators_projection(np.array(crop), axis="horizontal")
        col_seps = self._find_separators_projection(np.array(crop), axis="vertical")
        learned_rows, learned_cols = self._find_separators_learned(crop)
        row_seps = self._merge_separators(row_seps, learned_rows, crop_h)
        col_seps = self._merge_separators(col_seps, learned_cols, crop_w)
        row_seps = [0] + sorted(row_seps) + [crop_h]
        col_seps = [0] + sorted(col_seps) + [crop_w]
        row_seps = self._deduplicate(row_seps, min_gap=5)
        col_seps = self._deduplicate(col_seps, min_gap=5)
        num_rows = max(1, len(row_seps) - 1)
        num_cols = max(1, len(col_seps) - 1)
        cells = self._build_cells(row_seps, col_seps, x1, y1)

        return TableStructure(
            num_rows=num_rows,
            num_cols=num_cols,
            row_separators=[y1 + s for s in row_seps],
            col_separators=[x1 + s for s in col_seps],
            cells=cells,
        )

    def _find_separators_projection(
        self, gray: np.ndarray, axis: str
    ) -> list[int]:
        """Find separators using horizontal/vertical projection profiles."""
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5
        )
        if axis == "horizontal":
            projection = np.sum(binary, axis=1) / 255
            threshold = gray.shape[1] * 0.05
        else:
            projection = np.sum(binary, axis=0) / 255
            threshold = gray.shape[0] * 0.05

        separators: list[int] = []
        in_gap = False
        gap_start = 0
        for i, val in enumerate(projection):
            if val < threshold:
                if not in_gap:
                    gap_start = i
                    in_gap = True
            else:
                if in_gap:
                    separators.append((gap_start + i) // 2)
                    in_gap = False
        return separators

    @torch.no_grad()
    def _find_separators_learned(
        self, crop: Image.Image
    ) -> tuple[list[int], list[int]]:
        """Find separators using the learned model."""
        resized = crop.resize((self.input_size, self.input_size))
        tensor = transforms.ToTensor()(resized).unsqueeze(0).to(self.device)
        row_probs, col_probs = self.model(tensor)
        row_probs = row_probs[0].cpu().numpy()
        col_probs = col_probs[0].cpu().numpy()
        crop_w, crop_h = crop.size
        scale_h = crop_h / len(row_probs)
        scale_w = crop_w / len(col_probs)
        row_seps = [int(i * scale_h) for i, p in enumerate(row_probs) if p > self.separator_threshold]
        col_seps = [int(i * scale_w) for i, p in enumerate(col_probs) if p > self.separator_threshold]
        return row_seps, col_seps

    @staticmethod
    def _merge_separators(
        proj_seps: list[int], learned_seps: list[int], dimension: int
    ) -> list[int]:
        """Merge projection-based and learned separators."""
        all_seps = set(proj_seps)
        for ls in learned_seps:
            if not any(abs(ls - ps) < dimension * 0.03 for ps in all_seps):
                all_seps.add(ls)
        return sorted(all_seps)

    @staticmethod
    def _deduplicate(separators: list[int], min_gap: int = 5) -> list[int]:
        """Remove separators that are too close together."""
        if not separators:
            return []
        result = [separators[0]]
        for s in separators[1:]:
            if s - result[-1] >= min_gap:
                result.append(s)
        return result

    @staticmethod
    def _build_cells(
        row_seps: list[int],
        col_seps: list[int],
        offset_x: int,
        offset_y: int,
    ) -> list[Cell]:
        """Build cell grid from row and column separators."""
        cells: list[Cell] = []
        for r in range(len(row_seps) - 1):
            for c in range(len(col_seps) - 1):
                cells.append(Cell(
                    row=r,
                    col=c,
                    bbox=(
                        offset_x + col_seps[c],
                        offset_y + row_seps[r],
                        offset_x + col_seps[c + 1],
                        offset_y + row_seps[r + 1],
                    ),
                ))
        return cells


def main() -> None:
    """CLI entrypoint for table structure recognition."""
    parser = argparse.ArgumentParser(description="Recognize table structure")
    parser.add_argument("--image", type=str, required=True, help="Document image path")
    parser.add_argument("--bbox", type=int, nargs=4, required=True, help="Table bbox: x1 y1 x2 y2")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    image = Image.open(args.image)
    recognizer = TableStructureRecognizer()
    structure = recognizer.recognize(image, tuple(args.bbox))
    output = structure.to_dict()

    if args.output:
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Structure saved to {args.output}")
    else:
        print(json.dumps(output, indent=2))
    print(f"Found {structure.num_rows} rows x {structure.num_cols} cols, {len(structure.cells)} cells")


if __name__ == "__main__":
    main()
