"""Reading order prediction for detected layout regions.

Determines the natural reading sequence of detected regions using
spatial analysis, column detection, and graph-based ordering.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RegionBox:
    """A layout region with bounding box and metadata."""

    region_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    label: str
    text: str = ""

    @property
    def x_center(self) -> float:
        """Horizontal center of the region."""
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def y_center(self) -> float:
        """Vertical center of the region."""
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def width(self) -> float:
        """Width of the region."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Height of the region."""
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        """Area of the region."""
        return self.width * self.height


class ColumnDetector:
    """Detect column structure in a document page.

    Groups regions into columns based on horizontal overlap analysis.

    Args:
        overlap_threshold: Minimum horizontal overlap ratio to group into same column.
        gap_threshold_ratio: Maximum horizontal gap (as ratio of page width) between columns.
    """

    def __init__(
        self,
        overlap_threshold: float = 0.3,
        gap_threshold_ratio: float = 0.05,
    ) -> None:
        self.overlap_threshold = overlap_threshold
        self.gap_threshold_ratio = gap_threshold_ratio

    def detect_columns(
        self, regions: list[RegionBox], page_width: float
    ) -> list[list[int]]:
        """Detect columns and assign regions to them.

        Args:
            regions: List of detected regions.
            page_width: Width of the document page.

        Returns:
            List of columns, each containing region indices sorted top-to-bottom.
        """
        if not regions:
            return []
        x_ranges = [(r.bbox[0], r.bbox[2], i) for i, r in enumerate(regions)]
        x_ranges.sort(key=lambda t: t[0])
        gap_threshold = page_width * self.gap_threshold_ratio
        columns: list[list[int]] = []
        current_col: list[int] = [x_ranges[0][2]]
        col_right = x_ranges[0][1]

        for x1, x2, idx in x_ranges[1:]:
            overlap = min(col_right, x2) - max(x_ranges[0][0], x1)
            col_width = col_right - x_ranges[0][0]
            overlap_ratio = overlap / max(col_width, 1.0)

            if overlap_ratio > self.overlap_threshold or (x1 - col_right) < gap_threshold:
                current_col.append(idx)
                col_right = max(col_right, x2)
            else:
                columns.append(current_col)
                current_col = [idx]
                col_right = x2

        columns.append(current_col)

        for col in columns:
            col.sort(key=lambda i: regions[i].bbox[1])

        return columns


class ReadingOrderPredictor:
    """Predict natural reading order for document layout regions.

    Combines column detection with spatial heuristics to determine
    the sequence in which regions should be read.

    Args:
        column_overlap_threshold: Overlap threshold for column detection.
        priority_labels: Region labels that should appear first (e.g., titles).
    """

    def __init__(
        self,
        column_overlap_threshold: float = 0.3,
        priority_labels: Optional[list[str]] = None,
    ) -> None:
        self.column_detector = ColumnDetector(overlap_threshold=column_overlap_threshold)
        self.priority_labels = priority_labels or ["title", "header"]

    def predict_order(
        self, regions: list[RegionBox], page_width: float, page_height: float
    ) -> list[int]:
        """Predict reading order for a set of regions.

        Args:
            regions: List of detected regions with bounding boxes.
            page_width: Width of the document page.
            page_height: Height of the document page.

        Returns:
            List of region indices in reading order.
        """
        if not regions:
            return []
        if len(regions) == 1:
            return [0]

        priority_indices = [
            i for i, r in enumerate(regions) if r.label in self.priority_labels
        ]
        non_priority = [
            i for i in range(len(regions)) if i not in priority_indices
        ]
        priority_indices.sort(key=lambda i: regions[i].bbox[1])
        non_priority_regions = [regions[i] for i in non_priority]
        non_priority_map = {j: non_priority[j] for j in range(len(non_priority))}

        if non_priority_regions:
            columns = self.column_detector.detect_columns(non_priority_regions, page_width)
            columns.sort(key=lambda col: min(non_priority_regions[i].bbox[0] for i in col))
            ordered_non_priority = []
            for col in columns:
                col.sort(key=lambda j: non_priority_regions[j].bbox[1])
                ordered_non_priority.extend(non_priority_map[j] for j in col)
        else:
            ordered_non_priority = []

        return priority_indices + ordered_non_priority

    def build_adjacency_graph(
        self, regions: list[RegionBox], order: list[int]
    ) -> dict[int, list[int]]:
        """Build a directed adjacency graph from reading order.

        Args:
            regions: List of detected regions.
            order: Reading order indices.

        Returns:
            Adjacency list mapping each region to its successors.
        """
        graph: dict[int, list[int]] = {i: [] for i in range(len(regions))}
        for pos in range(len(order) - 1):
            graph[order[pos]].append(order[pos + 1])
        return graph

    def compute_spatial_distances(
        self, regions: list[RegionBox]
    ) -> np.ndarray:
        """Compute pairwise spatial distances between region centers.

        Args:
            regions: List of detected regions.

        Returns:
            Distance matrix of shape (N, N).
        """
        n = len(regions)
        centers = np.array([[r.x_center, r.y_center] for r in regions])
        diffs = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        return np.sqrt(np.sum(diffs ** 2, axis=2))

    def reorder_with_text(
        self,
        regions: list[RegionBox],
        page_width: float,
        page_height: float,
    ) -> list[RegionBox]:
        """Return regions sorted in reading order.

        Args:
            regions: List of detected regions.
            page_width: Width of the document page.
            page_height: Height of the document page.

        Returns:
            Regions sorted in predicted reading order.
        """
        order = self.predict_order(regions, page_width, page_height)
        return [regions[i] for i in order]


def main() -> None:
    """CLI entrypoint for reading order prediction."""
    parser = argparse.ArgumentParser(description="Predict reading order for layout regions")
    parser.add_argument("--input", type=str, required=True, help="Layout JSON from detector")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    page_h = data["image_size"]["height"]
    page_w = data["image_size"]["width"]
    regions = [
        RegionBox(
            region_id=r["region_id"],
            bbox=tuple(r["bbox"]),
            label=r["label"],
        )
        for r in data["regions"]
    ]

    predictor = ReadingOrderPredictor()
    order = predictor.predict_order(regions, page_w, page_h)

    result = {
        "reading_order": order,
        "ordered_regions": [
            {"region_id": regions[i].region_id, "label": regions[i].label, "position": pos}
            for pos, i in enumerate(order)
        ],
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Reading order saved to {args.output}")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
