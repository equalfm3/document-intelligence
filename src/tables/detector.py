"""Table boundary detection using line detection and learned scoring."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


@dataclass
class TableBoundary:
    """A detected table with bounding box and metadata."""

    table_id: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    has_borders: bool = True
    num_rows_estimate: int = 0
    num_cols_estimate: int = 0


@dataclass
class TableDetectionResult:
    """Result of table detection on a document page."""

    tables: list[TableBoundary] = field(default_factory=list)
    image_size: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "image_size": {"height": self.image_size[0], "width": self.image_size[1]},
            "tables": [
                {
                    "table_id": t.table_id,
                    "bbox": list(t.bbox),
                    "confidence": round(t.confidence, 4),
                    "has_borders": t.has_borders,
                    "num_rows_estimate": t.num_rows_estimate,
                    "num_cols_estimate": t.num_cols_estimate,
                }
                for t in self.tables
            ],
        }


class LineDetector:
    """Detect horizontal and vertical lines using Hough transform."""

    def __init__(self, min_line_length: int = 50, max_line_gap: int = 10, angle_tolerance: float = 5.0) -> None:
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.angle_tolerance = angle_tolerance

    def detect_lines(self, gray_image: np.ndarray) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
        """Detect horizontal and vertical lines in a grayscale image."""
        edges = cv2.Canny(gray_image, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=80,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )
        horizontal: list[tuple[int, int, int, int]] = []
        vertical: list[tuple[int, int, int, int]] = []

        if lines is None:
            return horizontal, vertical

        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            if angle < self.angle_tolerance:
                horizontal.append((x1, y1, x2, y2))
            elif angle > (90 - self.angle_tolerance):
                vertical.append((x1, y1, x2, y2))

        return horizontal, vertical

    def find_grid_intersections(self, horizontal: list[tuple[int, int, int, int]], vertical: list[tuple[int, int, int, int]], tolerance: int = 10) -> list[tuple[int, int]]:
        """Find intersection points between horizontal and vertical lines."""
        intersections: list[tuple[int, int]] = []
        for hx1, hy1, hx2, hy2 in horizontal:
            h_y = (hy1 + hy2) // 2
            h_xmin, h_xmax = min(hx1, hx2), max(hx1, hx2)
            for vx1, vy1, vx2, vy2 in vertical:
                v_x = (vx1 + vx2) // 2
                v_ymin, v_ymax = min(vy1, vy2), max(vy1, vy2)
                if (h_xmin - tolerance <= v_x <= h_xmax + tolerance and
                        v_ymin - tolerance <= h_y <= v_ymax + tolerance):
                    intersections.append((v_x, h_y))
        return intersections


class TableScoringNet(nn.Module):
    """Small CNN that scores candidate table regions."""

    def __init__(self) -> None:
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
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score a candidate region as table vs non-table."""
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)


class TableDetector:
    """Detect tables combining rule-based line detection with learned scoring."""

    def __init__(self, min_table_area: int = 5000, confidence_threshold: float = 0.4, device: Optional[str] = None) -> None:
        self.min_table_area = min_table_area
        self.confidence_threshold = confidence_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.line_detector = LineDetector()
        self.scorer = TableScoringNet().to(self.device)
        self.scorer.eval()
        self.resize = transforms.Resize((64, 64))

    def detect(self, image: Image.Image) -> TableDetectionResult:
        """Detect tables in a document image."""
        img_array = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        h_lines, v_lines = self.line_detector.detect_lines(gray)
        bordered = self._detect_bordered_tables(gray, h_lines, v_lines)
        borderless = self._detect_borderless_tables(gray, img_array)
        all_tables = bordered + borderless
        merged = self._merge_overlapping(all_tables)
        for i, table in enumerate(merged):
            table.table_id = i
        return TableDetectionResult(
            tables=merged,
            image_size=(gray.shape[0], gray.shape[1]),
        )

    def _detect_bordered_tables(self, gray: np.ndarray, h_lines: list[tuple[int, int, int, int]], v_lines: list[tuple[int, int, int, int]]) -> list[TableBoundary]:
        """Detect tables with visible borders using line intersections."""
        if len(h_lines) < 2 or len(v_lines) < 2:
            return []
        intersections = self.line_detector.find_grid_intersections(h_lines, v_lines)
        if len(intersections) < 4:
            return []
        pts = np.array(intersections)
        clusters = self._cluster_points(pts, distance_threshold=100)
        tables: list[TableBoundary] = []
        for cluster in clusters:
            if len(cluster) < 4:
                continue
            x1, y1 = cluster.min(axis=0)
            x2, y2 = cluster.max(axis=0)
            if (x2 - x1) * (y2 - y1) < self.min_table_area:
                continue
            tables.append(TableBoundary(
                table_id=0, bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=0.85, has_borders=True,
                num_rows_estimate=max(1, len(set(p[1] for p in cluster)) - 1),
                num_cols_estimate=max(1, len(set(p[0] for p in cluster)) - 1),
            ))
        return tables

    def _detect_borderless_tables(self, gray: np.ndarray, rgb: np.ndarray) -> list[TableBoundary]:
        """Detect borderless tables using text alignment analysis."""
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10)
        h_proj = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1)))
        v_proj = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)))
        contours, _ = cv2.findContours(cv2.bitwise_and(h_proj, v_proj), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tables: list[TableBoundary] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h < self.min_table_area:
                continue
            aspect = w / max(h, 1)
            if aspect < 0.3 or aspect > 10:
                continue
            score = self._score_candidate(gray, (x, y, x + w, y + h))
            if score >= self.confidence_threshold:
                tables.append(TableBoundary(
                    table_id=0,
                    bbox=(x, y, x + w, y + h),
                    confidence=score,
                    has_borders=False,
                ))
        return tables

    @torch.no_grad()
    def _score_candidate(self, gray: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
        """Score a candidate region using the learned model."""
        x1, y1, x2, y2 = bbox
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        pil_crop = Image.fromarray(crop)
        tensor = transforms.ToTensor()(self.resize(pil_crop)).unsqueeze(0).to(self.device)
        return self.scorer(tensor).item()

    @staticmethod
    def _cluster_points(points: np.ndarray, distance_threshold: float) -> list[np.ndarray]:
        """Cluster 2D points by proximity using simple agglomerative approach."""
        if len(points) == 0:
            return []
        labels = np.full(len(points), -1, dtype=int)
        cluster_id = 0
        for i in range(len(points)):
            if labels[i] >= 0:
                continue
            labels[i] = cluster_id
            queue = [i]
            while queue:
                current = queue.pop(0)
                dists = np.sqrt(np.sum((points - points[current]) ** 2, axis=1))
                neighbors = np.where((dists < distance_threshold) & (labels < 0))[0]
                for n in neighbors:
                    labels[n] = cluster_id
                    queue.append(n)
            cluster_id += 1
        return [points[labels == c] for c in range(cluster_id)]

    @staticmethod
    def _merge_overlapping(tables: list[TableBoundary], iou_threshold: float = 0.5) -> list[TableBoundary]:
        """Merge overlapping table detections."""
        if len(tables) <= 1:
            return tables
        boxes = [(t.bbox, t.confidence, t) for t in tables]
        boxes.sort(key=lambda x: -x[1])
        kept: list[TableBoundary] = []
        used = set()
        for i, (box_i, conf_i, table_i) in enumerate(boxes):
            if i in used:
                continue
            kept.append(table_i)
            for j in range(i + 1, len(boxes)):
                if j in used:
                    continue
                box_j = boxes[j][0]
                iou = _compute_iou(box_i, box_j)
                if iou > iou_threshold:
                    used.add(j)
        return kept


def _compute_iou(
    box1: tuple[int, int, int, int], box2: tuple[int, int, int, int]
) -> float:
    """Compute intersection over union between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / max(union, 1e-6)


def main() -> None:
    """CLI entrypoint for table detection."""
    parser = argparse.ArgumentParser(description="Detect tables in a document image")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    image = Image.open(args.image)
    detector = TableDetector()
    result = detector.detect(image)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    else:
        print(json.dumps(result.to_dict(), indent=2))
    print(f"Detected {len(result.tables)} tables")


if __name__ == "__main__":
    main()
