"""Key-value pair extraction and linking for form documents."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TextSegment:
    """A text segment from OCR with position information."""

    text: str
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float = 1.0

    @property
    def x_center(self) -> float:
        """Horizontal center."""
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def y_center(self) -> float:
        """Vertical center."""
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def width(self) -> float:
        """Width of the segment."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Height of the segment."""
        return self.bbox[3] - self.bbox[1]


@dataclass
class KeyValuePair:
    """An extracted key-value pair from a form."""

    key: TextSegment
    value: TextSegment
    linking_score: float
    pair_id: int = 0


@dataclass
class ExtractionResult:
    """Result of key-value extraction."""

    pairs: list[KeyValuePair] = field(default_factory=list)
    unmatched_keys: list[TextSegment] = field(default_factory=list)
    unmatched_values: list[TextSegment] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "pairs": [
                {
                    "pair_id": p.pair_id,
                    "key": {"text": p.key.text, "bbox": list(p.key.bbox)},
                    "value": {"text": p.value.text, "bbox": list(p.value.bbox)},
                    "score": round(p.linking_score, 4),
                }
                for p in self.pairs
            ],
            "unmatched_keys": [{"text": k.text, "bbox": list(k.bbox)} for k in self.unmatched_keys],
            "unmatched_values": [{"text": v.text, "bbox": list(v.bbox)} for v in self.unmatched_values],
        }


class SegmentClassifier(nn.Module):
    """Classify text segments as key, value, or other.

    Uses text length features and spatial position to predict segment role.
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 64, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict segment class probabilities."""
        return self.net(x)


class LinkingScorer(nn.Module):
    """Score key-value pair candidates based on spatial and semantic features."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score a key-value pair candidate."""
        return self.net(x)


class KeyValueExtractor:
    """Extract and link key-value pairs from form documents."""

    def __init__(self, max_linking_distance: float = 500.0, min_linking_score: float = 0.3, device: Optional[str] = None) -> None:
        self.max_linking_distance = max_linking_distance
        self.min_linking_score = min_linking_score
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classifier = SegmentClassifier().to(self.device)
        self.scorer = LinkingScorer().to(self.device)
        self.classifier.eval()
        self.scorer.eval()
        self._class_names = ["key", "value", "other"]

    def extract(self, segments: list[TextSegment]) -> ExtractionResult:
        """Extract key-value pairs from text segments."""
        if not segments:
            return ExtractionResult()

        classified = self._classify_segments(segments)
        keys = [s for s, label in classified if label == "key"]
        values = [s for s, label in classified if label == "value"]

        if not keys or not values:
            return ExtractionResult(
                unmatched_keys=keys,
                unmatched_values=values,
            )

        score_matrix = self._compute_score_matrix(keys, values)
        assignment = self._hungarian_match(score_matrix)

        pairs: list[KeyValuePair] = []
        matched_keys: set[int] = set()
        matched_values: set[int] = set()

        for ki, vi in assignment:
            score = score_matrix[ki, vi]
            if score >= self.min_linking_score:
                pairs.append(KeyValuePair(
                    key=keys[ki],
                    value=values[vi],
                    linking_score=float(score),
                    pair_id=len(pairs),
                ))
                matched_keys.add(ki)
                matched_values.add(vi)

        unmatched_k = [keys[i] for i in range(len(keys)) if i not in matched_keys]
        unmatched_v = [values[i] for i in range(len(values)) if i not in matched_values]

        return ExtractionResult(
            pairs=pairs,
            unmatched_keys=unmatched_k,
            unmatched_values=unmatched_v,
        )

    @torch.no_grad()
    def _classify_segments(
        self, segments: list[TextSegment]
    ) -> list[tuple[TextSegment, str]]:
        """Classify each segment as key, value, or other."""
        features = self._build_classification_features(segments)
        tensor = torch.tensor(features, dtype=torch.float32).to(self.device)
        logits = self.classifier(tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        return [(seg, self._class_names[p]) for seg, p in zip(segments, preds)]

    def _build_classification_features(self, segments: list[TextSegment]) -> np.ndarray:
        """Build feature vectors for segment classification."""
        if not segments:
            return np.zeros((0, 8))
        page_w = max(s.bbox[2] for s in segments) or 1.0
        page_h = max(s.bbox[3] for s in segments) or 1.0
        features = []
        for seg in segments:
            has_colon = 1.0 if seg.text.rstrip().endswith(":") else 0.0
            has_digits = 1.0 if any(c.isdigit() for c in seg.text) else 0.0
            features.append([
                len(seg.text) / 100.0, has_colon, 1.0 if len(seg.text) < 20 else 0.0,
                has_digits, seg.x_center / page_w, seg.y_center / page_h,
                seg.width / page_w, seg.height / page_h,
            ])
        return np.array(features, dtype=np.float32)

    @torch.no_grad()
    def _compute_score_matrix(self, keys: list[TextSegment], values: list[TextSegment]) -> np.ndarray:
        """Compute pairwise linking scores between keys and values."""
        n_keys, n_values = len(keys), len(values)
        scores = np.zeros((n_keys, n_values), dtype=np.float32)
        for ki, key in enumerate(keys):
            for vi, val in enumerate(values):
                dist = np.sqrt((key.x_center - val.x_center) ** 2 + (key.y_center - val.y_center) ** 2)
                if dist > self.max_linking_distance:
                    continue
                feat = self._build_linking_features(key, val)
                tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(self.device)
                scores[ki, vi] = self.scorer(tensor).item()
        return scores

    @staticmethod
    def _build_linking_features(key: TextSegment, val: TextSegment) -> list[float]:
        """Build feature vector for a key-value pair candidate."""
        dx = val.x_center - key.x_center
        dy = val.y_center - key.y_center
        dist = np.sqrt(dx ** 2 + dy ** 2)
        is_right = 1.0 if dx > 0 else 0.0
        is_below = 1.0 if dy > 0 else 0.0
        y_aligned = 1.0 if abs(dy) < max(key.height, val.height) * 0.5 else 0.0
        x_aligned = 1.0 if abs(dx) < max(key.width, val.width) * 0.5 else 0.0
        key_len = len(key.text) / 100.0
        val_len = len(val.text) / 100.0
        key_has_colon = 1.0 if key.text.rstrip().endswith(":") else 0.0
        size_ratio = val.width / max(key.width, 1.0)
        return [
            dx / 1000.0, dy / 1000.0, dist / 1000.0,
            is_right, is_below, y_aligned, x_aligned,
            key_len, val_len, key_has_colon, size_ratio,
            key.confidence * val.confidence,
        ]

    @staticmethod
    def _hungarian_match(score_matrix: np.ndarray) -> list[tuple[int, int]]:
        """Solve optimal assignment using a greedy approximation of Hungarian method.

        Args:
            score_matrix: (n_keys, n_values) matrix of linking scores.

        Returns:
            List of (key_index, value_index) assignments.
        """
        n_keys, n_values = score_matrix.shape
        assignments: list[tuple[int, int]] = []
        used_keys: set[int] = set()
        used_values: set[int] = set()
        flat_indices = np.argsort(score_matrix.ravel())[::-1]

        for flat_idx in flat_indices:
            ki = int(flat_idx // n_values)
            vi = int(flat_idx % n_values)
            if ki in used_keys or vi in used_values:
                continue
            if score_matrix[ki, vi] <= 0:
                break
            assignments.append((ki, vi))
            used_keys.add(ki)
            used_values.add(vi)
            if len(assignments) >= min(n_keys, n_values):
                break
        return assignments


def main() -> None:
    """CLI entrypoint for key-value extraction."""
    parser = argparse.ArgumentParser(description="Extract key-value pairs from form OCR output")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    with open(args.input) as f:
        data = json.load(f)
    segments = [
        TextSegment(text=s["text"], bbox=tuple(s["bbox"]), confidence=s.get("confidence", 1.0))
        for s in data["segments"]
    ]
    extractor = KeyValueExtractor()
    result = extractor.extract(segments)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    else:
        print(json.dumps(result.to_dict(), indent=2))
    print(f"Extracted {len(result.pairs)} key-value pairs")


if __name__ == "__main__":
    main()
