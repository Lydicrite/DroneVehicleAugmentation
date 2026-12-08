from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("rgb", "ir")


@dataclass(frozen=True)
class Annotation:
    object_id: str
    pair_id: str
    modality: str
    name: str
    polygon: np.ndarray
    occluded: bool | None = None
    truncated: bool | None = None
    track_id: str | None = None
    confidence: float | None = None
    source_attributes: dict[str, str] = field(default_factory=dict)

    @property
    def box(self):
        x1, y1 = self.polygon.min(axis=0)
        x2, y2 = self.polygon.max(axis=0)
        return float(x1), float(y1), float(x2), float(y2)


def rectangle(x1, y1, x2, y2):
    return np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)), dtype=np.float64)


@dataclass(frozen=True)
class FramePair:
    pair_id: str
    split: str
    images: dict[str, np.ndarray]
    labels: dict[str, tuple[Annotation, ...]]
    limits: dict[str, float]
    sources: tuple[str, ...]

    @property
    def size(self):
        height, width = self.images["rgb"].shape[:2]
        return width, height
