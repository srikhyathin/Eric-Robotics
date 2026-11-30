"""Pinhole-camera distance estimate from known object height."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CameraGeometry:
    focal_length_px: float
    object_heights_m: dict[str, float]

    def distance_m(self, class_name: str, box_height_px: float) -> float | None:
        """Return Z=fH/h in metres, or None when inputs are invalid/unknown."""
        height_m = self.object_heights_m.get(class_name)
        if height_m is None or self.focal_length_px <= 0 or box_height_px <= 0:
            return None
        return self.focal_length_px * height_m / box_height_px


def format_distance(distance_m: float | None) -> str:
    return "range unknown" if distance_m is None else f"{distance_m:.1f}m"
