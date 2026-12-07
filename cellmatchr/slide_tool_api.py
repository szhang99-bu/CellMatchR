"""Version 1 interface for an optional CellMatchR Slide Scanner tool.

Coordinates and pixel sizes in this interface are ordered (y, x).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class SlideScene:
    key: tuple[str, int]
    overview: Any
    overview_per_full_yx: tuple[float, float]
    full_pixel_um_yx: Optional[tuple[float, float]]
    brightfield: bool


@dataclass(frozen=True)
class SlideROI:
    id: str
    name: str
    polygon_yx: Any
    color: Optional[tuple[float, float, float, float]] = None
    provenance: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SlideToolContext:
    viewer: Any
    get_scene: Callable[[], SlideScene]
    add_rois: Callable[[tuple[str, int], list[SlideROI]], int]
