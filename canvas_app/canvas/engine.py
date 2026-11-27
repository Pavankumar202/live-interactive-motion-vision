"""Resolution-independent digital canvas engine."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


Color = Tuple[int, int, int]  # OpenCV BGR


@dataclass
class CanvasObject:
    object_id: int
    shape: str
    x: float
    y: float
    size: float
    color: Color


class CanvasEngine:
    """Stores, edits and renders objects using normalized coordinates."""

    SHAPES = {"circle", "square", "triangle"}

    COLORS: Dict[str, Color] = {
        "red": (0, 0, 255),
        "green": (0, 200, 0),
        "blue": (255, 0, 0),
        "yellow": (0, 255, 255),
        "orange": (0, 165, 255),
    }

    DEFAULT_COLOR: Color = (230, 230, 230)
    DEFAULT_SIZE = 0.09
    MIN_SIZE = 0.025
    MAX_SIZE = 0.25

    def __init__(self, width: int = 640, height: int = 480) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Canvas dimensions must be positive.")

        self.width = width
        self.height = height
        self.objects: List[CanvasObject] = []
        self.selected_id: Optional[int] = None
        self._next_id = 1
        self._history: List[tuple] = []

        # Drag transaction state.
        self._drag_object_id: Optional[int] = None
        self._drag_before: Optional[tuple] = None

    def _snapshot(self) -> None:
        self._history.append((deepcopy(self.objects), self.selected_id))

    @staticmethod
    def _valid_position(x: float, y: float) -> None:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("Canvas coordinates must be between 0 and 1.")

    def _get_object(self, object_id: int) -> Optional[CanvasObject]:
        return next(
            (obj for obj in self.objects if obj.object_id == object_id),
            None,
        )

    def create(
        self,
        shape: str,
        x: float,
        y: float,
        color: Optional[Color] = None,
        size: float = DEFAULT_SIZE,
    ) -> int:
        shape = shape.lower()
        if shape not in self.SHAPES:
            raise ValueError(f"Unsupported shape: {shape}")

        self._valid_position(x, y)

        if not self.MIN_SIZE <= size <= self.MAX_SIZE:
            raise ValueError(
                f"Size must be between {self.MIN_SIZE} and {self.MAX_SIZE}."
            )

        chosen_color = self.DEFAULT_COLOR if color is None else self._validate_color(color)

        self._snapshot()
        obj = CanvasObject(
            object_id=self._next_id,
            shape=shape,
            x=float(x),
            y=float(y),
            size=float(size),
            color=chosen_color,
        )
        self._next_id += 1
        self.objects.append(obj)
        self.selected_id = obj.object_id
        return obj.object_id

    @staticmethod
    def _validate_color(color: Color) -> Color:
        color = tuple(int(value) for value in color)
        if len(color) != 3 or any(value < 0 or value > 255 for value in color):
            raise ValueError("Color must contain three values from 0 to 255.")
        return color

    def select_at(self, x: float, y: float) -> Optional[int]:
        """Select the topmost object at a normalized cursor position."""
        self._valid_position(x, y)

        px = x * self.width
        py = y * self.height

        for obj in reversed(self.objects):
            cx = obj.x * self.width
            cy = obj.y * self.height
            radius = obj.size * min(self.width, self.height)

            if obj.shape == "circle":
                hit = (px - cx) ** 2 + (py - cy) ** 2 <= radius ** 2

            elif obj.shape == "square":
                hit = (
                    abs(px - cx) <= radius
                    and abs(py - cy) <= radius
                )

            else:
                # Use the exact same geometry as rendering.
                points = self._triangle_points_for_size(
                    obj, self.width, self.height
                )
                contour = np.asarray(points, dtype=np.float32)
                hit = cv2.pointPolygonTest(
                    contour, (float(px), float(py)), False
                ) >= 0

            if hit:
                self.selected_id = obj.object_id
                return obj.object_id

        self.selected_id = None
        return None

    def begin_drag(self, object_id: int) -> bool:
        """Begin a drag transaction for an existing object."""
        if self._get_object(object_id) is None:
            return False

        # Finish any previous transaction before starting another.
        self.end_drag()

        self.selected_id = object_id
        self._drag_object_id = object_id
        self._drag_before = (deepcopy(self.objects), self.selected_id)
        return True

    def end_drag(self) -> bool:
        """Finish a drag and save one undo entry if the object moved."""
        if self._drag_object_id is None or self._drag_before is None:
            self._drag_object_id = None
            self._drag_before = None
            return False

        before_objects, before_selected = self._drag_before
        changed = self.objects != before_objects

        if changed:
            self._history.append((before_objects, before_selected))

        self._drag_object_id = None
        self._drag_before = None
        return changed

    def move(self, object_id: int, x: float, y: float) -> bool:
        """Move an object to a normalized position."""
        self._valid_position(x, y)

        obj = self._get_object(object_id)
        if obj is None:
            return False

        if obj.x == x and obj.y == y:
            return True

        if self._drag_object_id != object_id:
            self.end_drag()
            self._snapshot()

        obj.x = float(x)
        obj.y = float(y)
        self.selected_id = object_id
        return True

    def move_selected(self, x: float, y: float) -> bool:
        if self.selected_id is None:
            return False
        return self.move(self.selected_id, x, y)

    def set_color(self, object_id: int, color: Color) -> bool:
        obj = self._get_object(object_id)
        if obj is None:
            return False

        color = self._validate_color(color)
        if obj.color == color:
            return True

        self.end_drag()
        self._snapshot()
        obj.color = color
        self.selected_id = object_id
        return True

    def color_selected(self, color: Color) -> bool:
        if self.selected_id is None:
            return False
        return self.set_color(self.selected_id, color)

    def delete(self, object_id: Optional[int] = None) -> bool:
        target_id = object_id if object_id is not None else self.selected_id
        if target_id is None:
            return False

        obj = self._get_object(target_id)
        if obj is None:
            return False

        self.end_drag()
        self._snapshot()
        self.objects.remove(obj)
        self.selected_id = None
        return True

    def clear(self) -> bool:
        if not self.objects:
            return False

        self.end_drag()
        self._snapshot()
        self.objects.clear()
        self.selected_id = None
        return True

    def undo(self) -> bool:
        self.end_drag()

        if not self._history:
            return False

        self.objects, self.selected_id = self._history.pop()
        return True

    @staticmethod
    def _triangle_points_for_size(
        obj: CanvasObject, width: int, height: int
    ) -> List[Tuple[int, int]]:
        """Calculate triangle vertices in the requested canvas dimensions."""
        cx = obj.x * width
        cy = obj.y * height
        radius = obj.size * min(width, height)

        return [
            (
                int(cx + radius * np.cos(angle)),
                int(cy + radius * np.sin(angle)),
            )
            for angle in (
                -np.pi / 2,
                -np.pi / 2 + 2 * np.pi / 3,
                -np.pi / 2 + 4 * np.pi / 3,
            )
        ]

    def render(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        background: Color = (28, 28, 28),
    ) -> np.ndarray:
        """Render the canvas as an OpenCV BGR image."""
        width = self.width if width is None else width
        height = self.height if height is None else height

        if width <= 0 or height <= 0:
            raise ValueError("Render dimensions must be positive.")

        background = self._validate_color(background)
        image = np.full((height, width, 3), background, dtype=np.uint8)
        scale = min(width, height)

        for obj in self.objects:
            cx = int(obj.x * width)
            cy = int(obj.y * height)
            radius = max(1, int(obj.size * scale))
            thickness = 2 if obj.object_id == self.selected_id else -1

            if obj.shape == "circle":
                cv2.circle(
                    image, (cx, cy), radius, obj.color,
                    thickness, cv2.LINE_AA,
                )

            elif obj.shape == "square":
                cv2.rectangle(
                    image,
                    (cx - radius, cy - radius),
                    (cx + radius, cy + radius),
                    obj.color, thickness, cv2.LINE_AA,
                )

            elif obj.shape == "triangle":
                points = np.asarray(
                    self._triangle_points_for_size(obj, width, height),
                    dtype=np.int32,
                )

                if thickness == -1:
                    cv2.fillPoly(image, [points], obj.color, cv2.LINE_AA)
                else:
                    cv2.polylines(
                        image, [points], True, obj.color, 2, cv2.LINE_AA
                    )

            cv2.putText(
                image,
                str(obj.object_id),
                (cx + 5, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return image
