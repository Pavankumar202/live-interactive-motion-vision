"""Focused tests for pinch-drag bounds and selection sync."""

import unittest

from canvas_app.canvas.engine import CanvasEngine
from canvas_app.demo_cursor import (
    clamp_drag_coordinates,
    select_canvas_object,
)


class PinchDragBoundaryTests(unittest.TestCase):
    def test_final_drag_coordinates_are_clamped_to_unit_interval(self):
        self.assertEqual(clamp_drag_coordinates(1.4, -0.2), (1.0, 0.0))
        self.assertEqual(clamp_drag_coordinates(-0.01, 1.01), (0.0, 1.0))
        self.assertEqual(clamp_drag_coordinates(0.0, 1.0), (0.0, 1.0))
        self.assertEqual(clamp_drag_coordinates(0.35, 0.8), (0.35, 0.8))

    def test_clamped_pinch_offset_move_does_not_raise(self):
        engine = CanvasEngine()
        object_id = engine.create("circle", 0.9, 0.1)
        engine.begin_drag(object_id)

        # Object sits above-left of the cursor, so the drag point leaves the canvas.
        cursor_x, cursor_y = 0.7, 0.4
        pinch_offset_x = 0.9 - cursor_x
        pinch_offset_y = 0.1 - cursor_y
        drag_x, drag_y = clamp_drag_coordinates(
            cursor_x + pinch_offset_x + 0.5,
            cursor_y + pinch_offset_y - 0.5,
        )

        self.assertTrue(engine.move(object_id, drag_x, drag_y))
        moved = engine.objects[0]
        self.assertEqual((moved.x, moved.y), (1.0, 0.0))

    def test_unclamped_drag_coordinates_crash_move(self):
        engine = CanvasEngine()
        object_id = engine.create("circle", 0.9, 0.1)

        with self.assertRaises(ValueError):
            engine.move(object_id, 1.4, -0.4)


class SelectionSyncTests(unittest.TestCase):
    def test_hit_keeps_local_id_equal_to_engine(self):
        engine = CanvasEngine()
        first = engine.create("circle", 0.2, 0.2)
        second = engine.create("square", 0.8, 0.8)
        local_selected_id = first

        local_selected_id = select_canvas_object(engine, 0.8, 0.8)

        self.assertEqual(local_selected_id, second)
        self.assertEqual(local_selected_id, engine.selected_id)

    def test_miss_clears_stale_local_id_to_match_engine(self):
        engine = CanvasEngine()
        local_selected_id = engine.create("circle", 0.2, 0.2)

        local_selected_id = select_canvas_object(engine, 0.95, 0.95)

        self.assertIsNone(engine.selected_id)
        self.assertEqual(local_selected_id, engine.selected_id)

    def test_topmost_object_is_the_synced_selection(self):
        engine = CanvasEngine()
        engine.create("circle", 0.5, 0.5)
        top = engine.create("triangle", 0.5, 0.5)
        local_selected_id = None

        local_selected_id = select_canvas_object(engine, 0.5, 0.5)

        self.assertEqual(local_selected_id, top)
        self.assertEqual(local_selected_id, engine.selected_id)


class CoordinateHandlingTests(unittest.TestCase):
    def test_mouse_drag_coordinates_are_clamped_before_move(self):
        engine = CanvasEngine()
        object_id = engine.create("square", 0.5, 0.5)

        nx, ny = clamp_drag_coordinates(1.2, -0.3)

        self.assertEqual((nx, ny), (1.0, 0.0))
        self.assertTrue(engine.move(object_id, nx, ny))
        self.assertEqual((engine.objects[0].x, engine.objects[0].y), (1.0, 0.0))

    def test_peace_create_clamps_cursor_before_create(self):
        engine = CanvasEngine()
        create_x, create_y = clamp_drag_coordinates(1.5, -0.2)

        object_id = engine.create("circle", create_x, create_y)

        created = engine.objects[0]
        self.assertEqual(object_id, created.object_id)
        self.assertEqual((created.x, created.y), (1.0, 0.0))
        self.assertEqual(engine.selected_id, object_id)

    def test_unclamped_peace_cursor_raises_on_create(self):
        engine = CanvasEngine()

        with self.assertRaises(ValueError):
            engine.create("circle", 1.5, -0.2)

    def test_selection_points_are_clamped_for_mouse_pinch_and_loop(self):
        cases = (
            ("mouse", -0.25, 1.4, 0.0, 1.0),
            ("pinch", 1.3, -0.1, 1.0, 0.0),
            ("loop", -0.05, 1.02, 0.0, 1.0),
        )

        for _source, raw_x, raw_y, expected_x, expected_y in cases:
            engine = CanvasEngine()
            object_id = engine.create("circle", expected_x, expected_y)
            engine.selected_id = None

            x, y = clamp_drag_coordinates(raw_x, raw_y)
            self.assertEqual((x, y), (expected_x, expected_y))
            self.assertGreaterEqual(x, 0.0)
            self.assertLessEqual(x, 1.0)
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(y, 1.0)

            local_selected_id = select_canvas_object(engine, x, y)

            self.assertEqual(local_selected_id, object_id)
            self.assertEqual(local_selected_id, engine.selected_id)

    def test_select_canvas_object_clamps_out_of_range_input(self):
        engine = CanvasEngine()
        object_id = engine.create("square", 1.0, 0.0)

        local_selected_id = select_canvas_object(engine, 1.4, -0.25)

        self.assertEqual(local_selected_id, object_id)
        self.assertEqual(local_selected_id, engine.selected_id)


if __name__ == "__main__":
    unittest.main()
