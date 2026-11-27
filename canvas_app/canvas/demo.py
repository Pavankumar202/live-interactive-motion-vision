"""Mouse-based visual test for the digital canvas engine."""
import cv2

from canvas_app.canvas.engine import CanvasEngine


def main():
    canvas = CanvasEngine(640, 480)

    shape = "circle"
    color_names = list(canvas.COLORS)
    color_index = 0
    selected_id = None
    dragging = False

    window = "Phase 2 - Canvas Demo"

    def mouse_callback(event, x, y, flags, userdata):
        nonlocal selected_id, dragging

        nx = min(max(x / canvas.width, 0.0), 1.0)
        ny = min(max(y / canvas.height, 0.0), 1.0)

        if event == cv2.EVENT_LBUTTONDOWN:
            canvas.end_drag()
            selected_id = canvas.create(
                shape,
                nx,
                ny,
                color=canvas.COLORS[color_names[color_index]],
            )

        elif event == cv2.EVENT_RBUTTONDOWN:
            canvas.end_drag()
            selected_id = canvas.select_at(nx, ny)
            dragging = selected_id is not None

            if dragging:
                canvas.begin_drag(selected_id)

        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            canvas.move(selected_id, nx, ny)

        elif event == cv2.EVENT_RBUTTONUP:
            canvas.end_drag()
            dragging = False

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    print("\nCanvas controls:")
    print("Left-click : Create selected shape")
    print("Right-click and drag : Select and move")
    print("1 / 2 / 3 : Circle / Square / Triangle")
    print("C : Cycle through colors")
    print("Delete or Backspace : Delete selected object")
    print("U : Undo")
    print("X : Clear canvas")
    print("Q : Quit\n")

    while True:
        image = canvas.render()

        cv2.putText(
            image,
            f"Shape: {shape} | Color: {color_names[color_index]}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"Objects: {len(canvas.objects)} | Selected: {selected_id}",
            (12, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(window, image)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            canvas.end_drag()
            break

        elif key == ord("1"):
            shape = "circle"

        elif key == ord("2"):
            shape = "square"

        elif key == ord("3"):
            shape = "triangle"

        elif key == ord("c"):
            color_index = (color_index + 1) % len(color_names)

        elif key == ord("u"):
            canvas.end_drag()
            canvas.undo()
            selected_id = canvas.selected_id

        elif key == ord("x"):
            canvas.end_drag()
            canvas.clear()
            selected_id = None

        elif key in (8, 127):
            canvas.end_drag()
            canvas.delete(selected_id)
            selected_id = None

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
