"""Ground one instruction in the current private X11 display. Dry run by default."""

import argparse
import tkinter as tk
from contextlib import closing

from owl_local import Desktop, Owl, click_command, screen_point
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", help="Describe the single target to click")
    parser.add_argument(
        "--apply", action="store_true", help="Click once if the frame has not changed"
    )
    parser.add_argument("--model", default="owl")
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    size = (root.winfo_screenwidth(), root.winfo_screenheight())
    root.destroy()
    if size != (1920, 1080):
        raise SystemExit("Use an isolated 1920x1080 display")
    model = Owl(args.model, args.instruction, (768, 448))
    model.prepare(Image.new("RGB", model.size))
    with closing(Desktop("./direct", size)) as desktop:
        frame = desktop.read_rgba()
        command = click_command(model.predict(model.prepare_rgba(frame, size)))
        if not command:
            raise SystemExit("Model did not emit a valid coordinate")
        point = screen_point(command, size)
        print(command, point)
        if args.apply:
            if desktop.read_rgba() != frame:
                raise SystemExit("Frame changed, skipping click")
            desktop.click(*point)


if __name__ == "__main__":
    main()
