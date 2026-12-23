"""Run only in a disposable 1920x1080 Xvfb display."""

import json
import os
import random
import subprocess
import sys
import tempfile
import tkinter as tk
from time import perf_counter as now

from owl_local import Desktop, Owl, click_command, screen_point
from PIL import Image

SIZE = (1920, 1080)


class Recorded:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.proc = subprocess.Popen(
            ["./auv", "mcp", "serve"], stdin=-1, stdout=-1, text=True
        )
        self.seq = 0
        self.rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "flash", "version": "1"},
            },
        )
        self.rpc("notifications/initialized", {}, False)

    def rpc(self, method, params, reply=True):
        data = {"jsonrpc": "2.0", "method": method, "params": params}
        self.seq += 1
        if reply:
            data["id"] = self.seq
        print(json.dumps(data), file=self.proc.stdin, flush=True)
        if reply:
            return json.loads(self.proc.stdout.readline())["result"]

    def call(self, cmd, **inputs):
        r = self.rpc(
            "tools/call",
            {
                "name": "invoke",
                "arguments": {
                    "command_id": cmd,
                    "inputs": inputs,
                    "store_root": self.tmp.name,
                },
            },
        )
        if r.get("isError"):
            raise ValueError(str(r)[:600])
        return r["structuredContent"]

    def capture(self):
        with Image.open(
            self.call("display.capture")["artifacts"][0]["file_path"]
        ) as image:
            return image.convert("RGB")

    def click(self, x, y):
        self.call("input.clickPoint", x=str(x), y=str(y))

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=5)
        self.tmp.cleanup()


def run(arm, model):
    if arm not in ("recorded", "direct", "fast", "gpu"):
        raise ValueError(arm)
    os.environ.pop("BENCH_FAST", None)
    if arm in ("fast", "gpu"):
        os.environ["BENCH_FAST"] = "1"
    desktop = Recorded() if arm == "recorded" else Desktop("./direct", SIZE)
    try:
        bench(arm, model, desktop)
    finally:
        desktop.close()


def bench(arm, model, desktop):
    rng = random.Random(int(os.getenv("OWL_SEED", "123")))
    for i in range(-3, int(os.getenv("OWL_TRIALS", "30"))):
        x, y = 60 + 120 * rng.randrange(16), 60 + 120 * rng.randrange(9)
        canvas.delete("all")
        for cx in range(60, 1920, 120):
            for cy in range(60, 1080, 120):
                if (cx, cy) != (x, y):
                    canvas.create_oval(
                        cx - 24, cy - 24, cx + 24, cy + 24, fill="#526477", outline=""
                    )
        canvas.create_oval(x - 24, y - 24, x + 24, y + 24, fill="#29ef81", outline="")
        root.update()
        events.clear()
        t = now()
        frame = (
            desktop.read_rgba()
            if arm == "gpu"
            else desktop.capture().resize(model.size, Image.Resampling.BILINEAR)
        )
        t1 = now()
        pixels = (
            model.prepare_rgba(frame, SIZE) if arm == "gpu" else model.prepare(frame)
        )
        t2 = now()
        raw = model.predict(pixels)
        t3 = now()
        command = click_command(raw)
        if command:
            desktop.click(*screen_point(command, SIZE))
            root.update()
        end = now()
        hit = (
            len(events) == 1
            and (events[0][0] - x) ** 2 + (events[0][1] - y) ** 2 <= 24**2
        )
        print(
            json.dumps(
                {
                    "arm": arm,
                    "seed": int(os.getenv("OWL_SEED", "123")),
                    "size": model.size,
                    "i": i,
                    "target": [x, y],
                    "raw": raw,
                    "events": events,
                    "hit": hit,
                    "ms": [
                        round((b - a) * 1000, 2)
                        for a, b in [(t, t1), (t1, t2), (t2, t3), (t3, end), (t, end)]
                    ],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    if os.environ.get("OWL_TEST_DISPLAY") != "1":
        sys.exit("Use an isolated Xvfb display and set OWL_TEST_DISPLAY=1")
    root = tk.Tk()
    root.overrideredirect(True)
    canvas = tk.Canvas(
        root, width=1920, height=1080, bg="#172331", highlightthickness=0
    )
    canvas.pack()
    events = []
    canvas.bind("<ButtonPress-1>", lambda e: events.append((e.x, e.y)))
    root.update()
    model = Owl(
        "owl",
        "Click the center of the green circle.",
        tuple(map(int, sys.argv[1].split("x"))),
    )
    for arm in sys.argv[2:]:
        run(arm, model)
