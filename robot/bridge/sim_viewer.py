"""Live window for sim_rollout.py --show: reads frames from stdin and shows them.

Started by sim_rollout.py as its own process, so the window lives on this process's main thread whatever thread the
sim renders on. Protocol on stdin: a 12-byte header (height, width, channels as little-endian uint32), then one raw
BGR uint8 frame of that size after another. Closing the window (or pressing q / Esc) stops the viewer; the sim keeps
running and just stops sending.
"""

from __future__ import annotations

import struct
import sys

import cv2
import numpy as np


def main() -> None:
    src = sys.stdin.buffer
    head = src.read(12)
    if len(head) < 12:
        return
    h, w, c = struct.unpack("<3I", head)
    size = h * w * c
    title = "sim rollout (left: policy's camera, right: overview)"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, w, h)
    while True:
        buf = src.read(size)
        if len(buf) < size:
            break
        cv2.imshow(title, np.frombuffer(buf, np.uint8).reshape(h, w, c))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        try:
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
