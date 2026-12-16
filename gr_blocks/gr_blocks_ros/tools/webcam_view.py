"""Live view of the USB webcams, to aim them.

Each camera is named by its USB port (from /dev/v4l/by-path, e.g. "5.1"), which stays the same after a replug or a
reboot; /dev/videoN can change. Both webcams report the same id, so the port is the only stable name.

    python3 -m gr_blocks_ros.tools.webcam_view            # every webcam, side by side
    python3 -m gr_blocks_ros.tools.webcam_view --port 5.1 # one of them, full size

Keys: s = save a still of each camera to OUT_DIR, q or Esc = quit.
"""

import argparse
import glob
import os
import re
import time

import cv2
import numpy as np

BY_PATH = "/dev/v4l/by-path"
WIDTH, HEIGHT = 1280, 720  # the webcams' largest mode (MJPEG, 30 fps rated)
SHOW_WIDTH = 1600  # the window's width when several cameras are shown side by side
OUT_DIR = "/tmp/gr_blocks_logs/webcam"
REOPEN_S = 2.0  # no image for this long: the camera is opened again (a replug gives it a new /dev/videoN)
_PORT = re.compile(r"-usb-[0-9]+:([0-9.]+):[0-9.]+-video-index0$")


def list_cameras(by_path=BY_PATH):
    """{usb port: device path} for every capture device (index0; index1 is each camera's metadata node)."""
    found = {}
    for link in sorted(glob.glob(os.path.join(by_path, "*"))):
        m = _PORT.search(os.path.basename(link))  # "usbv2" links are duplicates of "usb" ones and do not match
        if m:
            found[m.group(1)] = link
    return found


def open_camera(device, width=WIDTH, height=HEIGHT):
    cap = cv2.VideoCapture(os.path.realpath(device), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # YUYV gives only 10 fps at 1280x720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def draw_aim(img, label):
    """The centre cross, thirds lines and the label (port, size, fps), drawn in place."""
    h, w = img.shape[:2]
    for k in (1, 2):
        cv2.line(img, (w * k // 3, 0), (w * k // 3, h), (90, 90, 90), 1)
        cv2.line(img, (0, h * k // 3), (w, h * k // 3), (90, 90, 90), 1)
    cv2.line(img, (w // 2 - 40, h // 2), (w // 2 + 40, h // 2), (0, 0, 255), 2)
    cv2.line(img, (w // 2, h // 2 - 40), (w // 2, h // 2 + 40), (0, 0, 255), 2)
    for color, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(img, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thick, cv2.LINE_AA)
    return img


def side_by_side(images, width=SHOW_WIDTH):
    """The images in a row, each scaled to the same height, the row scaled to `width`."""
    h = min(i.shape[0] for i in images)
    row = np.hstack([cv2.resize(i, (round(i.shape[1] * h / i.shape[0]), h)) for i in images])
    return cv2.resize(row, (width, round(row.shape[0] * width / row.shape[1])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", help="show only the camera on this USB port (e.g. 5.1)")
    args = ap.parse_args(argv)

    cams = list_cameras()
    if not cams:
        print(f"no webcam found in {BY_PATH}")
        return 1
    print("webcams: " + ", ".join(f"port {p} -> {os.path.realpath(d)}" for p, d in cams.items()))
    if args.port:
        if args.port not in cams:
            print(f"no webcam on port {args.port}")
            return 1
        cams = {args.port: cams[args.port]}

    caps = {p: open_camera(d) for p, d in cams.items()}
    frames = {p: 0 for p in caps}
    last = {}
    t0 = time.monotonic()
    good = {p: t0 for p in caps}  # the time of each camera's last image
    window = "webcams (s = save, q = quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            for p, cap in caps.items():
                ok, img = cap.read()
                now = time.monotonic()
                if ok:
                    frames[p] += 1
                    last[p] = img
                    good[p] = now
                elif now - good[p] > REOPEN_S:  # the by-path link follows the port to the new device
                    cap.release()
                    print(f"port {p}: no image for {REOPEN_S:.0f} s, opening it again ({os.path.realpath(cams[p])})")
                    caps[p] = open_camera(cams[p])
                    good[p] = now
            if not last:
                if time.monotonic() - t0 > 5:
                    print("no image from any webcam in 5 s")
                    return 1
                continue
            dt = max(time.monotonic() - t0, 1e-3)
            shown = []
            for p in caps:
                img = last.get(p)
                if img is None:  # e.g. not enough USB bandwidth for this camera (two webcams on one hub)
                    img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
                    draw_aim(img, f"port {p}: no image")
                elif time.monotonic() - good[p] > 0.5:
                    img = draw_aim(img.copy(), f"port {p}: NO NEW IMAGE (reconnecting)")
                else:
                    img = draw_aim(img.copy(), f"port {p}  {img.shape[1]}x{img.shape[0]}  {frames[p] / dt:.0f} fps")
                shown.append(img)
            cv2.imshow(window, shown[0] if len(shown) == 1 else side_by_side(shown))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                os.makedirs(OUT_DIR, exist_ok=True)
                stamp = time.strftime("%Y-%m-%d_%H%M%S")
                for p, img in last.items():
                    path = os.path.join(OUT_DIR, f"port{p}_{stamp}.png")
                    cv2.imwrite(path, img)
                    print(f"saved {path}")
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
