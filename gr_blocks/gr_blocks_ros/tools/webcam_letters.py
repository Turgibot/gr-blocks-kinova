"""The letters on the cubes, read by the webcam (any colours; no arm moves, no ROS):

    python3 -m gr_blocks_ros.tools.webcam_letters [--enroll] [--image PATH]

The stacks come from tools/webcam_cubes (place, turn, count: the fitted box). For every cube of every stack:
  1. its faces seen from the camera: the side faces turned toward it (MIN_FACING or more) and the top cube's top face,
     straightened into FACE_PX squares (the box's corners projected with the lens: a homography; the side faces upright,
     as seen from outside),
  2. the letter's pixels, whatever the colours: inside MARGIN of the face's border, each pixel's colour distance
     (CIELAB) from the face's own colour (its median: the face is mostly background), so a blue letter on a pale face
     and a white letter on a dark face both come out bright,
  3. compared with the templates (tools/kinect_letters.letter_scores: each letter in its 4 turns, small shifts),
  4. the faces of a cube add their scores weighted by facing^2 (kinect_letters.read_cube); "?" when the winner is
     weak or close to the runner-up.
--enroll: the straightened faces are shown (labelled); type each face's letter (Enter = skip it; faces turned
ENROLL_FACING or better are asked; a cube may carry different letters on its faces), added to
calibration/letters/webcam_templates.npz (not the Kinect's: the features differ). Enrol each letter once or twice, the
cube turned differently. Without --enroll: each stack's letters bottom to top, an overlay and the straightened faces
saved under OUT_DIR.
"""
import argparse
import math
import os
import time

import cv2
import numpy as np

from gr_blocks_ros.tools import kinect_letters as kl
from gr_blocks_ros.tools import webcam_cubes as wcu

FACE_PX = 64
MARGIN = 0.14  # of the face's side, left out (the cube's frame, the fitted outline's error)
MIN_FACING = 0.35  # cos of the angle between a face's normal and the line to the camera (2026-12-16: at 0.28 a
#                   side face is a smear; the top faces are seen at 0.42-0.44, the front faces at 0.83-0.86)
ENROLL_FACING = 0.40
TEMPLATES = "webcam_templates.npz"  # in calibration/letters/
OUT_DIR = "/tmp/gr_blocks_logs/webcam"


def templates_path():
    from gr_blocks_ros import config
    return os.path.join(config.calibration_dir(), "letters", TEMPLATES)


def face_corners(stack, level, normal, cube=wcu.CUBE_M):
    """The 4 corners (base_link) of one face, in the order top-left, top-right, bottom-right, bottom-left as seen from
    outside. normal: a unit vector, (0, 0, 1) for the top face or a side's outward direction."""
    x, y = stack["xy"]
    z = stack["foot"][2]
    h = cube / 2
    centre = np.array([x, y, z + (level + 0.5) * cube])
    m = np.asarray(normal, float)
    fc = centre + m * h
    if abs(m[2]) > 0.5:  # the top face: "up" in the image is one side's direction
        up = np.array([math.cos(stack["yaw"]), math.sin(stack["yaw"]), 0.0])
    else:
        up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, m)  # the viewer looks along -m: right = (-m) x up = up x m
    return np.array([fc + (-right + up) * h, fc + (right + up) * h, fc + (right - up) * h, fc + (-right - up) * h])


def visible_faces(stack, cam, bgr, face_px=FACE_PX):
    """{level: [(face image face_px square BGR, facing cos, "top"/"side")]} (module doc, 1)."""
    eye = cam.T[:3, 3]
    c, s = math.cos(stack["yaw"]), math.sin(stack["yaw"])
    sides = [np.array(v) for v in ((c, s, 0.0), (-c, -s, 0.0), (-s, c, 0.0), (s, -c, 0.0))]
    square = np.float32([[0, 0], [face_px - 1, 0], [face_px - 1, face_px - 1], [0, face_px - 1]])
    out = {}
    for level in range(stack["count"]):
        normals = sides + ([np.array([0.0, 0.0, 1.0])] if level == stack["count"] - 1 else [])
        for m in normals:
            corners = face_corners(stack, level, m)
            to_eye = eye - corners.mean(axis=0)
            facing = float(m @ to_eye / np.linalg.norm(to_eye))
            if facing < MIN_FACING:
                continue
            px = cam.project(corners).astype(np.float32)
            H = cv2.getPerspectiveTransform(px, square)
            face = cv2.warpPerspective(bgr, H, (face_px, face_px), flags=cv2.INTER_LINEAR)
            out.setdefault(level, []).append((face, facing, "top" if m[2] > 0.5 else "side"))
    return out


def letter_feature(face):
    """(kl.FEATURE_PX + 2 kl.SHIFT_PX) square float32 (module doc, 2)."""
    n = face.shape[0]
    m = int(round(MARGIN * n))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)[m:n - m, m:n - m].astype(np.float32)
    ref = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - ref, axis=2)
    size = kl.FEATURE_PX + 2 * kl.SHIFT_PX
    return cv2.resize(dist, (size, size), interpolation=cv2.INTER_AREA)


def read_stacks(bgr, cam, templates):
    """[(stack (webcam_cubes), [letter per level, bottom first], [scores per level], faces {level: [...]})], rejected."""
    stacks, rejected = wcu.find_stacks(bgr, cam)
    out = []
    for st in stacks:
        faces = visible_faces(st, cam, bgr)
        reads = [kl.read_cube([letter_feature(f) for f, _, _ in faces.get(level, [])], templates,
                              [w for _, w, _ in faces.get(level, [])]) for level in range(st["count"])]
        out.append((st, [r[0] for r in reads], [r[1] for r in reads], faces))
    return out, rejected


def look(bgr, cam, templates):
    """The stacks as stack_word uses them: [{"xy", "yaw", "letters", "top", "count"}] (base_link), and the rejected
    blobs."""
    read, rejected = read_stacks(bgr, cam, templates)
    return [{"xy": st["xy"], "yaw": st["yaw"], "letters": letters, "top": st["top"], "count": st["count"]}
            for st, letters, _, _ in read], rejected


def face_mosaic(read):
    """One image of every straightened face (a row per stack, levels bottom first), labelled, for checking by eye."""
    rows = []
    for i, (st, letters, _, faces) in enumerate(read):
        tiles = []
        for level in range(st["count"]):
            for face, facing, kind in faces.get(level, []):
                t = cv2.resize(face, (128, 128), interpolation=cv2.INTER_NEAREST)
                cv2.putText(t, f"{i + 1}.{level} {letters[level]} {kind[0]} {facing:.2f}", (3, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
                tiles.append(t)
        if tiles:
            rows.append(np.hstack(tiles))
    if not rows:
        return None
    w = max(r.shape[1] for r in rows)
    return np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])


def main(argv=None):
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools.kinect_calibrate import show_image
    from gr_blocks_ros.tools.table_calibrate import corner_difference
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--enroll", action="store_true", help="type each cube's letter: its faces become templates")
    ap.add_argument("--image", help="a saved image in place of the camera")
    args = ap.parse_args(argv)
    try:
        cam = wcu.Camera.newest()
    except RuntimeError as error:
        print(error)
        return None
    if args.image:
        bgr = cv2.imread(args.image)
    else:
        from gr_blocks_ros.tools import webcam_view as wv
        from gr_blocks_ros.tools.webcam_calibrate import grab_median
        cams = wv.list_cameras()
        if cam.port not in cams:
            print(f"no webcam on port {cam.port}")
            return None
        bgr = grab_median(cams[cam.port], frames=wcu.FRAMES)
    path = templates_path()
    templates = kl.load_templates(path)
    read, rejected = read_stacks(bgr, cam, templates)
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    mosaic = face_mosaic(read)
    if mosaic is not None:
        cv2.imwrite(os.path.join(OUT_DIR, f"faces_{stamp}.png"), mosaic)

    if args.enroll:
        if mosaic is not None:
            show_image(os.path.join(OUT_DIR, f"faces_{stamp}.png"))
        print("the faces image shows every face, labelled STACK.LEVEL (level 0 = the bottom cube) and s/t (side, top);")
        print("type each face's letter as you see it on the cube (a cube may carry other letters on other faces)")
        added = 0
        for i, (st, _, _, faces) in enumerate(read):
            along, across = corner_difference(st["xy"], cam.corner, cam.yaw)
            for level in range(st["count"]):
                for face, facing, kind in faces.get(level, []):
                    if facing < ENROLL_FACING:
                        continue
                    ans = read_line(f"face {i + 1}.{level} {kind[0]} (stack {i + 1} at {along * 1000:.0f} mm along, "
                                    f"{across * 1000:.0f} mm across, cube {level + 1} from the bottom, its {kind}): "
                                    "letter (Enter = skip)? ").strip().upper()
                    if len(ans) == 1 and ans.isalpha():
                        templates.setdefault(ans, []).append(letter_feature(face))
                        added += 1
        if added:
            print(f"added {added} face(s); templates now: " +
                  ", ".join(f"{k} {len(v)}" for k, v in sorted(templates.items())))
            print(f"wrote {kl.save_templates(templates, path)}")
        else:
            print("nothing added")
        return templates

    if not templates:
        print("no templates yet: run with --enroll first")
    for i, (st, letters, scores, _) in enumerate(read):
        along, across = corner_difference(st["xy"], cam.corner, cam.yaw)
        detail = "; ".join(" ".join(f"{k} {v:.2f}" for k, v in sorted(s.items(), key=lambda kv: -kv[1])[:2])
                           for s in scores)
        print(f"  {i + 1}: {' '.join(letters)} (bottom to top) at {along * 1000:.0f} mm along, "
              f"{across * 1000:.0f} mm across  [{detail}]")
    for (x, y, w, h), score in rejected:
        print(f"  ? at pixel ({x + w // 2}, {y + h // 2}): no stack fits (best {score:.2f})")
    img = wcu.draw_stacks(bgr, cam, [st for st, _, _, _ in read], rejected)
    for st, letters, _, _ in read:
        top = np.round(cam.project([st["top"]])[0]).astype(int)
        text = " ".join(letters)
        for color, thick in (((0, 0, 0), 5), ((0, 255, 255), 2)):
            cv2.putText(img, text, (top[0] - 20, top[1] - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thick, cv2.LINE_AA)
    overlay = os.path.join(OUT_DIR, f"letters_{stamp}.png")
    cv2.imwrite(overlay, img)
    print(f"overlay: {overlay}")
    show_image(overlay)
    return read


if __name__ == "__main__":
    main()
