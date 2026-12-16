"""The letters on the cubes, read by the Kinect from the cubes' side faces (read-only on the camera, no arm moves):

    python3 -m gr_blocks_ros.tools.kinect_letters [--enroll] [--frames DEPTH.npy RGB.png]

Each cube carries one letter on all its faces (2026-12-15: G, U, Y, W). The stacks come from
gr_blocks_ros.tools.kinect_calibrate.find_stacks (position, turn, number of cubes); for every cube of every stack:
  1. its side faces that face the camera (MIN_FACING or more), straightened from the colour image into FACE_PX squares
     (the face's 3D corners projected with the camera's intrinsics and distortion: a homography). The top faces are
     not used: from the Kinect's low view they are squashed and blurred,
  2. the letter's pixels: the letters are the low-saturation (grey-white) strokes on the saturated blue, inside
     MARGIN of the face's border; a FEATURE_PX image, zero mean, unit length,
  3. compared with the templates of each letter in its 4 turns (a cube may sit any way round): the best correlation,
  4. the faces of a cube add their scores; the letter with the largest sum wins; "?" when the sum is below MIN_SCORE
     per face or the runner-up is within MIN_MARGIN.
Only enrolled letters can be told apart: a letter not enrolled reads "?" only if it looks unlike all of them (a drawn
X scores 0.62 as Y); keep other lettered things off the table.
--enroll: you type the letter of each cube seen (Enter = skip it); its faces are added to the templates
(calibration/letters/templates.npz) and nothing is read. Enrol each letter once or twice, the cubes turned differently.
Without --enroll: prints each stack's letters bottom to top and saves an overlay with them under OUT_DIR.
--frames: saved images (kinect_calibrate's depth_*.npy, rgb_*.png) in place of the camera.
"""
import argparse
import math
import os
import time

import numpy as np

FACE_PX = 64  # a straightened face
FEATURE_PX = 24  # the letter image compared with the templates
SHIFT_PX = 3  # the faces are compared at every shift up to this (a face cut a few pixels off: 2026-12-15, a stack whose
# outline came out 33 x 61 mm read "? ?"); the features are FEATURE_PX + 2 * SHIFT_PX wide, the templates' middle is used
MARGIN = 0.12  # of the face's side: the border left out (the cube's edges, the next face)
MIN_FACING = 0.30  # cos of the angle between a face's normal and the line of sight: more slanted faces are not read
ENROLL_FACING = 0.5  # only faces turned at least this well (cos) become templates
MIN_SCORE = 0.55  # mean correlation per face of the winning letter (an X, not enrolled, scored 0.48 as W)
MIN_MARGIN = 0.08  # per face: the winner must beat the runner-up by this
TEMPLATES = "templates.npz"  # in calibration/letters/
OUT_DIR = "/tmp/gr_blocks_logs/kinect"


def templates_path():
    from gr_blocks_ros import config
    return os.path.join(config.calibration_dir(), "letters", TEMPLATES)


def load_templates(path=None):
    """{letter: [FEATURE_PX x FEATURE_PX feature, ...]} ({} if there are none)."""
    path = path or templates_path()
    if not os.path.exists(path):
        return {}
    data = np.load(path)
    return {k: list(data[k]) for k in data.files}


def save_templates(templates, path=None):
    path = path or templates_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{k: np.stack(v) for k, v in templates.items() if v})
    return path


def visible_faces(stack, n, rgb, K, D, cube):
    """[(level, face image FACE_PX x FACE_PX BGR, facing cos)] of the stack's side faces turned toward the camera
    (camera frame; level 0 = the bottom cube)."""
    import cv2
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    e = np.asarray(stack["edge"], float)
    e = e - (e @ n) * n
    e /= np.linalg.norm(e)
    h = cube / 2
    square = np.float32([[0, 0], [FACE_PX - 1, 0], [FACE_PX - 1, FACE_PX - 1], [0, FACE_PX - 1]])
    out = []
    for level in range(stack["count"]):
        centre = np.asarray(stack["foot"], float) + (level + 0.5) * cube * n
        for m in (e, -e, np.cross(n, e), -np.cross(n, e)):
            fc = centre + m * h
            facing = float(m @ -fc / np.linalg.norm(fc))  # the camera is at the origin
            if facing < MIN_FACING:
                continue
            a = np.cross(n, m)  # along the face, horizontal; n: up
            corners = np.array([fc - a * h + n * h, fc + a * h + n * h, fc + a * h - n * h, fc - a * h - n * h])
            px, _ = cv2.projectPoints(corners, np.zeros(3), np.zeros(3), Km, np.asarray(D, float))
            H = cv2.getPerspectiveTransform(px.reshape(4, 2).astype(np.float32), square)
            out.append((level, cv2.warpPerspective(rgb, H, (FACE_PX, FACE_PX)), facing))
    return out


def letter_feature(face):
    """(FEATURE_PX + 2 SHIFT_PX) square: the letter's strokes (low saturation) inside the margin, float32."""
    import cv2
    m = int(round(MARGIN * FACE_PX))
    sat = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)[m:FACE_PX - m, m:FACE_PX - m, 1].astype(np.float32)
    size = FEATURE_PX + 2 * SHIFT_PX
    return cv2.resize(255.0 - sat, (size, size), interpolation=cv2.INTER_AREA)


def letter_scores(feature, templates):
    """{letter: the best normalised correlation of `feature` with its templates' middles, in 4 turns, at every shift up
    to SHIFT_PX}."""
    import cv2
    turns = [np.ascontiguousarray(np.rot90(feature, k)) for k in range(4)]
    mid = slice(SHIFT_PX, SHIFT_PX + FEATURE_PX)
    return {letter: max(float(cv2.matchTemplate(t, np.ascontiguousarray(s[mid, mid]), cv2.TM_CCOEFF_NORMED).max())
                        for s in samples for t in turns) for letter, samples in templates.items()}


def read_cube(features, templates, facing=None):
    """(letter or "?", {letter: the faces' mean score}) from one cube's face features; each face weighted by facing^2
    (its cos toward the camera: a face seen almost edge-on is a smear, and with equal weights it held a clear G at
    0.73 against U 0.67, 2026-12-15)."""
    if not features or not templates:
        return "?", {}
    w = np.ones(len(features)) if facing is None else np.asarray(facing, float) ** 2
    w = w / w.sum()
    total = {}
    for f, wf in zip(features, w):
        for letter, score in letter_scores(f, templates).items():
            total[letter] = total.get(letter, 0.0) + wf * score
    ranked = sorted(total.items(), key=lambda kv: -kv[1])
    best, score = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else -1.0
    ok = score >= MIN_SCORE and score - runner >= MIN_MARGIN
    return (best if ok else "?"), {k: round(v, 3) for k, v in total.items()}


def stacks_with_faces(depth, rgb, K, D):
    """The stacks (kinect_calibrate.find_stacks, camera frame) and, per stack, {level: [(face feature, facing cos)]};
    and the plane."""
    from gr_blocks_ros.tools import kinect_calibrate as kc
    rays = kc.pixel_rays(K, D, depth.shape)
    P = kc.depth_points(depth, rays)
    n, d = kc.fit_plane(P, (depth > 0) & (depth < kc.MAX_RANGE_M))
    stacks = kc.find_stacks(P, depth > 0, n, d, rgb, rays)
    faces = []
    for st in stacks:
        per_level = {}
        for level, img, facing in visible_faces(st, n, rgb, K, D, kc.CUBE_M):
            per_level.setdefault(level, []).append((letter_feature(img), facing))
        faces.append(per_level)
    return stacks, faces, (n, d)


def read_letters(depth, rgb, K, D, templates):
    """[(stack, [letter per level, bottom first], [scores per level])]."""
    stacks, faces, _ = stacks_with_faces(depth, rgb, K, D)
    out = []
    for st, per_level in zip(stacks, faces):
        reads = [read_cube([f for f, _ in per_level.get(level, [])], templates,
                           [c for _, c in per_level.get(level, [])]) for level in range(st["count"])]
        out.append((st, [r[0] for r in reads], [r[1] for r in reads]))
    return out


def main():
    import cv2
    from gr_blocks_ros.experiments.experiment_base import read_line
    from gr_blocks_ros.tools import kinect_calibrate as kc
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--enroll", action="store_true", help="type each cube's letter: its faces become templates")
    parser.add_argument("--frames", nargs=2, metavar=("DEPTH_NPY", "RGB_PNG"), help="saved images in place of the camera")
    args = parser.parse_args()
    if args.frames:
        depth, rgb, K, D = np.load(args.frames[0]).astype(float) / 1000.0, cv2.imread(args.frames[1]), kc.DEFAULT_K, kc.DEFAULT_D
    else:
        print(f"[camera] reading {kc.FRAMES} depth images from {kc.NAMESPACE} ...")
        depth, rgb, K, D, _ = kc.read_frames()
    templates = load_templates()
    if args.enroll:
        stacks, faces, _ = stacks_with_faces(depth, rgb, K, D)
        added = 0
        for i, (st, per_level) in enumerate(zip(stacks, faces)):
            for level in range(st["count"]):
                where = f"stack {i + 1} at pixel ({st['pixel'][0]:.0f}, {st['pixel'][1]:.0f}), " + (
                    "the cube" if st["count"] == 1 else f"cube {level + 1} of {st['count']} from the bottom")
                good = [f for f, c in per_level.get(level, []) if c >= ENROLL_FACING]
                if not good:
                    print(f"{where}: no face turned well enough to the camera")
                    continue
                line = read_line(f"{where} ({len(good)} faces): its letter (Enter = skip)> ")
                letter = (line or "").strip().upper()
                if letter:
                    templates.setdefault(letter, []).extend(good)
                    added += len(good)
        if added:
            print(f"{added} faces added; templates now: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(templates.items()))
                  + f" -> {save_templates(templates)}")
        else:
            print("nothing added")
        return
    if not templates:
        print(f"no letter templates ({templates_path()}): run with --enroll first")
        return
    view = rgb.copy()
    for i, (st, letters, scores) in enumerate(read_letters(depth, rgb, K, D, templates)):
        print(f"stack {i + 1} at pixel ({st['pixel'][0]:.0f}, {st['pixel'][1]:.0f}): {' '.join(letters)} "
              f"(bottom to top)  scores {scores}")
        u, v = (int(round(c)) for c in st["pixel"])
        cv2.putText(view, "".join(letters), (u - 10, v - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"letters_{time.strftime('%Y-%m-%d_%H%M%S')}.png")
    cv2.imwrite(path, view)
    print(f"[overlay] {path}")


if __name__ == "__main__":
    main()
