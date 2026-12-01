"""The images on the cubes' faces in the sim (one per face that shows something). No ROS; needs PIL (python3-pil).

A face with text in the default colour on a cube of the default colour uses the packaged worlds/textures/<text>.png when
there is one (the wooden letter cubes); any other text is drawn here in the same style: a darker band and frame around
the face, the text centred. An image face uses its file (relative to the experiment folder).
"""
import os

from PIL import Image, ImageColor, ImageDraw, ImageFont

from gr_blocks_ros.cubes.cube import DEFAULT_COLOR, DEFAULT_TEXT_COLOR

SIZE_PX = 256
BAND_PX, FRAME_PX = 14, 6  # the band around the face, then the frame line inside it (as worlds/textures/*.png)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def rgb(color):
    """(r, g, b) 0..255 of a colour name or "#rrggbb"; raises ValueError for an unknown one."""
    return ImageColor.getrgb(color)[:3]


def _darker(color, f):
    return tuple(int(c * f) for c in rgb(color))


def draw_text_face(text, color, cube_color, path):
    """Draw `text` (in `color`) on a face of a `cube_color` cube; write the PNG to `path`."""
    im = Image.new("RGB", (SIZE_PX, SIZE_PX), _darker(cube_color, 0.89))
    d = ImageDraw.Draw(im)
    d.rectangle([BAND_PX, BAND_PX, SIZE_PX - 1 - BAND_PX, SIZE_PX - 1 - BAND_PX], fill=_darker(cube_color, 0.62))
    inner = BAND_PX + FRAME_PX
    d.rectangle([inner, inner, SIZE_PX - 1 - inner, SIZE_PX - 1 - inner], fill=rgb(cube_color))
    if text:
        box = SIZE_PX - 2 * inner - 24  # the text fits in this square
        size = 200
        font = ImageFont.truetype(FONT, size)
        while size > 8:
            font = ImageFont.truetype(FONT, size)
            left, top, right, bottom = d.textbbox((0, 0), text, font=font)
            if right - left <= box and bottom - top <= box:
                break
            size -= 4
        left, top, right, bottom = d.textbbox((0, 0), text, font=font)
        d.text(((SIZE_PX - (right - left)) / 2 - left, (SIZE_PX - (bottom - top)) / 2 - top), text, font=font, fill=rgb(color))
    im.save(path)
    return path


def face_textures(cubes, out_dir, packaged_dir=None, experiment_dir=None):
    """{cube id: {face: image path}} for every face that shows something; text faces are drawn into `out_dir` (made if
    missing). Raises ValueError for an image that does not exist or an unknown colour."""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for cube in cubes.values():
        rgb(cube.color)
        paths = {}
        for name, face in cube.faces.items():
            if face.image:
                path = face.image if os.path.isabs(face.image) else os.path.join(experiment_dir or ".", face.image)
                if not os.path.isfile(path):
                    raise ValueError(f"cube {cube.id} face {name}: no image {path}")
                paths[name] = os.path.abspath(path)
            elif face.text:
                packaged = os.path.join(packaged_dir, f"{face.text}.png") if packaged_dir else None
                if (packaged and os.path.isfile(packaged) and face.color == DEFAULT_TEXT_COLOR
                        and cube.color == DEFAULT_COLOR):
                    paths[name] = packaged
                else:
                    paths[name] = draw_text_face(face.text, face.color, cube.color,
                                                 os.path.join(out_dir, f"{cube.id}_{name.replace('+', 'p').replace('-', 'm')}.png"))
        out[cube.id] = paths
    return out
