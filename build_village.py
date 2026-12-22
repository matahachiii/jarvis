"""
build_village.py - turn the raw art into the small game files of the village (Phase 6).

Input:   assets/village/raw/       originals from ChatGPT, never changed
Output:  assets/village/sprites/   the sprites as normal images, to look at
         village/sprites.js        the same sprites, for village/index.html

What it does:
1. scene.png          the square + a night sky on top + a row of dark trees on the horizon
2. <building>.png     cropped to the visible part and scaled to its size in the village
3. <building>_glow.png, scene_glow.png   only the bright neon pixels, so the page can let them pulse
4. <character>_walk.png   a 4x4 walk sheet (rows: down, left, right, up), cells of 96x96 with the feet on row 87.
   Real art (raw/characters/<name>_walk.png): every cell is cut out, put on the same feet line and scaled to the
   height of that character in the village. No real sheet yet -> a simple placeholder figure is drawn instead.
   <character>_work.png  a 2x2 work sheet (4 frames of the character at its desk), the same cells of 96x96: every
   figure stands on the same floor as its furniture, so the whole cell (hair or hat to feet) gets the character's
   height and the work pose is exactly as big as the walking figure. A sheet need not be square (market 1264x1244).
   No work sheet -> none in the bundle; the page then shows the standing walk cell while the agent works.

5. village/sprites.js  all sprites packed as text in one file. The page loads this one, because a
   browser may refuse image files from another folder when you open a page by double click.

Run:     python build_village.py      (needs: numpy, Pillow)
"""
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path("assets/village/raw")
OUT = Path("assets/village/sprites")
BUNDLE = Path("village/sprites.js")

# --- settings ---------------------------------------------------------------------------------
SKY = 250                                   # extra strip above the square, in pixels
NAVY = (10, 14, 38)
GRASS = (0, 82, 104)
CHROMA = (255, 0, 255)                      # background colour when ChatGPT could not do transparency
SCALE = {"town_hall": 0.40, "library": 0.30, "market": 0.345, "post_office": 0.36}
GLOW_HUE = {"town_hall": (165, 200), "library": (255, 290), "market": (135, 165), "post_office": (8, 45)}
CELL = 32                                   # one cell of a placeholder sheet, in art pixels
OUT_CELL, FEET = 96, 87                     # one cell of the finished sheet, and the row the feet stand on
HEIGHT = {"jarvis": 84, "market": 84, "research": 84, "mail": 59}   # in the village, like the cast line-up


# --- helpers ----------------------------------------------------------------------------------
def load_cutout(path):
    """Open a raw image as RGBA with a clean edge: faint haze becomes fully transparent."""
    pixels = np.array(Image.open(path).convert("RGBA"))
    distance = np.abs(pixels[..., :3].astype(int) - CHROMA).sum(axis=2)
    pixels[distance < 120, 3] = 0
    pixels[pixels[..., 3] < 128] = 0
    return pixels


def crop_visible(pixels):
    ys, xs = np.where(pixels[..., 3] > 0)
    return Image.fromarray(pixels[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def glow_mask(image, hue_low, hue_high, min_saturation=0.35, min_value=0.80):
    """Keep only the bright pixels with a hue (degrees) between the two limits."""
    pixels = np.array(image.convert("RGBA"))
    hsv = np.array(Image.fromarray(pixels[..., :3]).convert("HSV")).astype(float)
    hue, saturation, value = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    keep = (hue >= hue_low) & (hue <= hue_high) & (saturation >= min_saturation) & (value >= min_value)
    pixels[~(keep & (pixels[..., 3] > 0))] = 0
    return Image.fromarray(pixels)


# --- 1. scene ---------------------------------------------------------------------------------
def cut_bush(square, box):
    """Cut one bush out of the square: everything in the box that does not look like grass."""
    part = np.array(square.crop(box).convert("RGBA"))
    distance = np.abs(part[..., :3].astype(int) - GRASS).max(axis=2)
    solid = distance >= 34
    for row, line in enumerate(solid):                            # fill the holes between left and right edge
        xs = np.where(line)[0]
        solid[row] = False
        if len(xs) > 30:                                          # fewer = loose specks, leave them out
            solid[row, xs[0]:xs[-1] + 1] = True
    part[~solid] = 0
    return Image.fromarray(part)


def darken(image, amount):
    pixels = np.array(image).astype(float)
    pixels[..., :3] = pixels[..., :3] * (1 - amount) + np.array(NAVY) * amount
    return Image.fromarray(pixels.astype(np.uint8))


def build_scene():
    square = Image.open(RAW / "background/square.png").convert("RGBA")
    # Two lamps stand in the middle of the left and right path: cover them with path and grass.
    for lamp_x, path_x in ((404, 486), (1056, 972)):
        square.paste(square.crop((path_x, 440, path_x + 80, 548)), (lamp_x, 440))
        for y in (366, 403):
            square.paste(square.crop((712, 688, 792, 725)), (lamp_x, y))

    width, height = square.size
    scene = Image.new("RGBA", (width, height + SKY), NAVY + (255,))
    for y in range(0, SKY, 10):                                   # sky: navy to dark teal, in steps
        mix = round(y / SKY * 5) / 5 * 0.45
        color = tuple(round(a * (1 - mix) + b * mix) for a, b in zip(NAVY, GRASS))
        scene.paste(color + (255,), (0, y, width, y + 10))
    scene.paste(square, (0, SKY))

    boxes = [(72, 138, 212, 256), (1314, 126, 1464, 248), (1180, 224, 1300, 310), (536, 273, 656, 360)]
    bushes = [cut_bush(square, box) for box in boxes]
    for row, (dark, bottom, step) in enumerate(((0.80, 232, 84), (0.62, 262, 96), (0.38, 296, 118))):
        for i, x in enumerate(range(-60 + row * 37, width, step)):
            bush = darken(bushes[(i * 3 + row) % 4], dark)
            if x < 0:                                             # sticks out on the left: cut that part off
                bush = bush.crop((-x, 0, bush.width, bush.height))
            scene.alpha_composite(bush, (max(0, x), bottom - bush.height + (i % 3) * 5))
    scene.convert("RGB").save(OUT / "scene.png")
    glow_mask(scene, 165, 200, 0.30, 0.88).save(OUT / "scene_glow.png")


# --- 2 + 3. buildings -------------------------------------------------------------------------
def build_buildings():
    for name, scale in SCALE.items():
        image = crop_visible(load_cutout(RAW / f"buildings/{name}.png"))
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.LANCZOS)
        image.save(OUT / f"{name}.png")
        glow_mask(image, *GLOW_HUE[name]).save(OUT / f"{name}_glow.png")
        print(f"{name:12s} {size[0]} x {size[1]}")


# --- 4. characters ----------------------------------------------------------------------------
LOOK = {   # placeholder colours: skin/face, hair or hat, body, legs, accent
    "jarvis":   dict(face="1C2A49", top="2C355D", body="DDE8F5", legs="3D4877", accent="94F3F5"),
    "market":   dict(face="F0C39A", top="412B2D", body="1C2A49", legs="2C355D", accent="5CE08A"),
    "research": dict(face="F0C39A", top="D8C3A0", body="4B2E83", legs="4B2E83", accent="A06BFF"),
    "mail":  dict(face="6878B3", top="FF8A3D", body="6878B3", legs="3D4877", accent="FF8A3D"),
}


def placeholder_cell(who, direction, frame):
    """Draw one 32x32 cell with rectangles. Feet always stand on row 28, the figure is ~24 high."""
    look = {part: tuple(int(code[i:i + 2], 16) for i in (0, 2, 4)) for part, code in LOOK[who].items()}
    cell = np.zeros((CELL, CELL, 4), np.uint8)

    def rect(x, y, w, h, color):
        cell[y:y + h, x:x + w] = (*color, 255)

    step = (1, 0, -1, 0)[frame]
    bob = 0 if step else 1                                        # body one pixel higher with feet together
    side = {"left": -1, "right": 1}.get(direction, 0)
    if side:                                                      # legs: swing sideways when seen from the side
        rect(13 + step * 2, 24, 3, 4 + (step == 0), look["legs"]); rect(16 - step * 2, 24, 3, 4 + (step == 0), look["legs"])
    else:
        rect(12, 24, 3, 5 - (step < 0), look["legs"]); rect(17, 24, 3, 5 - (step > 0), look["legs"])
    top = 7 - bob
    wide = 12 if who == "mail" else 10
    rect(16 - wide // 2, top + 9, wide, 9, look["body"])          # body
    if who == "research":
        rect(11, top + 17, 10, 3, look["body"])                   # long robe
    rect(11, top, 10, 9, look["face"])                            # head
    if direction == "up":
        rect(11, top, 10, 8 if who != "jarvis" else 9, look["top"] if who != "jarvis" else look["body"])
    rect(11, top, 10, 2, look["top"])
    if who == "jarvis":
        rect(12, top - 3, 8, 4, look["top"]); rect(12, top, 8, 1, look["accent"])
        rect(10, top + 1, 12, 1, look["top"])                     # top hat with brim
        if direction != "up":
            rect(13 + side, top + 11, 6 - 2 * abs(side), 1, (250, 204, 107))     # mayor chain
            rect(15 + side * 2, top + 12, 2, 2, (250, 204, 107))
    if who == "research":
        rect(14, top - 2, 4, 2, look["top"])                      # bun
    if who == "mail":
        rect(11 + side * 2, top + 2, 10, 1, look["accent"])       # cap
        rect(19 if side <= 0 else 9, top + 11, 4, 5, (146, 88, 66))              # bag
    if who == "market" and direction != "up":
        rect(15 + side * 2, top + 10, 2, 5, (250, 204, 107))      # yellow tie
    eye_y = top + 5
    if direction == "down":
        rect(13, eye_y, 2, 2, look["accent"]); rect(17, eye_y, 2, 2, look["accent"])
    elif side:
        rect(17 if side > 0 else 13, eye_y, 2, 2, look["accent"])
    rect(16 - wide // 2, top + 16, wide, 1, look["accent"])       # light strip

    solid = cell[..., 3] > 0                                      # 1 pixel dark outline around everything
    near = np.zeros_like(solid)
    near[1:] |= solid[:-1]; near[:-1] |= solid[1:]; near[:, 1:] |= solid[:, :-1]; near[:, :-1] |= solid[:, 1:]
    cell[near & ~solid] = (*NAVY, 255)
    return cell


def cut_sheet(pixels, height, rows=4, cols=4):
    """A sheet from ChatGPT (4x4 walk or 2x2 work) -> the same sheet with OUT_CELL cells, every figure on the FEET row.
    The scale is the same for all cells (the median figure height), so the bobbing of the walk stays.
    Rows and columns are cut separately, so a sheet that is not exactly square works too."""
    cell_h, cell_w = pixels.shape[0] / rows, pixels.shape[1] / cols
    cells = [pixels[round(row * cell_h):round((row + 1) * cell_h), round(col * cell_w):round((col + 1) * cell_w)]
             for row in range(rows) for col in range(cols)]
    boxes = []
    for cell in cells:
        ys, xs = np.where(cell[..., 3] > 0)
        if not len(ys):
            raise ValueError(f"an empty cell: is it really a {rows}x{cols} sheet?")
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
    scale = height / np.median([bottom - top + 1 for top, bottom, _, _ in boxes])
    sheet = Image.new("RGBA", (OUT_CELL * cols, OUT_CELL * rows))
    for number, (cell, (top, bottom, left, right)) in enumerate(zip(cells, boxes)):
        figure = Image.fromarray(cell[top:bottom + 1, left:right + 1])
        figure = figure.resize((max(1, round(figure.width * scale)), max(1, round(figure.height * scale))), Image.LANCZOS)
        if figure.width > OUT_CELL or figure.height > OUT_CELL:                # wider than a cell: shrink to fit
            figure.thumbnail((OUT_CELL, OUT_CELL), Image.LANCZOS)
        middle = (left - cell.shape[1] / 2) * scale + OUT_CELL / 2           # keep its place left or right of the middle
        x = min(max(0, round(middle)), OUT_CELL - figure.width)
        y = max(0, FEET + 1 - figure.height)
        sheet.alpha_composite(figure, ((number % cols) * OUT_CELL + x, (number // cols) * OUT_CELL + y))
    return sheet


def build_characters():
    for who in LOOK:
        raw = RAW / f"characters/{who}_walk.png"
        if raw.exists():                                          # real art
            sheet = cut_sheet(load_cutout(raw), HEIGHT[who])
        else:                                                     # placeholder, 3x bigger without smoothing
            rows = [np.concatenate([placeholder_cell(who, d, f) for f in range(4)], axis=1)
                    for d in ("down", "left", "right", "up")]
            sheet = Image.fromarray(np.concatenate(rows, axis=0))
            sheet = sheet.resize((OUT_CELL * 4, OUT_CELL * 4), Image.NEAREST)
        sheet.save(OUT / f"{who}_walk.png")
        work = RAW / f"characters/{who}_work.png"
        if work.exists():                                         # 2x2 work sheet: the agent at its desk
            cut_sheet(load_cutout(work), HEIGHT[who], rows=2, cols=2).save(OUT / f"{who}_work.png")
        print(f"{who:12s} {'real art' if raw.exists() else 'placeholder'}{', work pose' if work.exists() else ''}")


# --- 5. one file for the page -----------------------------------------------------------------
def build_bundle():
    sprites = {path.stem: "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
               for path in sorted(OUT.glob("*.png"))}
    BUNDLE.write_text("// Made by build_village.py, do not edit.\nwindow.SPRITES = " + json.dumps(sprites, indent=1) + ";\n")
    print(f"{BUNDLE}: {len(sprites)} sprites, {BUNDLE.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_scene()
    build_buildings()
    build_characters()
    build_bundle()
