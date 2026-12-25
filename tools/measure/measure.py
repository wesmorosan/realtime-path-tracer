"""Numbers for captured frames. Needs Python 3 with NumPy, and Pillow for "show".

    python measure.py steady <run> [<run> ...]            how calm is the picture while the camera moves?
    python measure.py score  <reference> <run> [...]      error and flicker against a converged picture
    python measure.py bias   <reference> <run> [...]      average brightness of linear images (--hdr)
    python measure.py show   <run> [frame]                write one frame as a PNG

A run is the prefix given to rtrt.exe --out, without an extension.
"""
import json
import sys

import numpy as np


def info(run):
    with open(run + ".json") as file:
        return json.load(file)


def frames(run):
    """Display values, 0 to 255: frame, row, column, channel."""
    size = info(run)
    return np.memmap(run + ".rgb", np.uint8, "r").reshape(-1, size["height"], size["width"], 3)


def linear(run):
    size = info(run)
    border = size.get("margin", 0)  # rendered around the picture, but not in the .rgb file
    width, height = size["width"] + 2 * border, size["height"] + 2 * border
    values = np.fromfile(run + ".hdr", np.float16, width * height * 4).reshape(height, width, 4)
    return values[border : height - border, border : width - border, :3].astype(np.float32)


def blocks(image, size):
    height, width = image.shape[0] // size, image.shape[1] // size
    cut = image[: height * size, : width * size]
    return cut.reshape(height, size, width, size, -1).mean((1, 3))


def sample(image, x, y):
    """Bilinear lookup. Pixel centers are at whole numbers."""
    height, width = image.shape[:2]
    left = np.clip(np.floor(x).astype(int), 0, width - 2)
    top = np.clip(np.floor(y).astype(int), 0, height - 2)
    fx, fy = np.clip(x - left, 0, 1), np.clip(y - top, 0, 1)
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    upper = image[top, left] * (1 - fx) + image[top, left + 1] * fx
    lower = image[top + 1, left] * (1 - fx) + image[top + 1, left + 1] * fx
    return upper * (1 - fy) + lower * fy


def smooth(image):
    for _ in range(2):
        image = (np.roll(image, 1, 0) + 2 * image + np.roll(image, -1, 0)) / 4
        image = (np.roll(image, 1, 1) + 2 * image + np.roll(image, -1, 1)) / 4
    return image


def offset(a, b, valid):
    """The shift in pixels that turns a into b, by least squares over the whole picture."""
    a, b = smooth(a), smooth(b)
    gy, gx = np.gradient((a + b) / 2)
    change = b - a
    use = valid & (np.abs(change) < np.percentile(np.abs(change[valid]), 97))
    gx, gy, change = (values[use].astype(np.float64) for values in (gx, gy, change))
    return np.linalg.solve([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]], [-(gx @ change), -(gy @ change)])


def steady(runs):
    """Compares every frame with the one before it, moved along by the renderer's own motion vectors (--motion).
    A shift that remains from frame to frame is drift: reflections do not move like the surface they are seen in.
    A shift that jumps back and forth is trembling. Single pixels that change are flicker. Needs 4 frames."""
    print(f"{'run':28s} {'speed':>7s} {'drift':>7s} {'tremble':>8s} {'worst':>7s} {'change':>7s} {'worst 1%':>9s}")
    for run in runs:
        size = info(run)
        width, height, w, h = size["width"], size["height"], size["renderWidth"], size["renderHeight"]
        gray = [np.asarray(frame, np.float32).mean(-1) for frame in frames(run)]
        motion = np.fromfile(run + ".mv", np.float16).reshape(-1, h, w, 2).astype(np.float32)
        border = size.get("margin", 0)
        scale = np.array([(width + 2 * border) / w, (height + 2 * border) / h])
        row, column = np.mgrid[0:height, 0:width].astype(np.float32)
        speed, shift, change, peak = [], [], [], []
        for t in range(1, len(gray)):
            move = sample(motion[t], (column + border + 0.5) / scale[0] - 0.5, (row + border + 0.5) / scale[1] - 0.5) * scale
            x, y = column + move[..., 0], row + move[..., 1]
            valid = (x >= 1) & (y >= 1) & (x < width - 2) & (y < height - 2)
            before = sample(gray[t - 1], x, y)
            left = np.abs(gray[t] - before)[valid]
            speed.append(np.hypot(move[..., 0], move[..., 1]).mean())
            shift.append(offset(before, gray[t], valid))
            change.append(left.mean())
            peak.append(np.percentile(left, 99))
        shift = np.array(shift)
        jump = (shift[1:-1] - (shift[:-2] + shift[2:]) / 2) / np.sqrt(1.5)  # 1.5: the neighbors tremble as well
        tremble = np.hypot(jump[:, 0], jump[:, 1])
        print(
            f"{run[-28:]:28s} {np.mean(speed):7.2f} {np.hypot(*shift.mean(0)):7.3f} {np.sqrt(np.mean(tremble**2)):8.4f} "
            f"{tremble.max():7.4f} {np.mean(change):7.3f} {np.mean(peak):9.2f}"
        )
    print("speed, drift, tremble and worst are in pixels per frame, the changes in display values from 0 to 255")


def score(runs):
    truth = np.asarray(frames(runs[0])[0], np.float32)
    psnr = lambda error: 10 * np.log10(255**2 / np.mean(error**2))
    print(f"{'run':28s} {'PSNR':>6s} {'in blocks':>10s} {'offset':>7s} {'flicker':>8s} {'worst 1%':>9s} {'ms':>7s}")
    for run in runs[1:]:
        picture = frames(run)
        error = np.asarray(picture[-1], np.float32) - truth
        recent = np.asarray(picture[-24:], np.float32).mean(-1)
        spread = recent.std(0)
        print(
            f"{run[-28:]:28s} {psnr(error):6.2f} {psnr(blocks(error, 8)):10.2f} {error.mean():7.2f} "
            f"{spread.mean():8.3f} {np.percentile(spread, 99):9.2f} {info(run)['total']:7.2f}"
        )


def bias(runs):
    limit = 20  # single very bright pixels would decide the result otherwise
    truth = np.minimum(linear(runs[0]), limit)
    print(f"{'run':28s} {'brightness':>11s} {'block median':>13s}")
    for run in runs[1:]:
        picture = np.minimum(linear(run), limit)
        a, b = blocks(picture, 12).mean(-1), blocks(truth, 12).mean(-1)
        bright = b > np.percentile(b, 3)
        print(f"{run[-28:]:28s} {picture.mean() / truth.mean():11.4f} {np.median(a[bright] / b[bright]):13.4f}")


def show(arguments):
    from PIL import Image

    frame = int(arguments[1]) if len(arguments) > 1 else -1
    Image.fromarray(np.asarray(frames(arguments[0])[frame])).save(arguments[0] + ".png")
    print(arguments[0] + ".png")


if __name__ == "__main__":
    commands = {"steady": steady, "score": score, "bias": bias, "show": show}
    if len(sys.argv) < 3 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
