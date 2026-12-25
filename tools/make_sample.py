"""Writes models/sample/sample.obj, the small room the program opens when no scene is named."""
from math import cos, pi, sin
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "models" / "sample"
MATERIALS = {  # color, roughness, metal, glow
    "plaster": ((.78, .76, .72), .9, 0, 0), "clay": ((.62, .22, .13), .8, 0, 0), "moss": ((.16, .32, .2), .8, 0, 0),
    "oak": ((.45, .29, .16), .5, 0, 0), "stone": ((.55, .55, .56), .7, 0, 0), "brass": ((.9, .68, .33), .22, 1, 0),
    "steel": ((.82, .84, .87), .06, 1, 0), "ink": ((.05, .06, .09), .25, 0, 0), "lamp": ((1, .86, .68), 1, 0, 14),
    "neon": ((.35, .65, 1), 1, 0, 9),
}
lines, count = ["mtllib sample.mtl"], 0


def quad(*points):
    global count
    lines.extend("v %.5f %.5f %.5f" % p for p in points)
    lines.append("f " + " ".join(str(count + i) for i in (1, 2, 3, 4)))
    count += 4


def box(name, material, lo, hi):
    (a, b, c), (d, e, f) = lo, hi
    lines.extend([f"o {name}", f"usemtl {material}"])
    quad((a, b, f), (d, b, f), (d, e, f), (a, e, f)); quad((d, b, c), (a, b, c), (a, e, c), (d, e, c))
    quad((d, b, f), (d, b, c), (d, e, c), (d, e, f)); quad((a, b, c), (a, b, f), (a, e, f), (a, e, c))
    quad((a, e, f), (d, e, f), (d, e, c), (a, e, c)); quad((a, b, c), (d, b, c), (d, b, f), (a, b, f))


def sphere(name, material, center, radius, n=64):
    global count
    lines.extend([f"o {name}", f"usemtl {material}", "s 1"])
    for i in range(n + 1):
        for j in range(2 * n):
            t, p = pi * i / n, pi * j / n
            d = (sin(t) * cos(p), cos(t), sin(t) * sin(p))
            lines.append("v %.5f %.5f %.5f" % tuple(c + radius * x for c, x in zip(center, d)))
    for i in range(n):
        for j in range(2 * n):
            k = (j + 1) % (2 * n)
            a, b, c, d = (count + 1 + x for x in (i * 2 * n + j, i * 2 * n + k, (i + 1) * 2 * n + k, (i + 1) * 2 * n + j))
            if i > 0: lines.append(f"f {a} {b} {c}")
            if i < n - 1: lines.append(f"f {a} {c} {d}")
    count += (n + 1) * 2 * n
    lines.append("s off")


W, H, D = 3.0, 2.8, 3.6  # half width, height, half depth in meters
box("floor", "oak", (-W, -.1, -D), (W, 0, D)); box("ceiling", "plaster", (-W, H, -D), (W, H + .1, D))
box("back", "plaster", (-W, 0, -D - .1), (W, H, -D)); box("front", "plaster", (-W, 0, D), (W, H, D + .1))
box("left", "clay", (-W - .1, 0, -D), (-W, H, D)); box("right", "moss", (W, 0, -D), (W + .1, H, D))
for i in range(3): box(f"lamp{i}", "lamp", (-1.7 + 1.4 * i, H - .06, -1.4), (-1.1 + 1.4 * i, H - .02, -.8))
box("tube", "neon", (-2.6, .3, -D + .02), (-2.54, 2.3, -D + .08))
box("table", "stone", (-1.3, .5, -1.9), (1.3, .62, -.7)); box("leg1", "ink", (-1.1, 0, -1.7), (-.9, .5, -.9)); box("leg2", "ink", (.9, 0, -1.7), (1.1, .5, -.9))
box("block", "ink", (-1.05, .62, -1.55), (-.65, 1.25, -1.15))
sphere("ball1", "steel", (.05, .98, -1.35), .36); sphere("ball2", "brass", (.85, .84, -1.1), .22); sphere("ball3", "clay", (1.9, .45, -2.5), .45)
for i in range(5): box(f"step{i}", "stone", (-2.7, 0, -2.9 + .34 * i), (-1.9, .16 * (5 - i), -2.56 + .34 * i))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "sample.obj").write_text("\n".join(lines) + "\n")
(OUT / "sample.mtl").write_text("".join("newmtl %s\nKd %g %g %g\nPr %g\nPm %g\nNs %g\nKe %g %g %g\n\n" % (n, *c, r, m, 2 / max(r, .05) ** 4, *(g * x for x in c)) for n, (c, r, m, g) in MATERIALS.items()))
