"""Generate the animated SVG figures used in README.md.

Run from the repository root:  python scripts/make_readme_assets.py

The training curve, scatter points, and demand curve come from real MELBA
runs on the bundled synthetic dataset. The solver race uses the actual GD,
heavy-ball momentum, and Adam update rules on a small 2-D quadratic.
Animations are pure SVG/CSS (no scripts), loop forever, and stop under
prefers-reduced-motion, leaving the finished figure visible.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from melba import MELBA  # noqa: E402
from melba.datasets import load_business_sales  # noqa: E402
from melba.model_selection import train_test_split  # noqa: E402

OUT = ROOT / "assets" / "readme"

BG = "#0a0a0c"
PANEL = "#111116"
GRID = "#1e1e26"
AXIS = "#3a3a46"
RED = "#ff2a36"
RED_SOFT = "#ff6b73"
AMBER = "#ffb23f"
SILVER = "#c9c9d3"
MUTED = "#8a8a96"
WHITE = "#f4f4f6"

SANS = "'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
MATH = "'Cambria Math', 'STIX Two Math', 'Latin Modern Math', 'Times New Roman', serif"

BASE_CSS = f"""
text {{ font-family: {SANS}; }}
.mono {{ font-family: {MONO}; }}
.math {{ font-family: {MATH}; font-style: italic; }}
.draw {{ stroke-dasharray: 1; stroke-dashoffset: 0; }}
@keyframes cycle {{ 0%, 93% {{ opacity: 1; }} 97%, 100% {{ opacity: 0; }} }}
.cycle {{ animation: cycle var(--loop) linear infinite; }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; }}
}}
"""


def fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def path_d(points) -> str:
    return "M" + " L".join(f"{fmt(x)},{fmt(y)}" for x, y in points)


def svg(width: int, height: int, loop: float, css: str, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n"
        f"<style>{BASE_CSS}\n:root {{ --loop: {loop}s; }}\n{css}</style>\n"
        f'<rect width="{width}" height="{height}" rx="18" fill="{BG}"/>\n'
        f"{body}\n</svg>\n"
    )


class Keyframes:
    """Collect per-element keyframes expressed as fractions of one loop."""

    def __init__(self, loop: float) -> None:
        self.loop = loop
        self.rules: list[str] = []
        self.count = 0

    def _name(self) -> str:
        self.count += 1
        return f"k{self.count}"

    def appear(self, start: float, end: float, *, shift: str = "") -> str:
        """Fade (and optionally slide) in between two loop fractions."""
        name = self._name()
        hidden = f"opacity:0;{'transform:' + shift + ';' if shift else ''}"
        shown = f"opacity:1;{'transform:none;' if shift else ''}"
        self.rules.append(
            f"@keyframes {name} {{ 0%, {start * 100:.2f}% {{ {hidden} }} "
            f"{end * 100:.2f}%, 100% {{ {shown} }} }}\n"
            f".{name} {{ animation: {name} {self.loop}s ease-out infinite; }}"
        )
        return name

    def draw(self, start: float, end: float) -> str:
        """Stroke-draw a path that has pathLength=1 between two loop fractions."""
        name = self._name()
        self.rules.append(
            f"@keyframes {name} {{ 0%, {start * 100:.2f}% {{ stroke-dashoffset:1; }} "
            f"{end * 100:.2f}%, 100% {{ stroke-dashoffset:0; }} }}\n"
            f".{name} {{ animation: {name} {self.loop}s ease-in-out infinite; }}"
        )
        return name

    def css(self) -> str:
        return "\n".join(self.rules)


def grid_lines(x0, y0, x1, y1, step) -> str:
    lines = []
    x = x0
    while x <= x1 + 0.1:
        lines.append(f'<line x1="{fmt(x)}" y1="{y0}" x2="{fmt(x)}" y2="{y1}"/>')
        x += step
    y = y0
    while y <= y1 + 0.1:
        lines.append(f'<line x1="{x0}" y1="{fmt(y)}" x2="{x1}" y2="{fmt(y)}"/>')
        y += step
    return f'<g stroke="{GRID}" stroke-width="1">{"".join(lines)}</g>'


# --------------------------------------------------------------------- data
def fitted_models():
    X, y = load_business_sales(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    model = MELBA(solver="adam", epochs=300, early_stopping=True, random_state=7)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)

    typical = X_train.median().to_frame().T
    prices = np.linspace(20.0, 80.0, 61)
    scenarios = typical.loc[typical.index.repeat(len(prices))].reset_index(drop=True)
    scenarios["price"] = prices
    curve = model.predict(scenarios)
    slope, intercept = np.polyfit(prices, curve, 1)
    return {
        "X": X,
        "y": y,
        "model": model,
        "metrics": metrics,
        "curve_prices": prices,
        "curve_units": curve,
        "demand_a": float(intercept),
        "demand_b": float(-slope),
    }


# --------------------------------------------------------------------- hero
def hero(data) -> str:
    width, height, loop = 1200, 420, 9.0
    kf = Keyframes(loop)

    px0, px1, py0, py1 = 690, 1150, 70, 350

    def to_px(price, units):
        x = px0 + (price - 20.0) / 60.0 * (px1 - px0)
        y = py1 - (units - 50.0) / 450.0 * (py1 - py0)
        return x, y

    rng = np.random.default_rng(3)
    rows = rng.choice(len(data["X"]), size=150, replace=False)
    dots = []
    for order, row in enumerate(rows):
        x, y = to_px(float(data["X"]["price"].iloc[row]), float(data["y"].iloc[row]))
        start = 0.02 + 0.30 * order / len(rows)
        name = kf.appear(start, start + 0.05)
        dots.append(
            f'<circle class="{name}" cx="{fmt(x)}" cy="{fmt(y)}" r="3.2" '
            f'fill="{SILVER}" fill-opacity="0.55"/>'
        )

    curve = [to_px(p, u) for p, u in zip(data["curve_prices"], data["curve_units"])]
    draw = kf.draw(0.36, 0.62)
    label = kf.appear(0.6, 0.68, shift="translateY(6px)")

    glyphs = ["∇", "Σ", "∂", "λ", "δ", "ŷ", "θ", "∫", "‖w‖²", "η", "argmin", "E(P)"]
    floating = []
    glyph_css = []
    grng = np.random.default_rng(11)
    for index, glyph in enumerate(glyphs):
        x = 40 + index * 98 + grng.uniform(-20, 20)
        y = grng.uniform(120, 400)
        size = grng.uniform(18, 34)
        duration = grng.uniform(9, 16)
        delay = -grng.uniform(0, duration)
        glyph_css.append(
            f".g{index} {{ animation: float {duration:.1f}s linear {delay:.1f}s infinite; }}"
        )
        floating.append(
            f'<text class="math g{index}" x="{fmt(x)}" y="{fmt(y)}" font-size="{size:.0f}" '
            f'fill="{RED}" fill-opacity="0.16">{glyph}</text>'
        )

    css = (
        kf.css()
        + "\n@keyframes float { 0% { transform: translateY(30px); opacity: 0; } "
        "15% { opacity: 1; } 85% { opacity: 1; } 100% { transform: translateY(-110px); opacity: 0; } }\n"
        + "\n".join(glyph_css)
        + "\n@keyframes pulse { 0%, 100% { opacity: .55; } 50% { opacity: 1; } }"
        "\n.pulse { animation: pulse 2.4s ease-in-out infinite; }"
        "\n@keyframes caret { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0; } }"
        "\n.caret { animation: caret 1.1s step-end infinite; }"
    )

    body = f"""
<defs>
  <radialGradient id="glow" cx="78%" cy="45%" r="60%">
    <stop offset="0" stop-color="{RED}" stop-opacity="0.22"/>
    <stop offset="1" stop-color="{RED}" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="title" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#ff4a54"/>
    <stop offset="1" stop-color="#c3000c"/>
  </linearGradient>
  <filter id="soft" x="-20%" y="-20%" width="140%" height="140%">
    <feGaussianBlur stdDeviation="3" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
</defs>
<rect width="{width}" height="{height}" rx="18" fill="url(#glow)"/>
{grid_lines(20, 20, width - 20, height - 20, 40)}
<g>{''.join(floating)}</g>
<g transform="translate(64 0)">
  <text x="0" y="168" font-size="104" font-weight="800" letter-spacing="14" fill="url(#title)">MELBA</text>
  <text x="4" y="208" font-size="19" fill="{SILVER}" letter-spacing="1.5">Mathematical Economics Learning-Based Algorithm</text>
  <text x="4" y="246" font-size="16" fill="{MUTED}">Huber regression · GD / SGD / Adam · early stopping · economic mathematics</text>
  <g transform="translate(4 282)">
    <rect width="236" height="44" rx="10" fill="{PANEL}" stroke="{AXIS}"/>
    <text class="mono" x="18" y="28" font-size="17" fill="{MUTED}">$</text>
    <text class="mono" x="38" y="28" font-size="17" fill="{WHITE}">pip install melba</text>
    <rect class="caret" x="214" y="13" width="9" height="19" fill="{RED}"/>
  </g>
</g>
<rect x="{px0 - 26}" y="{py0 - 34}" width="{px1 - px0 + 52}" height="{py1 - py0 + 72}" rx="14" fill="{PANEL}" fill-opacity="0.75" stroke="{GRID}"/>
<g class="cycle">
  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{AXIS}"/>
  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{AXIS}"/>
  <text x="{px1}" y="{py1 + 26}" font-size="13" fill="{MUTED}" text-anchor="end">price →</text>
  <text x="{px0 + 6}" y="{py0 - 12}" font-size="13" fill="{MUTED}">units sold</text>
  {''.join(dots)}
  <path class="draw {draw}" pathLength="1" d="{path_d(curve)}" fill="none" stroke="{RED}" stroke-width="4" stroke-linecap="round" filter="url(#soft)"/>
  <g class="{label}">
    <circle class="pulse" cx="{fmt(curve[-1][0])}" cy="{fmt(curve[-1][1])}" r="6" fill="{RED}"/>
    <text class="mono" x="{px1 - 4}" y="{py0 + 4}" font-size="13" fill="{RED_SOFT}" text-anchor="end">MELBA fit · 1,000 synthetic rows</text>
  </g>
</g>
"""
    return svg(width, height, loop, css, body, "MELBA: Mathematical Economics Learning-Based Algorithm")


# ------------------------------------------------------------- huber + math
def huber_figure() -> str:
    width, height, loop = 960, 400, 10.0
    kf = Keyframes(loop)
    delta = 1.345
    x0, x1, y0, y1 = 60, 440, 50, 340
    r_max, l_max = 4.0, 5.0

    def to_px(r, loss):
        return x0 + (r + r_max) / (2 * r_max) * (x1 - x0), y1 - loss / l_max * (y1 - y0)

    rs = np.linspace(-r_max, r_max, 161)
    squared = [to_px(r, min(0.5 * r * r, l_max)) for r in rs if 0.5 * r * r <= l_max + 1e-9]
    huber = [
        to_px(r, 0.5 * r * r if abs(r) <= delta else delta * (abs(r) - 0.5 * delta)) for r in rs
    ]
    band_left, _ = to_px(-delta, 0)
    band_right, _ = to_px(delta, 0)

    draw_sq = kf.draw(0.04, 0.24)
    draw_hu = kf.draw(0.18, 0.40)
    band = kf.appear(0.02, 0.1)

    # A residual sliding out to an outlier: both losses follow it.
    frames = np.concatenate([np.linspace(0, r_max * 0.98, 40), np.linspace(r_max * 0.98, 0, 40)])
    sq_vals = ";".join(
        f"{fmt(to_px(r, min(0.5 * r * r, l_max))[0])},{fmt(to_px(r, min(0.5 * r * r, l_max))[1])}"
        for r in frames
    )
    hu_vals = ";".join(
        "{},{}".format(
            *map(fmt, to_px(r, 0.5 * r * r if r <= delta else delta * (r - 0.5 * delta)))
        )
        for r in frames
    )

    lines = [
        (50, "HUBER LOSS", "label"),
        (88, "L<tspan baseline-shift='sub' font-size='15'>δ</tspan>(r) = ½ r²", "eq"),
        (88, "if |r| ≤ δ", "cond"),
        (124, "L<tspan baseline-shift='sub' font-size='15'>δ</tspan>(r) = δ (|r| − ½δ)", "eq"),
        (124, "if |r| &gt; δ", "cond"),
        (178, "OBJECTIVE", "label"),
        (216, "J(w) = (1/n) Σ<tspan baseline-shift='sub' font-size='15'>i</tspan> L<tspan baseline-shift='sub' font-size='15'>δ</tspan>(ŷ<tspan baseline-shift='sub' font-size='15'>i</tspan> − y<tspan baseline-shift='sub' font-size='15'>i</tspan>) + (λ/2) ‖w‖²", "eq"),
        (270, "UPDATE", "label"),
        (308, "w ← w − (η / L) ∇J(w)", "eq"),
        (344, "L = ‖A‖²<tspan baseline-shift='sub' font-size='13'>F</tspan> / n + λ  (safe step bound)", "note"),
    ]
    rendered = []
    for index, (y, text, kind) in enumerate(lines):
        start = 0.30 + index * 0.045
        name = kf.appear(start, start + 0.06, shift="translateX(-12px)")
        if kind == "label":
            rendered.append(
                f'<text class="{name}" x="500" y="{y}" font-size="13" letter-spacing="3" '
                f'fill="{RED}" font-weight="700">{text}</text>'
            )
        elif kind == "cond":
            rendered.append(
                f'<text class="{name} mono" x="800" y="{y}" font-size="14" fill="{MUTED}">{text}</text>'
            )
        elif kind == "note":
            rendered.append(
                f'<text class="{name} mono" x="500" y="{y}" font-size="13" fill="{MUTED}">{text}</text>'
            )
        else:
            rendered.append(
                f'<text class="{name} math" x="500" y="{y}" font-size="23" fill="{WHITE}">{text}</text>'
            )

    origin_x, origin_y = to_px(0, 0)
    body = f"""
<rect x="24" y="20" width="440" height="362" rx="14" fill="{PANEL}" stroke="{GRID}"/>
{grid_lines(x0, y0, x1, y1, 47.5)}
<g class="cycle">
  <rect class="{band}" x="{fmt(band_left)}" y="{y0}" width="{fmt(band_right - band_left)}" height="{y1 - y0}" fill="{RED}" fill-opacity="0.08"/>
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{AXIS}"/>
  <line x1="{fmt(origin_x)}" y1="{y0}" x2="{fmt(origin_x)}" y2="{y1}" stroke="{AXIS}"/>
  <text x="{fmt(band_left)}" y="{y1 + 20}" font-size="13" fill="{RED_SOFT}" text-anchor="middle" class="math">−δ</text>
  <text x="{fmt(band_right)}" y="{y1 + 20}" font-size="13" fill="{RED_SOFT}" text-anchor="middle" class="math">δ</text>
  <text x="{x1}" y="{y1 + 20}" font-size="13" fill="{MUTED}" text-anchor="end">residual r</text>
  <path class="draw {draw_sq}" pathLength="1" d="{path_d(squared)}" fill="none" stroke="{SILVER}" stroke-width="2.5" stroke-dasharray="1" stroke-opacity="0.65"/>
  <path class="draw {draw_hu}" pathLength="1" d="{path_d(huber)}" fill="none" stroke="{RED}" stroke-width="4" stroke-linecap="round"/>
  <circle r="6" fill="{SILVER}"><animateMotion dur="5s" repeatCount="indefinite" values="{sq_vals}"/></circle>
  <circle r="7" fill="{RED}" stroke="{BG}" stroke-width="2"><animateMotion dur="5s" repeatCount="indefinite" values="{hu_vals}"/></circle>
  <g font-size="13">
    <rect x="150" y="62" width="12" height="3" fill="{SILVER}"/><text x="170" y="68" fill="{SILVER}">squared loss ½r²</text>
    <rect x="150" y="84" width="12" height="4" fill="{RED}"/><text x="170" y="90" fill="{WHITE}">Huber: linear for outliers</text>
  </g>
  {''.join(rendered)}
</g>
"""
    return svg(width, height, loop, kf.css(), body, "Huber loss and the MELBA objective")


# ------------------------------------------------------------- solver race
def solver_paths():
    angle = math.radians(28)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    curvature = np.diag([1.0, 12.0])
    hessian = rotation @ curvature @ rotation.T
    lipschitz = 12.0
    start = np.array([-4.3, 2.6])
    steps = 70

    def grad(w):
        return hessian @ w

    gd = [start.copy()]
    w = start.copy()
    for _ in range(steps):
        w = w - (0.9 / lipschitz) * grad(w)
        gd.append(w.copy())

    rng = np.random.default_rng(5)
    sgd = [start.copy()]
    w, velocity = start.copy(), np.zeros(2)
    for _ in range(steps):
        noisy = grad(w) + rng.normal(0, 0.45, 2)
        velocity = 0.6 * velocity - (0.9 / lipschitz) * noisy
        w = w + velocity
        sgd.append(w.copy())

    adam = [start.copy()]
    w, m, v = start.copy(), np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(w)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w = w - 0.22 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        adam.append(w.copy())
    return hessian, {"gd": gd, "sgd": sgd, "adam": adam}


def solver_figure() -> str:
    width, height, loop = 960, 420, 9.0
    hessian, paths = solver_paths()
    cx, cy, scale = 300, 210, 54
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    rotate = math.degrees(math.atan2(eigenvectors[1, 0], eigenvectors[0, 0]))

    def to_px(w):
        return cx + w[0] * scale, cy - w[1] * scale

    contours = []
    for index, level in enumerate([0.15, 0.6, 1.5, 3.0, 5.2, 8.0, 11.5, 16.0]):
        rx = math.sqrt(2 * level / eigenvalues[0]) * scale
        ry = math.sqrt(2 * level / eigenvalues[1]) * scale
        opacity = 0.55 - index * 0.055
        contours.append(
            f'<ellipse cx="{cx}" cy="{cy}" rx="{fmt(rx)}" ry="{fmt(ry)}" '
            f'transform="rotate({fmt(-rotate)} {cx} {cy})" fill="none" stroke="{RED}" '
            f'stroke-opacity="{opacity:.2f}" stroke-width="1.2"/>'
        )

    styles = {"gd": (SILVER, "GD · full batch"), "sgd": (AMBER, "SGD + momentum"), "adam": (RED, "Adam")}
    trails, runners, legend = [], [], []
    hold = 18
    for row, (key, points) in enumerate(paths.items()):
        color, label = styles[key]
        pixels = [to_px(p) for p in points]
        frames = pixels + [pixels[-1]] * hold
        values = ";".join(f"{fmt(x)},{fmt(y)}" for x, y in frames)
        trails.append(
            f'<path d="{path_d(pixels)}" fill="none" stroke="{color}" stroke-opacity="0.35" '
            f'stroke-width="1.6" stroke-linejoin="round"/>'
        )
        runners.append(
            f'<circle r="7" fill="{color}" stroke="{BG}" stroke-width="2">'
            f'<animateMotion dur="{loop}s" repeatCount="indefinite" calcMode="linear" values="{values}"/>'
            f"</circle>"
        )
        y = 120 + row * 46
        legend.append(
            f'<circle cx="636" cy="{y - 5}" r="7" fill="{color}"/>'
            f'<text x="654" y="{y}" font-size="17" fill="{WHITE}">{label}</text>'
        )

    sx, sy = to_px(paths["gd"][0])
    body = f"""
<rect x="24" y="20" width="560" height="380" rx="14" fill="{PANEL}" stroke="{GRID}"/>
<clipPath id="plot"><rect x="24" y="20" width="560" height="380" rx="14"/></clipPath>
<g clip-path="url(#plot)">
  {''.join(contours)}
  {''.join(trails)}
  <circle cx="{cx}" cy="{cy}" r="5" fill="{WHITE}"/>
  <text x="{cx + 10}" y="{cy + 22}" font-size="15" fill="{WHITE}" class="math">w*</text>
  <circle cx="{fmt(sx)}" cy="{fmt(sy)}" r="4" fill="{MUTED}"/>
  <text x="{fmt(sx) }" y="{fmt(sy - 12)}" font-size="13" fill="{MUTED}" text-anchor="middle">start</text>
  {''.join(runners)}
</g>
<text x="616" y="66" font-size="13" letter-spacing="3" fill="{RED}" font-weight="700">SAME OBJECTIVE, THREE SOLVERS</text>
{''.join(legend)}
<g font-size="14" fill="{MUTED}">
  <text x="616" y="272">GD takes the safe step η/L every update.</text>
  <text x="616" y="296">SGD estimates the gradient on mini-batches;</text>
  <text x="616" y="318">momentum carries it through narrow valleys.</text>
  <text x="616" y="342">Adam rescales each coordinate by its own</text>
  <text x="616" y="364">gradient history.</text>
</g>
"""
    return svg(width, height, loop, "", body, "Gradient descent, SGD with momentum, and Adam on one loss surface")


# ----------------------------------------------------------- training curve
def training_figure(data) -> str:
    width, height, loop = 960, 380, 9.0
    kf = Keyframes(loop)
    model = data["model"]
    train = np.asarray(model.loss_history_)
    valid = np.asarray(model.validation_loss_history_)
    epochs = len(train) - 1
    best = int(model.best_iteration_)

    x0, x1, y0, y1 = 80, 640, 50, 320
    top = float(max(train.max(), valid.max())) * 1.05
    bottom = 0.0

    def to_px(epoch, loss):
        return x0 + epoch / epochs * (x1 - x0), y1 - (loss - bottom) / (top - bottom) * (y1 - y0)

    train_pts = [to_px(i, v) for i, v in enumerate(train)]
    valid_pts = [to_px(i, v) for i, v in enumerate(valid)]
    bx, by = to_px(best, valid[best])
    sx, _ = to_px(epochs, valid[-1])

    draw_train = kf.draw(0.03, 0.45)
    draw_valid = kf.draw(0.05, 0.47)
    best_mark = kf.appear(0.48, 0.54)
    stop_mark = kf.appear(0.54, 0.6)
    stats = kf.appear(0.6, 0.68, shift="translateY(8px)")

    ticks = []
    for epoch in range(0, epochs + 1, 5):
        x, _ = to_px(epoch, 0)
        ticks.append(
            f'<text x="{fmt(x)}" y="{y1 + 22}" font-size="12" fill="{MUTED}" text-anchor="middle">{epoch}</text>'
        )

    metrics = data["metrics"]
    body = f"""
<rect x="24" y="20" width="640" height="340" rx="14" fill="{PANEL}" stroke="{GRID}"/>
{grid_lines(x0, y0, x1, y1, 45)}
<g class="cycle">
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{AXIS}"/>
  <line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}"/>
  {''.join(ticks)}
  <text x="{x1}" y="{y1 + 40}" font-size="12" fill="{MUTED}" text-anchor="end">epoch</text>
  <text x="{x0 - 12}" y="{y0 - 14}" font-size="12" fill="{MUTED}">Huber loss (standardized)</text>
  <path class="draw {draw_train}" pathLength="1" d="{path_d(train_pts)}" fill="none" stroke="{RED}" stroke-width="3.5" stroke-linecap="round"/>
  <path class="draw {draw_valid}" pathLength="1" d="{path_d(valid_pts)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>
  <g class="{best_mark}">
    <circle cx="{fmt(bx)}" cy="{fmt(by)}" r="12" fill="none" stroke="{AMBER}" stroke-width="2"/>
    <circle cx="{fmt(bx)}" cy="{fmt(by)}" r="5" fill="{AMBER}"/>
    <text x="{fmt(bx)}" y="{fmt(by - 48)}" font-size="13" fill="{AMBER}" text-anchor="middle">best epoch {best}</text>
  </g>
  <g class="{stop_mark}">
    <line x1="{fmt(sx)}" y1="{y0}" x2="{fmt(sx)}" y2="{y1}" stroke="{WHITE}" stroke-opacity="0.6" stroke-dasharray="5 5"/>
    <text x="{fmt(sx - 8)}" y="{y0 + 16}" font-size="13" fill="{WHITE}" text-anchor="end">stop: {model.n_iter_no_change} epochs without improvement</text>
  </g>
  <g font-size="14">
    <rect x="{x0 + 330}" y="{y0 + 54}" width="14" height="4" fill="{RED}"/><text x="{x0 + 352}" y="{y0 + 60}" fill="{WHITE}">training loss</text>
    <rect x="{x0 + 330}" y="{y0 + 78}" width="14" height="4" fill="{AMBER}"/><text x="{x0 + 352}" y="{y0 + 84}" fill="{WHITE}">validation loss</text>
  </g>
</g>
<text x="696" y="62" font-size="13" letter-spacing="3" fill="{RED}" font-weight="700">REAL RUN, EARLY STOPPING</text>
<text class="mono" x="696" y="96" font-size="14" fill="{SILVER}">MELBA(solver="adam",</text>
<text class="mono" x="696" y="118" font-size="14" fill="{SILVER}">      early_stopping=True)</text>
<g class="{stats}">
  <text x="696" y="170" font-size="15" fill="{MUTED}">held-out test rows</text>
  <text x="696" y="206" font-size="30" font-weight="700" fill="{WHITE}">R² {metrics['r2']:.3f}</text>
  <text x="696" y="244" font-size="20" fill="{WHITE}">MAE {metrics['mae']:.1f} units</text>
  <text x="696" y="290" font-size="14" fill="{MUTED}">{epochs} epochs, weights from</text>
  <text x="696" y="312" font-size="14" fill="{MUTED}">epoch {best} restored automatically</text>
</g>
"""
    return svg(width, height, loop, kf.css(), body, "MELBA training and validation loss with early stopping")


# ---------------------------------------------------------------- economics
def economics_figure(data) -> str:
    width, height, loop = 960, 400, 8.0
    a, b = data["demand_a"], data["demand_b"]
    x0, x1, y0, y1 = 80, 500, 50, 330
    p_min, p_max, q_max = 0.0, 100.0, 520.0

    def to_px(price, quantity):
        return (
            x0 + (price - p_min) / (p_max - p_min) * (x1 - x0),
            y1 - quantity / q_max * (y1 - y0),
        )

    line = [to_px(p, a - b * p) for p in (20.0, 90.0)]
    unitary = a / (2 * b)

    count = 48
    phase = (1 - np.cos(np.linspace(0, 2 * np.pi, count))) / 2
    prices = 25.0 + phase * 60.0
    points = [to_px(p, a - b * p) for p in prices]
    origin_x, origin_y = to_px(0, 0)
    key_times = ";".join(f"{i / (count - 1):.4f}" for i in range(count))
    motion = ";".join(f"{fmt(x)},{fmt(y)}" for x, y in points)
    rect_y = ";".join(fmt(y) for _, y in points)
    rect_h = ";".join(fmt(origin_y - y) for _, y in points)
    rect_w = ";".join(fmt(x - origin_x) for x, _ in points)

    def category(price):
        elasticity = abs(-b * price / (a - b * price))
        if abs(elasticity - 1) < 0.12:
            return "unitary"
        return "elastic" if elasticity > 1 else "inelastic"

    categories = [category(p) for p in prices]

    def highlight(name):
        return ";".join("1" if c == name else "0.18" for c in categories)

    labels = [
        ("inelastic", "|E| &lt; 1", "inelastic: revenue rises with price", 150),
        ("unitary", "|E| = 1", "unitary: revenue is at its peak", 210),
        ("elastic", "|E| &gt; 1", "elastic: revenue falls with price", 270),
    ]
    rendered = []
    for name, formula, text, y in labels:
        rendered.append(
            f'<g opacity="0.18"><animate attributeName="opacity" dur="{loop}s" '
            f'repeatCount="indefinite" calcMode="discrete" keyTimes="{key_times}" values="{highlight(name)}"/>'
            f'<rect x="560" y="{y - 30}" width="370" height="46" rx="10" fill="{PANEL}" stroke="{RED}" stroke-opacity="0.5"/>'
            f'<text class="math" x="578" y="{y}" font-size="20" fill="{WHITE}">{formula}</text>'
            f'<text x="660" y="{y - 2}" font-size="14" fill="{SILVER}">{text}</text></g>'
        )

    ux, uy = to_px(unitary, a - b * unitary)
    ticks = "".join(
        f'<text x="{fmt(to_px(p, 0)[0])}" y="{y1 + 22}" font-size="12" fill="{MUTED}" text-anchor="middle">{p}</text>'
        for p in (0, 20, 40, 60, 80, 100)
    )
    body = f"""
<rect x="24" y="20" width="500" height="362" rx="14" fill="{PANEL}" stroke="{GRID}"/>
{grid_lines(x0, y0, x1, y1, 35)}
<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{AXIS}"/>
<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{AXIS}"/>
{ticks}
<text x="{x1}" y="{y1 + 40}" font-size="12" fill="{MUTED}" text-anchor="end">price P</text>
<text x="{x0 - 10}" y="{y0 - 14}" font-size="12" fill="{MUTED}">quantity Q</text>
<rect x="{fmt(origin_x)}" fill="{RED}" fill-opacity="0.16" stroke="{RED}" stroke-opacity="0.5">
  <animate attributeName="y" dur="{loop}s" repeatCount="indefinite" keyTimes="{key_times}" values="{rect_y}"/>
  <animate attributeName="height" dur="{loop}s" repeatCount="indefinite" keyTimes="{key_times}" values="{rect_h}"/>
  <animate attributeName="width" dur="{loop}s" repeatCount="indefinite" keyTimes="{key_times}" values="{rect_w}"/>
</rect>
<path d="{path_d(line)}" stroke="{RED}" stroke-width="4" stroke-linecap="round"/>
<line x1="{fmt(ux)}" y1="{fmt(uy)}" x2="{fmt(ux)}" y2="{y1}" stroke="{AMBER}" stroke-dasharray="4 5" stroke-opacity="0.7"/>
<text x="{fmt(ux + 6)}" y="{y1 - 8}" font-size="12" fill="{AMBER}">|E| = 1 at P ≈ {unitary:.0f}</text>
<circle r="8" fill="{WHITE}" stroke="{RED}" stroke-width="3">
  <animateMotion dur="{loop}s" repeatCount="indefinite" keyTimes="{key_times}" values="{motion}"/>
</circle>
<text x="{x0 + 230}" y="{y0 + 16}" font-size="13" fill="{RED_SOFT}">shaded area = revenue P·Q</text>
<text x="560" y="62" font-size="13" letter-spacing="3" fill="{RED}" font-weight="700">FROM MODEL TO ECONOMICS</text>
<text class="math" x="560" y="100" font-size="22" fill="{WHITE}">Q<tspan baseline-shift="sub" font-size="14">d</tspan> = {a:.0f} − {b:.2f} P</text>
<text class="math" x="760" y="100" font-size="22" fill="{WHITE}">E = (dQ/dP)·(P/Q)</text>
{''.join(rendered)}
<text x="560" y="350" font-size="13" fill="{MUTED}">Demand line fitted to MELBA predictions on the synthetic dataset.</text>
"""
    return svg(width, height, loop, "", body, "Demand curve, revenue, and price elasticity")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = fitted_models()
    figures = {
        "hero.svg": hero(data),
        "huber.svg": huber_figure(),
        "solvers.svg": solver_figure(),
        "training.svg": training_figure(data),
        "economics.svg": economics_figure(data),
    }
    for name, content in figures.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"wrote {OUT / name} ({len(content) / 1024:.1f} KiB)")
    print(f"demand: Qd = {data['demand_a']:.1f} - {data['demand_b']:.3f} P; metrics {data['metrics']}")


if __name__ == "__main__":
    main()
