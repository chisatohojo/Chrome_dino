"""CINEMA charts and model displays built from archived measurements."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from .cinema import subtitle_lines
from .genetic_training import read

BG = "#0c111b"
PANEL = "#141d2b"
PLOT = "#101926"
LINE = "#2e4152"
WHITE = "#f3f7ff"
MUTED = "#a2b4c8"
TEAL = "#54e1cc"
ORANGE = "#ffb375"
PINK = "#ee8bac"
ACTIONS = ("NOOP", "JUMP", "DUCK")
CONV_SCALE = (1.0, 1.5, 2.0)
RESEARCH = Path("docs/results/phase6")


@lru_cache(maxsize=48)
def face(size, style="regular"):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = {"regular": "meiryo.ttc", "bold": "meiryob.ttc", "mono": "consola.ttf"}
    path = fonts / names[style]
    if not path.is_file():
        raise FileNotFoundError(f"required installed system font: {names[style]}")
    return ImageFont.truetype(str(path), size)


def text(draw, x, y, value, size=25, color=WHITE, style="regular", anchor="lt"):
    content = str(value)
    if style == "mono" and any(ord(character) >= 0x3000 for character in content):
        style = "regular"
    draw.text((x, y), content, font=face(size, style), fill=color, anchor=anchor)


def panel(draw, rect, color=PANEL):
    draw.rounded_rectangle(rect, radius=18, fill=color, outline=LINE, width=1)


def paragraph(draw, point, width, message, size=25, color=MUTED):
    font = face(size)
    for index, line in enumerate(subtitle_lines(message, font.getlength, width)):
        text(draw, point[0], point[1] + index * (size + 7), line, size, color)


def magnitude(value, ceiling):
    return min(abs(float(value)) / ceiling, 1.0)


def tone(value, ceiling=1.0):
    strength = magnitude(value, ceiling)
    base = (34, 50, 68)
    target = (84, 225, 204) if value >= 0 else (238, 139, 172)
    return tuple(round(a + (b - a) * strength) for a, b in zip(base, target, strict=True))


def action_values(draw, values, greedy, x, y, caption):
    text(draw, x, y, caption, 22, MUTED)
    extent = max(max(abs(float(v)) for v in values), 0.001)
    for index, (action, value) in enumerate(zip(ACTIONS, values, strict=True)):
        dy = y + 38 + 36 * index
        text(draw, x, dy, action, 25, WHITE if index == greedy else MUTED, "mono")
        track = x + 128
        draw.line((track, dy + 12, track + 245, dy + 12), fill=LINE, width=5)
        draw.line((track + 122, dy + 5, track + 122, dy + 19), fill=MUTED, width=1)
        endpoint = track + 122 + int(value / extent * 114)
        draw.line((track + 122, dy + 12, endpoint, dy + 12), fill=tone(value, extent), width=7)
        text(
            draw,
            x + 460,
            dy,
            f"{value:+.3f}",
            25,
            TEAL if index == greedy else WHITE,
            "mono",
            anchor="rt",
        )


def mlp_edges(record, model, mode):
    if record["model_format"] == "fixed_ga":
        arrays = [layer[0] for layer in model.layers]
    else:
        arrays = [
            layer.weight.detach().cpu().numpy()
            for layer in (model.first, model.second, model.output)
        ]
    limit = 24 if mode == "all" else 14
    return [
        [
            (int(j), int(i), float(w[i, j]))
            for i, j in zip(
                *np.unravel_index(np.argsort(np.abs(w), axis=None)[-limit:], w.shape), strict=True
            )
        ]
        for w in arrays
    ]


def mlp(draw, trace, edges, mode, bounds, ga=False):
    x, y, right, bottom = bounds
    text(draw, x + 20, y + 20, "NETWORK  /  27 → 64 → 64 → 3", 28, WHITE, "bold")
    text(draw, x + 20, y + 62, "重みの大きい接続を表示　赤紫＝負の寄与", 22, MUTED)
    left = x + 24
    if trace is None:
        text(draw, left, y + 138, "終端状態", 30, TEAL, "bold")
        text(draw, left, y + 190, "次の行動の推論はありません", 24, MUTED)
        return
    values = [
        trace["observation"],
        trace["hidden1"],
        trace["hidden2"],
        trace["action_scores" if ga else "q"],
    ]
    centers = [left + 42, left + 204, left + 369, min(right - 58, left + 534)]
    low, high = y + 144, bottom - 222
    points = []
    for col, (cx, activations) in enumerate(zip(centers, values, strict=True)):
        if mode == "summary" and col in (1, 2):
            selected = sorted(np.argsort(np.abs(activations))[-9:])
        elif mode == "summary" and col == 0:
            selected = list(range(27))
        else:
            selected = range(len(activations))
        ys = np.linspace(low + 8, high - 8, len(selected))
        points.append({int(node): (cx, int(py)) for node, py in zip(selected, ys, strict=True)})
    for i, cols in enumerate(edges):
        for src, dst, weight in cols:
            if src in points[i] and dst in points[i + 1]:
                source = values[i][src]
                color = tone(source * weight if source else weight * 0.08, 0.9)
                draw.line(
                    (*points[i][src], *points[i + 1][dst]),
                    fill=color,
                    width=1 + int(2 * magnitude(weight, 0.8)),
                )
    titles = ("INPUT 27", "HIDDEN 64", "HIDDEN 64", "OUT 3")
    for col, (cx, nodes) in enumerate(zip(centers, points, strict=True)):
        text(draw, cx, y + 111, titles[col], 19, MUTED, "mono", anchor="mt")
        dot = 3 if len(nodes) > 28 else 5
        for index, (px, py) in nodes.items():
            value = values[col][index]
            draw.ellipse((px - dot, py - dot, px + dot, py + dot), fill=tone(value, 0.75))
            if mode == "summary" and col in (1, 2):
                text(draw, px + 10, py, f"{index:02} {value:.2f}", 17, MUTED, "mono", anchor="lm")
    greedy = trace.get("greedy", trace["action"])
    action_values(
        draw,
        values[-1],
        greedy,
        left,
        bottom - 169,
        "行動スコア" if ga else "Q値  /  greedy候補を強調",
    )
    source = trace.get("source", "greedy")
    text(
        draw,
        left,
        bottom - 20,
        f"greedy {ACTIONS[greedy]}   実行 {ACTIONS[trace['action']]}   {source}   残り {trace.get('hold_remaining', 0)} tick",
        19,
        MUTED,
        "mono",
        anchor="lb",
    )


def heat_image(array, ceiling):
    value = np.clip(array / ceiling, 0, 1)
    rgb = np.stack((18 + 65 * value, 27 + 200 * value, 44 + 166 * value), axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))


def cnn(image, draw, media, tick, mode, bounds):
    x, y, right, bottom = bounds
    text(draw, x + 20, y + 20, "PIXEL POLICY  /  4 × 50 × 200", 28, WHITE, "bold")
    stack, layers = media.cnn(tick)
    width = (right - x - 52) // 4
    for i, offset in enumerate((12, 8, 4, 0)):
        px = x + 20 + i * (width + 4)
        text(draw, px, y + 69, f"−{offset} tick" if offset else "現在", 20, MUTED)
        thumb = (
            Image.fromarray(stack[i])
            .convert("RGB")
            .resize((width, width // 4), Image.Resampling.NEAREST)
        )
        image.paste(thumb, (px, y + 101))
    if layers is None:
        text(draw, x + 20, y + 198, "終端状態", 28, TEAL)
        return
    for index, (layer, ceiling) in enumerate(zip(layers[:3], CONV_SCALE, strict=True)):
        dy = y + 163 + index * 111
        channels, h, w = layer.shape
        text(
            draw,
            x + 20,
            dy,
            f"CONV {index + 1}   {channels} × {h} × {w}   scale 0–{ceiling:g}",
            21,
            MUTED,
            "mono",
        )
        amount = channels if mode == "all" else 6
        columns = 16 if mode == "all" else 6
        tile = (right - x - 47) // columns
        height = 28 if mode == "all" else 51
        for j in range(amount):
            pixels = heat_image(layer[j], ceiling).resize(
                (tile - 4, height), Image.Resampling.BILINEAR
            )
            image.paste(
                pixels, (x + 20 + j % columns * tile, dy + 32 + j // columns * (height + 3))
            )
    hy = y + 503
    text(draw, x + 20, hy, "FC64 活性", 23, MUTED)
    cell = (right - x - 60) // 32
    for idx, value in enumerate(layers[3]):
        px = x + 20 + idx % 32 * cell
        py = hy + 32 + idx // 32 * 15
        draw.rectangle((px, py, px + cell - 3, py + 12), fill=tone(value, 1.0))
    trace = media.network(tick)
    action_values(
        draw, layers[-1], trace["greedy"], x + 20, bottom - 178, "Q値  /  固定チャンネル順"
    )


def neat_graph(draw, graph, row, bounds, *, compare=None):
    x, y, right, bottom = bounds
    connections = graph["connections"]
    nodes = {item["id"] for item in graph["nodes"]}
    prior_nodes = {item["id"] for item in compare["nodes"]} if compare else set(nodes)
    current = {item["innovation"]: item for item in connections}
    prior = {item["innovation"]: item for item in compare["connections"]} if compare else current
    old_edges = [
        item
        for key, item in prior.items()
        if key not in current or not current[key]["enabled"] and item["enabled"]
    ]
    new_edges = {
        key
        for key, item in current.items()
        if item["enabled"] and (key not in prior or not prior[key]["enabled"])
    }
    hidden = sorted((nodes | prior_nodes) - set(graph["outputs"]))
    columns = (graph["inputs"], hidden, graph["outputs"])
    top = y + 54
    coordinates = {}
    for i, column in enumerate(columns):
        cx = x + 19 + i * (right - x - 38) // 2
        for name, py in zip(column, np.linspace(top + 8, bottom - 22, len(column)), strict=True):
            coordinates[name] = (cx, int(py))
    active = row.get("nodes", {}) if row else {}
    if compare:
        for connection in old_edges:
            a, b = coordinates[connection["source"]], coordinates[connection["target"]]
            for pos in range(0, 10, 2):
                dots = [
                    tuple(round(s + (t - s) * k / 10) for s, t in zip(a, b, strict=True))
                    for k in (pos, pos + 1)
                ]
                draw.line(dots, fill=PINK, width=2)
    for item in connections:
        a, b = coordinates[item["source"]], coordinates[item["target"]]
        if item["enabled"]:
            fresh = item["innovation"] in new_edges
            signal = float(active.get(str(item["source"])) or 0) * item["weight"]
            color = ORANGE if fresh else tone(signal or item["weight"] * 0.13, 1.5)
            draw.line(
                (*a, *b), fill=color, width=1 + int(2 * magnitude(item["weight"], 2.0)) + int(fresh)
            )
        elif not compare:
            draw.line((*a, *b), fill="#303446", width=1)
    for name, (px, py) in coordinates.items():
        c = ORANGE if name in nodes - prior_nodes else tone(float(active.get(str(name)) or 0), 1)
        radius = 4 if name < 0 else 8
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=c, outline=MUTED)
        if name in hidden:
            text(draw, px + 11, py, str(name), 17, WHITE, "mono", anchor="lm")
    mark = (
        "追加 "
        + ",".join(map(str, sorted(new_edges)))
        + "   無効化 "
        + ",".join(str(item["innovation"]) for item in old_edges)
    )
    text(
        draw,
        x + 11,
        y + 13,
        ("Innovation " + mark).rstrip() if compare else "入力 → 隠れノード → 行動スコア",
        19,
        MUTED,
    )


class Research:
    def __init__(self):
        self.frozen = read(RESEARCH / "frozen.json")
        self.metrics = read(RESEARCH / "metrics.json")
        self.history = read(RESEARCH / "learning.json")
        self.per = read(Path("docs/results/phase3-3/priority.json"))
        self.curves = self.history["development"]

    def candidate(self, asset):
        return next(
            (
                c
                for c in self.frozen["candidates"]
                if c["name"] == asset["model_id"]
                and c["sha256"] == asset["model_sha256"]
                and c["role"] == asset["role"]
                and c["budget"] == asset["budget"]
            ),
            None,
        )

    def median(self, asset):
        candidate = self.candidate(asset)
        return self.metrics["policies"][candidate["policy"]]["median"] if candidate else None

    def family(self, name, key):
        return next(
            r[key]
            for r in self.metrics["families"]
            if r["family"] == name and r["role"] == "selected" and r["budget"] == 1_000_000
        )

    def curve(self, draw, rectangle, name, step, budget):
        x, y, right, bottom = rectangle
        panel(draw, rectangle)
        points = [
            p for p in self.curves.get(name, {}).get("8", ()) if not budget or p["step"] <= budget
        ]
        text(draw, x + 20, y + 12, "開発8コース  /  スコア中央値・実測保存点", 25, WHITE, "bold")
        if not points:
            text(draw, x + 20, y + 70, "学習曲線の対象外", 23, MUTED)
            return
        lo, hi = y + 69, bottom - 34
        scale_x = budget or max(max(p["step"] for p in points), 1)
        scale_y = max(max(p["median"] for p in points) * 1.07, 50)
        left, xmax = x + 67, right - 30
        for k in range(3):
            yy = hi - (hi - lo) * k / 2
            draw.line((left, yy, xmax, yy), fill=LINE, width=1)
            text(draw, left - 12, yy, f"{scale_y * k / 2:.0f}", 17, MUTED, "mono", anchor="rm")
        pts = [
            (
                left + (xmax - left) * min(p["step"], scale_x) / scale_x,
                hi - (hi - lo) * p["median"] / scale_y,
            )
            for p in points
        ]
        if len(pts) > 1:
            draw.line(pts, fill=TEAL, width=2)
        for xx, yy in pts:
            draw.ellipse((xx - 3, yy - 3, xx + 3, yy + 3), fill=TEAL)
        if step is not None and step <= scale_x:
            selected = left + (xmax - left) * step / scale_x
            draw.line((selected, lo, selected, hi), fill=ORANGE, width=2)
        text(draw, left, bottom - 15, "0", 17, MUTED, "mono", anchor="lb")
        text(draw, xmax, bottom - 15, f"{scale_x:,} transitions", 17, MUTED, "mono", anchor="rb")
