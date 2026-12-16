"""Game-forward Cinema layout for audited ghost cohorts and recorded exploration."""

from functools import lru_cache

from PIL import Image, ImageDraw

from .cinema import FPS
from .cinema_visuals import (
    ACTIONS,
    BG,
    LINE,
    MUTED,
    ORANGE,
    TEAL,
    WHITE,
    neat_graph,
    panel,
    paragraph,
    text,
    tone,
)
from .ghost import (
    FADE_TICKS,
    IMPACT_FADE_TICKS,
    IMPACT_MARK_TICKS,
    IMPACT_POPUP_TICKS,
    Sprites,
    VisiblePose,
    at_tick,
    collisions,
    impact_opacity,
)

SIZE = (1920, 1080)
CANVAS = (1784, 446)
CY = 174
TITLE_FRAMES = 180
PALETTE = ("#f287a3", "#bdabff", "#7facff", "#54e1cc", "#ffc07d")
LABELS = ("0–25k", "50–100k", "200–400k", "500–900k", "1M")
IMPACT_RED = "#f04a61"


def stage_index(step):
    return sum(step >= threshold for threshold in (50_000, 200_000, 500_000, 1_000_000))


def color_for(record):
    person = record.get("person", {})
    return (
        PALETTE[(person["species"] - 1) % len(PALETTE)]
        if "species" in person
        else PALETTE[stage_index(record["step"])]
    )


def short_name(record, compact=False):
    if record["population"]:
        return f"#{record['person']['id']}"
    step = record["step"]
    suffix = "1M" if step == 1_000_000 else f"{step // 1000}k"
    if compact:
        return f"{record['model'].replace('HDDQN-D', 'HD-D')}  {suffix}"
    return f"{record['model']}   {step:,} 遷移"


def bitmap(draw, x, y, values):
    for i, value in enumerate(values):
        col, row = i % 32, i // 32
        left, top = x + col * 16, y + row * 9
        draw.rectangle((left, top, left + 13, top + 7), fill=tone(value, 1.0))


def scores(draw, x, y, values, actual):
    for i, name in enumerate(ACTIONS):
        bx = x + i * 191
        c = TEAL if i == actual else MUTED
        text(draw, bx, y, name, 18, c, "mono")
        text(draw, bx, y + 25, f"{values[i]:+.3f}", 27, WHITE if i == actual else MUTED, "mono")


class GhostStudio:
    def __init__(self, shot, camera_path, camera, members, sprites, single=None, graphs=None):
        self.shot = shot
        self.camera_path = camera_path
        self.camera = camera
        self.actors = members
        self.sprites = sprites if isinstance(sprites, Sprites) else Sprites(sprites)
        self.single = single
        self.graphs = graphs or {}
        self.ids = tuple(members)
        self.cohort = tuple(members[name][0] for name in self.ids)
        self.ends = tuple(r["ticks"] for r in self.cohort)
        self.collided = tuple(r["reason"] == "collision" for r in self.cohort)
        self.impacts = bool(shot.get("impact")) and single is None
        self.collisions = collisions(members) if self.impacts else {}
        self.board = lru_cache(maxsize=48)(self.board)

    def alive(self, tick):
        return tuple(
            last > tick or (last == tick and not crash)
            for last, crash in zip(self.ends, self.collided, strict=True)
        )

    def focus(self, tick, alive):
        picks = self.shot.get("focus", [])
        requested = [name for start, name in picks if tick >= start]
        if requested and requested[-1] in self.ids:
            idx = self.ids.index(requested[-1])
            if alive[idx] or (
                not self.impacts and self.collided[idx] and tick <= self.ends[idx] + FADE_TICKS
            ):
                return idx
        candidates = [i for i, yes in enumerate(alive) if yes]
        return max(candidates, key=lambda idx: self.cohort[idx]["step"], default=None)

    def pose(self, index, tick, focus):
        frames = self.actors[self.ids[index]][1]
        if self.impacts and self.collided[index] and tick >= self.ends[index]:
            age = tick - self.ends[index]
            return VisiblePose(frames[-1], impact_opacity(age)) if age < IMPACT_FADE_TICKS else None
        return at_tick(frames, tick, 0.96 if index == focus else 0.28)

    def recent_impact(self, tick):
        return next(
            (
                self.collisions[t]
                for t in range(tick, tick - IMPACT_POPUP_TICKS, -1)
                if t in self.collisions
            ),
            None,
        )

    def board(self, alive, focus):
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        panel(draw, (58, 78, 1862, 633))
        panel(draw, (58, 654, 1192, 982))
        panel(draw, (1207, 654, 1862, 982))
        draw.line((58, 1000, 1862, 1000), fill=LINE)
        text(draw, 60, 28, self.shot["strap"], 23, TEAL, "bold")
        text(
            draw,
            1860,
            29,
            "独立Chrome走行を同期・合成" if not self.single else "公式Chromeの保存走行",
            21,
            MUTED,
            anchor="rt",
        )
        paragraph(draw, (60, 1019), 1770, self.shot["subtitle"], 27, WHITE)
        if self.single:
            return image

        text(draw, 76, 676, self.shot.get("roster", "参加モデル / 生存・脱落"), 25, WHITE, "bold")
        columns = 8 if len(self.ids) != 14 else 7
        width = (1100 - 5 * (columns - 1)) // columns
        for i, (record, visible) in enumerate(zip(self.cohort, alive, strict=True)):
            col, row = i % columns, i // columns
            x, y = 76 + col * (width + 5), 720 + row * 46
            c = color_for(record)
            frame = (x, y, x + width, y + 38)
            dropped = self.impacts and not visible
            draw.rounded_rectangle(
                frame,
                radius=7,
                fill="#202124"
                if dropped
                else "#263b4c"
                if focus == i
                else "#1b2736"
                if visible
                else "#101620",
                outline=c if focus == i else LINE,
            )
            if dropped:
                draw.line((x + 8, y + 15, x + 15, y + 22), fill="#818186", width=2)
                draw.line((x + 15, y + 15, x + 8, y + 22), fill="#818186", width=2)
            else:
                draw.ellipse((x + 7, y + 15, x + 15, y + 23), fill=c if visible else "#465465")
            text(
                draw,
                x + 20,
                y + 10,
                short_name(record, compact=True),
                15,
                "#85858b" if dropped else WHITE if visible else MUTED,
                "mono",
            )
            if record["population"] and "species" in record["person"]:
                text(
                    draw,
                    x + width - 9,
                    y + 10,
                    f"S{record['person']['species']}",
                    15,
                    c if visible else MUTED,
                    "mono",
                    "rt",
                )
        if not self.shot.get("population"):
            for i, (c, label) in enumerate(zip(PALETTE, LABELS, strict=True)):
                x = 78 + 125 * i
                draw.rounded_rectangle((x, 956, x + 10, 966), radius=3, fill=c)
                text(draw, x + 15, 949, label, 17, MUTED, "mono")
        else:
            text(draw, 78, 948, self.shot.get("generation_note", ""), 18, MUTED)
        return image

    def render(self, frame, tick):
        if self.single:
            return self.render_single(frame, tick)
        alive = self.alive(tick)
        focus = self.focus(tick, alive)
        image = self.board(alive, focus).copy()
        paint = ImageDraw.Draw(image)
        state = self.camera[tick]["state"]
        with Image.open(self.camera_path / f"{tick:05}.png") as still:
            native = still.convert("RGBA")
        ghosts = Image.new("RGBA", native.size)
        fallen = Image.new("RGBA", native.size) if self.impacts else None
        strongest = 0.0
        for i, record in enumerate(self.cohort):
            if i == focus:
                continue
            pose = self.pose(i, tick, focus)
            if pose:
                impact = fallen is not None and pose.frame["state"]["crashed"]
                layer = fallen if impact else ghosts
                color = IMPACT_RED if impact else color_for(record)
                self.sprites.paint(layer, pose.frame["poses"], color=color, opacity=pose.opacity)
                if impact:
                    strongest = max(strongest, pose.opacity)
        if fallen is not None:
            cap = round(255 * strongest)
            fallen.putalpha(fallen.getchannel("A").point(lambda value: min(value, cap)))
            native.alpha_composite(fallen)
        ghosts.putalpha(ghosts.getchannel("A").point(lambda value: min(value, 161)))
        native.alpha_composite(ghosts)
        if focus is not None:
            record, frames = self.actors[self.ids[focus]]
            pose = self.pose(focus, tick, focus)
            if pose:
                self.sprites.paint(
                    native,
                    pose.frame["poses"],
                    color="#06645a" if not state["night"] else TEAL,
                    opacity=pose.opacity,
                )
            self.focus_panel(paint, record, frames[min(tick, len(frames) - 1)])
        else:
            text(paint, 1229, 679, "この走行の全個体が終了", 30, TEAL, "bold")
        image.paste(native.convert("RGB").resize(CANVAS, Image.Resampling.NEAREST), (68, CY))
        self.game_chrome(image, paint, frame, tick, state, sum(alive), len(alive), focus)
        if not self.shot.get("hide_event"):
            self.events(paint, tick)
        return image

    def impact_overlays(self, image, draw, event, tick, alive, count):
        age = tick - event.tick
        label = f"−{event.count}  {'同時脱落' if event.count > 1 else '脱落'}"
        # The displayed value is always current. Only its size and decoration move.
        emphasis = max(0, 14 - age) / 14
        text(
            draw,
            765,
            110 - round(4 * emphasis),
            f"生存 {alive:02}/{count:02}",
            28 + round(6 * emphasis),
            WHITE if age < 6 else TEAL,
            "bold",
        )
        y = 146 + round(7 * max(0, 1 - age / 10))
        draw.rounded_rectangle(
            (765, y - 3, 952, y + 22), radius=7, fill="#54232f" if age < 24 else "#35232c"
        )
        text(draw, 778, y, label, 17, "#ffb1ba", "bold")
        if age >= IMPACT_MARK_TICKS:
            return
        alpha = round(255 * min(1, (IMPACT_MARK_TICKS - age) / 10))
        patch = Image.new("RGBA", (50, 50))
        marker = ImageDraw.Draw(patch)
        for line in ((9, 9, 41, 41), (9, 41, 41, 9)):
            marker.line(line, fill=(39, 17, 27, alpha), width=9)
        for line in ((9, 9, 41, 41), (9, 41, 41, 9)):
            marker.line(line, fill=(255, 78, 99, alpha), width=5)
        for x, y in event.markers:
            position = (68 + round(x * CANVAS[0] / 600) - 25, CY + round(y * CANVAS[1] / 150) - 25)
            image.paste(patch, position, patch)

    def events(self, draw, tick):
        eclipsed = [
            (r["ticks"], r)
            for r in self.cohort
            if r["reason"] == "collision" and r["ticks"] <= tick
        ]
        if eclipsed:
            _, item = max(eclipsed, key=lambda v: (v[0], v[1]["id"]))
            recent = "最終脱落  " + short_name(item, compact=True) + f"　{item['score']:,}点"
            text(draw, 1167, 683, recent, 19, ORANGE, anchor="rt")

    def game_chrome(self, image, draw, frame, tick, state, alive, count, focus):
        text(draw, 77, 104, self.shot["title"], 36, WHITE, "bold")
        event = self.recent_impact(tick) if self.impacts else None
        metrics = (
            (765, f"生存 {alive:02}/{count:02}" if count > 1 else "保存走行", TEAL),
            (1012, f"脱落 {count - alive:02}" if count > 1 else "探索トレース", MUTED),
            (1263, f"{tick / FPS:06.2f}s", WHITE),
            (1474, f"{state['score']:,}点", WHITE),
            (1713, self.shot["speed"], MUTED),
        )
        for x, value, c in metrics:
            if x == 765 and event:
                continue
            text(draw, x, 110, value, 28, c, "bold")
        text(draw, 1830, 145, f"速度 {state['speed']:.2f} px/tick", 16, MUTED, "mono", "rt")
        title = self.shot.get("over_game")
        if title and frame < TITLE_FRAMES:
            top = Image.new(
                "RGBA",
                (811, 104),
                (10, 18, 27, min(200, (frame + 1) * 17, (TITLE_FRAMES - frame) * 16)),
            )
            draw_title = ImageDraw.Draw(top)
            text(draw_title, 23, 20, title, 47, WHITE, "bold")
            image.paste(top, (520, 210), top)
        if self.shot.get("cut") and frame < 18:
            glow = max(1, 6 - frame // 3)
            draw.rectangle((67, CY - 1, 1852, CY + 446), outline=TEAL, width=glow)
        if event:
            self.impact_overlays(image, draw, event, tick, alive, count)
        if focus is not None:
            featured = self.cohort[focus]
            text(
                draw,
                1817,
                598,
                "注目  " + short_name(featured, compact=True),
                20,
                "#51c5b4" if state["night"] else "#055d53",
                "bold",
                "rt",
            )

    def focus_panel(self, draw, record, row):
        person = record.get("person")
        title = short_name(record)
        if person:
            title = f"{record['model']}  第{record['generation']}世代  {title}"
        text(draw, 1228, 676, title, 28, TEAL, "bold")
        nn = row["nn"]
        if person:
            parent = person.get("parents", [person.get("parent_id")])
            labels = ", ".join(str(x) for x in parent if x is not None) or "—"
            title = f"親 {labels}　学習時の適応度 {person['fitness']:,.1f}"
            text(draw, 1228, 727, title, 23, WHITE)
        else:
            text(draw, 1228, 723, "27 → 64 → 64 → 3  /  評価・greedy", 23, MUTED)
        if record["format"] == "variable_neat":
            structure = person["structure"]
            variant = person["mutation"]
            added = ", ".join(map(str, variant["nodes_added"])) or "—"
            text(
                draw,
                1228,
                766,
                f"種 {person['species']}  隠れ {structure['hidden']}  追加ノード {added}",
                22,
                MUTED,
            )
            if record["id"] in self.graphs:
                graph, prior = self.graphs[record["id"]]
                neat_graph(draw, graph, nn, (1233, 800, 1821, 969), compare=prior)
            return
        if not nn:
            status = (
                f"衝突　{row['state']['score']:,}点"
                if row["state"]["crashed"]
                else "保存個体の状態"
            )
            text(draw, 1228, 805, status, 27, ORANGE)
            return
        text(draw, 1228, 765, "隠れ層1　64活性", 17, MUTED)
        bitmap(draw, 1228, 790, nn["first"])
        text(draw, 1228, 823, "隠れ層2　64活性", 17, MUTED)
        bitmap(draw, 1228, 850, nn["second"])
        text(draw, 1228, 884, "行動スコア" if person else "Q値 / 点灯は実行行動", 17, MUTED)
        scores(draw, 1228, 911, nn["scores"], row["action"])

    def render_single(self, frame, tick):
        image = self.board((), None).copy()
        draw = ImageDraw.Draw(image)
        game = self.single
        state = game.state(tick)
        row = game.network(tick)
        image.paste(game.rgb(tick, CANVAS), (68, CY))
        self.game_chrome(image, draw, frame, tick, state, 1, 1, None)
        text(draw, 82, 687, "HDDQN-D　学習中の保存済み探索リプレイ", 30, TEAL, "bold")
        text(draw, 82, 747, "27観測 → 隠れ64＋64 → NOOP・JUMP・DUCK", 29, WHITE)
        text(draw, 82, 805, "記録した行動が固定された区間と、greedyに戻る区間を表示", 24, MUTED)
        if row:
            note = {"start": "探索開始", "hold": "探索保持", "greedy": "greedy"}[
                row.get("source", "greedy")
            ]
            text(
                draw,
                82,
                888,
                f"実行 {ACTIONS[game.action(tick)]}   /   {note}   /   残り {row.get('hold_remaining', 0)} tick",
                32,
                ORANGE if note != "greedy" else TEAL,
                "bold",
            )
            text(draw, 1228, 680, "保存済みNN活性", 26, TEAL, "bold")
            bitmap(draw, 1228, 746, row["hidden1"])
            bitmap(draw, 1228, 797, row["hidden2"])
            scores(draw, 1228, 888, row["q"], game.action(tick))
        return image
