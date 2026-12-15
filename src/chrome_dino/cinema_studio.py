"""Compose Cinema frames from native images, archival charts and NN measurements."""

from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .cinema import FPS
from .cinema_visuals import (
    ACTIONS,
    BG,
    LINE,
    MUTED,
    ORANGE,
    PLOT,
    TEAL,
    WHITE,
    cnn,
    mlp,
    mlp_edges,
    neat_graph,
    panel,
    paragraph,
    text,
)
from .genetic_training import read

SIZE = (1920, 1080)
POLICY_PANEL = (1200, 173, 1856, 923)
METHODS = ("DQN", "DDQN", "HDDQN", "G995", "PER", "GA", "NEAT", "CNN")


@lru_cache(maxsize=12)
def ga_generation(run, generation):
    return read(Path("outputs/phase4-0") / run / "generations" / f"{generation:05d}.json")


def header(draw, scene, label):
    draw.rectangle((64, 41, 78, 67), fill=TEAL)
    text(draw, 96, 43, "CHROME DINO   /   AI RESEARCH CINEMA", 24, TEAL, "mono")
    text(draw, 1854, 43, label, 23, MUTED, "mono", anchor="rt")
    text(draw, 64, 84, scene.title, 47, WHITE, "bold")
    draw.line((64, 154, 1856, 154), fill=LINE, width=1)


def footer(draw, scene):
    draw.line((64, 946, 1856, 946), fill=LINE, width=1)
    paragraph(draw, (64, 963), 1740, scene.subtitle, 29, WHITE)
    text(draw, 64, 1042, "公式Chromeの映像  /  保存済み方策の再生  /  独立研究", 20, MUTED)
    text(draw, 1856, 1042, "1080 / 60", 20, MUTED, "mono", anchor="rt")


def native(image, draw, media, tick, rectangle):
    x, y, right, _bottom = rectangle
    panel(draw, rectangle, PLOT)
    width = right - x - 24
    dims = width, width // 4
    image.paste(media.rgb(tick, dims), (x + 12, y + 48))
    text(draw, x + 14, y + 15, "公式ゲーム画面", 21, MUTED)
    state = media.state(tick)
    text(draw, right - 14, y + 15, "夜間" if state["night"] else "昼間", 21, TEAL, anchor="rt")


def field(draw, bounds, caption, value, *, color=WHITE):
    x, y, _right, bottom = bounds
    panel(draw, bounds)
    text(draw, x + 16, y + 12, caption, 20, MUTED)
    text(draw, x + 16, bottom - 11, value, 32, color, "bold", anchor="lb")


def game_fields(draw, media, tick, x, y, width, rate, holding):
    state = media.state(tick)
    chosen = media.action(tick)
    fields = (
        ("ゲームスコア", f"{state['score']:,}", TEAL),
        ("ゲーム内時間", f"{tick / FPS:06.2f}s", WHITE),
        ("速度 px/tick", f"{state['speed']:.2f}", WHITE),
        ("実行行動", ACTIONS[chosen] if chosen is not None else "終了", WHITE),
    )
    for index, (title, value, color) in enumerate(fields):
        span = (width - 36) // 4
        px = x + index * (span + 12)
        field(draw, (px, y, px + span, y + 93), title, value, color=color)
    text(
        draw,
        x,
        y + 108,
        f"TICK {tick:05d}   /   {float(rate):g}×" + ("   /   静止" if holding else ""),
        22,
        MUTED,
        "mono",
    )


class Studio:
    def __init__(self, scene, media, research, name):
        self.scene = scene
        self.media = media
        self.research = research
        self.name = name
        self.edges = {
            key: mlp_edges(item.record, item.model, scene.network)
            for key, item in media.items()
            if item.kind in ("fixed_mlp", "fixed_ga")
        }

    @cached_property
    def background(self):
        picture = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(picture)
        header(draw, self.scene, self.name)
        footer(draw, self.scene)
        if self.scene.layout in ("title", "research"):
            self.research_panel(draw)
        elif self.scene.layout == "split":
            panel(draw, (64, 454, 1856, 924))
        else:
            item = self.media[self.scene.tracks[0].asset]
            data = item.record
            panel(draw, POLICY_PANEL)
            title = (
                f"{data['model_id']}   /   保存点 {data['training_transitions']:,}"
                if data["training_transitions"] is not None
                else f"{data['model_id']}   /   既存ベースライン"
            )
            text(draw, 64, 687, title, 25, WHITE, "bold")
            budget = data["budget"]
            scope = f"予算 {budget:,} 遷移" if budget else "保存済みの成長資料"
            if data["generation"] is not None:
                scope += f"    世代 {data['generation']}"
            value = self.research.median(data)
            if value is not None:
                scope += f"    最終128コース中央値 {value:,.1f}"
            text(draw, 64, 729, scope, 22, MUTED)
            self.research.curve(
                draw, (64, 773, 1168, 923), data["model_id"], data["training_transitions"], budget
            )
        return picture

    def render(self, frame, size=SIZE):
        pic = self.background.copy()
        draw = ImageDraw.Draw(pic)
        if self.scene.layout == "split":
            self.split(pic, draw, frame)
        elif self.scene.tracks:
            self.policy(pic, draw, frame)
        if frame < self.scene.transition:
            pic = Image.blend(Image.new("RGB", SIZE, BG), pic, (frame + 1) / self.scene.transition)
        return pic if size == SIZE else pic.resize(size, Image.Resampling.LANCZOS)

    def policy(self, pic, draw, frame):
        track = self.scene.tracks[0]
        media = self.media[track.asset]
        tick = track.tick(frame)
        native(pic, draw, media, tick, (64, 173, 1168, 506))
        game_fields(draw, media, tick, 64, 531, 1104, track.rate, track.holding(frame))
        trace = media.network(tick)
        if media.kind == "pixel_cnn":
            cnn(pic, draw, media, tick, self.scene.network, POLICY_PANEL)
        elif media.kind == "variable_neat":
            self.neat_policy(draw, media, trace)
        elif media.kind == "baseline_rule":
            text(draw, 1228, 212, "RULE v2", 41, WHITE, "bold")
            paragraph(
                draw,
                (1228, 303),
                575,
                "速度、障害物の距離・高さ、恐竜の姿勢からジャンプやしゃがみを決める固定ルール。",
                29,
            )
            text(draw, 1228, 513, f"{self.research.median(media.record):,.1f}", 65, TEAL, "mono")
            text(draw, 1228, 598, "最終128コースの中央値", 27, MUTED)
        else:
            media.action(tick, trace)
            mlp(
                draw,
                trace,
                self.edges[track.asset],
                self.scene.network,
                POLICY_PANEL,
                media.kind == "fixed_ga",
            )
        if trace and trace.get("source") in ("start", "hold"):
            note = "探索の記録  /  " + ("新しい行動" if trace["source"] == "start" else "行動保持")
            text(draw, 1168, 650, note, 21, ORANGE, anchor="rt")
        elif media.kind != "baseline_rule":
            text(draw, 1168, 650, "評価走行  /  greedy", 21, TEAL, anchor="rt")
        course = media.record.get("course")
        if course:
            scope = "公開検証走行"
            if media.record["end_reason"] == "step_limit":
                scope = f"COURSE {course}    LIMIT {media.record['verified_ticks']:,}"
            text(
                draw,
                1168,
                691,
                scope,
                20,
                ORANGE,
                "mono",
                anchor="rt",
            )

    def neat_policy(self, draw, media, row):
        individual = media.checkpoint["individual"]
        text(draw, 1224, 192, f"NEAT  /  種 {individual['species']}", 32, WHITE, "bold")
        text(
            draw,
            1224,
            240,
            f"個体 {individual['id']}   親 {', '.join(map(str, individual['parents']))}",
            23,
            MUTED,
        )
        neat_graph(draw, media.checkpoint["graph"], row, (1221, 290, 1828, 727))
        if row:
            from .cinema_visuals import action_values

            action_values(draw, row["action_scores"], row["action"], 1230, 747, "行動スコア")

    def split(self, pic, draw, frame):
        sources = [self.media[track.asset] for track in self.scene.tracks]
        for i, (track, media) in enumerate(zip(self.scene.tracks, sources, strict=True)):
            x = 64 + 910 * i
            tick = track.tick(frame)
            native(pic, draw, media, tick, (x, 173, x + 882, 437))
            state = media.state(tick)
            action = media.action(tick)
            chosen = ACTIONS[action] if action is not None else "終了"
            data = media.record
            scope = "公開開発" if data["source"] == "Phase 7 verified replay" else "保存走行"
            text(
                draw,
                x + 228,
                189,
                f"{data['model_id']}   {state['score']:,}点   {tick / FPS:05.2f}s   {float(track.rate):g}×"
                + ("  静止" if track.holding(frame) else ""),
                19,
                WHITE,
                "mono",
            )
            text(
                draw,
                x + 12,
                437,
                f"{scope}  /  TICK {tick:05d}  /  {state['speed']:.2f} px/tick  /  {chosen}"
                f"  /  保存点 {data['training_transitions']:,}",
                16,
                MUTED,
                "mono",
            )
        kinds = {media.kind for media in sources}
        if kinds == {"variable_neat"}:
            first = sources[0].checkpoint["graph"]
            for i, (track, media) in enumerate(zip(self.scene.tracks, sources, strict=True)):
                x = 82 + i * 907
                unit = media.checkpoint["individual"]
                score = media.network(track.tick(frame))
                text(
                    draw,
                    x,
                    472,
                    f"個体 {unit['id']}   種 {unit['species']}   隠れ {unit['structure']['hidden']}",
                    28,
                    TEAL,
                    "bold",
                )
                connections = unit["structure"]["evaluated_connections"]
                text(
                    draw,
                    x,
                    519,
                    f"世代 {media.checkpoint['generation']}   評価接続 {connections}   親 {', '.join(map(str, unit['parents']))}",
                    21,
                    MUTED,
                )
                neat_graph(
                    draw,
                    media.checkpoint["graph"],
                    score,
                    (x, 553, x + 828, 902),
                    compare=first if i else None,
                )
        elif kinds == {"fixed_ga"}:
            self.ga_population(draw, sources)
        else:
            for i, media in enumerate(sources):
                x = 82 + 904 * i
                data = media.record
                text(
                    draw,
                    x,
                    475,
                    f"{data['model_id']}    {data['training_transitions']:,} 遷移",
                    30,
                    WHITE,
                    "bold",
                )
                value = self.research.median(data)
                if value is not None:
                    text(draw, x, 526, f"最終128コース中央値 {value:,.1f}", 25, TEAL)
                self.research.curve(
                    draw,
                    (x, 594, x + 840, 896),
                    data["model_id"],
                    data["training_transitions"],
                    data["budget"],
                )

    def ga_population(self, draw, sources):
        for i, media in enumerate(sources):
            x = 83 + i * 900
            unit = media.checkpoint["individual"]
            gen = media.checkpoint["generation"]
            run = media.record["model_id"]
            data = ga_generation(run, gen)
            amount = media.checkpoint["manifest"]["ga"]["elite"]
            previous = (
                [m["id"] for m in ga_generation(run, gen - 1)["ranked"][:amount]] if gen > 0 else []
            )
            text(
                draw,
                x,
                475,
                f"世代 {gen}   個体 {unit['id']}   親 {unit['parent_id'] if unit['parent_id'] is not None else '—'}",
                28,
                TEAL,
                "bold",
            )
            origin = {"mutation": "突然変異", "immigrant": "新規個体", "initial": "初期個体"}[
                unit["origin"]
            ]
            text(
                draw,
                x,
                521,
                f"適応度 {unit['fitness']:,.1f}   {origin}   行動不一致率 {data['diversity']['action_disagreement']:.1%}",
                23,
                MUTED,
            )
            if previous:
                text(
                    draw,
                    x,
                    555,
                    f"前世代からのエリート持越しID  {', '.join(map(str, previous))}",
                    20,
                    ORANGE,
                )
            values = [member["fitness"] for member in data["ranked"]]
            scores = [episode["score"] for episode in data["episodes"]]
            for j, (measure, caption) in enumerate(
                ((values, "集団の適応度分布"), (scores, "集団64走行のスコア分布"))
            ):
                py = 590 + 153 * j
                text(draw, x, py, caption, 22, WHITE)
                counts, bins = np.histogram(measure, bins=9)
                for k, count in enumerate(counts):
                    xp = x + k * 90
                    draw.rectangle(
                        (xp, py + 114 - 77 * count / max(counts), xp + 70, py + 114),
                        fill=TEAL if k == 8 else LINE,
                    )
                text(draw, x, py + 124, f"{bins[0]:.0f}", 18, MUTED, "mono")
                text(draw, x + 787, py + 124, f"{bins[-1]:.0f}", 18, MUTED, "mono", anchor="rt")

    def research_panel(self, draw):
        if self.scene.layout == "title":
            panel(draw, (64, 191, 1856, 916), PLOT)
            text(draw, 118, 250, "どこまで進めるか。", 88, WHITE, "bold")
            text(
                draw,
                118,
                388,
                "保存済みのゲーム走行と、判断を生んだニューラルネットワーク。",
                32,
                MUTED,
            )
            for index, (value, caption) in enumerate(
                (("30", "独立学習系統"), ("36M", "学習遷移"), ("8,320", "最終評価走行"))
            ):
                x = 120 + index * 556
                text(draw, x, 574, value, 88, TEAL, "mono")
                text(draw, x + 4, 684, caption, 31, WHITE, "bold")
            text(
                draw,
                122,
                826,
                "ゲーム映像出典  /  Google Chrome 内蔵 Dinosaur Game・Chromium",
                23,
                MUTED,
            )
        elif self.scene.graph == "per":
            self.per_panel(draw)
        elif self.scene.graph == "cost":
            self.cost_panel(draw)
        else:
            panel(draw, (64, 173, 1856, 923))
            field(draw, (119, 219, 622, 326), "学習済み最高中央値   PER-E", "853.5", color=TEAL)
            field(draw, (684, 219, 1187, 326), "単一の上限到達例   PER-D", "5,238", color=ORANGE)
            field(draw, (1249, 219, 1789, 326), "固定ルール中央値   Rule v2", "3,283.5")
            text(
                draw,
                121,
                370,
                "主比較　100万遷移枠・最終128コース・選択モデルの系統中央値",
                27,
                WHITE,
            )
            for i, name in enumerate(METHODS):
                value = self.research.family(name, "median_of_lineage_medians")
                end = next(
                    row["median_of_lineage_medians"]
                    for row in self.research.metrics["families"]
                    if (row["family"], row["budget"], row["role"]) == (name, 1_000_000, "end")
                )
                y = 428 + 56 * i
                text(draw, 123, y, name, 26, WHITE, "mono")
                draw.rounded_rectangle(
                    (325, y + 1, 325 + value * 1.62, y + 23),
                    radius=5,
                    fill=TEAL if name == "PER" else LINE,
                )
                draw.line((325, y + 34, 325 + end * 1.62, y + 34), fill=ORANGE, width=4)
                text(
                    draw,
                    348 + value * 1.62,
                    y,
                    f"{value:.1f}",
                    25,
                    TEAL if name == "PER" else MUTED,
                    "mono",
                )
            text(draw, 1430, 426, "棒　開発選択", 23, TEAL)
            text(draw, 1430, 476, "線　予算終了", 23, ORANGE)
            text(draw, 1430, 535, "各系統の中央値を集約", 21, MUTED)

    def cost_panel(self, draw):
        panel(draw, (64, 173, 1856, 923))
        text(draw, 117, 213, "100万枠の選択モデル　/　各系統の実測値を集約", 32, WHITE, "bold")
        titles = (
            (126, "方式"),
            (305, "平均生存秒"),
            (720, "10連続回避"),
            (1180, "学習実時間の中央値"),
            (1510, "NNパラメータ中央値"),
        )
        for x, label in titles:
            text(draw, x, 311, label, 24, MUTED)
        families = self.research.metrics["families"]
        choices = self.research.frozen["candidates"]
        for i, name in enumerate(METHODS):
            rows = [
                r
                for r in choices
                if (r["family"], r["budget"], r["role"]) == (name, 1_000_000, "selected")
            ]
            rec = next(
                r
                for r in families
                if (r["family"], r["budget"], r["role"]) == (name, 1_000_000, "selected")
            )
            survival = rec["mean_of_lineage_mean_survival_s"]
            streak = np.mean(
                [self.research.metrics["policies"][r["policy"]]["streak_rates"]["10"] for r in rows]
            )
            timings = [
                self.research.metrics["lineages"][f"{r['name']}/1000000"]["budget_timing"][
                    "seconds"
                ]
                for r in rows
            ]
            measured = [value / 60 for value in timings if value is not None]
            minutes = f"{np.median(measured):.1f} 分" if measured else "—"
            parameters = np.median([r["structure"]["parameters"] for r in rows])
            y = 383 + i * 59
            text(draw, 125, y, name, 25, WHITE, "mono")
            draw.line((305, y + 30, 305 + survival * 4, y + 30), fill=TEAL, width=4)
            text(draw, 305, y, f"{survival:.1f}", 23, WHITE, "mono")
            draw.line((720, y + 30, 720 + streak * 340, y + 30), fill=TEAL, width=4)
            text(draw, 720, y, f"{streak:.1%}", 23, WHITE, "mono")
            text(draw, 1180, y, minutes, 23, WHITE)
            text(draw, 1510, y, f"{parameters:,.0f}", 23, WHITE, "mono")

    def per_panel(self, draw):
        data = self.research.per["PER-E"]["windows"]["700000"]
        pop, sample = data["population"], data["sample"]
        panel(draw, (64, 173, 1856, 923))
        text(draw, 117, 211, "PER-E   /   70万遷移時点の保存済み統計", 32, WHITE, "bold")
        text(
            draw,
            118,
            266,
            "優先度はTD誤差から計算。重要度補正は高頻度で抽選された経験の寄与を調整する。",
            25,
            MUTED,
        )
        titles = (
            "高速帯のバッファ占有",
            "優先度から計算した抽選確率",
            "実測抽選割合",
            "補正後の重み付き割合",
        )
        values = (
            pop["fast_occupancy"],
            pop["fast_probability"],
            sample["fast_draw_fraction"],
            sample["fast_weighted_fraction"],
        )
        cap = max(values)
        for i, (title, value) in enumerate(zip(titles, values, strict=True)):
            y = 338 + 106 * i
            text(draw, 117, y, title, 24, WHITE)
            draw.rounded_rectangle(
                (121, y + 46, 121 + value / cap * 812, y + 64),
                radius=6,
                fill=TEAL if i < 3 else ORANGE,
            )
            text(draw, 149 + value / cap * 812, y + 43, f"{value:.2%}", 22, MUTED, "mono")
        x = 1100
        for i, (title, key) in enumerate(
            (
                ("絶対TD誤差", "abs_td_error"),
                ("抽選時の優先度", "priority"),
                ("IS補正の重み", "weight"),
            )
        ):
            y = 343 + i * 117
            q = sample[key]["quantiles"]
            text(draw, x, y, title, 25, WHITE)
            text(draw, x, y + 50, f"中央値 {q[3]:.4g}    95%点 {q[5]:.4g}", 23, TEAL, "mono")
        text(
            draw,
            118,
            844,
            f"バッファ {pop['size']:,}件   記録済み抽選 {sample['draws']:,}件   高速帯 ≥8.5 px/tick",
            26,
            MUTED,
        )
