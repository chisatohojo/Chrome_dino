"""The recut keeps game footage visible through every comparison."""

from functools import cached_property
from pathlib import Path

from PIL import ImageDraw

from .cinema_final import DocumentaryStudio
from .cinema_studio import header, native
from .cinema_visuals import BG, LINE, MUTED, ORANGE, TEAL, WHITE, panel, paragraph, text
from .genetic_training import read
from .ghost_studio import SIZE


def comparisons(research, budget):
    return [
        (r["family"], r["role"], r["median_of_lineage_medians"])
        for r in research.metrics["families"]
        if r["budget"] == budget
    ]


def model_median(research, name, role):
    row = next(r for r in research.frozen["candidates"] if (r["name"], r["role"]) == (name, role))
    return research.metrics["policies"][row["policy"]]["median"]


def bars(draw, title, rows, note):
    panel(draw, (64, 666, 1856, 936))
    text(draw, 88, 685, title, 25, WHITE, "bold")
    ceiling = max(max(best, end) for _, best, end in rows)
    columns = (len(rows) + 1) // 2 if len(rows) > 4 else len(rows)
    for i, (label, best, end) in enumerate(rows):
        x, y = 90 + i % columns * (1740 // columns), 726 + i // columns * 74
        width = min(202, 1740 // columns - 18)
        text(draw, x, y, label, 21, WHITE, "bold")
        for dy, value, color in ((31, best, TEAL), (50, end, ORANGE)):
            draw.line((x, y + dy, x + width, y + dy), fill=LINE, width=6)
            draw.line((x, y + dy, x + width * value / ceiling, y + dy), fill=color, width=6)
            text(
                draw,
                x + width + 10,
                y + dy,
                f"{value:,.2f}".rstrip("0").rstrip("."),
                20,
                color,
                "mono",
                "lm",
            )
    text(draw, 90, 908, note, 21, MUTED)


class RecutStudio(DocumentaryStudio):
    """A full-width game frame for research overlays and the endurance finish."""

    @cached_property
    def background(self):
        if self.scene.graph is None:
            return super().background
        from PIL import Image

        pic = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(pic)
        header(draw, self.scene, self.name)
        paragraph(draw, (66, 969), 1780, self.scene.subtitle, 29, WHITE)
        text(draw, 68, 1040, "公式Chrome・保存済み走行  /  独立研究", 20, MUTED)
        self.summary(draw)
        return pic

    def summary(self, draw):
        name = self.scene.graph
        if name in ("million", "two-million"):
            rows = comparisons(self.research, 1_000_000 if name == "million" else 2_000_000)
            values = {(label, role): score for label, role, score in rows}
            bars(
                draw,
                "最終128コース  /  系統別中央値をさらに中央値で集約",
                [
                    (label, best, values[label, "end"])
                    for label, role, best in rows
                    if role == "selected"
                ],
                "青緑：開発で選んだ保存点     橙：予算終了時     単位：ゲームスコア",
            )
            return
        if name == "finish":
            panel(draw, (64, 666, 1856, 936))
            text(draw, 90, 695, "PER-D  /  F001", 32, MUTED, "mono")
            text(draw, 90, 866, "評価上限    18,000 tick   /   300.00 秒", 31, WHITE, "bold")
            return
        if name == "hold":
            data = read(Path("docs/results/phase3-1/warmup.json"))
            rows = []
            for family, description in (("DDQN", "毎tick抽選"), ("HDDQN", "1〜12 tick保持")):
                runs = [data[f"{family}-{suffix}"] for suffix in "DEF"]
                count = sum(row["completed_passes"] for row in runs)
                episodes = sum(row["episodes"] for row in runs)
                rows.append(
                    (family, f"{count} 回", f"{description}  /  完了エピソード {episodes:,} 件")
                )
            note = "D・E・F合計  /  各系統の共通構成10,000遷移  /  完了エピソードでの障害物全通過"
        elif name in ("leaders", "priority"):
            entries = [
                ("PER-E", "selected", "70万遷移・開発で選んだ保存点"),
                ("PER-E", "end", "100万遷移・予算終了時"),
            ]
            if name == "leaders":
                entries += [("PER-D", "end", "100万遷移・予算終了時")]
                entries += [("rule_v2", "baseline", "固定ルール・学習モデルとの参考比較")]
            rows = [
                (label, f"{model_median(self.research, label, role):,.1f} 点", desc)
                for label, role, desc in entries
            ]
            note = "最終128コース  /  個別モデルの中央値"
        elif name == "credits":
            rows = [
                (
                    "Chrome Dino AI Research",
                    "研究・編集・可視化",
                    "github.com/chisatohojo/Chrome_dino",
                ),
                ("Google Chrome", "Dinosaur Game", "ゲーム映像  /  Chromium Authors"),
                ("音楽・効果音", "本作向けの合成音源", "F001 300秒ノーカット走行は番外編へ"),
            ]
            note = "独立研究"
        else:
            raise ValueError(f"unknown recut data panel: {name}")
        panel(draw, (64, 666, 1856, 936))
        text(draw, 90, 687, note, 25, WHITE, "bold")
        span = 1740 // len(rows)
        for i, (label, value, detail) in enumerate(rows):
            x = 90 + i * span
            text(draw, x, 738, label, 25, MUTED, "bold")
            text(draw, x, 783, value, 38 if name == "credits" else 47, TEAL, "bold")
            paragraph(draw, (x, 862), span - 16, detail, 22, WHITE)

    def policy(self, pic, draw, frame):
        if self.scene.graph is None:
            super().policy(pic, draw, frame)
            return
        track = self.scene.tracks[0]
        media = self.media[track.asset]
        tick = track.tick(frame)
        state = media.state(tick)
        native(pic, draw, media, tick, (64, 170, 1856, 662))
        text(
            draw,
            326,
            187,
            f"{media.record['model_id']}  /  TICK {tick:05d}"
            f"  /  {state['score']:,}点  /  {float(track.rate):g}×",
            22,
            WHITE,
            "mono",
        )
        if self.scene.graph == "finish":
            text(draw, 87, 748, f"{state['score']:,} 点", 90, TEAL, "bold")
            if tick == media.last:
                if state["score"] != 5238 or media.record["end_reason"] != "step_limit":
                    raise ValueError("endurance climax differs from the archived result")
                text(draw, 1819, 767, "評価上限到達", 62, ORANGE, "bold", "rt")
            else:
                text(
                    draw,
                    1819,
                    800,
                    f"{tick / 60:06.2f} 秒    {state['speed']:.2f} px/tick",
                    46,
                    WHITE,
                    "mono",
                    "rt",
                )
