"""Editorial timeline and research panels for the final documentary."""

from dataclasses import dataclass
from pathlib import Path

from .cinema import FPS, Scene, subtitle_lines
from .cinema_studio import METHODS, Studio, field
from .cinema_visuals import MUTED, ORANGE, TEAL, WHITE, face, panel, paragraph, text
from .genetic_training import read


@dataclass(frozen=True)
class Shot:
    scene: Scene
    chapter: str
    chapter_title: str
    start: int
    cut: bool

    @property
    def stop(self):
        return self.start + self.scene.frames


def documentary(document, assets):
    shots = []
    frame = 0
    seen = set()
    for chapter in document["chapters"]:
        for section in chapter["shots"]:
            seconds = section["seconds"]
            if type(seconds) is not int or seconds < 3:
                raise ValueError("documentary subtitle needs at least three seconds")
            scene = Scene.load({"layout": "policy", **section, "frames": seconds * FPS}, assets)
            if scene.id in seen or not scene.subtitle:
                raise ValueError("documentary shots need unique IDs and subtitle text")
            lines = subtitle_lines(scene.subtitle, face(29).getlength, 1740)
            if len(lines) > 2 or len(scene.subtitle) / seconds > 12:
                raise ValueError(f"subtitle is too long to read in {scene.id}")
            cut = section["subtitle"].startswith("カット。")
            shots.append(Shot(scene, chapter["id"], chapter["title"], frame, cut))
            seen.add(scene.id)
            frame += scene.frames
    if not 9 * 60 * FPS <= frame <= 12 * 60 * FPS:
        raise ValueError("documentary must be nine to twelve minutes long")
    return shots


def chapter_rows(shots):
    chapters = []
    for shot in shots:
        if not chapters or chapters[-1]["id"] != shot.chapter:
            chapters.append(
                {
                    "id": shot.chapter,
                    "title": shot.chapter_title,
                    "frame": shot.start,
                    "end": shot.stop,
                }
            )
        else:
            chapters[-1]["end"] = shot.stop
    return chapters


def timecode(frame, separator=","):
    millis = (frame * 1000 + FPS // 2) // FPS
    seconds, ms = divmod(millis, 1000)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{ms:03d}"


def subtitles(shots):
    return (
        "\n\n".join(
            f"{i}\n{timecode(shot.start)} --> {timecode(shot.stop)}\n{shot.scene.subtitle}"
            for i, shot in enumerate(shots, 1)
        )
        + "\n"
    )


class DocumentaryStudio(Studio):
    def research_panel(self, draw):
        graph = self.scene.graph
        if graph in ("primer", "reward", "holdout", "scale", "credits"):
            self.info_panel(draw, graph)
        elif graph == "hold":
            self.hold_panel(draw)
        elif graph == "methods":
            self.methods_panel(draw)
        elif graph == "per-results":
            self.per_results(draw)
        elif graph == "limit":
            self.limit_panel(draw)
        else:
            super().research_panel(draw)

    def info_panel(self, draw, graph):
        evaluation = self.research.metrics["evaluation"]
        content = {
            "primer": (
                ("27入力", "速度、恐竜の状態、見えている障害物"),
                ("64 → 64", "2つの隠れ層。入力に応じてノードが反応"),
                ("3行動", "NOOP・JUMP・DUCKから毎tick選ぶ"),
            ),
            "reward": (
                ("生存", "走り続けたtickに加点"),
                ("距離", "前進した距離に応じて加点"),
                ("衝突", "減点してエピソードを終了"),
            ),
            "holdout": (
                ("開発", "保存点の成績を測り、候補を選択"),
                ("凍結", "評価に使うモデルと条件を固定"),
                ("128コース", "各モデルを共通の最終コースで評価"),
            ),
            "scale": (
                ("30独立学習系統", "本学習3,600万遷移・5,940,000回のOptimizer更新"),
                ("65方策", "学習済みモデルと5つのベースライン"),
                ("8,320走行", "凍結後に集計した最終評価"),
            ),
            "credits": (
                ("Chrome Dino AI Research", "研究・映像・可視化　Chrome_dinoプロジェクト"),
                ("Game footage", "Google Chrome 内蔵 Dinosaur Game / Chromium Authors"),
                ("Research and code", "github.com/chisatohojo/Chrome_dino"),
            ),
        }[graph]
        panel(draw, (64, 180, 1856, 921))
        for i, (value, caption) in enumerate(content):
            y = 225 + 223 * i
            text(draw, 125, y, value, 70 if graph == "scale" else 58, TEAL, "bold")
            text(draw, 129, y + 91, caption, 33, WHITE)
            if i < 2:
                draw.line((126, y + 166, 1793, y + 166), fill=MUTED, width=1)
        if graph == "credits":
            text(draw, 129, 847, "音楽・効果音　この作品のために合成　/　独立研究", 25, MUTED)
        if graph == "scale" and (evaluation["episodes"], evaluation["policies"]) != (8320, 65):
            raise ValueError("frozen evaluation count differs from the documentary")

    def hold_panel(self, draw):
        data = read(Path("docs/results/phase3-1/warmup.json"))
        panel(draw, (64, 180, 1856, 921))
        text(draw, 130, 238, "D/E/F合計・各方式30,000遷移のWarm-up", 42, WHITE, "bold")
        for index, (family, caption) in enumerate(
            (("DDQN", "毎tick抽選"), ("HDDQN", "1〜12 tick保持"))
        ):
            rows = [data[f"{family}-{suffix}"] for suffix in "DEF"]
            passed = sum(row["completed_passes"] for row in rows)
            episodes = sum(row["episodes"] for row in rows)
            field(
                draw,
                (132 + index * 864, 350, 910 + index * 864, 560),
                caption,
                f"{passed}回",
                color=TEAL,
            )
            text(draw, 149 + index * 864, 595, f"完了エピソード {episodes}件での全通過", 29, WHITE)
        paragraph(
            draw,
            (132, 758),
            1550,
            "探索の押下が続くと、ジャンプしたまま障害物を越える経験が増えた。",
            34,
            MUTED,
        )

    def methods_panel(self, draw):
        panel(draw, (64, 180, 1856, 921))
        text(draw, 121, 224, "100万遷移枠　最終128コース", 42, WHITE, "bold")
        text(draw, 1455, 221, "開発選択       予算終了", 25, MUTED)
        for i, method in enumerate(METHODS):
            y = 315 + i * 65
            selected = self.research.family(method, "median_of_lineage_medians")
            end = next(
                row["median_of_lineage_medians"]
                for row in self.research.metrics["families"]
                if (row["family"], row["budget"], row["role"]) == (method, 1_000_000, "end")
            )
            text(draw, 122, y, method, 31, WHITE, "mono")
            draw.rounded_rectangle((321, y, 321 + selected * 1.45, y + 28), radius=6, fill=TEAL)
            draw.line((321, y + 38, 321 + end * 1.45, y + 38), fill=ORANGE, width=4)
            text(draw, 1570, y, f"{selected:g}", 29, TEAL, "mono", "rt")
            text(draw, 1776, y, f"{end:g}", 29, ORANGE, "mono", "rt")
        text(draw, 122, 850, "各方式の中で、独立系統ごとの中央値をさらに中央値で集約", 27, MUTED)

    def per_results(self, draw):
        panel(draw, (64, 180, 1856, 921))
        text(draw, 128, 224, "最終128コース中央値　/　個別モデル", 41, WHITE, "bold")
        for i, (name, role, desc) in enumerate(
            (
                ("PER-E", "selected", "70万・開発選択"),
                ("PER-E", "end", "100万・予算終了"),
                ("PER-F", "end", "100万・予算終了"),
                ("PER-D", "end", "100万・予算終了"),
            )
        ):
            candidate = next(
                r
                for r in self.research.frozen["candidates"]
                if (r["name"], r["role"]) == (name, role)
            )
            stats = self.research.metrics["policies"][candidate["policy"]]
            y = 333 + i * 123
            text(draw, 130, y, name, 36, WHITE, "mono")
            text(draw, 364, y + 4, desc, 33, MUTED)
            text(draw, 1130, y, f"{stats['median']:,.1f}点", 42, TEAL, "bold", "rt")
            if name == "PER-D":
                text(
                    draw,
                    1190,
                    y + 9,
                    f"平均{stats['mean']:,.1f}　上限{round(stats['limit_rate'] * 128)}/128",
                    27,
                    ORANGE,
                )

    def limit_panel(self, draw):
        panel(draw, (64, 180, 1856, 921))
        text(draw, 133, 242, "PER-D  /  F001", 44, MUTED, "mono")
        text(draw, 125, 342, "5,238", 190, TEAL, "mono")
        text(draw, 134, 589, "Evaluation limit reached", 63, WHITE, "bold")
        text(draw, 136, 729, "18,000 tick    /    Game time: 300 seconds", 41, MUTED, "mono")
