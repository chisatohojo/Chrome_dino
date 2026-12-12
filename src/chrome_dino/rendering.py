"""Original Pygame artwork and read-only visualization for Mesa Runner."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import pygame as pg

from .simulation import (
    DUCK_HEIGHT,
    GROUND_Y,
    HEIGHT,
    RUNNER_WIDTH,
    RUNNER_X,
    STANDING_HEIGHT,
    WIDTH,
    Box,
    GameState,
    Kind,
    Obstacle,
    Runner,
)


@dataclass(frozen=True, slots=True)
class Palette:
    top: str
    bottom: str
    far: str
    near: str
    soil: str
    band: str
    sand: str
    light: str
    ink: str
    muted: str
    panel: str


DAY = Palette(
    "#ffc486",
    "#ffe3ba",
    "#d6876c",
    "#a8594d",
    "#503536",
    "#734641",
    "#ea9b69",
    "#fff3c9",
    "#261f34",
    "#714f50",
    "#fff2d7",
)
NIGHT = Palette(
    "#191a33",
    "#413758",
    "#504263",
    "#34304f",
    "#212038",
    "#2e2946",
    "#956383",
    "#ffe4bc",
    "#f8dfce",
    "#d6afbd",
    "#272640",
)


def _polygon(surface: pg.Surface, color, points, x: int, y: int) -> None:
    pg.draw.polygon(surface, color, [(x + dx, y + dy) for dx, dy in points])


class Renderer:
    """Software surfaces for offscreen rendering, with one optional SDL window."""

    def __init__(self, *, window: bool = False) -> None:
        if not pg.font.get_init():
            pg.font.init()
        self.screen = None
        if window:
            if pg.display.get_surface() is not None:
                raise RuntimeError("Pygame supports one Mesa Runner window per process")
            pg.display.init()
            self.screen = pg.display.set_mode((WIDTH, HEIGHT))
            pg.display.set_caption("Mesa Runner")
        self.surface = pg.Surface((WIDTH, HEIGHT))
        self.title = pg.font.SysFont("bahnschrift,dejavusans", 23, bold=True)
        self.small = pg.font.SysFont("consolas,dejavusansmono", 14)
        self.digits = pg.font.SysFont("consolas,dejavusansmono", 24, bold=True)
        self._skies = tuple(self._make_sky(palette) for palette in (DAY, NIGHT))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self.screen is not None:
            pg.display.quit()
            self.screen = None

    def _make_sky(self, palette: Palette) -> pg.Surface:
        sky = pg.Surface((WIDTH, HEIGHT))
        first, last = pg.Color(palette.top), pg.Color(palette.bottom)
        for y in range(GROUND_Y + 1):
            pg.draw.line(sky, first.lerp(last, y / GROUND_Y), (0, y), (WIDTH, y))
        return sky

    def _terrain(self, state: GameState, palette: Palette) -> None:
        surface = self.surface
        surface.blit(self._skies[state.night], (0, 0))
        if state.night:
            for index in range(38):
                point = (19 + index * 181 % (WIDTH - 36), 70 + index * 43 % 125)
                pg.draw.circle(surface, palette.light, point, 2 if index % 7 == 0 else 1)
            pg.draw.circle(surface, palette.light, (619, 123), 35)
            pg.draw.circle(surface, "#25243e", (632, 115), 32)
        else:
            pg.draw.circle(surface, "#ffd694", (619, 137), 60)
            pg.draw.circle(surface, palette.light, (619, 137), 43)
            for x, y, k in ((73, 112, 110), (178, 149, 116), (693, 171, 85)):
                pg.draw.line(surface, "#ffe7b9", (x, y), (x + k, y), 2)
        self._mesa_layer(state.distance * 0.10, 364, 211, palette.far)
        self._mesa_layer(state.distance * 0.22 + 166, 469, 240, palette.near)
        pg.draw.rect(surface, palette.soil, (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        pg.draw.line(surface, palette.sand, (0, GROUND_Y), (WIDTH, GROUND_Y), 2)
        for index in range(19):
            x = (index * 61 - int(state.distance)) % (WIDTH + 61) - 30
            y = GROUND_Y + 7 + index * 7 % 35
            pg.draw.line(surface, palette.band, (x, y), (x + 15 + index % 13, y), 2)
        pg.draw.line(surface, palette.band, (0, 320), (WIDTH, 320))

    def _mesa_layer(self, scroll: float, repeat: int, ridge: int, color: str) -> None:
        offset = -(int(scroll) % repeat)
        for x in range(offset - repeat, WIDTH, repeat):
            _polygon(
                self.surface,
                color,
                [
                    (0, 84),
                    (46, 6),
                    (74, 4),
                    (92, -11),
                    (157, -11),
                    (186, 3),
                    (204, 3),
                    (227, 28),
                    (279, 44),
                    (repeat, 84),
                ],
                x,
                ridge,
            )

    def _runner(self, runner: Runner, frame: int, crashed: bool) -> None:
        surface = self.surface
        x = RUNNER_X
        y = round(GROUND_Y - (DUCK_HEIGHT if runner.ducking else STANDING_HEIGHT) - runner.height)
        primary, dark, belly = "#30998c", "#205e63", "#a8d5ad"
        shadow_width = max(15, 48 - round(runner.height / 3))
        pg.draw.ellipse(
            surface, "#4b3141", (x + 25 - shadow_width // 2, GROUND_Y + 2, shadow_width, 5)
        )
        if runner.ducking:
            _polygon(surface, dark, [(-11, 7), (14, 11), (27, 4), (39, 17), (12, 22)], x, y)
            pg.draw.ellipse(surface, primary, (x + 9, y + 7, 35, 13))
            pg.draw.rect(surface, primary, (x + 33, y + 4, 20, 13), border_radius=5)
            pg.draw.line(surface, belly, (x + 26, y + 17), (x + 49, y + 15), 2)
            eye = (x + 46, y + 9)
        else:
            phase = 0 if runner.jumping or crashed else ((frame // 5) % 4) * 2 - 3
            _polygon(surface, dark, [(-12, 22), (12, 28), (22, 16), (32, 32), (9, 36)], x, y)
            pg.draw.line(surface, dark, (x + 26, y + 33), (x + 25 - phase, y + 46), 5)
            pg.draw.line(surface, primary, (x + 20, y + 34), (x + 20 + phase, y + 46), 5)
            pg.draw.ellipse(surface, primary, (x + 9, y + 17, 32, 24))
            pg.draw.rect(surface, primary, (x + 26, y + 3, 24, 21), border_radius=7)
            pg.draw.ellipse(surface, belly, (x + 21, y + 23, 18, 14))
            pg.draw.rect(surface, primary, (x + 38, y + 12, 16, 11), border_radius=4)
            pg.draw.line(surface, dark, (x + 38, y + 18), (x + 51, y + 18), 1)
            eye = (x + 42, y + 10)
        pg.draw.circle(surface, "#fef6df", eye, 4)
        if crashed:
            pg.draw.line(surface, dark, (eye[0] - 2, eye[1] - 2), (eye[0] + 2, eye[1] + 2), 2)
        else:
            pg.draw.circle(surface, "#1f3041", (eye[0] + 1, eye[1]), 2)

    def _obstacle(self, obstacle: Obstacle, frame: int) -> None:
        x, y = round(obstacle.x), obstacle.y
        surface = self.surface
        if obstacle.kind == Kind.PTEROSAUR:
            wing = (5, -8, -2, 9)[(frame // 5) % 4]
            _polygon(surface, "#744b8e", [(12, 14), (26, wing), (51, 9), (46, 23), (28, 23)], x, y)
            _polygon(
                surface,
                "#943f77",
                [(1, 16), (12, 10), (23, 14), (42, 16), (55, 11), (43, 22), (26, 26), (9, 21)],
                x,
                y,
            )
            pg.draw.circle(surface, "#ffe4a9", (x + 13, y + 15), 2)
            return
        width = obstacle.width // obstacle.count
        for index in range(obstacle.count):
            center = x + index * width + width // 2
            color = "#387f68" if index % 2 == 0 else "#51a27c"
            pg.draw.rect(surface, color, (center - 5, y + 1, 11, obstacle.height), border_radius=5)
            pg.draw.line(surface, color, (center - 1, y + 23), (center - 9, y + 18), 6)
            pg.draw.line(surface, color, (center + 2, y + 27), (center + 10, y + 20), 6)
            pg.draw.line(
                surface, "#8dc489", (center - 2, y + 7), (center - 2, y + obstacle.height - 6), 1
            )
            if obstacle.kind == Kind.TALL_CACTUS:
                pg.draw.circle(surface, "#ed9496", (center + 1, y + 4), 4)

    def _text(self, font, text: str, color: str, x: int, y: int, *, right: bool = False) -> None:
        label = font.render(text, True, color)
        self.surface.blit(label, (x - label.get_width() if right else x, y))

    def _hud(self, state: GameState, high_score: int, palette: Palette) -> None:
        self._text(self.title, "MESA RUNNER", palette.ink, 25, 22)
        self._text(self.small, "BEST", palette.muted, 682, 16, right=True)
        self._text(self.digits, f"{high_score:05}", palette.ink, 682, 33, right=True)
        self._text(self.small, "SCORE", palette.muted, 813, 16, right=True)
        self._text(self.digits, f"{state.score:05}", palette.ink, 813, 33, right=True)

    def _box(self, box: Box, color: str) -> None:
        pg.draw.rect(self.surface, color, (round(box.x), round(box.y), box.w, box.h), 1)

    def _debug(self, state: GameState, palette: Palette) -> None:
        for box in state.runner.boxes():
            self._box(box, "#bcf5e6")
        for obstacle in state.obstacles:
            for box in obstacle.boxes():
                self._box(box, "#ffe494")
        closest = next(state.upcoming(), None)
        gap = "--" if closest is None else f"{max(0, closest.x - RUNNER_X - RUNNER_WIDTH):.1f}"
        pg.draw.rect(self.surface, palette.panel, (206, 75, 287, 103), border_radius=9)
        for index, value in enumerate(
            (
                f"FRAME {state.frame:05d}   {'NIGHT' if state.night else 'DAY'}",
                f"RUN {state.speed:6.1f} px/s    GAP {gap} px",
                f"Y   {state.runner.height:6.1f} px",
                f"VY  {state.runner.velocity:+6.1f} px/s",
            )
        ):
            self._text(self.small, value, palette.ink, 219, 85 + index * 21)

    def draw(
        self,
        state: GameState,
        high_score: int = 0,
        *,
        debug: bool = False,
        hud: bool = True,
        message: str = "",
        controls: bool = False,
    ) -> None:
        palette = NIGHT if state.night else DAY
        self._terrain(state, palette)
        for obstacle in state.obstacles:
            if obstacle.x < WIDTH:
                self._obstacle(obstacle, state.frame)
        self._runner(state.runner, state.frame, state.crashed)
        if hud:
            self._hud(state, high_score, palette)
        if debug:
            self._debug(state, palette)
        if controls:
            self._text(
                self.small,
                "SPACE / UP  Jump     DOWN  Duck / Dive     F1  Debug",
                palette.light,
                26,
                332,
            )
        if message:
            self._text(self.small, message, palette.light, 814, 332, right=True)

    def present(self, *, pump: bool = True) -> None:
        if self.screen is None:
            raise RuntimeError("renderer has no window")
        self.screen.blit(self.surface, (0, 0))
        pg.display.flip()
        if pump:
            pg.event.pump()

    def rgb_array(self):
        return pg.surfarray.array3d(self.surface).transpose(1, 0, 2).copy()

    def save(self, path: str | Path) -> None:
        pg.image.save(self.surface, str(path))
