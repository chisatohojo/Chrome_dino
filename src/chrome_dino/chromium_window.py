"""Display a local capture from the official browser canvas."""

import pygame as pg

from .chromium_browser import HEIGHT, WIDTH


class ChromeDinoWindow:
    def __init__(self) -> None:
        if pg.display.get_surface() is not None:
            raise RuntimeError("a Pygame display is already active in this process")
        pg.display.init()
        self.screen = pg.display.set_mode((WIDTH * 2, HEIGHT * 2))
        pg.display.set_caption("Chrome Dino · isolated research session")

    def present(self, rgb) -> None:
        frame = pg.surfarray.make_surface(rgb.swapaxes(0, 1))
        pg.transform.scale(frame, self.screen.get_size(), self.screen)
        pg.display.flip()
        pg.event.pump()

    def close(self) -> None:
        pg.display.quit()
