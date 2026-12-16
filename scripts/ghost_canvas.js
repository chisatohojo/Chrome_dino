// Observe native Dino drawing without changing the runner clock, RNG or simulation.
(runner, hidden) => {
  const rex = runner.tRex;
  const draw = rex.draw;
  const clear = runner.clearCanvas;
  const cells = {};
  let poses = [];
  runner.clearCanvas = function(...args) {
    poses = [];
    return clear.apply(this, args);
  };
  rex.draw = function(...args) {
    const context = this.canvasCtx;
    const original = context.drawImage;
    context.drawImage = function(image, ...rect) {
      if (rect.length !== 8) throw Error("Unexpected native Dino draw arguments");
      const [sx, sy, sw, sh, x, y, w, h] = rect;
      const cell = `${sx}-${sy}-${sw}-${sh}`;
      if (!(cell in cells)) {
        const tile = document.createElement("canvas");
        tile.width = sw;
        tile.height = sh;
        tile.getContext("2d").drawImage(image, sx, sy, sw, sh, 0, 0, sw, sh);
        cells[cell] = tile.toDataURL("image/png").split(",")[1];
      }
      poses.push([cell, x, y, w, h, context.globalAlpha]);
      if (!hidden) return original.call(this, image, ...rect);
    };
    try {
      return draw.apply(this, args);
    } finally {
      context.drawImage = original;
    }
  };
  window.ghostCamera = {
    poses: () => poses,
    cells: () => cells,
    advance(keys, screenshot) {
      const state = chromeDinoResearch.advance(keys);
      return {state, poses, png: screenshot ? chromeDinoResearch.pixels(false) : null};
    },
  };
}
