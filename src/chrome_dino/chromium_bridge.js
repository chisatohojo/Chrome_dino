// Scheduling, input and measurements for the installed Chrome page.
(seed, runner) => {
  const retina = window.devicePixelRatio;
  const realNow = performance.now.bind(performance);
  let now = 1000;
  let tick = 0;
  let sequence = 0;
  let pending = new Map();
  let rng = seed >>> 0;
  let held = [false, false];

  // Cancel the idle runner's browser callback before installing the fixed clock.
  runner.stop();
  clearInterval(runner.resizeTimerId);
  Object.defineProperty(performance, "now", {
    configurable: true, value: () => now,
  });
  window.requestAnimationFrame = (callback) => {
    pending.set(++sequence, callback);
    return sequence;
  };
  window.cancelAnimationFrame = (id) => pending.delete(id);
  Math.random = () => {
    rng = (rng + 0x6d2b79f5) >>> 0;
    let bits = Math.imul(rng ^ (rng >>> 15), rng | 1);
    bits ^= bits + Math.imul(bits ^ (bits >>> 7), bits | 61);
    return ((bits ^ (bits >>> 14)) >>> 0) / 4294967296;
  };
  const buttons = [
    {key: " ", code: "Space", keyCode: 32},
    {key: "ArrowDown", code: "ArrowDown", keyCode: 40},
  ];
  const right = (obstacle) => obstacle.xPos + obstacle.width;
  const offset = (obstacle) => obstacle.speedOffset || 0;
  function input(keys) {
    for (const pressed of [false, true]) {
      for (let index = 0; index < buttons.length; index++) {
        if (keys[index] === pressed && keys[index] !== held[index]) {
          document.dispatchEvent(new KeyboardEvent(pressed ? "keydown" : "keyup", {
            ...buttons[index], bubbles: true, cancelable: true,
          }));
        }
      }
    }
    held = keys;
  }

  function state() {
    const rex = runner.tRex;
    const obstacles = runner.horizon.obstacles;
    return {
      tick, speed: runner.currentSpeed, distance: runner.distanceRan,
      score: runner.distanceMeter.getActualDistance(Math.ceil(runner.distanceRan)),
      night: runner.isDarkMode !== runner.inverted, crashed: runner.crashed,
      x: rex.xPos, width: rex.config.width,
      height: rex.groundYPos - rex.yPos, velocity: -rex.jumpVelocity,
      jumping: rex.jumping, ducking: rex.ducking, diving: rex.speedDrop,
      reachedMin: rex.jumping && rex.reachedMinHeight, held,
      obstacles: obstacles.map((obstacle) => ({
        kind: obstacle.typeConfig.type, x: obstacle.xPos, width: obstacle.width,
        height: obstacle.typeConfig.height,
        altitude: runner.dimensions.height - runner.config.bottomPad
          - obstacle.yPos - obstacle.typeConfig.height,
        offset: offset(obstacle),
      })),
    };
  }

  function begin() {
    if (runner.isAltGameModeEnabled() || runner.hasSlowdown || retina !== 1 ||
        runner.dimensions.height !== 150 || runner.config.speed !== 6 ||
        runner.config.maxSpeed !== 13) {
      throw new Error("Expected the standard desktop Chrome Dino");
    }
    // Enter the already activated desktop state used by the fixed-step reference.
    runner.dimensions.width = 600;
    runner.horizon.resize(600, 150);
    runner.distanceMeter.calcXpos(600);
    runner.containerEl.style.width = "600px";
    runner.updatePending = false;
    runner.activated = true;
    runner.paused = false;
    runner.setPlayStatus(true);
    runner.tRex.xInitialPos = runner.tRex.config.startXPos;
    runner.syncHighestScore = false;
    runner.saveHighScore(0, true);
    runner.time = now;
    runner.horizon.clouds = [];
    runner.horizon.reset();
    runner.horizon.addCloud();
    runner.clearCanvas();
    runner.horizon.update(0, runner.currentSpeed, false, false);
    runner.distanceMeter.update(0, 0);
    runner.tRex.reset();
    runner.scheduleNextUpdate();
    return state();
  }

  function advance(keys) {
    if (runner.crashed) throw new Error("reset after a collision");
    input(keys);
    tick++;
    now = 1000 + tick * 1000 / 60;
    const callbacks = pending;
    pending = new Map();
    for (const callback of callbacks.values()) callback(now);
    return state();
  }

  function paint(canvas, ctx, debug) {
    const night = runner.isDarkMode !== runner.inverted;
    ctx.fillStyle = night ? "#202124" : "#f7f7f7";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.filter = night ? "invert(1)" : "none";
    ctx.drawImage(runner.canvas, 0, 0);
    ctx.filter = "none";
    if (debug) {
      function boxes(list, x, y, color) {
        ctx.strokeStyle = color;
        for (const box of list) ctx.strokeRect(x + box.x, y + box.y, box.width, box.height);
      }
      const rex = runner.tRex;
      boxes(rex.getCollisionBoxes(), rex.xPos + 1, rex.yPos + 1, "#de4855");
      for (const item of runner.horizon.obstacles) {
        boxes(item.collisionBoxes, item.xPos + 1, item.yPos + 1, "#1b9d89");
      }
      ctx.fillStyle = night ? "#ffffff" : "#173858";
      ctx.font = "12px monospace";
      ctx.fillText(`tick ${tick} | speed ${runner.currentSpeed.toFixed(3)} px/tick`, 160, 14);
    }
  }

  function pixels(debug) {
    const canvas = document.createElement("canvas");
    canvas.width = runner.canvas.width;
    canvas.height = runner.canvas.height;
    paint(canvas, canvas.getContext("2d"), debug);
    return canvas.toDataURL("image/png").split(",")[1];
  }

  let scratch, gray, readback;
  function grayPixels() {
    if (!scratch) {
      scratch = document.createElement("canvas");
      scratch.width = 600;
      scratch.height = 150;
      readback = scratch.getContext("2d", {willReadFrequently: true});
      gray = new Uint8Array(10000);
    }
    paint(scratch, readback, false);
    const rgba = readback.getImageData(0, 0, 600, 150).data;
    let index = 0;
    for (let y = 0; y < 150; y += 3) {
      for (let x = 0; x < 600; x += 3) {
        let sum = 0;
        for (let dy = 0; dy < 3; dy++) {
          let i = ((y + dy) * 600 + x) * 4;
          for (let dx = 0; dx < 3; dx++, i += 4) {
            sum += 77 * rgba[i] + 150 * rgba[i + 1] + 29 * rgba[i + 2];
          }
        }
        gray[index++] = Math.floor((sum + 1152) / 2304);
      }
    }
    const runs = [];
    for (let start = 0; start < gray.length;) {
      let end = start + 1;
      while (end < gray.length && gray[end] === gray[start]) end++;
      const count = end - start;
      runs.push(count & 255, count >>> 8, gray[start]);
      if (runs.length >= gray.length) return "u" + btoa(String.fromCharCode(...gray));
      start = end;
    }
    return "r" + btoa(String.fromCharCode(...runs));
  }

  function advanceWithPixels(keys, profile = false) {
    const start = profile ? realNow() : 0;
    const state = advance(keys);
    const stepped = profile ? realNow() : 0;
    const frame = grayPixels();
    return {state, frame, times: profile ? [stepped - start, realNow() - stepped] : null};
  }

  window.chromeDinoResearch = {
    advance, pixels, grayPixels, advanceWithPixels,
  };
  return begin();
}
