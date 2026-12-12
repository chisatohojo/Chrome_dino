// Evaluate a few methods from a pinned upstream checkout with inert UI dependencies.
import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {stripTypeScriptTypes} from 'node:module';
import {join} from 'node:path';
import {parseArgs} from 'node:util';

const sha = '0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c';
const root = 'components/neterror/resources/dino_game';
const {values: options, positionals} = parseArgs({
  options: {fetch: {type: 'boolean'}, traces: {type: 'boolean'}},
  allowPositionals: true,
});
assert.ok(positionals.length <= 1, 'provide at most one reference directory');
const destination = positionals[0] ?? 'outputs/chromium-reference';
const names = [
  'constants.ts', 'utils.ts', 'offline_sprite_definitions.ts', 'trex.ts',
  'obstacle.ts', 'horizon.ts', 'distance_meter.ts', 'night_mode.ts', 'offline.ts',
];
const files = {};
if (options.fetch) {
  await mkdir(destination, {recursive: true});
  await Promise.all([...names.map((name) => `${root}/${name}`), 'LICENSE'].map(async (path) => {
    const response = await fetch(`https://raw.githubusercontent.com/chromium/chromium/${sha}/${path}`);
    if (!response.ok) {
      throw new Error(`Couldn't retrieve ${path}: ${response.status}`);
    }
    await writeFile(join(destination, path.split('/').at(-1)), await response.text());
  }));
}
await Promise.all(names.map(async (name) => {
  files[name] = await readFile(join(destination, name), 'utf8');
}));

function load(file, dependencies, symbols) {
  const source = files[file].replace(/^import .+;\r?\n/gm, '').replace(/^export /gm, '');
  const executable = stripTypeScriptTypes(source, {mode: 'transform'});
  return Function(...Object.keys(dependencies), `${executable}\nreturn { ${symbols.join(', ')} };`)(
    ...Object.values(dependencies),
  );
}

const noOp = () => {};
class ProbeKey {
  constructor(keyCode) {
    this.keyCode = keyCode;
    this.target = null;
  }
  preventDefault() {}
}
let now = 1000;
const constants = load('constants.ts', {
  window: {navigator: {userAgent: 'Desktop'}, devicePixelRatio: 1},
  document: {documentElement: {dir: 'ltr'}},
}, ['DEFAULT_DIMENSIONS', 'FPS', 'IS_MOBILE', 'IS_HIDPI', 'IS_RTL', 'IS_IOS']);
const {getTimeStamp} = load('utils.ts', {...constants, performance: {now: () => now}}, ['getTimeStamp']);
const sprite = load('offline_sprite_definitions.ts', {}, ['CollisionBox', 'spriteDefinitionByType']);
const {CollisionBox} = sprite;
const shared = {
  ...constants, ...sprite, assert, getTimeStamp, KeyboardEvent: ProbeKey,
  loadTimeData: {valueExists: () => false},
  document: {firstElementChild: {classList: {toggle: (_name, force) => force}}},
};
const {Trex} = load('trex.ts', shared, ['Trex']);
const {Runner, defaultBaseConfig, normalModeConfig, boxCompare} =
  load('offline.ts', shared, ['Runner', 'defaultBaseConfig', 'normalModeConfig', 'boxCompare']);
const {DistanceMeter} = load('distance_meter.ts', shared, ['DistanceMeter']);
let draws;
const math = Object.assign(Object.create(Math), {random() {
  if (draws === undefined) return 0;
  assert.ok(draws.length, 'unexpected additional random draw');
  return draws.shift();
}});
const getRandomNum = load('utils.ts', {
  ...shared, Math: math,
}, ['getRandomNum']).getRandomNum;
const {Obstacle} = load('obstacle.ts', {...shared, getRandomNum, Math: math}, ['Obstacle']);
const {Horizon} = load('horizon.ts', {...shared, getRandomNum, Obstacle}, ['Horizon']);
const config = {...defaultBaseConfig, ...normalModeConfig};
const canvas = {getContext: () => ({drawImage: noOp})};
const resource = {
  getConfig: () => config, getRunnerImageSprite: () => ({}),
  isPlaying: true, isAltGameModeEnabled: () => false,
};

function poseFixture(speed = config.speed) {
  const rex = new Trex(canvas, {x: 0, y: 0}, resource);
  rex.reset();
  const input = Object.assign(Object.create(Runner.prototype), {
    tRex: rex, playing: true, raqId: 1, currentSpeed: speed, isCanvasInView: () => true,
    soundFx: {}, playSound: noOp,
  });
  return {rex, input};
}

function jump(hz, kind, eventAt = Math.ceil(hz * 4 / 60), capture = false) {
  const {rex, input} = poseFixture();
  const ground = rex.yPos;
  input.onKeyDown(new ProbeKey(32));
  const samples = [];
  const record = () => samples.push({
    height_px: ground - rex.yPos,
    velocity_up_px_per_tick: -rex.jumpVelocity,
    jumping: rex.jumping,
    diving: rex.speedDrop,
  });
  if (capture) record();
  let max = 0;
  let frames = 0;
  while (rex.jumping && frames < hz * 2) {
    if (frames === eventAt && kind !== 'hold') input.onKeyUp(new ProbeKey(32));
    if (frames === eventAt && kind === 'dive') input.onKeyDown(new ProbeKey(40));
    rex.updateJump(1000 / hz);
    max = Math.max(max, ground - rex.yPos);
    frames++;
    if (capture) record();
  }
  assert.equal(rex.jumping, false);
  return {
    apex_px: max, frames, milliseconds: frames * 1000 / hz,
    ...(capture ? {samples} : {}),
  };
}

function updateFixture() {
  return Object.assign(Object.create(Runner.prototype), {
    config, time: now, currentSpeed: config.speed, msPerFrame: 1000 / constants.FPS,
    distanceRan: 0, runningTime: 0, playing: true, activated: true, crashed: false,
    playingIntro: false, altGameModeFlashTimer: null, invertTimer: 0, inverted: false,
    tRex: {jumping: false, jumpCount: 0, update: noOp},
    clearCanvas: noOp, scheduleNextUpdate: noOp, isAltGameModeEnabled: () => false,
    horizon: {obstacles: [], update: noOp},
    distanceMeter: Object.assign(Object.create(DistanceMeter.prototype), {update: () => false}),
    canvasCtx: {},
  });
}

function sampleRunner(hz, capture = false) {
  now = 1000;
  let firstSpawn = null;
  let firstNight = null;
  const runner = updateFixture();
  runner.horizon.update = (_delta, _speed, hasObstacles) => {
    if (hasObstacles && firstSpawn === null) firstSpawn = now - 1000;
  };
  let speedAtOneSecond;
  let cappedAtFrame;
  const samples = [];
  const transitions = [];
  const record = () => samples.push([runner.currentSpeed, runner.distanceRan,
    runner.distanceMeter.getActualDistance(Math.ceil(runner.distanceRan)), runner.inverted]);
  if (capture) record();
  for (let frame = 1; frame <= 180 * hz; frame++) {
    now = 1000 + frame * 1000 / hz;
    const previous = runner.inverted;
    runner.update();
    if (frame === hz) speedAtOneSecond = runner.currentSpeed;
    if (runner.inverted && firstNight === null) firstNight = now - 1000;
    if (runner.currentSpeed >= config.maxSpeed && cappedAtFrame === undefined) cappedAtFrame = frame;
    if (capture) {
      record();
      if (previous !== runner.inverted) transitions.push({frame, night: runner.inverted});
    }
  }
  return {
    speedAtOneSecond, firstSpawn, firstNight, speedAt180s: runner.currentSpeed,
    ...(capture ? {cappedAtFrame, transitions, samples} : {}),
  };
}

const original = sprite.spriteDefinitionByType.original;
const small = new Obstacle(canvas.getContext(), original.obstacles[0], original.ldpi.cactusSmall,
  constants.DEFAULT_DIMENSIONS, config.gapCoefficient, config.speed, 17, resource);
const xBefore = small.xPos;
small.update(1000 / constants.FPS, config.speed + 0.07);
assert.equal(small.gap, 174);
assert.equal(xBefore - small.xPos, 6);
const horizon = Object.assign(Object.create(Horizon.prototype), {
  obstacleHistory: ['cactusSmall', 'cactusSmall'], resourceProvider: resource,
});
const aabb = [
  boxCompare(new CollisionBox(0, 0, 10, 10), new CollisionBox(10, 0, 10, 10)),
  boxCompare(new CollisionBox(0, 0, 10, 10), new CollisionBox(9.9, 0, 10, 10)),
];
assert.deepEqual(aabb, [false, true]);
assert.equal(horizon.duplicateObstacleCheck('cactusSmall'), true);
const full = jump(60, 'hold');
const release = jump(60, 'release');
const dive = jump(60, 'dive');
assert.ok(full.apex_px > release.apex_px && release.frames > dive.frames);
const at60 = sampleRunner(60);
const at120 = sampleRunner(120);
assert.ok(at120.speedAtOneSecond > at60.speedAtOneSecond);
const distances = [0, 19, 20, 39, 40, 27999, 28000];
const meter = Object.create(DistanceMeter.prototype);
assert.deepEqual(distances.map((distance) => meter.getActualDistance(distance)),
  [0, 0, 1, 1, 1, 700, 700]);

function withDraws(values, measure) {
  assert.ok(values.every((value) => value >= 0 && value < 1));
  draws = [...values];
  try {
    const result = measure();
    assert.equal(draws.length, 0, 'unused random draws');
    return result;
  } finally {
    draws = undefined;
  }
}

function obstacleMeasurements() {
  const makeHorizon = (history = []) => Object.assign(Object.create(Horizon.prototype), {
    dimensions: constants.DEFAULT_DIMENSIONS, obstacleTypes: original.obstacles,
    obstacles: [], obstacleHistory: history, resourceProvider: resource,
    spritePos: original.ldpi, gapCoefficient: config.gapCoefficient, canvasCtx: canvas.getContext(),
  });
  const generate = (speed, sequence, history) => withDraws(sequence, () => {
    const layer = makeHorizon(history);
    layer.addNewObstacle(speed);
    const [obstacle] = layer.obstacles;
    const start = obstacle.xPos;
    obstacle.update(1000 / constants.FPS, speed);
    return {
      kind: obstacle.typeConfig.type, group: obstacle.size, y: obstacle.yPos,
      gap: obstacle.gap, dx: start - obstacle.xPos,
    };
  });
  const layer = makeHorizon();
  withDraws([0, 0, 0], () => layer.updateObstacles(0, 6));
  const first = layer.obstacles[0];
  first.xPos = constants.DEFAULT_DIMENSIONS.width - first.width - first.gap;
  withDraws([], () => layer.updateObstacles(0, 6));
  assert.equal(layer.obstacles.length, 1);
  withDraws([0.4, 0, 0], () => layer.updateObstacles(1000 / constants.FPS, 6));
  assert.equal(layer.obstacles.length, 2);
  return {
    small_below_group_threshold: generate(3.99, [0, 0.99, 0]),
    small_max_group: generate(4, [0, 0.99, 0]),
    tall_below_group_threshold: generate(6.99, [0.4, 0.99, 0]),
    tall_max_group: generate(7, [0.4, 0.99, 0.9999]),
    bird_locked_retry: generate(8.49, [0.9, 0, 0, 0]),
    bird_lanes: [0, 0.4, 0.9].flatMap((altitude) =>
      [0.2, 0.8].map((direction) => generate(8.5, [0.9, 0.99, altitude, direction, 0.5]))),
    repeat_rejected: generate(8.5, [0, 0.4, 0, 0], ['cactusSmall', 'cactusSmall']),
    following_gap: layer.obstacles[1].xPos - first.xPos - first.width,
  };
}

function contactMeasurements() {
  const {rex, input} = poseFixture();
  const runners = {};
  for (const [label, prepare] of [
    ['run', () => {}], ['duck', () => input.onKeyDown(new ProbeKey(40))],
    ['released', () => input.onKeyUp(new ProbeKey(40))],
  ]) {
    prepare();
    const boxes = rex.getCollisionBoxes();
    const edgesPassed = boxes.every((box) => {
      const right = box.x + box.width;
      const touching = new CollisionBox(right, box.y, 1, 1);
      const overlap = new CollisionBox(right - 0.25, box.y, 1, 1);
      return !boxCompare(box, touching) && boxCompare(box, overlap);
    });
    const collisionOffsets = {};
    for (const type of original.obstacles.filter(({type: name}) => name !== 'collectable')) {
      const obstacle = withDraws(type.type === 'pterodactyl' ? [0, 0.4, 0.8, 0] : [0, 0],
        () => new Obstacle(canvas.getContext(), type, original.ldpi[type.type],
          constants.DEFAULT_DIMENSIONS, config.gapCoefficient, 8.5, 0, resource));
      const result = [];
      for (let x = -obstacle.width; x <= rex.config.width; x++) {
        obstacle.xPos = x + rex.xPos;
        if (input.checkForCollision(obstacle, rex)) result.push(x);
      }
      assert.ok(obstacle.collisionBoxes.every((box) => {
        const bottom = box.y + box.height;
        return !boxCompare(box, new CollisionBox(box.x, bottom, 1, 1))
          && boxCompare(box, new CollisionBox(box.x, bottom - 0.25, 1, 1));
      }));
      collisionOffsets[type.type] = result.length;
    }
    runners[label] = {ducking: rex.ducking, boxCount: boxes.length, edgesPassed, collisionOffsets};
  }
  return runners;
}

function collisionOrder() {
  return ['first', 'second'].map((target) => {
    now = 1000;
    const runner = updateFixture();
    const calls = [];
    runner.runningTime = config.clearTime;
    runner.distanceRan = 300;
    runner.horizon.update = () => calls.push('move');
    runner.horizon.obstacles = ['first', 'second'];
    runner.checkForCollision = (obstacle) => {
      calls.push(obstacle);
      return obstacle === target;
    };
    runner.gameOver = () => { runner.crashed = true; runner.playing = false; };
    now += 1000 / constants.FPS;
    runner.update();
    return {target, calls, crashed: runner.crashed, distance: runner.distanceRan};
  });
}

const result = {
  chromium: sha,
  jump_60hz: {full, release, dive},
  jump_120hz: jump(120, 'hold'),
  runner_60hz: at60,
  runner_120hz: at120,
  small_cactus_minimum_gap_at_speed_6: small.gap,
  obstacle_displacement_60hz_at_speed_6_07: xBefore - small.xPos,
  edge_contact_and_overlap: aabb,
  draws_of_same_kind_rejected_after: config.maxObstacleDuplication,
  score_samples: Object.fromEntries(distances.map((distance) =>
    [distance, meter.getActualDistance(distance)])),
};
if (options.traces) {
  const roundingInputs = [-2.5, -1.5, -0.5, -0.1, 0.1, 0.5, 1.5, 2.5];
  result.measurements = {
    format: 'chromium-method-measurements-v1',
    fps: constants.FPS,
    rounding: roundingInputs.map((x) => ({
      x, round: Math.round(x), floor: Math.floor(x), ceil: Math.ceil(x),
      roundNegativeZero: Object.is(Math.round(x), -0),
    })),
    jump: {
      hold: jump(60, 'hold', 4, true),
      release_1: jump(60, 'release', 1, true),
      release_4: jump(60, 'release', 4, true),
      release_8: jump(60, 'release', 8, true),
      dive_4: jump(60, 'dive', 4, true),
    },
    running: sampleRunner(60, true),
    obstacle: obstacleMeasurements(),
    contact: contactMeasurements(),
    collision_order: collisionOrder(),
  };
}
console.log(JSON.stringify(result, null, options.traces ? 0 : 2));
