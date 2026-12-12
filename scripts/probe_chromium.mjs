// Evaluate a few methods from a pinned upstream checkout with inert UI dependencies.
import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {stripTypeScriptTypes} from 'node:module';
import {join} from 'node:path';

const sha = '0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c';
const root = 'components/neterror/resources/dino_game';
const destination = process.argv[2] ?? 'outputs/chromium-reference';
const names = [
  'constants.ts', 'utils.ts', 'offline_sprite_definitions.ts', 'trex.ts',
  'obstacle.ts', 'horizon.ts', 'distance_meter.ts', 'night_mode.ts', 'offline.ts',
];
const files = {};
if (process.argv.includes('--fetch')) {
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
let now = 1000;
const constants = load('constants.ts', {
  window: {navigator: {userAgent: 'Desktop'}, devicePixelRatio: 1},
  document: {documentElement: {dir: 'ltr'}},
}, ['DEFAULT_DIMENSIONS', 'FPS', 'IS_MOBILE', 'IS_HIDPI', 'IS_RTL', 'IS_IOS']);
const {getTimeStamp} = load('utils.ts', {...constants, performance: {now: () => now}}, ['getTimeStamp']);
const sprite = load('offline_sprite_definitions.ts', {}, ['CollisionBox', 'spriteDefinitionByType']);
const {CollisionBox} = sprite;
const shared = {...constants, ...sprite, assert, getTimeStamp};
const {Trex} = load('trex.ts', shared, ['Trex']);
const {Runner, defaultBaseConfig, normalModeConfig, boxCompare} =
  load('offline.ts', shared, ['Runner', 'defaultBaseConfig', 'normalModeConfig', 'boxCompare']);
const {DistanceMeter} = load('distance_meter.ts', shared, ['DistanceMeter']);
const {Horizon} = load('horizon.ts', shared, ['Horizon']);
const getRandomNum = load('utils.ts', {
  ...shared, Math: Object.assign(Object.create(Math), {random: () => 0}),
}, ['getRandomNum']).getRandomNum;
const {Obstacle} = load('obstacle.ts', {...shared, getRandomNum}, ['Obstacle']);
const config = {...defaultBaseConfig, ...normalModeConfig};
const canvas = {getContext: () => ({drawImage: noOp})};
const resource = {getConfig: () => config, getRunnerImageSprite: () => ({})};

function jump(hz, kind) {
  const rex = new Trex(canvas, {x: 0, y: 0}, resource);
  rex.reset();
  const ground = rex.yPos;
  rex.startJump(config.speed);
  let max = 0;
  let frames = 0;
  while (rex.jumping && frames < hz * 2) {
    if (kind === 'release' && frames === Math.ceil(hz * 4 / 60)) rex.endJump();
    if (kind === 'dive' && frames === Math.ceil(hz * 4 / 60)) rex.setSpeedDrop();
    rex.updateJump(1000 / hz);
    max = Math.max(max, ground - rex.yPos);
    frames++;
  }
  assert.equal(rex.jumping, false);
  return {apex_px: max, frames, milliseconds: frames * 1000 / hz};
}

function sampleRunner(hz) {
  now = 1000;
  let firstSpawn = null;
  let firstNight = null;
  const runner = Object.assign(Object.create(Runner.prototype), {
    config, time: now, currentSpeed: config.speed, msPerFrame: 1000 / constants.FPS,
    distanceRan: 0, runningTime: 0, playing: true, activated: true, crashed: false,
    playingIntro: false, altGameModeFlashTimer: null, invertTimer: 0, inverted: false,
    tRex: {jumping: false, jumpCount: 0, update: noOp},
    clearCanvas: noOp, scheduleNextUpdate: noOp, isAltGameModeEnabled: () => false,
    invert() {
      if (this.invertTrigger && firstNight === null) firstNight = now - 1000;
    },
    horizon: {obstacles: [], update(_delta, _speed, hasObstacles) {
      if (hasObstacles && firstSpawn === null) firstSpawn = now - 1000;
    }},
    distanceMeter: Object.assign(Object.create(DistanceMeter.prototype), {update: () => false}),
    canvasCtx: {},
  });
  let speedAtOneSecond;
  for (let frame = 1; frame <= 180 * hz; frame++) {
    now = 1000 + frame * 1000 / hz;
    runner.update();
    if (frame === hz) speedAtOneSecond = runner.currentSpeed;
  }
  return {speedAtOneSecond, firstSpawn, firstNight, speedAt180s: runner.currentSpeed};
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
console.log(JSON.stringify({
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
}, null, 2));
