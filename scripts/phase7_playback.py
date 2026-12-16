"""Exercise delivered MP4s with the installed Windows Chrome decoder and seek API."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path
from time import monotonic, sleep

from phase7_render import NAMES

from chrome_dino.chromium_browser import ChromeDinoBrowser
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, require_build, save_json
from chrome_dino.genetic_training import read

SETUP = r"""
window.cinema = (() => {
  const v = document.querySelector('video');
  const events = {};
  for (const event of ['waiting','stalled','error','playing','ended'])
    v.addEventListener(event, () => events[event] = (events[event] || 0) + 1);
  function waitEvent(name) {
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(Error(name + ' timed out')), 4200);
      v.addEventListener(name, () => { clearTimeout(timeout); resolve(); }, {once:true});
    });
  }
  async function frames(count) {
    let result = [];
    const done = new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(Error('decoded frames timed out')), 4200);
      function sample(_, meta) {
        result.push([meta.mediaTime, meta.presentedFrames]);
        if (result.length === count) { clearTimeout(t); resolve(result); }
        else v.requestVideoFrameCallback(sample);
      }
      v.requestVideoFrameCallback(sample);
    });
    await v.play();
    const out = await done;
    v.pause();
    return out;
  }
  return {
    async open() {
      if (v.readyState < 2) await waitEvent('loadeddata');
      return {duration: v.duration, width: v.videoWidth, height: v.videoHeight, clips: await frames(8)};
    },
    async seek(t) {
      const ready = waitEvent('seeked');
      v.currentTime = t;
      await ready;
      const played = await frames(3);
      return {requested:t, samples:played};
    },
    async startLong() {
      const ready = waitEvent('seeked');
      v.currentTime = 0;
      await ready;
      for (const key of Object.keys(events)) delete events[key];
      window.longRecord = {start:performance.now(), frames:0, frameGap:0, last:null, reports:0};
      let q = window.longRecord;
      const before = v.getVideoPlaybackQuality();
      function sample(_, meta) {
        if (q.last !== null) q.frameGap = Math.max(q.frameGap, meta.mediaTime - q.last);
        q.last = meta.mediaTime;
        q.reports++;
        if (!v.ended) v.requestVideoFrameCallback(sample);
      }
      v.requestVideoFrameCallback(sample);
      v.addEventListener('ended', () => {
        const after = v.getVideoPlaybackQuality();
        q.frames = after.totalVideoFrames - before.totalVideoFrames;
        q.dropped = after.droppedVideoFrames - before.droppedVideoFrames;
        q.wallSeconds = (performance.now() - q.start) / 1000;
        q.ended = true;
      }, {once:true});
      await v.play();
      return true;
    },
    status() {
      return {position:v.currentTime, duration:v.duration, quality:window.longRecord || null,
              paused:v.paused, readyState:v.readyState, networkState:v.networkState,
              buffered:Array.from({length:v.buffered.length}, (_,i)=>[v.buffered.start(i),v.buffered.end(i)]),
              events, error:v.error ? {code:v.error.code,message:v.error.message} : null};
    }
  };
})();
"""


def async_eval(browser, script):
    return browser._result(
        browser._cdp(
            "Runtime.evaluate",
            {
                "expression": script,
                "awaitPromise": True,
                "returnByValue": True,
            },
        )
    )


def check_motion(rows):
    if len(rows) < 2 or any(a[0] >= b[0] or a[1] >= b[1] for a, b in itertools.pairwise(rows)):
        raise ValueError("Chrome video playback did not present ascending decoded frames")


def player(root, name, proof, endurance, seek_times=None, *, foreground_media=False):
    target = root / "renders" / f"{name}.mp4"
    if digest_file(target) != proof["sha256"]:
        raise ValueError("MP4 differs from the verified render")
    page = root / "verification" / f"{name}-chrome.html"
    atomic_text(
        page,
        f"""<!doctype html>
<meta charset="utf-8">
<title>Cinema decoder test</title>
<video width="800" height="450" muted playsinline preload="auto" src="../renders/{name}.mp4"></video>
""",
    )
    with ChromeDinoBrowser(foreground_media=foreground_media) as browser:
        require_build(browser.identity)
        browser._socket.settimeout(12)
        browser._cdp("Page.navigate", {"url": page.absolute().as_uri()})
        if foreground_media:
            browser._cdp("Page.bringToFront")
        deadline = monotonic() + 5
        while not browser.evaluate("Boolean(document.querySelector('video'))"):
            if monotonic() > deadline:
                raise TimeoutError("Chrome did not load the playback page")
            sleep(0.03)
        browser.evaluate(SETUP)
        opened = async_eval(browser, "cinema.open()")
        check_motion(opened["clips"])
        total = proof["duration_s"]
        if (opened["width"], opened["height"]) != (1920, 1080) or abs(
            opened["duration"] - total
        ) > 1 / 60:
            raise ValueError("Chrome video dimensions or duration differ from FFprobe")
        seeks = []
        positions = seek_times or (total * 0.17, total * 0.51, total * 0.83, total - 0.5)
        for target_time in positions:
            sample = async_eval(browser, f"cinema.seek({target_time})")
            check_motion(sample["samples"])
            if abs(sample["samples"][0][0] - target_time) > 0.20:
                raise ValueError("Chrome seek resolved to the wrong presentation position")
            seeks.append(sample)
        state = browser.evaluate("cinema.status()")
        if state["error"]:
            raise ValueError("Chrome reported a media decode error")
        result = {"chrome": browser.identity, "opened": opened, "seeks": seeks}
        if endurance:
            async_eval(browser, "cinema.startLong()")
            until = monotonic() + total + 25
            checkpoint = -1
            while True:
                state = browser.evaluate("cinema.status()")
                if state["quality"].get("ended"):
                    break
                if state["error"] or monotonic() > until:
                    save_json(root / "verification" / f"{name}-chrome-stall.json", state)
                    raise RuntimeError(
                        f"continuous Chrome playback stopped at {state['position']:.3f}s: "
                        f"{state['error'] or state['events']}"
                    )
                step = int(state["position"] // 30)
                if step != checkpoint:
                    checkpoint = step
                    print("Chrome endurance", f"{state['position']:.2f}s", flush=True)
                sleep(2)
            result["continuous"] = {
                **state["quality"],
                "events": state["events"],
                "end_position": state["position"],
            }
            if abs(state["position"] - total) > 1 / 60 or state["quality"]["frameGap"] > 0.25:
                save_json(root / "verification" / f"{name}-chrome-stall.json", state)
                raise ValueError("Chrome long playback has a gap or an incorrect ending")
    return result


def standard_player(target, receipt, sha256):
    if receipt.is_file():
        result = json.loads(receipt.read_text(encoding="utf-8-sig"))
        if result["sha256"] == sha256:
            return result["windows_standard"]
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-STA",
                "-File",
                "scripts/phase7_media_player.ps1",
                "-Video",
                str(target.resolve()),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            check=False,
        )
    except OSError as exc:
        return {"available": False, "validated": False, "reason": type(exc).__name__}
    if result.returncode:
        return {"available": False, "validated": False, "exit_code": result.returncode}
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    parser.add_argument("--movie", choices=NAMES)
    parser.add_argument("--endurance", action="store_true")
    args = parser.parse_args()
    for name in (args.movie,) if args.movie else NAMES:
        file = args.root / "verification" / f"{name}-playback.json"
        proof = read(args.root / "verification" / f"{name}.json")
        cached = read(file) if file.exists() else {}
        endurance = args.endurance and name == "E-endurance"
        if (
            cached.get("sha256") == proof["sha256"]
            and (not endurance or "continuous" in cached)
            and cached.get("player_check_rev") == 2
        ):
            continue
        result = player(args.root, name, proof, endurance)
        result.update(
            {
                "sha256": proof["sha256"],
                "windows_standard": standard_player(
                    args.root / "renders" / f"{name}.mp4",
                    args.root / "verification" / f"{name}-windows-engine.json",
                    proof["sha256"],
                ),
                "player_check_rev": 2,
            }
        )
        save_json(file, result)
        print("playback verified", name, result["windows_standard"], flush=True)


if __name__ == "__main__":
    main()
