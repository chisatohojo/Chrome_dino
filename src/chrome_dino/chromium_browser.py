"""Own a local Chrome instance and step its built-in game through DevTools."""

import base64
import hashlib
import json
import os
import shutil
import subprocess
from contextlib import suppress
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

from .simulation import Keys

WIDTH, HEIGHT, FPS = 600, 150, 60


def chrome_seed(seed: int) -> int:
    return int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:4], "little")


def find_chrome(executable: str | Path | None = None) -> str:
    if requested := executable or os.environ.get("CHROME_DINO_BINARY"):
        if binary := shutil.which(str(requested)):
            return binary
        raise FileNotFoundError("CHROME_DINO_BINARY or executable does not identify Chrome")
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if binary := shutil.which(name):
            return binary
    for prefix in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if root := os.environ.get(prefix):
            candidate = Path(root) / "Google/Chrome/Application/chrome.exe"
            if candidate.is_file():
                return str(candidate)
    mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac.is_file():
        return str(mac)
    raise FileNotFoundError("Chrome was not found. Install Chrome or set CHROME_DINO_BINARY.")


class ChromeDinoBrowser:
    """Native episode backend. Protocol calls are synchronous and process-local."""

    def __init__(self, executable: str | Path | None = None, *, foreground_media=False) -> None:
        from websocket import create_connection

        binary = find_chrome(executable)
        self._profile = TemporaryDirectory(prefix="chrome-dino-", ignore_cleanup_errors=True)
        self._process = None
        self._socket = None
        self._request_id = 0
        self._bridge = files("chrome_dino").joinpath("chromium_bridge.js").read_text("utf-8")
        try:
            self._process = subprocess.Popen(
                [
                    binary,
                    "--headless=new",
                    "--disable-background-networking",
                    *(
                        (
                            "--disable-background-timer-throttling",
                            "--disable-renderer-backgrounding",
                        )
                        if foreground_media
                        else ("--disable-gpu",)
                    ),
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--mute-audio",
                    "--lang=en-US",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={self._profile.name}",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            port_file = Path(self._profile.name) / "DevToolsActivePort"
            port = self._wait_port(port_file)
            opener = build_opener(ProxyHandler({}))
            request = Request(
                f"http://127.0.0.1:{port}/json/new?{quote('about:blank', safe='')}",
                method="PUT",
            )
            with opener.open(request, timeout=5) as response:
                tab = json.load(response)
            self._socket = create_connection(
                tab["webSocketDebuggerUrl"],
                timeout=5,
                suppress_origin=True,
                http_no_proxy=["127.0.0.1", "localhost"],
            )
            version = self._cdp("Browser.getVersion")
            self.identity = {key: version[key] for key in ("product", "revision")}
            self._cdp(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 880,
                    "height": 500,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            self._cdp(
                "Emulation.setEmulatedMedia",
                {
                    "features": [{"name": "prefers-color-scheme", "value": "light"}],
                },
            )
        except BaseException:
            self.close()
            raise

    def _wait_port(self, file: Path) -> int:
        deadline = monotonic() + 12
        while monotonic() < deadline and self._process.poll() is None:
            with suppress(FileNotFoundError, PermissionError):
                lines = file.read_text(encoding="utf-8").splitlines()
                if len(lines) >= 2:
                    return int(lines[0])
            sleep(0.025)
        raise RuntimeError("Chrome did not start its local DevTools session")

    def _cdp(self, method: str, params: dict | None = None) -> dict:
        self._request_id += 1
        request_id = self._request_id
        self._socket.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        while True:
            reply = json.loads(self._socket.recv())
            if reply.get("id") == request_id:
                if "error" in reply:
                    raise RuntimeError(f"Chrome DevTools {method}: {reply['error']['message']}")
                return reply.get("result", {})

    def evaluate(self, expression: str):
        reply = self._cdp("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        return self._result(reply)

    @staticmethod
    def _result(reply: dict):
        if "exceptionDetails" in reply:
            error = reply["exceptionDetails"]
            raise RuntimeError(error.get("exception", {}).get("description", error["text"]))
        return reply["result"].get("value")

    def reset(self, seed: int) -> dict:
        seed32 = chrome_seed(seed)
        navigation = self._cdp("Page.navigate", {"url": "chrome://dino/"})
        if navigation.get("errorText") not in (None, "net::ERR_INTERNET_DISCONNECTED"):
            raise RuntimeError(f"Chrome Dino navigation failed: {navigation['errorText']}")
        deadline = monotonic() + 6
        while monotonic() < deadline:
            if self.evaluate("document.querySelector('.runner-canvas') !== null"):
                return self._attach(seed32)
            sleep(0.02)
        raise RuntimeError("Chrome Dino canvas was not found in the installed browser")

    def _attach(self, seed: int) -> dict:
        return self._call_runner(f"function(seed) {{ return ({self._bridge})(seed, this); }}", seed)

    def _call_runner(self, function: str, *values):
        group = "chrome-dino-attach"
        callback = self._cdp(
            "Runtime.evaluate",
            {
                "expression": "window.initializeEasterEggHighScore",
                "objectGroup": group,
            },
        )["result"]
        try:
            if callback.get("type") != "function":
                raise RuntimeError("The installed Chrome build does not expose the Dino callback")
            details = self._cdp(
                "Runtime.getProperties",
                {
                    "objectId": callback["objectId"],
                    "ownProperties": True,
                },
            )
            bound = next(
                (
                    p["value"]["objectId"]
                    for p in details.get("internalProperties", [])
                    if p["name"] == "[[BoundThis]]"
                ),
                None,
            )
            if bound is None:
                raise RuntimeError("The installed Chrome build does not expose the native runner")
            return self._result(
                self._cdp(
                    "Runtime.callFunctionOn",
                    {
                        "objectId": bound,
                        "functionDeclaration": function,
                        "arguments": [{"value": value} for value in values],
                        "returnByValue": True,
                    },
                )
            )
        finally:
            self._cdp("Runtime.releaseObjectGroup", {"objectGroup": group})

    def step(self, keys: Keys) -> dict:
        return self.evaluate(f"chromeDinoResearch.advance({json.dumps([keys.jump, keys.down])})")

    def png(self, *, debug: bool = False) -> bytes:
        encoded = self.evaluate(f"chromeDinoResearch.pixels({json.dumps(debug)})")
        return base64.b64decode(encoded, validate=True)

    def close(self) -> None:
        if self._socket is not None:
            with suppress(Exception):
                self._cdp("Browser.close")
            with suppress(Exception):
                self._socket.close(timeout=0.2)
            self._socket = None
        if self._process is not None:
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)
            self._process = None
        self._profile.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
