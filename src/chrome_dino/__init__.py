"""Gymnasium registration for Mesa Runner and the native Chrome adapter."""

ENV_VERSION = "mesa-runner-1"
ENV_ID = "MesaRunner-v0"
CHROMIUM_ENV_ID = "ChromiumDino-v0"
CHROMIUM_ENV_VERSION = "chrome-browser-bridge-1"
PIXEL_ENV_ID = "ChromiumDinoPixels-v0"


# Import Gymnasium here only when registration is explicitly requested.
def register_env() -> None:
    from gymnasium import register, registry

    if ENV_ID not in registry:
        register(ENV_ID, entry_point="chrome_dino.env:RunnerEnv")
    if CHROMIUM_ENV_ID not in registry:
        register(CHROMIUM_ENV_ID, entry_point="chrome_dino.chromium_env:ChromiumEnv")
    if PIXEL_ENV_ID not in registry:
        register(PIXEL_ENV_ID, entry_point="chrome_dino.pixel_env:PixelEnv")
