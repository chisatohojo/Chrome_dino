"""Research environment for Mesa Runner."""

ENV_VERSION = "mesa-runner-1"
ENV_ID = "MesaRunner-v0"


# Import Gymnasium here only when registration is explicitly requested.
def register_env() -> None:
    from gymnasium import register, registry

    if ENV_ID not in registry:
        register(ENV_ID, entry_point="chrome_dino.env:RunnerEnv")
