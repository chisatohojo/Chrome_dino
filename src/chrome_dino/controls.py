"""The agent action space is independent of the simulator's keyboard protocol."""

from enum import IntEnum

from .simulation import Keys


class Action(IntEnum):
    NOOP = 0
    JUMP = 1
    DUCK = 2


ACTION_KEYS = {
    Action.NOOP: Keys(),
    Action.JUMP: Keys(jump=True),
    Action.DUCK: Keys(down=True),
}
