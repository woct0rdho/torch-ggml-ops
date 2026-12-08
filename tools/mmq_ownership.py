"""How a routed body learns which rows it owns.

A `Serial` body walks the route bank itself and derives each group's row range
from the expert offsets. A `DeviceRowTasks` body reads a task bank that
`grouped_row_task_setup` built, so a workgroup owns one tile of one expert and
a tall expert spreads over several workgroups.

The two names are the values the generated deployment record carries, so the
catalog, the record, the launch plan and every launcher spell the concept once.
"""

from enum import Enum


class Ownership(str, Enum):
    SERIAL = "Serial"
    DEVICE_ROW_TASKS = "DeviceRowTasks"
