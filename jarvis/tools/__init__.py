"""
Jarvis' tools. Importing this package registers every tool in `registry`.

To add a tool module: write it with the @tool decorator, then import it below.
"""

from jarvis.tools.registry import ToolResult, registry, tool  # noqa: F401

# Importing a module is what registers its tools (the @tool decorators run on import)
from jarvis.tools import basic  # noqa: F401
from jarvis.tools import mac_apps  # noqa: F401
from jarvis.tools import media  # noqa: F401
from jarvis.tools import files  # noqa: F401
from jarvis.tools import weather  # noqa: F401
from jarvis.tools import memory  # noqa: F401  (Phase 5)
from jarvis.tools import agenda  # noqa: F401  (Phase 5)
from jarvis.tools import market  # noqa: F401  (Phase 6)
from jarvis.tools import research  # noqa: F401  (Phase 6)
