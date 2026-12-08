"""Run the engine as a directory (`python engine`), the shape the front spawns.

`python <dir>` puts `<dir>` on ``sys.path`` and runs ``<dir>/__main__.py``. That
is what ``UNLIMITED_SVG_ENGINE_SCRIPT=<app>/engine`` relies on, and it is also
why the package needs no install: ``import unlimited_svg_engine`` resolves from
the source tree beside this file.
"""

from unlimited_svg_engine.server import main

if __name__ == "__main__":
    main()
