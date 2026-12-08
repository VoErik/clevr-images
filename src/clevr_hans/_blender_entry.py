"""Entry point for running a worker inside a Blender binary:

    blender -b --factory-startup -noaudio --python _blender_entry.py -- JOB.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from clevr_hans.worker import main  # noqa: E402

main()
