"""Feed a Jetson-connected Xbox controller to R26 shadow inference only.

Deploy beside r26_rollout.py and jetson_xbox_shadow.py. This entry point always
selects R26's no-motor ``shadow`` mode and requires a supported suspended robot.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

from jetson_xbox_shadow import Gamepad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Path)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--suspended-fixed-base", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 10:
        parser.error("seconds must be in (0, 10]")
    if not args.suspended_fixed_base:
        parser.error("R26 shadow requires --suspended-fixed-base")

    import r26_rollout

    pad = Gamepad(args.device)
    original_history = r26_rollout.R26History
    original_argv = sys.argv
    input_log = Path(__file__).resolve().parent / f"xbox_r26_input_{time.time_ns()}.jsonl"
    try:
        first = pad.sample()
        if not first["connected"]:
            raise RuntimeError("No readable Xbox controller; run jetson_xbox_shadow.py scan")
        if not first["armed"]:
            raise RuntimeError("Centre the left stick and release LB and B before starting")

        with input_log.open("x", encoding="utf-8") as log:
            class XboxHistory(original_history):
                def advance_command(self, _requested: object) -> None:
                    state = pad.sample()
                    log.write(json.dumps({"time": time.time(), "motor_output": False, **state}) + "\n")
                    log.flush()
                    if not state["connected"]:
                        raise RuntimeError("Xbox controller disconnected during R26 shadow")
                    super().advance_command(state["command"])

            r26_rollout.R26History = XboxHistory
            sys.argv = [
                "r26_rollout.py", "shadow", "--seconds", str(args.seconds),
                "--delay", "0", "--command", "stop", "--suspended-fixed-base",
            ]
            r26_rollout.main()
    finally:
        r26_rollout.R26History = original_history
        sys.argv = original_argv
        pad.close()
    print(f"XBOX_R26_INPUT_LOG {input_log}", flush=True)


if __name__ == "__main__":
    main()
