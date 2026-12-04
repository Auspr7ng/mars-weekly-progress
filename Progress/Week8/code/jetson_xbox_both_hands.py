"""Bounded Xbox teleoperation for Sunday A1's two hand grippers only.

LB+A/Y controls the left hand; RB+A/Y controls the right hand. B stops both.
LB/RB may stay held. If A and Y overlap, the last press wins after an
internal stop interval. No arm or leg goals are sent.
"""

import argparse
import os
import time

from jetson_hand_jog import MOTOR_ID, PORTS, inspect, write
from jetson_xbox_shadow import button_down, controller_candidates
from rollout import LegBus


BUTTONS = {"a": 304, "b": 305, "y": 308, "lb": 310, "rb": 311}
BOUNDS = {"left": (1840, 2590), "right": (1900, 2650)}
TRIGGER = {"left": "lb", "right": "rb"}
MAX_LEAD_TICKS = 200
END_TOLERANCE_TICKS = 50
SPEED = {"left": {-1: 150, 1: 150}, "right": {-1: 115, 1: 150}}


def controller():
    for path, name in controller_candidates():
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            continue
        return fd, path, name
    raise RuntimeError("No readable Xbox controller")


def buttons(fd, path):
    if not path.exists() or os.stat(path).st_rdev != os.fstat(fd).st_rdev:
        raise RuntimeError("Xbox controller disconnected")
    return {name: button_down(fd, code) for name, code in BUTTONS.items()}


class InputIntent:
    """Resolve overlapping A/Y presses by their latest rising edge."""

    def __init__(self):
        self.previous_a = False
        self.previous_y = False
        self.selected = 0
        self.stop_latched = False

    def update(self, raw):
        a_edge = raw["a"] and not self.previous_a
        y_edge = raw["y"] and not self.previous_y
        if raw["b"]:
            self.stop_latched = True
        elif not raw["a"] and not raw["y"]:
            self.stop_latched = False
        if a_edge and y_edge:
            self.selected = 0
        elif a_edge:
            self.selected = -1
        elif y_edge:
            self.selected = 1
        # A previously held button must not regain control when the newer
        # button is released. Only a fresh press can select a new action.
        if (self.selected == -1 and not raw["a"]) or (self.selected == 1 and not raw["y"]):
            self.selected = 0
        self.previous_a, self.previous_y = raw["a"], raw["y"]
        action = 0 if self.stop_latched else self.selected
        return {**raw, "a": action < 0, "y": action > 0}


class Hand:
    def __init__(self, side):
        self.side = side
        self.open_tick, self.closed_tick = BOUNDS[side]
        self.bus = LegBus(PORTS[side], 1_000_000, [MOTOR_ID])
        self.active = False
        self.direction = 0
        self.blocked = False
        self.cooldown_until = 0.0
        self.progress_pos = 0
        self.progress_time = 0.0
        self.last_report = 0.0
        try:
            state = inspect(self.bus)
            self.original_speed = state["speed"]
            self.original_limit = state["torque_limit"]
            if not self.open_tick - END_TOLERANCE_TICKS <= state["position"] <= self.closed_tick + END_TOLERANCE_TICKS:
                raise RuntimeError(f"{side} hand position is outside its observed range")
            if not state["min"] + 30 <= self.open_tick < self.closed_tick <= state["max"] - 30:
                raise RuntimeError(f"{side} hand range conflicts with stored servo limits")
            print(f"{side.upper()}_READY position={state['position']}", flush=True)
        except Exception:
            self.bus.close()
            raise

    def off(self):
        try:
            position = self.bus.read(MOTOR_ID, 56)
            write(self.bus, 42, position, 2)
        except Exception as exc:
            print(f"{self.side} hold-position read/write: {exc}", flush=True)
        for attempt in range(3):
            try:
                write(self.bus, 40, 0, 1)
                self.active = False
                self.direction = 0
                print(f"{self.side.upper()}_TORQUE_OFF", flush=True)
                return
            except Exception as exc:
                print(f"{self.side} torque-off attempt {attempt + 1}: {exc}", flush=True)
        print(f"CUT MOTOR POWER NOW: {self.side} torque-off unverified", flush=True)
        raise RuntimeError(f"{self.side} torque-off unverified")

    def arm_hold(self, desired, position):
        """Enable torque at the measured position, without requesting motion."""
        write(self.bus, 46, SPEED[self.side][desired], 2)
        write(self.bus, 48, min(500, self.original_limit), 2)
        write(self.bus, 42, position, 2)
        write(self.bus, 40, 1, 1)
        time.sleep(0.15)
        held = self.bus.read(MOTOR_ID, 56)
        if abs(held - position) > 8:
            raise RuntimeError(f"{self.side} hand moved unexpectedly on torque enable")
        self.active = True
        self.direction = desired
        self.progress_pos = held
        self.progress_time = time.monotonic()
        print(f"{self.side.upper()}_{'OPENING' if desired < 0 else 'CLOSING'}", flush=True)

    def step(self, state):
        now = time.monotonic()
        if not state["b"] and now >= self.cooldown_until:
            self.blocked = False
        if state["b"] or (state["a"] and state["y"]):
            self.blocked = True
        desired = 0
        if not self.blocked and state[TRIGGER[self.side]]:
            if state["a"] and not state["y"]:
                desired = -1
            elif state["y"] and not state["a"]:
                desired = 1
        if self.active and desired != self.direction:
            self.off()
            self.blocked = True
            self.cooldown_until = time.monotonic() + 1.0
            print(f"{self.side.upper()}_WAITING_TO_REVERSE", flush=True)
            return
        if desired == 0:
            return
        position = self.bus.read(MOTOR_ID, 56)
        if not self.open_tick - END_TOLERANCE_TICKS <= position <= self.closed_tick + END_TOLERANCE_TICKS:
            raise RuntimeError(f"{self.side} hand left its observed range")
        boundary = self.open_tick if desired < 0 else self.closed_tick
        if abs(position - boundary) <= END_TOLERANCE_TICKS:
            if self.active:
                self.off()
                self.blocked = True
                self.cooldown_until = time.monotonic() + 1.0
            return
        if not self.active:
            self.arm_hold(desired, position)
        target = position + desired * min(MAX_LEAD_TICKS, abs(boundary - position))
        write(self.bus, 42, target, 2)
        now = time.monotonic()
        if abs(position - self.progress_pos) >= 3:
            self.progress_pos, self.progress_time = position, now
        if now - self.progress_time > 1.5:
            raise RuntimeError(f"{self.side} hand stopped tracking")
        if self.bus.read(MOTOR_ID, 65, 1):
            raise RuntimeError(f"{self.side} hand servo reported a fault")
        if now - self.last_report > 0.5:
            print(f"{self.side} position={position} target={target}", flush=True)
            self.last_report = now

    def close(self):
        try:
            self.off()
            write(self.bus, 46, self.original_speed, 2)
            write(self.bus, 48, self.original_limit, 2)
            print(f"{self.side.upper()}_FINAL_POSITION={self.bus.read(MOTOR_ID, 56)}", flush=True)
        finally:
            self.bus.close()


def monitor(seconds):
    fd, path, name = controller()
    print(f"Xbox: {name} {path}", flush=True)
    previous = None
    try:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            state = buttons(fd, path)
            if state != previous:
                print(f"buttons={state}", flush=True)
                previous = state
            time.sleep(0.05)
    finally:
        os.close(fd)


def run(seconds):
    fd, path, name = controller()
    hands = []
    intent = InputIntent()
    print(f"Xbox: {name} {path}", flush=True)
    try:
        initial_buttons = buttons(fd, path)
        if initial_buttons["a"] or initial_buttons["y"] or initial_buttons["b"]:
            print("Release A, Y and B to arm; LB/RB may stay held", flush=True)
        release_deadline = time.monotonic() + 10.0
        while True:
            initial_buttons = buttons(fd, path)
            if not (initial_buttons["a"] or initial_buttons["y"] or initial_buttons["b"]):
                break
            if time.monotonic() > release_deadline:
                raise RuntimeError("A/Y/B stayed held during startup")
            time.sleep(0.05)
        for side in ("left", "right"):
            hands.append(Hand(side))
        print("READY: LB+A/Y left, RB+A/Y right, B stop", flush=True)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            raw = buttons(fd, path)
            state = intent.update(raw)
            dual = (state["lb"] and state["rb"] and not state["b"]
                    and state["a"] != state["y"])
            if dual and not all(hand.active for hand in hands):
                desired = -1 if state["a"] else 1
                positions = [hand.bus.read(MOTOR_ID, 56) for hand in hands]
                pending = [
                    abs(position - (hand.open_tick if desired < 0 else hand.closed_tick))
                    > END_TOLERANCE_TICKS
                    for hand, position in zip(hands, positions)
                ]
                # A hand already at its endpoint must not stop the other hand
                # from finishing the same command.
                if all(pending) and any(hand.active for hand in hands):
                    for hand in hands:
                        if hand.active:
                            hand.off()
                        hand.blocked = True
                        hand.cooldown_until = time.monotonic() + 1.0
                    print("WAITING_TO_SWITCH_TO_DUAL_CONTROL", flush=True)
                    continue
                if all(pending) and any(hand.blocked for hand in hands):
                    if all(time.monotonic() >= hand.cooldown_until for hand in hands):
                        for hand in hands:
                            hand.blocked = False
                    else:
                        time.sleep(0.06)
                        continue
                if all(pending) and all(not hand.active and not hand.blocked for hand in hands):
                    print("DUAL_PREARM_AT_CURRENT_POSITIONS", flush=True)
                    hands[0].arm_hold(desired, positions[0])
                    time.sleep(0.6)
                    current = buttons(fd, path)
                    if current != raw:
                        hands[0].off()
                        for hand in hands:
                            hand.blocked = True
                            hand.cooldown_until = time.monotonic() + 1.0
                        continue
                    hands[1].arm_hold(desired, positions[1])
                    for hand in hands:
                        hand.progress_time = time.monotonic()
                    print("DUAL_READY_TO_MOVE", flush=True)
            for hand in hands:
                hand.step(state)
            time.sleep(0.06)
    finally:
        errors = []
        for hand in hands:
            try:
                hand.close()
            except Exception as exc:
                errors.append((hand.side, str(exc)))
        os.close(fd)
        if errors:
            print(f"HAND_CLEANUP_ERRORS={errors}", flush=True)
            raise RuntimeError("Hand cleanup failed; cut motor power")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("monitor", "run"))
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120:
        parser.error("Duration must be 1..120 seconds")
    if args.mode == "monitor":
        monitor(args.seconds)
    else:
        run(args.seconds)


if __name__ == "__main__":
    main()
