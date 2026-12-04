"""One-motor, bounded diagnostic for the Sunday A1 hand grippers.

Run only with the robot suspended, the gripper empty, the sweep area clear,
and an operator at the motor power cutoff. This does not control the arms,
legs, or any other hand motor. It is a direction check, not a teleop program.
"""

import argparse
import time

from rollout import LegBus


PORTS = {
    "left": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D040665-if00",
    "right": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6082486-if00",
}
MOTOR_ID = 6


def write(bus, address, value, size):
    fn = bus.packet.write1ByteTxRx if size == 1 else bus.packet.write2ByteTxRx
    comm, error = fn(bus.port, MOTOR_ID, address, value)
    if comm != bus.sdk.COMM_SUCCESS or error:
        raise OSError(f"Motor {MOTOR_ID} write {address}: communication={comm}, device={error}")
    if bus.read(MOTOR_ID, address, size) != value:
        raise OSError(f"Motor {MOTOR_ID} write {address} did not read back")


def inspect(bus):
    state = {
        "model": bus.read(MOTOR_ID, 3),
        "mode": bus.read(MOTOR_ID, 33, 1),
        "torque": bus.read(MOTOR_ID, 40, 1),
        "min": bus.read(MOTOR_ID, 9),
        "max": bus.read(MOTOR_ID, 11),
        "position": bus.read(MOTOR_ID, 56),
        "speed": bus.read(MOTOR_ID, 46),
        "torque_limit": bus.read(MOTOR_ID, 48),
        "status": bus.read(MOTOR_ID, 65, 1),
    }
    print(state, flush=True)
    if state["model"] != 777 or state["mode"] != 0 or state["torque"] != 0:
        raise RuntimeError("Expected STS3215 in position mode with torque OFF")
    if state["status"] != 0:
        raise RuntimeError("Servo reports a fault")
    return state


def jog(bus, state, delta, torque_limit, speed, seconds):
    start = state["position"]
    target = start + delta
    if not state["min"] + 30 <= target <= state["max"] - 30:
        raise ValueError("Target is too near a configured angle limit")
    original_speed = state["speed"]
    original_limit = state["torque_limit"]
    if torque_limit > original_limit:
        raise ValueError("Requested torque limit exceeds the motor's original setting")
    enabled = False
    try:
        write(bus, 46, speed, 2)
        write(bus, 48, torque_limit, 2)  # Never exceed the original setting.
        write(bus, 42, start, 2)  # Prevent a jump to a stale stored goal.
        write(bus, 40, 1, 1)
        enabled = True
        time.sleep(0.15)
        held = bus.read(MOTOR_ID, 56)
        if abs(held - start) > 8:
            raise RuntimeError(f"Unexpected motion when enabling torque: {start}->{held}")
        print(f"Moving motor {MOTOR_ID}: {start} -> {target}", flush=True)
        write(bus, 42, target, 2)
        began = time.monotonic()
        deadline = began + seconds
        while time.monotonic() < deadline:
            actual = bus.read(MOTOR_ID, 56)
            print(f"position={actual} load_raw={bus.read(MOTOR_ID, 60)}", flush=True)
            if abs(actual - start) > abs(delta) + 12:
                raise RuntimeError("Motion exceeded requested range")
            if (actual - start) * delta < -8:
                raise RuntimeError("Motor moved opposite the requested direction")
            if bus.read(MOTOR_ID, 65, 1) != 0:
                raise RuntimeError("Servo reported a fault during motion")
            if time.monotonic() - began > 1.5 and abs(actual - start) < 3:
                raise RuntimeError("No progress; stopping before sustained stall")
            if abs(actual - target) <= 3:
                break
            time.sleep(0.1)
    finally:
        if enabled:
            try:
                actual = bus.read(MOTOR_ID, 56)
                write(bus, 42, actual, 2)
            except Exception as exc:
                print(f"Could not latch final position: {exc}", flush=True)
        off = False
        for _ in range(3):
            try:
                write(bus, 40, 0, 1)
                off = True
                break
            except Exception as exc:
                print(f"Torque-off retry: {exc}", flush=True)
        if not off:
            print("CUT MOTOR POWER NOW: torque-off could not be verified", flush=True)
            raise RuntimeError("Torque-off could not be verified")
        print("Torque OFF verified", flush=True)
        write(bus, 46, original_speed, 2)
        write(bus, 48, original_limit, 2)
        print(f"Final position={bus.read(MOTOR_ID, 56)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("side", choices=PORTS)
    parser.add_argument("--delta", type=int, default=0)
    parser.add_argument("--torque-limit", type=int, default=100)
    parser.add_argument("--speed", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=1.2)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and not 0 < abs(args.delta) <= 250:
        parser.error("Execution requires a nonzero delta of at most 250 ticks")
    if not 50 <= args.torque_limit <= 500:
        parser.error("Torque limit must be between 50 and 500 (original is 500)")
    if not 10 <= args.speed <= 200 or not 0.5 <= args.seconds <= 5.0:
        parser.error("Speed must be 10..200 and duration 0.5..5 seconds")
    bus = LegBus(PORTS[args.side], 1_000_000, [MOTOR_ID])
    try:
        state = inspect(bus)
        if args.execute:
            jog(bus, state, args.delta, args.torque_limit, args.speed, args.seconds)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
