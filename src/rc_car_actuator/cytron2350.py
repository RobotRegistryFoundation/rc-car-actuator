"""Cytron Motion 2350 Pro (RP2350) 4-channel Mecanum drive over USB CDC serial.

The Cytron Motion 2350 Pro sits between the Raspberry Pi and the four brushed
Mecanum motors (M1..M4 on GP8/9, GP10/11, GP12/13, GP14/15). Because it is an
MCU with its own clock, it enforces a hardware deadman lease in firmware: each
command sends `{"cmd":"mecanum","vx":...,"vy":...,"vz":...,"lease_ms":...}` or
`{"cmd":"motors","m1":...,"m2":...,"m3":...,"m4":...,"lease_ms":...}`, and the
RP2350 zeros all four motor PWM channels in firmware the instant `lease_ms`
expires without a renewal — even if Linux panics, the gateway process is
SIGKILLed, or the USB cable is pulled.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass

from .drive import clamp

logger = logging.getLogger("rc_car.cytron2350")


@dataclass(frozen=True)
class MecanumConfig:
    """Per-chassis motor polarity and firmware lease parameters."""

    invert_fl: bool = False  # M1: front-left
    invert_fr: bool = False  # M2: front-right
    invert_rl: bool = False  # M3: rear-left
    invert_rr: bool = False  # M4: rear-right
    #: Firmware deadman lease sent with each setpoint, milliseconds.
    firmware_lease_ms: int = 600


def mix_mecanum(
    vx: float,
    vy: float,
    vz: float,
    cfg: MecanumConfig = MecanumConfig(),
) -> tuple[float, float, float, float]:
    """Resolve holonomic (vx, vy, vz) in [-1, 1] into (m1_fl, m2_fr, m3_rl, m4_rr).

    Standard X-configuration Mecanum kinematics:
      * vx: forward (+) / backward (-)
      * vy: strafe right (+) / strafe left (-)
      * vz: yaw clockwise/right (+) / counter-clockwise/left (-)

    Normalized by max(1.0, |fl|, |fr|, |rl|, |rr|) so combined translation +
    strafe + yaw preserves the commanded direction vector without exceeding
    [-1.0, 1.0] on any wheel.
    """
    vx_c = clamp(vx)
    vy_c = clamp(vy)
    vz_c = clamp(vz)

    fl = vx_c + vy_c + vz_c
    fr = vx_c - vy_c - vz_c
    rl = vx_c - vy_c + vz_c
    rr = vx_c + vy_c - vz_c

    peak = max(1.0, abs(fl), abs(fr), abs(rl), abs(rr))
    fl /= peak
    fr /= peak
    rl /= peak
    rr /= peak

    if cfg.invert_fl:
        fl = -fl
    if cfg.invert_fr:
        fr = -fr
    if cfg.invert_rl:
        rl = -rl
    if cfg.invert_rr:
        rr = -rr

    return (round(fl, 4), round(fr, 4), round(rl, 4), round(rr, 4))


class Cytron2350MecanumDrive:
    """4-wheel Mecanum drive on a Cytron Motion 2350 Pro over USB CDC serial."""

    firmware_lease: bool = True

    def __init__(self, port, config: MecanumConfig = MecanumConfig()) -> None:  # noqa: ANN001
        self._port = port
        self._cfg = config
        self._lock = threading.Lock()
        self._last_wheels: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_holonomic: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.neutral()

    @property
    def last_wheels(self) -> tuple[float, float, float, float]:
        with self._lock:
            return self._last_wheels

    @property
    def last_holonomic(self) -> tuple[float, float, float]:
        with self._lock:
            return self._last_holonomic

    def _send(self, payload: dict) -> dict | None:
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self._port.write(line.encode("utf-8"))
        flush = getattr(self._port, "flush", None)
        if callable(flush):
            flush()
        readline = getattr(self._port, "readline", None)
        if callable(readline):
            raw = readline()
            if raw:
                try:
                    return json.loads(raw.decode("utf-8", errors="replace").strip())
                except Exception:  # noqa: BLE001
                    return None
        return None

    def set_drive(self, throttle: float, steering: float) -> None:
        """2-DoF compatibility seam (vx = throttle, vy = 0, vz = steering)."""
        self.set_holonomic(vx=throttle, vy=0.0, vz=steering)

    def set_holonomic(self, vx: float, vy: float, vz: float) -> None:
        """Command 3-DoF holonomic motion: forward (vx), strafe (vy), yaw (vz)."""
        wheels = mix_mecanum(vx, vy, vz, self._cfg)
        m1, m2, m3, m4 = wheels
        with self._lock:
            self._send({
                "cmd": "motors",
                "m1": m1,
                "m2": m2,
                "m3": m3,
                "m4": m4,
                "lease_ms": self._cfg.firmware_lease_ms,
            })
            self._last_wheels = wheels
            self._last_holonomic = (clamp(vx), clamp(vy), clamp(vz))

    def neutral(self) -> None:
        with self._lock:
            self._send({"cmd": "stop"})
            self._last_wheels = (0.0, 0.0, 0.0, 0.0)
            self._last_holonomic = (0.0, 0.0, 0.0)

    def reachable(self) -> str | None:
        """None if the Cytron Motion 2350 Pro serial port is open and healthy."""
        with self._lock:
            if getattr(self._port, "closed", False) or not getattr(self._port, "is_open", True):
                return "serial port is closed"
            name = getattr(self._port, "port", None)
            if isinstance(name, str) and name.startswith("/dev/"):
                import os
                if not os.path.exists(name):
                    return f"{name} is no longer present (USB unplugged or board powered off)"
            try:
                self._send({"cmd": "ping"})
            except Exception as exc:  # noqa: BLE001
                return f"{type(exc).__name__}: {exc}"
        return None
