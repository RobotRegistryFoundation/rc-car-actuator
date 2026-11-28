"""The PCA9685 drive backend, tested against a fake bus.

Every rule here is about a chip that holds its output forever. The tests are
written as the questions somebody would ask standing next to a car on a stand:
did it centre before it could move, does a stop actually stop, and does a
command nobody can interpret become a safe pulse rather than an undefined one.
"""
from __future__ import annotations

import math

import pytest

from rc_car_actuator.pca9685 import (
    DEFAULT_FRAME_HZ,
    NOMINAL_OSCILLATOR_HZ,
    Channel,
    DriveChannels,
    PCA9685Drive,
)

_LED0_ON_L = 0x06
_PRESCALE = 0xFE
_MODE1 = 0x00


class FakeBus:
    """Records every register write, and can be told to fail on cue."""

    def __init__(self):
        self.writes: list[tuple[int, int, int]] = []
        self.registers: dict[int, int] = {}
        self.fail_on_register: int | None = None

    def write_byte_data(self, addr: int, register: int, value: int) -> None:
        if self.fail_on_register is not None and register == self.fail_on_register:
            raise OSError("I2C write failed")
        self.writes.append((addr, register, value))
        self.registers[register] = value

    def read_byte_data(self, addr: int, register: int) -> int:
        return self.registers.get(register, 0)

    # -- helpers the tests read in terms of ---------------------------------

    def pulse_counts(self, channel_index: int) -> int:
        """The current OFF count for a channel, as the chip now holds it."""
        base = _LED0_ON_L + 4 * channel_index
        low = self.registers.get(base + 2, 0)
        high = self.registers.get(base + 3, 0)
        return (high << 8) | low

    def pulse_us(self, channel_index: int, frame_hz: int = DEFAULT_FRAME_HZ) -> float:
        return self.pulse_counts(channel_index) * (1_000_000.0 / frame_hz) / 4096.0


@pytest.fixture
def bus():
    return FakeBus()


#: Arming is a real half-second of held neutral on real hardware. Tests opt out
#: rather than the default being lowered: the delay exists so an ESC recognises
#: the signal, and a suite that quietly made it zero would be testing a driver
#: nobody ships. It also perturbs the deadman's timing in the envelope tests,
#: which is how this was noticed.
NO_ARMING = DriveChannels(throttle=Channel(0), steering=Channel(1), arm_delay_s=0)


@pytest.fixture
def drive(bus):
    return PCA9685Drive(bus, channels=NO_ARMING)


# -- arming ------------------------------------------------------------------


def test_construction_centres_both_channels_before_anything_can_command_motion(bus):
    drive = PCA9685Drive(bus, channels=NO_ARMING)
    assert drive.counts(1500.0) == bus.pulse_counts(0)
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1500, abs=3)


def test_a_bus_that_fails_during_setup_still_produces_a_drive_that_ADMITS_IT(bus):
    # CONTRACT CHANGED DELIBERATELY. This used to require construction to raise,
    # on the reasoning that an object must never exist for a chip that was never
    # configured (out of reset it runs at 200 Hz, which a servo reads as a
    # permanent full-travel command).
    #
    # That reasoning protected the wrong thing. On this vehicle the PCA9685 is
    # powered from the ESC's BEC, so it is absent whenever the RC pack is flat,
    # unplugged or charging — most of the time somebody is working on the car.
    # Raising here killed the gateway at startup and crash-looped it: no status,
    # no telemetry, no way to ask the robot what was wrong. And it bought
    # nothing, because set_drive raises on the same bus error regardless. The
    # only thing refusing to construct prevented was FINDING OUT.
    #
    # So: the object exists, reports itself unreachable, and still cannot drive.
    bus.fail_on_register = _PRESCALE
    drive = PCA9685Drive(bus, channels=NO_ARMING)
    assert drive.reachable() is not None, "an unconfigured chip must not read as healthy"
    with pytest.raises(OSError):
        drive.set_drive(0.2, 0.0)


def test_the_drive_RECOVERS_when_the_chip_comes_back(bus):
    # Plugging the pack back in must not need a service restart.
    bus.fail_on_register = _PRESCALE
    drive = PCA9685Drive(bus, channels=NO_ARMING)
    assert drive.reachable() is not None

    bus.fail_on_register = None
    assert drive.reachable() is None, "the chip answered again and was not brought up"
    # And it is genuinely configured now, not merely answering: centred, at the
    # right frame rate, rather than left at the 200 Hz a reset leaves behind.
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1500, abs=3)


def test_the_frame_rate_is_written_while_the_chip_is_asleep(bus):
    # The prescale register is write-protected unless SLEEP is set. Written to an
    # awake chip it is silently ignored, and the outputs keep running at the
    # reset default with no error anywhere.
    PCA9685Drive(bus, channels=NO_ARMING)
    order = [reg for _, reg, _ in bus.writes]
    mode1_before_prescale = [
        value for (_, reg, value), position in zip(bus.writes, range(len(bus.writes)))
        if reg == _MODE1 and position < order.index(_PRESCALE)
    ]
    assert mode1_before_prescale, "MODE1 must be written before PRESCALE"
    assert mode1_before_prescale[-1] & 0x10, "SLEEP must be set when PRESCALE is written"


def test_the_chip_is_woken_after_configuration(bus):
    PCA9685Drive(bus, channels=NO_ARMING)
    assert not bus.registers[_MODE1] & 0x10, "SLEEP must be cleared before driving"


def test_sharing_a_channel_between_throttle_and_steering_is_refused(bus):
    # One channel driving both means every steering input is a throttle input,
    # and the first left turn is a launch.
    with pytest.raises(ValueError):
        PCA9685Drive(bus, channels=DriveChannels(arm_delay_s=0, throttle=Channel(0),
                                                 steering=Channel(0)))


# -- the prescale arithmetic -------------------------------------------------


def test_prescale_matches_the_datasheet_for_fifty_hertz():
    # round(25e6 / (4096 * 50)) - 1 == 121, the number every PCA9685 servo
    # example in the world uses.
    assert PCA9685Drive.prescale(50) == 121


def test_prescale_is_clamped_into_the_legal_range():
    # An out-of-range value is not rejected by the chip, it just produces a frame
    # rate nobody asked for — on hardware about to hold it forever.
    assert PCA9685Drive.prescale(10_000) >= 3
    assert PCA9685Drive.prescale(1) <= 255
    with pytest.raises(ValueError):
        PCA9685Drive.prescale(0)


def test_a_measured_oscillator_changes_the_prescale():
    # THE CALIBRATION THAT WILL BITE FIRST. A part running 4% fast emits a 1440
    # us pulse when asked for 1500 — which many ESCs read as a slow crawl in
    # reverse, i.e. a car that moves while commanded to stop.
    fast = PCA9685Drive.prescale(50, oscillator_hz=26_000_000)
    assert fast > PCA9685Drive.prescale(50, oscillator_hz=NOMINAL_OSCILLATOR_HZ)


# -- commands ----------------------------------------------------------------


def test_full_forward_and_full_reverse_are_the_hobby_standard_pulses(bus, drive):
    drive.set_drive(1.0, 0.0)
    assert bus.pulse_us(0) == pytest.approx(2000, abs=3)
    drive.set_drive(-1.0, 0.0)
    assert bus.pulse_us(0) == pytest.approx(1000, abs=3)


def test_steering_and_throttle_are_independent(bus, drive):
    drive.set_drive(0.5, -1.0)
    assert bus.pulse_us(0) == pytest.approx(1750, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1000, abs=3)


def test_a_command_beyond_full_scale_is_clamped_not_wrapped(bus, drive):
    drive.set_drive(5.0, -5.0)
    assert bus.pulse_us(0) == pytest.approx(2000, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1000, abs=3)


def test_nan_becomes_neutral_rather_than_an_undefined_pulse(bus, drive):
    drive.set_drive(float("nan"), float("nan"))
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1500, abs=3)


def test_the_off_count_never_exceeds_twelve_bits(drive):
    # A pulse longer than the frame does not become a long pulse; the counter
    # wraps and it becomes a short one, turning full forward into something near
    # neutral. Clamping is what keeps that from being expressible.
    assert drive.counts(1_000_000) == 4095
    assert drive.counts(-5) == 0
    assert drive.counts(float("nan")) == 0
    assert all(0 <= drive.counts(us) <= 4095 for us in (0, 1000, 1500, 2000, 25_000))


def test_the_high_byte_only_ever_carries_four_bits(bus, drive):
    # The top nibble of the OFF_H register is the full-off flag. Spilling bit 4
    # of a count into it would silently disable the channel.
    drive.set_drive(1.0, 1.0)
    for base in (_LED0_ON_L, _LED0_ON_L + 4):
        assert bus.registers[base + 3] <= 0x0F


# -- per-vehicle trim --------------------------------------------------------


def test_a_trimmed_neutral_is_what_gets_written(bus):
    # Two identical-looking servo headers disagree about centre: the ESC's is
    # whatever it was taught, the steering servo's is wherever the linkage puts
    # the wheels straight. Hardcoding 1500 for both is how a car creeps at rest
    # and tracks five degrees left.
    drive = PCA9685Drive(bus, channels=DriveChannels(
        arm_delay_s=0,
        throttle=Channel(0, neutral_us=1480),
        steering=Channel(1, neutral_us=1520)))
    drive.neutral()
    assert bus.pulse_us(0) == pytest.approx(1480, abs=3)
    assert bus.pulse_us(1) == pytest.approx(1520, abs=3)


def test_a_narrowed_span_protects_a_linkage_that_binds(bus):
    # A servo pushing against a mechanical bind stalls, heats, and dies.
    drive = PCA9685Drive(bus, channels=DriveChannels(
        arm_delay_s=0,
        throttle=Channel(0),
        steering=Channel(1, span_us=300)))
    drive.set_drive(0.0, 1.0)
    assert bus.pulse_us(1) == pytest.approx(1800, abs=3)


def test_inverting_a_channel_flips_it(bus):
    drive = PCA9685Drive(bus, channels=DriveChannels(
        arm_delay_s=0,
        throttle=Channel(0, invert=True), steering=Channel(1)))
    drive.set_drive(1.0, 0.0)
    assert bus.pulse_us(0) == pytest.approx(1000, abs=3)


# -- stopping ----------------------------------------------------------------


def test_neutral_writes_throttle_before_steering(bus, drive):
    # If the second write fails the car should already be stopped.
    bus.writes.clear()
    drive.neutral()
    registers = [reg for _, reg, _ in bus.writes]
    assert registers.index(_LED0_ON_L + 2) < registers.index(_LED0_ON_L + 6)


def test_neutral_still_straightens_the_wheels_when_stopping_raises(bus, drive):
    # Otherwise a failed stop leaves the wheels locked over for whatever happens
    # next — and what happens next is the deadman writing neutral again.
    drive.set_drive(0.5, 1.0)
    bus.fail_on_register = _LED0_ON_L + 2      # throttle OFF_L
    with pytest.raises(OSError):
        drive.neutral()
    assert bus.pulse_us(1) == pytest.approx(1500, abs=3)


def test_off_sets_the_full_off_bit_for_every_channel(bus, drive):
    drive.off()
    assert bus.registers[0xFD] == 0x10


def test_set_drive_after_neutral_moves_again(bus, drive):
    # Neutral must not latch anything: the deadman stops the car between
    # commands constantly, and a stop that could not be undone would make the
    # first lease the only one.
    drive.neutral()
    drive.set_drive(0.3, 0.0)
    assert bus.pulse_us(0) == pytest.approx(1650, abs=3)


# -- the contract it has to satisfy ------------------------------------------


def test_it_satisfies_the_same_protocol_the_deadman_drives(bus, drive):
    # Checked structurally rather than with isinstance: `DriveHardware` is a
    # plain typing Protocol, and making it runtime-checkable to satisfy a test
    # would be the test changing the shipping contract to suit itself.
    from rc_car_actuator.drive import DriveHardware, SimulatedDrive

    required = {name for name in vars(DriveHardware) if not name.startswith("_")}
    assert required <= set(dir(drive))
    assert required <= set(dir(SimulatedDrive))
    assert math.isclose(bus.pulse_us(0), 1500, abs_tol=3)


# -- pulse-width bounds, ported from castor's RC driver ----------------------


def test_a_mistyped_trim_cannot_emit_a_pulse_that_damages_a_servo(bus):
    # The trims are per-vehicle numbers edited by hand in a config file. A fat
    # fingered 15000 must become a survivable pulse, not a 15 ms one.
    from rc_car_actuator.pca9685 import PULSE_MAX_US, PULSE_MIN_US

    drive = PCA9685Drive(bus, channels=DriveChannels(
        arm_delay_s=0,
        throttle=Channel(0, neutral_us=15000),
        steering=Channel(1, neutral_us=10)))
    drive.neutral()
    assert bus.pulse_us(0) == pytest.approx(PULSE_MAX_US, abs=3)
    assert bus.pulse_us(1) == pytest.approx(PULSE_MIN_US, abs=3)


def test_the_bounds_are_the_same_numbers_castor_uses():
    # Ported, not reinvented. If these drift apart, two drivers on one robot
    # disagree about what is safe to send the same ESC.
    from rc_car_actuator.pca9685 import PULSE_MAX_US, PULSE_MIN_US

    assert (PULSE_MIN_US, PULSE_MAX_US) == (500, 2500)


# -- ESC arming --------------------------------------------------------------


def test_construction_holds_neutral_long_enough_for_an_ESC_to_arm(bus, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("rc_car_actuator.pca9685.time.sleep", slept.append)
    PCA9685Drive(bus)                     # default channels => default arm delay
    assert slept and slept[0] == pytest.approx(0.5), \
        "an ESC that never armed ignores everything afterwards"
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3), "and it is NEUTRAL it holds"


def test_reverse_arming_is_OFF_by_default_at_this_layer(bus, monkeypatch):
    # castor's driver defaults it on; this one sits under a 50 ms deadman
    # watchdog and the handshake sleeps. A stop must never wait on an ESC.
    slept: list[float] = []
    monkeypatch.setattr("rc_car_actuator.pca9685.time.sleep", slept.append)
    drive = PCA9685Drive(bus, channels=NO_ARMING)
    drive.set_drive(0.4, 0.0)
    drive.set_drive(-0.4, 0.0)
    assert slept == [], "no handshake unless the operator asked for one"


def test_reverse_arming_sends_neutral_first_when_enabled(bus):
    ch = DriveChannels(arm_delay_s=0, throttle=Channel(0), steering=Channel(1),
                       esc_reverse_arming=True, esc_arm_neutral_ms=1)
    drive = PCA9685Drive(bus, channels=ch)
    drive.set_drive(0.4, 0.0)
    bus.writes.clear()
    drive.set_drive(-0.4, 0.0)
    # Neutral before the reverse pulse: the whole point of the handshake.
    throttles = [t for c, t in _throttle_sequence(bus) if c == 0]
    assert throttles[0] == pytest.approx(1500, abs=3)
    assert throttles[-1] == pytest.approx(1300, abs=3)


def test_only_the_forward_to_reverse_TRANSITION_arms(bus):
    ch = DriveChannels(arm_delay_s=0, throttle=Channel(0), steering=Channel(1),
                       esc_reverse_arming=True, esc_arm_neutral_ms=1)
    drive = PCA9685Drive(bus, channels=ch)
    drive.set_drive(-0.4, 0.0)      # first reverse: arms
    bus.writes.clear()
    drive.set_drive(-0.6, 0.0)      # still reverse: must NOT re-handshake
    throttles = [t for c, t in _throttle_sequence(bus) if c == 0]
    assert throttles == [pytest.approx(1200, abs=3)]


def test_A_STOP_CUTS_THE_HANDSHAKE_SHORT(bus):
    """The rule this whole layer is built around: stopping never waits.

    A reverse handshake can sleep for hundreds of milliseconds. If a deadman
    expiry had to queue behind it, a stop would land late by exactly that much.
    So every pause is a wait on the stop event, and neutral() sets it.
    """
    import threading

    ch = DriveChannels(arm_delay_s=0, throttle=Channel(0), steering=Channel(1),
                       esc_reverse_arming=True, esc_arm_neutral_ms=5000,
                       esc_double_tap_reverse=True)
    drive = PCA9685Drive(bus, channels=ch)
    drive.set_drive(0.4, 0.0)

    done = threading.Event()

    def reverse():
        drive.set_drive(-0.4, 0.0)
        done.set()

    threading.Thread(target=reverse, daemon=True).start()
    import time as _t
    _t.sleep(0.05)                       # let the handshake begin and block
    started = _t.monotonic()
    drive.neutral()                      # the deadman's move
    assert _t.monotonic() - started < 1.0, "neutral() waited on the handshake"
    assert done.wait(timeout=2.0), "the handshake never abandoned itself"
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3), "and it ended at neutral"


def _throttle_sequence(bus):
    """(channel, pulse_us) for every complete channel write, in order."""
    out = []
    pending: dict[int, dict[int, int]] = {}
    for _, reg, val in bus.writes:
        if reg < _LED0_ON_L:
            continue
        channel, offset = divmod(reg - _LED0_ON_L, 4)
        pending.setdefault(channel, {})[offset] = val
        if offset == 3:
            counts = pending[channel].get(2, 0) | (val << 8)
            out.append((channel, counts * (1_000_000.0 / DEFAULT_FRAME_HZ) / 4096.0))
    return out


class TestReachability:
    """The chip that vanished while telemetry kept saying everything was fine.

    On the bench the PCA9685 dropped off the bus mid-session: i2cdetect lost
    0x40 while the fuel gauge two addresses down kept answering. Every drive.set
    failed with OSError 121, and status.report still reported
    hardware=PCA9685Drive, throttle 0.0, no error field.
    """

    def test_a_present_chip_reports_reachable(self):
        from rc_car_actuator.pca9685 import PCA9685Drive

        drive = PCA9685Drive(bus=FakeBus())
        assert drive.reachable() is None

    def test_a_vanished_chip_reports_why(self):
        from rc_car_actuator.pca9685 import PCA9685Drive

        bus = FakeBus()
        drive = PCA9685Drive(bus=bus)

        def gone(addr, register):
            raise OSError(121, "Remote I/O error")

        bus.read_byte_data = gone
        detail = drive.reachable()
        assert detail is not None
        assert "121" in detail or "Remote I/O" in detail

    def test_telemetry_admits_the_chip_is_gone(self):
        """The actual regression: a green-looking robot that cannot move."""
        from rc_car_actuator.actuator import RCCarActuator
        from rc_car_actuator.pca9685 import PCA9685Drive

        bus = FakeBus()
        actuator = RCCarActuator(hardware=PCA9685Drive(bus=bus))
        assert actuator.read_state()["hardware_reachable"] is True

        def gone(addr, register):
            raise OSError(121, "Remote I/O error")

        bus.read_byte_data = gone
        telemetry = actuator.read_state()
        assert telemetry["hardware"] == "PCA9685Drive"
        assert telemetry["hardware_reachable"] is False, "reported healthy with no chip"
        assert telemetry["hardware_detail"]

    def test_a_backend_that_cannot_be_probed_says_unknown_not_yes(self):
        from rc_car_actuator.actuator import RCCarActuator
        from rc_car_actuator.drive import SimulatedDrive

        telemetry = RCCarActuator(hardware=SimulatedDrive()).read_state()
        # None means "no answer available". True would be a claim nothing checked.
        assert telemetry["hardware_reachable"] is None


# -- a chip that power-cycled under a running driver (OpenCastor#947) --------

#: What a PCA9685 holds after a power-on reset, per the datasheet: PRESCALE
#: back to 0x1E (~200 Hz) and MODE1 asleep with ALLCALL set.
_RESET_PRESCALE = 0x1E
_RESET_MODE1 = 0x11


def _power_cycle(bus):
    """The pack is unplugged and plugged back in; the gateway never noticed."""
    bus.registers[_PRESCALE] = _RESET_PRESCALE
    bus.registers[_MODE1] = _RESET_MODE1


def test_A_POWER_CYCLED_CHIP_IS_RECONFIGURED_BEFORE_THE_NEXT_COMMAND(bus, drive):
    """Found live: after a disarm/re-arm the chip ran at 200 Hz while the
    driver still believed 50 Hz, so every command was accepted, written, and
    emitted at a quarter of its width. The first command after the cycle must
    reconfigure the chip BEFORE writing a pulse, so no wrong-scale pulse lands."""
    drive.set_drive(0.2, 0.0)
    _power_cycle(bus)
    writes_before = len(bus.writes)

    drive.set_drive(0.2, 0.0)

    assert bus.registers[_PRESCALE] == PCA9685Drive.prescale(DEFAULT_FRAME_HZ)
    new = bus.writes[writes_before:]
    prescale_at = next(i for i, w in enumerate(new) if w[1] == _PRESCALE)
    first_channel_write = next(
        i for i, w in enumerate(new) if _LED0_ON_L <= w[1] < _LED0_ON_L + 8
    )
    assert prescale_at < first_channel_write


def test_a_chip_that_kept_its_configuration_is_not_reconfigured(bus, drive):
    drive.set_drive(0.2, 0.0)
    writes_before = len(bus.writes)
    drive.set_drive(0.3, 0.0)
    assert not any(w[1] == _PRESCALE for w in bus.writes[writes_before:])


def test_a_power_cycled_chip_that_cannot_be_reconfigured_refuses_to_drive(bus, drive):
    _power_cycle(bus)
    bus.fail_on_register = _PRESCALE
    with pytest.raises(OSError, match="lost its configuration"):
        drive.set_drive(0.2, 0.0)


#: The shipped arming hold is 0.5 s; 0.4 keeps these tests quick and still far
#: longer than the timing margins they assert.
ARMING = DriveChannels(throttle=Channel(0), steering=Channel(1), arm_delay_s=0.4)


def test_a_re_armed_ESC_gets_its_neutral_hold_before_the_next_command(bus):
    """A power cycle re-arms the ESC, so the first command after it waits out
    `arm_delay_s` of neutral before any throttle reaches the chip."""
    import time as _t

    drive = PCA9685Drive(bus, channels=ARMING)
    drive.set_drive(0.2, 0.0)
    _power_cycle(bus)
    bus.writes.clear()

    started = _t.monotonic()
    drive.set_drive(0.3, 0.0)

    assert _t.monotonic() - started >= 0.35, "the re-armed ESC never got its neutral hold"
    throttles = [t for c, t in _throttle_sequence(bus) if c == 0]
    assert throttles[0] == pytest.approx(1500, abs=3), "neutral first"
    assert throttles[-1] == pytest.approx(1650, abs=3), "then the command"


def test_A_STOP_DURING_RE_ARMING_DROPS_THE_COMMAND(bus):
    """Found in review: the re-arm hold was a plain sleep. A stop landing in it
    was acknowledged, then this command cleared it and drove for its whole lease.
    The hold is a wait on the stop event now, and a stop ends the command."""
    import threading
    import time as _t

    drive = PCA9685Drive(bus, channels=ARMING)
    drive.set_drive(0.2, 0.0)
    _power_cycle(bus)

    done = threading.Event()

    def command():
        drive.set_drive(0.3, 0.0)
        done.set()

    threading.Thread(target=command, daemon=True).start()
    _t.sleep(0.1)                        # reconfigured, holding neutral for the ESC
    stopped_at = _t.monotonic()
    drive.neutral()                      # the deadman's move
    assert done.wait(timeout=2.0), "the command never finished"
    assert _t.monotonic() - stopped_at < 0.2, "the command sat out the hold after a stop"
    assert bus.pulse_us(0) == pytest.approx(1500, abs=3), "and the car did not drive"


def test_a_stop_that_cut_the_hold_short_does_not_shorten_the_next_one(bus):
    """The ESC still needs its neutral; the next command waits for what is left."""
    import threading
    import time as _t

    drive = PCA9685Drive(bus, channels=ARMING)
    drive.set_drive(0.2, 0.0)
    _power_cycle(bus)
    first = threading.Thread(target=drive.set_drive, args=(0.3, 0.0), daemon=True)
    first.start()
    _t.sleep(0.1)
    drive.neutral()
    first.join(timeout=2.0)

    started = _t.monotonic()
    drive.set_drive(0.3, 0.0)
    assert _t.monotonic() - started >= 0.2, "the rest of the hold was skipped"
    assert bus.pulse_us(0) == pytest.approx(1650, abs=3)


def test_reachable_reports_and_repairs_a_power_cycled_chip(bus, drive):
    """`reachable()` is what telemetry polls. Answering at the reset frame rate
    is not healthy, so it must reconfigure rather than report None on a chip
    that would emit garbage."""
    _power_cycle(bus)
    assert drive.reachable() is None
    assert bus.registers[_PRESCALE] == PCA9685Drive.prescale(DEFAULT_FRAME_HZ)
    assert not bus.registers[_MODE1] & 0x10


def test_stop_during_re_arm_hold_never_bills_envelope_or_rearms_deadman(bus):
    """End-to-end through RCCarActuator: if `drive.stop` aborts `set_drive()`
    during the re-arm hold, the actuator must NOT bill the envelope, must NOT
    re-arm the deadman, and must return an honest stopped receipt."""
    import threading
    import time as _t
    from pathlib import Path
    from rc_car_actuator.actuator import RCCarActuator

    drive = PCA9685Drive(bus, channels=ARMING)
    actuator = RCCarActuator(hardware=drive, lease_timeout_s=0.3)
    try:
        actuator.envelope_open(motion_budget_s=10.0, window_s=60.0, max_throttle=0.5)
        _power_cycle(bus)

        result_holder: list = []

        def run_drive():
            res = actuator.execute(
                envelope={
                    "tool_name": "drive.set",
                    "tool_args": {"throttle": 0.3, "steering": 0.0, "duration_s": 2.0},
                    "scope": "CONTROL",
                },
                manifest_path=Path("/tmp/unused.md"),
                tier="actuate",
                config={},
            )
            result_holder.append(res)

        t = threading.Thread(target=run_drive, daemon=True)
        t.start()
        _t.sleep(0.1)
        actuator.drive_stop()
        t.join(timeout=2.0)

        assert len(result_holder) == 1
        outcome = result_holder[0]
        assert outcome.success is True
        assert outcome.telemetry["throttle"] == 0.0
        assert outcome.telemetry["lease_s"] == 0.0
        assert outcome.telemetry["lease_cut_by"] == "stopped"
        assert outcome.telemetry["aborted_by_stop"] is True
        assert outcome.telemetry["stops_at_monotonic"] is None
        assert actuator.read_state()["lease_alive"] is False
        assert actuator.read_state()["envelope"]["motion_spent_s"] == pytest.approx(0.0, abs=0.01)
        assert bus.pulse_us(0) == pytest.approx(1500, abs=3)
    finally:
        actuator.shutdown()


def test_stop_during_reverse_handshake_never_rearms_deadman(bus):
    """Same invariant for `_arm_reverse()`: an aborted reverse handshake must
    not re-arm the deadman or claim throttle was applied."""
    import threading
    import time as _t
    from pathlib import Path
    from rc_car_actuator.actuator import RCCarActuator

    ch = DriveChannels(
        arm_delay_s=0,
        throttle=Channel(0),
        steering=Channel(1),
        esc_reverse_arming=True,
        esc_arm_neutral_ms=500,
    )
    drive = PCA9685Drive(bus, channels=ch)
    actuator = RCCarActuator(hardware=drive, lease_timeout_s=0.3)
    try:
        actuator.envelope_open(motion_budget_s=10.0, window_s=60.0, max_throttle=0.5)
        drive.set_drive(0.3, 0.0)

        result_holder: list = []

        def run_reverse():
            res = actuator.execute(
                envelope={
                    "tool_name": "drive.set",
                    "tool_args": {"throttle": -0.3, "steering": 0.0, "duration_s": 2.0},
                    "scope": "CONTROL",
                },
                manifest_path=Path("/tmp/unused.md"),
                tier="actuate",
                config={},
            )
            result_holder.append(res)

        t = threading.Thread(target=run_reverse, daemon=True)
        t.start()
        _t.sleep(0.08)
        actuator.drive_stop()
        t.join(timeout=2.0)

        assert len(result_holder) == 1
        outcome = result_holder[0]
        assert outcome.telemetry["throttle"] == 0.0
        assert outcome.telemetry["lease_s"] == 0.0
        assert outcome.telemetry["lease_cut_by"] == "stopped"
        assert actuator.read_state()["lease_alive"] is False
        assert bus.pulse_us(0) == pytest.approx(1500, abs=3)
    finally:
        actuator.shutdown()


def test_concurrent_reachable_and_set_drive_reconfigure_cleanly(bus):
    """`reachable()` and `set_drive()` racing after a power cycle must
    synchronise through `_reconfig_lock` without double-reconfiguring."""
    import threading

    drive = PCA9685Drive(bus, channels=NO_ARMING)
    _power_cycle(bus)
    bus.writes.clear()

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def do_reachable():
        try:
            barrier.wait()
            assert drive.reachable() is None
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def do_drive():
        try:
            barrier.wait()
            assert drive.set_drive(0.25, 0.0) is True
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=do_reachable), threading.Thread(target=do_drive)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    assert not errors
    prescale_writes = [w for w in bus.writes if w[1] == _PRESCALE]
    assert len(prescale_writes) == 1, f"expected single reconfigure, saw {len(prescale_writes)}"
