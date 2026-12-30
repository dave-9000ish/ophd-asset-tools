#!/usr/bin/env python3
"""Generate analog-style 44.1 kHz stereo Ogg Vorbis audio assets for OutpostHD.

Uses Python standard-library waveform synthesis plus ffmpeg (libvorbis mastering).
Produces 5 ambient music tracks and 17 tactile gameplay SFX in <out-dir>/{music,sfx}/.

Dependencies: Python 3 stdlib + ffmpeg (built with libvorbis).
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

SAMPLE_RATE = 44100
TWO_PI = 2.0 * math.pi


def clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if value < lo else (hi if value > hi else value)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def write_wav_and_encode(
    left: list[float],
    right: list[float],
    out_path: Path,
    ffmpeg_filter: str,
    quality: str = "5",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    peak = max(max(abs(s) for s in left), max(abs(s) for s in right), 1e-6)
    scale = min(1.0, 0.90 / peak)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            frames = bytearray(len(left) * 4)
            pack_into = struct.pack_into
            for i, (l_s, r_s) in enumerate(zip(left, right)):
                li = int(clamp(l_s * scale) * 32767.0)
                ri = int(clamp(r_s * scale) * 32767.0)
                pack_into("<hh", frames, i * 4, li, ri)
            wf.writeframes(frames)

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(tmp_path),
            "-af",
            ffmpeg_filter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "libvorbis",
            "-q:a",
            quality,
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def make_buffers(duration_s: float) -> tuple[list[float], list[float]]:
    n = int(duration_s * SAMPLE_RATE)
    return [0.0] * n, [0.0] * n


def generate_ambient_track(
    out_path: Path,
    duration_s: float,
    root_midi: int,
    chords: list[tuple[int, ...]],
    seed: int,
    shimmer_scale: list[int],
    lpf_hz: int,
    bell_rate_s: float,
) -> None:
    rng = random.Random(seed)
    left, right = make_buffers(duration_s)
    n = len(left)
    chord_len = duration_s / len(chords)

    drone_freq = midi_to_hz(root_midi - 12)
    drone_phase_l = 0.0
    drone_phase_r = 0.0
    fifth_freq = midi_to_hz(root_midi - 5)
    fifth_phase_l = 0.0
    fifth_phase_r = 0.0

    pad_phases: list[list[float]] = []
    for chord in chords:
        pad_phases.append([rng.random() * TWO_PI for _ in range(len(chord) * 4)])

    bell_events: list[tuple[float, float, float, float]] = []
    t_ev = 3.5 + rng.random() * 2.0
    while t_ev < duration_s - 6.0:
        chord_idx = min(len(chords) - 1, int(t_ev / chord_len))
        note = rng.choice(shimmer_scale) + rng.choice([0, 12])
        pan = rng.uniform(0.2, 0.8)
        amp = rng.uniform(0.035, 0.065)
        bell_events.append((t_ev, midi_to_hz(note), pan, amp))
        t_ev += bell_rate_s * rng.uniform(0.7, 1.45) + (0.2 if chord_idx % 2 == 0 else 0.0)

    dt = 1.0 / SAMPLE_RATE
    for i in range(n):
        t = i * dt
        breath = 0.78 + 0.22 * math.sin(TWO_PI * t / 11.0)
        shimmer = 0.5 + 0.5 * math.sin(TWO_PI * t / 17.3 + 1.1)

        drone_phase_l += TWO_PI * (drone_freq * 0.999) * dt
        drone_phase_r += TWO_PI * (drone_freq * 1.001) * dt
        fifth_phase_l += TWO_PI * (fifth_freq * 0.9985) * dt
        fifth_phase_r += TWO_PI * (fifth_freq * 1.0015) * dt

        sl = 0.24 * math.sin(drone_phase_l) + 0.06 * math.sin(2.0 * drone_phase_l) + 0.09 * math.sin(fifth_phase_l) * breath
        sr = 0.24 * math.sin(drone_phase_r) + 0.06 * math.sin(2.0 * drone_phase_r) + 0.09 * math.sin(fifth_phase_r) * breath

        c_pos = t / chord_len
        c_idx = int(c_pos) % len(chords)
        c_next = (c_idx + 1) % len(chords)
        frac = c_pos - int(c_pos)
        xfade = smoothstep(0.68, 1.0, frac)

        for idx, weight in ((c_idx, 1.0 - xfade), (c_next, xfade)):
            if weight <= 1e-4:
                continue
            chord = chords[idx]
            phases = pad_phases[idx]
            chord_gain = weight * 0.10 * breath / max(1, len(chord))
            for k, mnote in enumerate(chord):
                base_hz = midi_to_hz(mnote)
                p0 = phases[k * 4 + 0] + TWO_PI * (base_hz * 0.9965) * t
                p1 = phases[k * 4 + 1] + TWO_PI * (base_hz * 1.0035) * t
                p2 = phases[k * 4 + 2] + TWO_PI * (base_hz * 0.9978) * t
                p3 = phases[k * 4 + 3] + TWO_PI * (base_hz * 1.0022) * t

                vl = (
                    math.sin(p0)
                    + 0.45 * math.sin(p1)
                    + 0.22 * math.sin(2.0 * p0)
                    + 0.08 * shimmer * math.sin(3.0 * p1)
                )
                vr = (
                    math.sin(p2)
                    + 0.45 * math.sin(p3)
                    + 0.22 * math.sin(2.0 * p2)
                    + 0.08 * shimmer * math.sin(3.0 * p3)
                )
                sl += vl * chord_gain
                sr += vr * chord_gain

        fade = smoothstep(0.0, 4.0, t) * (1.0 - smoothstep(duration_s - 5.0, duration_s, t))
        left[i] = sl * fade
        right[i] = sr * fade

    bell_dur = 4.2
    bell_len = int(bell_dur * SAMPLE_RATE)
    for start_t, freq, pan, amp in bell_events:
        start_i = int(start_t * SAMPLE_RATE)
        end_i = min(n, start_i + bell_len)
        g_l = math.cos(pan * math.pi * 0.5)
        g_r = math.sin(pan * math.pi * 0.5)
        for i in range(start_i, end_i):
            lt = (i - start_i) * dt
            env = smoothstep(0.0, 0.06, lt) * math.exp(-lt * 1.05)
            tone = (
                math.sin(TWO_PI * freq * lt)
                + 0.25 * math.sin(TWO_PI * freq * 2.0 * lt) * math.exp(-lt * 1.8)
                + 0.08 * math.sin(TWO_PI * freq * 3.0 * lt) * math.exp(-lt * 3.2)
            )
            v = tone * env * amp
            left[i] += v * g_l
            right[i] += v * g_r

    af = (
        f"highpass=f=32,"
        f"lowpass=f={lpf_hz}:poles=2,"
        f"equalizer=f=140:t=q:w=1.2:g=2.5,"
        f"equalizer=f=3200:t=q:w=1.5:g=-3.0,"
        f"aecho=0.8:0.86:90|185|310:0.26|0.20|0.14,"
        f"afade=t=in:st=0:d=3.5,"
        f"afade=t=out:st={duration_s - 4.5:.1f}:d=4.5,"
        f"volume=-6dB"
    )
    write_wav_and_encode(left, right, out_path, af, quality="5")


def gen_click(out_path: Path) -> None:
    dur = 0.065
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        freq = 320.0 - 140.0 * (t / dur)
        phase += TWO_PI * freq / SAMPLE_RATE
        env = smoothstep(0.0, 0.003, t) * math.exp(-t * 78.0)
        v = (math.sin(phase) * 0.78 + math.sin(2.0 * phase) * 0.14) * env
        left[i] = v
        right[i] = v * 0.96
    write_wav_and_encode(left, right, out_path, "lowpass=f=1300:poles=2,highpass=f=80,volume=-4dB")


def gen_hover(out_path: Path) -> None:
    dur = 0.045
    left, right = make_buffers(dur)
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        env = smoothstep(0.0, 0.003, t) * math.exp(-t * 95.0)
        v = (math.sin(TWO_PI * 520.0 * t) + 0.2 * math.sin(TWO_PI * 780.0 * t)) * env * 0.55
        left[i] = v
        right[i] = v
    write_wav_and_encode(left, right, out_path, "lowpass=f=1800:poles=2,highpass=f=180,volume=-9dB")


def gen_place_structure(out_path: Path) -> None:
    dur = 0.34
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        freq = 115.0 * math.exp(-t * 8.5) + 42.0
        phase += TWO_PI * freq / SAMPLE_RATE
        thump = math.sin(phase) * smoothstep(0.0, 0.005, t) * math.exp(-t * 11.5)
        latch = 0.0
        if t >= 0.045:
            latch_t = t - 0.045
            latch = (
                math.sin(TWO_PI * 220.0 * latch_t) * 0.34
                + math.sin(TWO_PI * 330.0 * latch_t) * 0.16
            ) * smoothstep(0.0, 0.006, latch_t) * math.exp(-latch_t * 24.0)
        v = thump * 0.88 + latch * 0.45
        left[i] = v
        right[i] = v * 0.98
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=900:poles=2,highpass=f=35,aecho=0.8:0.45:30:0.12,volume=-2dB",
    )


def gen_place_tube(out_path: Path) -> None:
    dur = 0.18
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        freq = 145.0 + 115.0 * math.exp(-t * 28.0)
        phase += TWO_PI * freq / SAMPLE_RATE
        env = smoothstep(0.0, 0.005, t) * math.exp(-t * 22.0)
        lock = math.sin(phase) * 0.72 + math.sin(TWO_PI * 410.0 * t) * 0.18 * math.exp(-t * 32.0)
        v = lock * env
        left[i] = v
        right[i] = v * 0.96
    write_wav_and_encode(left, right, out_path, "lowpass=f=1100:poles=2,highpass=f=90,volume=-4dB")


def gen_deploy_robot(out_path: Path) -> None:
    dur = 0.38
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        servo_hz = 190.0 + 180.0 * smoothstep(0.0, 0.14, t)
        phase += TWO_PI * servo_hz / SAMPLE_RATE
        servo = math.sin(phase) * smoothstep(0.0, 0.015, t) * math.exp(-t * 10.0) * 0.42
        confirm = 0.0
        if t >= 0.12:
            ct = t - 0.12
            confirm += math.sin(TWO_PI * 330.0 * ct) * smoothstep(0.0, 0.008, ct) * math.exp(-ct * 16.0) * 0.38
        if t >= 0.20:
            ct2 = t - 0.20
            confirm += math.sin(TWO_PI * 440.0 * ct2) * smoothstep(0.0, 0.008, ct2) * math.exp(-ct2 * 14.0) * 0.34
        left[i] = servo + confirm * 0.95
        right[i] = servo * 0.96 + confirm
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=2200:poles=2,aecho=0.8:0.5:45:0.16,volume=-3dB",
    )


def gen_bulldoze(out_path: Path) -> None:
    """Warm low-frequency mechanical rumble with zero random noise."""
    dur = 0.50
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        env = smoothstep(0.0, 0.02, t) * math.exp(-t * 5.2)
        freq = 56.0 - 22.0 * (t / dur)
        phase += TWO_PI * freq / SAMPLE_RATE
        lfo = 0.85 + 0.15 * math.sin(TWO_PI * 14.0 * t)
        rumble = (
            math.sin(phase) * 0.62
            + math.sin(phase * 1.5) * 0.24
            + math.sin(phase * 2.0) * 0.14
        ) * lfo
        left[i] = rumble * env
        right[i] = rumble * env * 0.98
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=320:poles=2,highpass=f=30,aecho=0.8:0.45:45:0.14,volume=-2dB",
    )


def gen_mass_driver_launch(out_path: Path) -> None:
    """Clean rising electromagnetic charge culminating in a deep sub discharge."""
    dur = 1.8
    left, right = make_buffers(dur)
    phase_charge = 0.0
    phase_sub = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        if t < 0.95:
            u = t / 0.95
            charge_hz = 110.0 + 490.0 * (u ** 1.9)
            phase_charge += TWO_PI * charge_hz / SAMPLE_RATE
            charge_env = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.88, 0.95, t))
            charge = (
                math.sin(phase_charge) * 0.52
                + math.sin(phase_charge * 1.5) * 0.24
                + math.sin(phase_charge * 2.0) * 0.14
            ) * charge_env
        else:
            charge = 0.0

        if t >= 0.90:
            lt = t - 0.90
            sub_hz = 96.0 * math.exp(-lt * 3.8) + 34.0
            phase_sub += TWO_PI * sub_hz / SAMPLE_RATE
            sub_env = smoothstep(0.0, 0.008, lt) * math.exp(-lt * 2.9)
            punch = (
                math.sin(phase_sub) * 0.85
                + math.sin(phase_sub * 2.0) * 0.22 * math.exp(-lt * 6.5)
            ) * sub_env
            shimmer_env = smoothstep(0.02, 0.14, lt) * math.exp(-lt * 3.1)
            shimmer = (
                math.sin(TWO_PI * 261.63 * lt) * 0.18
                + math.sin(TWO_PI * 392.00 * lt) * 0.15
                + math.sin(TWO_PI * 523.25 * lt) * 0.12
            ) * shimmer_env
        else:
            punch = 0.0
            shimmer = 0.0

        v = charge * 0.68 + punch * 0.92 + shimmer * 0.65
        left[i] = v
        right[i] = v * 0.98 + shimmer * 0.08
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1800:poles=2,highpass=f=28,aecho=0.8:0.5:70:0.20,volume=-1dB",
    )


def gen_turn_advance(out_path: Path) -> None:
    dur = 0.28
    left, right = make_buffers(dur)
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        env = smoothstep(0.0, 0.012, t) * math.exp(-t * 11.5)
        tone = (
            math.sin(TWO_PI * 196.0 * t) * 0.55
            + math.sin(TWO_PI * 293.66 * t) * 0.30
            + math.sin(TWO_PI * 392.0 * t) * 0.12
        )
        left[i] = tone * env
        right[i] = tone * env * 0.96
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1500:poles=2,aecho=0.8:0.6:60:0.18,volume=-5dB",
    )


def gen_research_complete(out_path: Path) -> None:
    dur = 1.25
    left, right = make_buffers(dur)
    notes = [(0.0, 293.66), (0.14, 440.0), (0.28, 587.33), (0.42, 739.99)]
    for start_t, freq in notes:
        start_i = int(start_t * SAMPLE_RATE)
        for i in range(start_i, len(left)):
            t = (i - start_i) / SAMPLE_RATE
            env = smoothstep(0.0, 0.025, t) * math.exp(-t * 3.1)
            tone = (
                math.sin(TWO_PI * freq * t) * 0.55
                + math.sin(TWO_PI * freq * 1.003 * t) * 0.25
                + math.sin(TWO_PI * freq * 2.0 * t) * 0.12 * math.exp(-t * 4.0)
            )
            left[i] += tone * env * 0.52
            right[i] += tone * env * 0.55
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=3200:poles=2,aecho=0.8:0.75:85|170:0.25|0.16,volume=-4dB",
    )


def gen_alert_warning(out_path: Path) -> None:
    dur = 0.55
    left, right = make_buffers(dur)
    for start_t, freq in ((0.0, 440.0), (0.18, 392.0)):
        start_i = int(start_t * SAMPLE_RATE)
        for i in range(start_i, len(left)):
            t = (i - start_i) / SAMPLE_RATE
            env = smoothstep(0.0, 0.012, t) * math.exp(-t * 10.0)
            tone = math.sin(TWO_PI * freq * t) + 0.18 * math.sin(TWO_PI * freq * 2.0 * t)
            left[i] += tone * env * 0.55
            right[i] += tone * env * 0.55
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1800:poles=2,aecho=0.8:0.5:70:0.16,volume=-4dB",
    )


def gen_alert_critical(out_path: Path) -> None:
    dur = 0.78
    left, right = make_buffers(dur)
    for start_t in (0.0, 0.30):
        start_i = int(start_t * SAMPLE_RATE)
        for i in range(start_i, len(left)):
            t = (i - start_i) / SAMPLE_RATE
            env = smoothstep(0.0, 0.01, t) * math.exp(-t * 7.5)
            tone = (
                math.sin(TWO_PI * 220.0 * t) * 0.65
                + math.sin(TWO_PI * 311.13 * t) * 0.42
                + math.sin(TWO_PI * 110.0 * t) * 0.35
            )
            left[i] += tone * env * 0.55
            right[i] += tone * env * 0.55
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1200:poles=2,aecho=0.8:0.6:65:0.18,volume=-2dB",
    )


def gen_lander_deploy(out_path: Path) -> None:
    """Clean tonal descent beacon + warm touchdown thump (zero random noise)."""
    dur = 0.62
    left, right = make_buffers(dur)
    sweep_phase = 0.0
    thump_phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        sweep = 0.0
        if t < 0.20:
            u = min(1.0, t / 0.18)
            sweep_hz = 260.0 - 165.0 * u
            sweep_phase += TWO_PI * sweep_hz / SAMPLE_RATE
            sweep_env = smoothstep(0.0, 0.008, t) * (1.0 - smoothstep(0.11, 0.20, t))
            sweep = (
                math.sin(sweep_phase) * 0.42
                + math.sin(sweep_phase * 1.5) * 0.12
            ) * sweep_env

        thump = 0.0
        lock = 0.0
        if t >= 0.14:
            tt = t - 0.14
            freq = 92.0 * math.exp(-tt * 7.5) + 38.0
            thump_phase += TWO_PI * freq / SAMPLE_RATE
            thump = math.sin(thump_phase) * smoothstep(0.0, 0.006, tt) * math.exp(-tt * 7.0) * 0.85
            lock = (
                math.sin(TWO_PI * 180.0 * tt) * 0.22
                + math.sin(TWO_PI * 270.0 * tt) * 0.11
            ) * smoothstep(0.0, 0.008, tt) * math.exp(-tt * 14.0)

        v = sweep + thump + lock
        left[i] = v
        right[i] = v * 0.98
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1200:poles=2,highpass=f=35,aecho=0.8:0.45:40:0.12,volume=-2dB",
    )


def gen_invalid_action(out_path: Path) -> None:
    dur = 0.24
    left, right = make_buffers(dur)
    for start_t, freq in ((0.0, 165.0), (0.095, 130.0)):
        start_i = int(start_t * SAMPLE_RATE)
        for i in range(start_i, len(left)):
            t = (i - start_i) / SAMPLE_RATE
            env = smoothstep(0.0, 0.005, t) * math.exp(-t * 24.0)
            tone = math.sin(TWO_PI * freq * t) + 0.2 * math.sin(TWO_PI * freq * 1.5 * t)
            left[i] += tone * env * 0.65
            right[i] += tone * env * 0.65
    write_wav_and_encode(left, right, out_path, "lowpass=f=850:poles=2,highpass=f=50,volume=-4dB")


def gen_depth_change(out_path: Path) -> None:
    dur = 0.22
    left, right = make_buffers(dur)
    phase = 0.0
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        freq = 240.0 + 140.0 * smoothstep(0.0, dur, t)
        phase += TWO_PI * freq / SAMPLE_RATE
        env = smoothstep(0.0, 0.015, t) * (1.0 - smoothstep(dur * 0.55, dur, t))
        v = math.sin(phase) * env * 0.58
        left[i] = v
        right[i] = v
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1400:poles=2,aecho=0.8:0.5:45:0.16,volume=-5dB",
    )


def gen_colony_event(out_path: Path) -> None:
    """Low dramatic radar warning pulse for colony events."""
    dur = 0.72
    left, right = make_buffers(dur)
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        p1 = smoothstep(0.0, 0.02, t) * math.exp(-t * 6.0)
        p2 = smoothstep(0.28, 0.30, t) * math.exp(-(t - 0.28) * 5.2) if t >= 0.28 else 0.0
        tone1 = math.sin(TWO_PI * 196.0 * t) * 0.52 + math.sin(TWO_PI * 293.66 * t) * 0.24
        tone2 = math.sin(TWO_PI * 164.81 * t) * 0.58 + math.sin(TWO_PI * 246.94 * t) * 0.26
        v = tone1 * p1 + tone2 * p2
        left[i] = v
        right[i] = v * 0.96
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=1200:poles=2,highpass=f=45,aecho=0.8:0.5:60:0.18,volume=-2dB",
    )


def gen_discovery(out_path: Path) -> None:
    """Warm ascending harmonic chime for discoveries and prevented hazards."""
    dur = 0.85
    left, right = make_buffers(dur)
    notes = [(0.0, 392.0), (0.12, 493.88), (0.24, 587.33), (0.36, 783.99)]
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        v = 0.0
        for start, freq in notes:
            if t >= start:
                nt = t - start
                env = smoothstep(0.0, 0.012, nt) * math.exp(-nt * 4.5)
                v += (math.sin(TWO_PI * freq * nt) * 0.36 + math.sin(TWO_PI * freq * 2.0 * nt) * 0.09) * env
        left[i] = v
        right[i] = v * 0.95
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=2400:poles=2,aecho=0.8:0.55:55:0.22,volume=-3dB",
    )


def gen_victory_fanfare(out_path: Path) -> None:
    """Warm orbital C-Lydian triumph chord fanfare (~2.2s)."""
    dur = 2.2
    left, right = make_buffers(dur)
    notes = [
        (0.00, 130.81),
        (0.00, 196.00),
        (0.14, 261.63),
        (0.28, 329.63),
        (0.42, 392.00),
        (0.56, 493.88),
        (0.70, 523.25),
    ]
    for i in range(len(left)):
        t = i / SAMPLE_RATE
        vl = 0.0
        vr = 0.0
        for idx, (start, freq) in enumerate(notes):
            if t >= start:
                nt = t - start
                env = smoothstep(0.0, 0.04, nt) * math.exp(-nt * 1.45)
                sig = (
                    math.sin(TWO_PI * freq * nt) * 0.24
                    + math.sin(TWO_PI * (freq * 1.003) * nt) * 0.14
                    + math.sin(TWO_PI * freq * 2.0 * nt) * 0.06
                ) * env
                pan = 0.85 + 0.15 * ((idx % 2) * 2 - 1)
                vl += sig * pan
                vr += sig * (1.7 - pan)
        left[i] = vl
        right[i] = vr
    write_wav_and_encode(
        left, right, out_path,
        "lowpass=f=2400:poles=2,highpass=f=40,aecho=0.8:0.55:90:0.24,volume=-1dB",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate procedural Ogg Vorbis audio assets for OutpostHD.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/audio"),
        help="Output directory containing music/ and sfx/ subfolders (default: out/audio).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sfx-only", action="store_true", help="Generate only the 17 SFX files.")
    mode.add_argument("--music-only", action="store_true", help="Generate only the 5 ambient music tracks.")
    args = parser.parse_args()

    music_dir = args.out_dir / "music"
    sfx_dir = args.out_dir / "sfx"

    if not args.sfx_only:
        print("Generating 5 ambient music tracks...")
        generate_ambient_track(
            music_dir / "game_frontier.ogg",
            duration_s=58.0,
            root_midi=50,
            chords=[(50, 57, 62, 65), (48, 55, 60, 64), (45, 52, 57, 60), (46, 53, 58, 62)],
            seed=17,
            shimmer_scale=[62, 65, 67, 69, 72, 74],
            lpf_hz=1550,
            bell_rate_s=6.5,
        )
        generate_ambient_track(
            music_dir / "game_subterranean.ogg",
            duration_s=56.0,
            root_midi=45,
            chords=[(45, 52, 57, 60), (41, 48, 53, 57), (43, 50, 55, 59), (40, 47, 52, 55)],
            seed=29,
            shimmer_scale=[57, 60, 64, 67, 69, 71],
            lpf_hz=1250,
            bell_rate_s=7.5,
        )
        generate_ambient_track(
            music_dir / "game_horizon.ogg",
            duration_s=60.0,
            root_midi=48,
            chords=[(48, 55, 60, 64), (50, 57, 62, 66), (45, 52, 57, 62), (41, 48, 53, 57)],
            seed=43,
            shimmer_scale=[60, 64, 66, 67, 71, 74],
            lpf_hz=1800,
            bell_rate_s=6.0,
        )
        generate_ambient_track(
            music_dir / "game_deep_orbit.ogg",
            duration_s=58.0,
            root_midi=42,
            chords=[(42, 49, 54, 57), (45, 52, 57, 61), (47, 54, 59, 62), (40, 47, 52, 56)],
            seed=61,
            shimmer_scale=[54, 57, 59, 61, 64, 66],
            lpf_hz=1450,
            bell_rate_s=7.0,
        )
        generate_ambient_track(
            music_dir / "game_starlight_forge.ogg",
            duration_s=56.0,
            root_midi=40,
            chords=[(40, 47, 52, 55), (43, 50, 55, 59), (45, 52, 57, 60), (47, 54, 59, 62)],
            seed=79,
            shimmer_scale=[52, 55, 59, 62, 64, 67],
            lpf_hz=1500,
            bell_rate_s=6.8,
        )

    if not args.music_only:
        print("Generating 17 tactile gameplay SFX...")
        gen_click(sfx_dir / "click.ogg")
        gen_hover(sfx_dir / "menu4.ogg")
        gen_place_structure(sfx_dir / "place_structure.ogg")
        gen_place_tube(sfx_dir / "place_tube.ogg")
        gen_deploy_robot(sfx_dir / "deploy_robot.ogg")
        gen_bulldoze(sfx_dir / "bulldoze.ogg")
        gen_turn_advance(sfx_dir / "turn_advance.ogg")
        gen_research_complete(sfx_dir / "research_complete.ogg")
        gen_alert_warning(sfx_dir / "alert_warning.ogg")
        gen_alert_critical(sfx_dir / "alert_critical.ogg")
        gen_lander_deploy(sfx_dir / "lander_deploy.ogg")
        gen_invalid_action(sfx_dir / "invalid_action.ogg")
        gen_depth_change(sfx_dir / "depth_change.ogg")
        gen_mass_driver_launch(sfx_dir / "mass_driver_launch.ogg")
        gen_colony_event(sfx_dir / "colony_event.ogg")
        gen_discovery(sfx_dir / "discovery.ogg")
        gen_victory_fanfare(sfx_dir / "victory_fanfare.ogg")

    print("Done. Generated files:")
    total = 0
    for path in sorted(args.out_dir.rglob("*.ogg")):
        size = path.stat().st_size
        total += size
        print(f"  {path.relative_to(args.out_dir)} ({size // 1024} KiB)")
    print(f"Total audio pack size: {total / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
