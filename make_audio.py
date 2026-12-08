#!/usr/bin/env python3
"""Astral Age — original synth score, synthesized from code.

A dreamy 80s New Age pad: slow chord crossfades (Am9 - Fmaj7 - Cmaj7 -
Gadd9 - Am9 - Fmaj7 - Dm9 - Em7), a pentatonic bell arpeggio with echo,
a soft sub bass and high sparkle notes. No samples, no borrowed music.
Writes a 60 s stereo 44.1 kHz WAV.
"""
import math
import sys

import numpy as np

SR = 44100
DUR = 60.0

NOTE = {
    "A2": 110.00, "B2": 123.47, "C3": 130.81, "D3": 146.83, "E3": 164.81,
    "F3": 174.61, "G3": 196.00, "A3": 220.00, "B3": 246.94, "C4": 261.63,
    "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00,
    "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25, "F5": 698.46,
    "G5": 783.99, "A5": 880.00, "B5": 987.77, "C6": 1046.50, "D6": 1174.66,
    "E6": 1318.51,
}

# one chord per 7.5 s shot: (bass, pad tones)
CHORDS = [
    ("A2", ["A3", "C4", "E4", "G4", "B4"]),
    ("F2", ["F3", "A3", "C4", "E4"]),
    ("C3", ["C4", "E4", "G4", "B4"]),
    ("G2", ["G3", "B3", "D4", "A4"]),
    ("A2", ["A3", "C4", "E4", "G4", "B4"]),
    ("F2", ["F3", "A3", "C4", "E4"]),
    ("D3", ["D4", "F4", "A4", "C5", "E5"]),
    ("E3", ["E4", "G4", "B4", "D5"]),
]
NOTE["F2"] = 87.31
NOTE["G2"] = 98.00

PENTA = ["A4", "B4", "C5", "D5", "E5", "G5", "A5", "B5", "C6", "D6", "E6"]


def sine(freq, n, phase=0.0):
    t = np.arange(n, dtype=np.float64) / SR
    return np.sin(2.0 * math.pi * freq * t + phase)


def pad_track(n):
    """Slow crossfading pads, one chord per 7.5 s."""
    out = np.zeros(n)
    chord_len = int(7.5 * SR)
    fade = int(1.6 * SR)
    for ci, (bass, tones) in enumerate(CHORDS):
        start = ci * chord_len
        seg = np.zeros(chord_len)
        for tone in tones:
            f = NOTE[tone]
            for det in (-0.06, 0.0, 0.07):
                seg += 0.20 * sine(f * (1.0 + det / 100.0), chord_len,
                                   phase=det)
            seg += 0.06 * sine(f * 2.0, chord_len)
        env = np.ones(chord_len)
        env[:fade] = np.linspace(0.0, 1.0, fade) ** 2
        env[-fade:] = np.linspace(1.0, 0.0, fade) ** 2
        seg *= env
        end = min(n, start + chord_len)
        out[start:end] += seg[:end - start]
    return out


def bass_track(n):
    out = np.zeros(n)
    chord_len = int(7.5 * SR)
    for ci, (bass, _tones) in enumerate(CHORDS):
        start = ci * chord_len
        f = NOTE[bass]
        seg = 0.5 * sine(f, chord_len) + 0.18 * sine(f * 2.0, chord_len)
        env = np.ones(chord_len)
        fade = int(0.8 * SR)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        seg *= env
        end = min(n, start + chord_len)
        out[start:end] += seg[:end - start]
    return out


def arp_track(n):
    """Pentatonic bell plucks, eighth notes, with a soft echo."""
    out = np.zeros(n)
    rng = np.random.default_rng(77)
    step = int(0.375 * SR)  # eighth notes at 80 bpm feel
    notes = []
    idx = 4
    for s in range(int(DUR / 0.375)):
        move = rng.choice([-2, -1, -1, 1, 1, 2])
        idx = int(np.clip(idx + move, 0, len(PENTA) - 1))
        # favour chord tones on the beat
        if s % 4 == 0 and rng.random() < 0.5:
            idx = int(np.clip(idx, 2, 8))
        notes.append(PENTA[idx])
    for s, name in enumerate(notes):
        start = s * step
        if start >= n:
            break
        ln = min(int(1.4 * SR), n - start)
        f = NOTE[name]
        env = np.exp(-np.arange(ln) / (SR * 0.32))
        tone = (0.34 * sine(f, ln) + 0.12 * sine(f * 2.76, ln)
                + 0.05 * sine(f * 5.4, ln)) * env
        out[start:start + ln] += tone
    # echo: two quiet repeats
    echo = np.zeros(n)
    for delay, gain in ((int(0.375 * SR), 0.28), (int(0.75 * SR), 0.12)):
        echo[delay:] += out[:-delay] * gain
    return out + echo


def sparkle_track(n):
    """Sparse high bell notes, deterministic."""
    out = np.zeros(n)
    rng = np.random.default_rng(31)
    for _ in range(46):
        start = int(rng.uniform(1.0, DUR - 2.0) * SR)
        name = rng.choice(["C6", "D6", "E6", "G5", "A5", "B5"])
        f = NOTE[name]
        ln = int(1.1 * SR)
        env = np.exp(-np.arange(ln) / (SR * 0.25))
        out[start:start + ln] += 0.16 * sine(f, ln) * env
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "audio.wav"
    n = int(DUR * SR)
    mix = 0.9 * pad_track(n) + 0.8 * bass_track(n) + 1.0 * arp_track(n) \
        + 1.0 * sparkle_track(n)
    # gentle master fade in/out
    fade = int(1.5 * SR)
    mix[:fade] *= np.linspace(0.0, 1.0, fade)
    mix[-fade:] *= np.linspace(1.0, 0.0, fade)
    peak = np.max(np.abs(mix))
    mix = mix / peak * 0.89
    stereo = np.stack([mix, mix], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print("wrote %s (%.1f s, peak %.2f)" % (path, DUR, peak))


if __name__ == "__main__":
    main()
