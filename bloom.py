#!/usr/bin/env python3
"""
BLOOM  -  an ASCII nocturne in blue.  By Siddharth Nandy.

A 50-second looping terminal animation, rendered in real 3D.

  I.   A point of white light glows on a shark's tail tip and runs up its
       body, revealing a great white gliding through moonlit water.  It
       turns its eye to us and sweeps past the lens.
  II.  As its tail leaves the frame, the two tips of the tail fin draw out
       like dough, snap free and drift down like falling leaves into a bud;
       four more tepals grow inside it while a stem and leaves grow below.
  III. The bud unfurls into a lily with glowing veins, freckled tepals and a
       galaxy glowing through its petals.
  IV.  The lily turns its face to us and we sink into its throat, deep into the
       galaxy inside it; the throat crumbles away into stars streaming past, one
       of them grows into a full moon, and a lake rises out of the mist.  The
       shark's dorsal fin rises and glides through the moon's reflection,
       trailing a wake, as the title rises out of the water.
  V.   The moon slowly collapses into a white point that streaks back to the
       shark's tail tip - and the loop begins again.

Each character cell is shaded from 2x2 sub-samples of a lit 3D model
(key + rim light, specular highlights, translucency, falloff to black).
Partly-covered silhouette cells use braille dots for sub-cell accuracy.

    python bloom.py                 play (Ctrl+C to exit)
    python bloom.py --256           256-colour fallback for older consoles
    python bloom.py --speed 0.5     slow motion
    python bloom.py --start 35      start at the moon (seconds into the loop)
    python bloom.py --export-html frames.html --times 2,8,13,20,30,33
    python bloom.py --export-web site/   pre-render the loop into a web page that
                                         plays smoothly and fills any screen,
                                         phones too (one film per screen shape)

Needs Python 3.9+ and numpy.  Looks best in Windows Terminal at >= 120x40.
"""
from __future__ import annotations

import argparse
import base64
import functools
import gzip
import html
import json
import math
import multiprocessing
import os
import shutil
import signal
import struct
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

F32 = np.float32

# --------------------------------------------------------------------------
# Timeline (story seconds; the 40 s story plays over a 50 s loop)
# --------------------------------------------------------------------------
CYCLE = 40.0                 # story time; the events below are placed on it
LOOP = 50.0                  # real seconds per loop: the story is laid over it at a
                             # gently varying pace (Renderer.story_time)
OPENING = 2.95               # the white dot glows on the shark's tail tip...
REVEAL = (0.7, 3.6)          # ...and its light runs up the body, revealing the shark
SHARK_IN = (0.5, 1.6)        # the shark's light comes up (only where it has been revealed)
SHARK_PACE = 0.72            # its swim is choreographed on a 0.72x clock
LOOK = (6.0, 7.8)            # it turns its head and looks at us, the body following
SWIM_HZ = 0.85               # tail beats per story second: slow and unhurried
FLY = 2.4                    # the two tail-tip petals glide to where the lily grows
STRETCH = 1.2                # before that, the tips cling and draw out of the tail like dough
EXIT_LATEST = 9.7            # the tail is gone by then on any screen shape
NEVER = 1e9
RIM_IN = (8.4, 10.2)         # backlight finds the two petals as they peel away
KEY_IN = (9.0, 11.8)         # then the key light reveals form and colour
DOLLY = (10.0, 20.0)         # long push-in
HOLD = (19.5, 21.5)          # the showcase: the open bloom, close up
OPEN = (13.8, 19.0)          # bud unfurls upward into full bloom
STAMENS = (15.0, 19.5)
GALAXY_IN = (14.5, 19.0)     # moonlight and stars appear inside the petals
DIVE = (21.5, 26.5)          # the lily turns its face to us and we sink into its throat
SKY = (25.4, 28.0)           # ...out into the night over a lake
TUNNEL = (24.0, 27.2)        # the throat opens around us like a tunnel and we pass through
WARP = (24.2, 27.8)          # the galaxy inside the petals streams past us
MOON_BORN = (25.4, 27.8)     # one star, dead ahead, comes closer and becomes the moon
HORIZON_UP = (25.8, 28.4)    # the lake rises out of a low mist
DRIFT = (27.6, 31.2)         # the camera drifts down: more lake, the moon riding higher
TITLE_RISE = (28.6, 31.6)    # the title rises out of the moon's reflection
FIN_DRIFT = (26.6, 35.9)     # the shark's fin glides across the moon's path, then dives
FIN_RISE = 1.6               # ...rising out of the water and slipping back under
FIN_DEPTH = 0.55             # how far down the lake it swims (0 horizon .. 1 bottom)
FIN_VIEW_EL = 11.0           # we look across the water from just above it (degrees)
FIN_BEAT = 0.42              # tail beats per second as it cruises
FIN_BODY = 2.6               # the body under the water reaches this far behind the fin (fin lengths)
COLLAPSE = (35.0, 38.2)      # the moon shrinks, then rushes in to a white point
FLING = (38.2, 40.0)         # the point streaks back to the shark's tail tip; loop

# --------------------------------------------------------------------------
# Look
# --------------------------------------------------------------------------
def C(*rgb):
    return np.array(rgb, dtype=F32)


AXIS = np.array([0.10, 1.0, 0.28], F32) / np.linalg.norm([0.10, 1.0, 0.28])   # stands upright, leaning to us
KEY_DIR = np.array([-0.55, 0.75, 0.55], F32) / np.linalg.norm([-0.55, 0.75, 0.55])
RIM_DIR = np.array([0.35, 0.45, -1.0], F32) / np.linalg.norm([0.35, 0.45, -1.0])
KEY_COL = C(1.05, 1.08, 1.18)          # cool white
TRANS_COL = C(36, 80, 210)             # light glowing through the petals
RIM_COL = C(120, 150, 225)
AMBIENT = 0.03
GLOW_BG = C(10, 22, 60)                # faint halo behind the flower
STAGE_HALO = C(18, 34, 86)            # the moonlit halo that swells as the lily opens

THROAT_W = C(226, 232, 244)
PETAL_MID, PETAL_TIP = C(60, 100, 222), C(28, 44, 150)
SEPAL_MID, SEPAL_TIP = C(52, 88, 206), C(26, 40, 136)
OUTER_BASE, OUTER_TIP = C(92, 112, 172), C(36, 52, 130)
FRECKLE = C(26, 26, 92)
FILAMENT, ANTHER = C(176, 206, 196), C(205, 132, 52)
PISTIL, STIGMA = C(150, 205, 176), C(178, 216, 168)
STEM = C(38, 92, 66)

# VFX
PETAL_GLOW = C(40, 72, 190)            # bioluminescence the petals inherit from the shark
SHIMMER_COL = C(160, 185, 235)         # unfurl light / shimmer wave
GROW_COL = C(140, 170, 230)             # the light the lily grows out of
NECTARY = C(150, 225, 205)             # pale green furrow at the base of each tepal
LEAF_BASE, LEAF_TIP = C(34, 96, 74), C(26, 74, 66)
LEAF_PID, STIGMA_PID, DEW_PID, STRAND_PID, TRAIL_PID = 60, 70, 80, 90, 95
WALTZ_LAG = 0.3                        # the first petal arrives this long before the second
CARRY = 0.3                            # after the snap a petal coasts on its momentum this long
SWAY_PERIOD = 0.9                      # falling like a leaf: one slow swing to and fro
SWAY_AMP = 0.11                        # how far it swings to each side (world units)
SWAY_TILT = 0.55                       # how far it tips into each swing (radians)
RECOIL = (0.34, 0.75)                  # the snapped tail springs back: decay, period (s)
SPIRAL = 2 * math.pi / 3               # how far the pair turn round each other as they settle
SNAP_FADE = 0.6                       # the two halves of a snapped strand shrink away
VEIN_GLOW = C(110, 140, 215)            # the veins carry light up the blade
STEM_TOP = C(92, 150, 104)             # pale where it meets the flower
DEW = C(200, 215, 240)
IRID_A, IRID_B = C(130, 110, 240), C(150, 210, 250)   # thin-film sheen on the petals
FILAMENT_PID, ANTHER_PID = 76, 77
# The water: deep navy, lighter toward the moonlit surface, with slow shafts of moonlight.
FILAMENT_R = (0.0095, 0.0045)          # slender filaments: radius at the base, at the tip
BUD_PAIR = (1, 4)                      # the two tepals that were the shark's tail tips

# The shark: a great white (Carcharodon carcharias) built from its real
# proportions, as fractions of total length (snout = 0, tail tip = 1), moonlit
# from above.  It rises from the deep, swims up past us and away; its two
# tail-fin tips are the last thing to leave the frame.
SHARK_LEN = 4.8
# Dorsal outline, ventral outline and half-width along the body: a conical
# snout, deepest (~24% of length) a third of the way back, a slim keeled stalk.
_GW_S = (0.0, 0.01, 0.03, 0.05, 0.08, 0.13, 0.20, 0.25, 0.30, 0.36, 0.45, 0.50, 0.60, 0.70,
         0.76, 0.80, 0.85)
GW_DORSAL = tuple(zip(_GW_S, (0.0, 0.012, 0.020, 0.026, 0.037, 0.049, 0.060, 0.067, 0.073, 0.079,
                              0.072, 0.066, 0.046, 0.033, 0.022, 0.019, 0.008)))
GW_VENTRAL = tuple(zip(_GW_S, (0.0, 0.013, 0.026, 0.034, 0.053, 0.073, 0.087, 0.097, 0.099, 0.099,
                               0.096, 0.094, 0.079, 0.048, 0.025, 0.015, 0.008)))
# Seen from above a great white is nearly as round as it is deep.
GW_WIDTH = tuple((s, 0.43 * (a + b)) for (s, a), (_, b) in zip(GW_DORSAL, GW_VENTRAL))
BODY_END = 0.85
SHARK_KEYS = (
    (0.0, (-6.0, -3.0, -16.0)), (3.0, (-5.2, -1.7, -9.5)), (6.0, (-4.0, -0.4, -5.0)),
    (8.0, (-2.6, 0.5, -1.5)), (9.4, (-0.3, 1.0, 3.2)), (10.6, (2.2, 1.25, 3.9)),
    (11.8, (4.2, 1.4, 3.6)), (13.0, (8.0, 1.6, 3.4)), (16.0, (17.0, 2.0, 2.0)))
# Lunate tail: upper lobe slightly longer than the lower one.
CAUDAL_RIM = ((0.80, 0.021), (0.86, 0.063), (0.92, 0.110), (0.96, 0.132), (1.0, 0.144),
              (0.98, 0.116), (0.96, 0.095), (0.94, 0.065), (0.92, 0.030), (0.91, 0.0),
              (0.925, -0.045), (0.94, -0.081), (0.952, -0.108), (0.90, -0.093), (0.86, -0.062),
              (0.82, -0.024), (0.80, -0.015))
TAIL_TIPS = ((1.0, 0.144), (0.952, -0.108))     # the two points the lily grows from
CAM0 = (AXIS * F32(0.55) + 6.5 * np.array([0, math.sin(math.radians(6)),
                                           math.cos(math.radians(6))], F32)).astype(F32)
MOON_DIR = np.array([0.25, 1.0, 0.35], F32) / np.linalg.norm([0.25, 1.0, 0.35])
MOON_COL = C(1.05, 1.14, 1.38)
SKIN_DORSAL, SKIN_BELLY = C(76, 78, 77), C(196, 194, 188)  # charcoal-grey back, white belly
BELLY_BLEND = 0.09                     # the mottled border between them
SHARK_RIM = C(120, 150, 215)
FIN_EDGE = C(100, 130, 200)
EYE_IRIS = C(110, 160, 230)
LATERAL = C(140, 170, 220)
GILL = C(170, 200, 235)
SILVER = C(196, 212, 238)              # moonlight: the shark's light, which the petals carry
SHARK_PID = 1000                       # shark parts are drawn with pid >= this

RAMP = np.array(list(" .`',:;-~=+*o0#%&@"))
# Solid surfaces (skin, petals) need glyphs without a direction, or smooth
# shading turns into stripes.  RAMP's streaky glyphs suit light and flares.
RAMP_SURFACE = np.array(list(" .':;!ilvcxzoaeOQ0WM8B&@"))
RAMP_SKY = np.array(list(" .`·.:·'*vxzoaeOQ0WM8B&@"))   # the galaxy: stardust where it is dim
# braille dots for the 2x2 sub-samples: TL, TR, BL, BR
BRAILLE_BITS = np.array([0x01 | 0x02, 0x08 | 0x10, 0x04 | 0x40, 0x20 | 0x80])
BRAILLE_GLYPHS = np.array([chr(0x2800 + b) for b in range(256)])

LOGO = {
    "B": ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██████╔╝", "╚═════╝ "],
    "L": ["██╗     ", "██║     ", "██║     ", "██║     ", "███████╗", "╚══════╝"],
    "O": [" ██████╗ ", "██╔═══██╗", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    "M": ["███╗   ███╗", "████╗ ████║", "██╔████╔██║", "██║╚██╔╝██║", "██║ ╚═╝ ██║", "╚═╝     ╚═╝"],
}
YEAR = "2026"
SIGNATURE = "Siddharth Nandy"
# Grain: short runs of glyphs laid over dense texture for a moment at a time.
# (start, end, packed glyphs, where: fractions of the screen (row, col) to look
# near, or "moon" for its face.)
_GRAIN = (
    (9.0, 11.5, b'|x', (0.5, 0.5)),
    (17.0, 19.5, b'|_Y #3+\x14\x0f', (0.55, 0.5)),
    (22.6, 23.8, b'aWS 2', (0.6, 0.45)),
    (27.85, 28.5, b'|x', "moon"),
)


def _unpack(b):
    return "".join(chr(c ^ ((0x2F + 7 * i) & 0xFF)) for i, c in enumerate(b))


GRAIN = tuple((a, b, _unpack(w), where) for a, b, w, where in _GRAIN)
GRAIN_ON = set("vcxzoaeOQ0WM8B&@#%")           # only ever in place of dense texture
SUBTITLE = "a   n o c t u r n e   i n   b l u e"
SCRAMBLE = np.array(list("░▒▓/\\|<>=+*#%"))


# --------------------------------------------------------------------------
# Easing & small helpers
# --------------------------------------------------------------------------
def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)


def span(t, a, b):
    return clamp01((t - a) / (b - a))


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_in_out(x):
    x = clamp01(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def ease_out_cubic(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def _ease7(u):
    """0..1 ease with zero speed, acceleration and jolt at both ends."""
    u = np.clip(u, 0, 1)
    return u ** 4 * (35 + u * (-84 + u * (70 - 20 * u)))


def pchip(xk, yk):
    """A smooth monotone curve through the knots (Fritsch-Carlson): the pace it
    describes changes gradually and never runs backwards."""
    xk, yk = np.asarray(xk, float), np.asarray(yk, float)
    h, d = np.diff(xk), np.diff(yk) / np.diff(xk)
    m = np.zeros_like(xk)
    for i in range(1, len(xk) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0] = m[-1] = 0.5 * (d[0] + d[-1])          # same pace at both ends: the loop joins up

    def f(x):
        i = int(np.clip(np.searchsorted(xk, x, side="right") - 1, 0, len(xk) - 2))
        s = (x - xk[i]) / h[i]
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        return h00 * yk[i] + h10 * h[i] * m[i] + h01 * yk[i + 1] + h11 * h[i] * m[i + 1]
    return f


def lerp(a, b, t):
    return a + (b - a) * t


def hash2(a, b):
    v = np.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - np.floor(v)


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], F32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], F32)


def shift(a, sh, ax):
    """Like np.roll by +/-1, but the pixel that would wrap round is zeroed."""
    out = np.roll(a, sh, ax)
    edge = [slice(None)] * a.ndim
    edge[ax] = 0 if sh > 0 else -1
    out[tuple(edge)] = 0
    return out


def box_blur(a, rx, ry):
    def one(a, r, axis):
        if r <= 0:
            return a
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        cs = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        n = a.shape[axis]
        hi = np.take(cs, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(cs, np.arange(0, n), axis=axis)
        return (hi - lo) / (2 * r + 1)
    return one(one(a, rx, 1), ry, 0)


def flower_frame():
    """Rotation taking flower-local coordinates (z = flower axis) to world."""
    z = AXIS
    ref = np.array([0, 1, 0], F32) if abs(float(z[1])) < 0.9 else np.array([0, 0, 1], F32)
    x = normalize(np.cross(ref, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1).astype(F32)     # columns


# --------------------------------------------------------------------------
# 3D geometry (all built in flower-local space; z = the flower's axis)
# --------------------------------------------------------------------------
class Part:
    """A cloud of surface samples with per-sample material."""
    __slots__ = ("P", "N", "alb_in", "alb_out", "spec", "trans", "emit", "ao", "pid", "gal", "glow")

    def __init__(self, P, N, alb_in, alb_out=None, spec=0.3, trans=0.2, emit=None,
                 ao=None, pid=0, gal=None, glow=None):
        n = len(P)
        self.gal = np.zeros(n, F32) if gal is None else np.asarray(gal, F32).reshape(n)
        self.glow = np.zeros((n, 3), F32) if glow is None else np.broadcast_to(glow, (n, 3)).astype(F32)
        self.pid = np.full(n, pid, np.int16)
        self.P, self.N = P.astype(F32), N.astype(F32)
        self.alb_in = np.broadcast_to(alb_in, (n, 3)).astype(F32)
        self.alb_out = self.alb_in if alb_out is None else np.broadcast_to(alb_out, (n, 3)).astype(F32)
        self.spec = np.broadcast_to(F32(spec), (n,)).astype(F32)
        self.trans = np.broadcast_to(F32(trans), (n,)).astype(F32)
        self.emit = np.zeros((n, 3), F32) if emit is None else emit.astype(F32)
        self.ao = np.ones(n, F32) if ao is None else ao.astype(F32)


FIELDS = ("P", "N", "alb_in", "alb_out", "spec", "trans", "emit", "ao", "pid", "gal", "glow")


def merge(parts):
    out = Part.__new__(Part)
    for k in FIELDS:
        setattr(out, k, np.concatenate([getattr(p, k) for p in parts]))
    return out


def take(m, keep):
    """The samples of a Part where keep is true."""
    s = Part.__new__(Part)
    for k in FIELDS:
        setattr(s, k, getattr(m, k)[keep])
    return s


def vein_field(uu, vv, k):
    """Fine parallel veins fanning up the blade (0..1, 1 on a vein)."""
    vc = vv * 12.5 * (0.6 + 0.4 * uu) + 0.25 * np.sin(uu * 7 + k)
    return (np.exp(-((vc - np.round(vc)) / 0.06) ** 2)
            * np.clip((uu - 0.05) / 0.1, 0, 1) * np.clip((0.94 - uu) / 0.25, 0, 1))


def ruffle(u, v, k, W, o):
    """Soft, uneven ruffling of the margins: a few slow waves of different lengths,
    their own for each tepal, swelling and fading along the edge like real petals."""
    rnd = [float(hash2(k * 1.0 + 0.5, s)) for s in (3.3, 4.7, 6.1, 8.3, 1.9)]
    wave = np.zeros_like(u)
    for (f, a), r in zip(((9.1, 0.32), (13.7, 0.30), (19.3, 0.24), (27.1, 0.14)), rnd):
        wave = wave + a * np.sin(u * f * (0.85 + 0.3 * r) + 6.283 * r)
    swell = 1 + 0.5 * np.sin(u * 4.3 + 6.283 * rnd[4])
    return 0.045 * W * wave * swell * np.abs(v) ** 3 * (0.3 + 0.7 * o) * np.sqrt(np.clip(u, 0, 1))


def tepal(k, o, nu, nv, t, g=1.0, wrap=0.0):
    """One lily tepal: a cupped, recurving, ruffled surface.

    o is how far it has opened, g how far it has grown, and wrap (0..1) widens and
    cups it so that two of them alone can close around the young bud."""
    sepal = k % 2 == 1
    # Every tepal is a little different - real flowers are never symmetric.
    r1, r2, r3, r4 = (float(hash2(k * 1.0 + 0.5, s)) - 0.5 for s in (7.3, 2.9, 5.1, 9.7))
    gs = ease_out_cubic(g)
    phi = math.radians(90 + 60 * k + 12 * r1 + 2.5 * math.sin(t * 0.3 + k))
    L = (1.16 if sepal else 1.24) * (1 + 0.12 * r2) * (0.12 + 0.88 * gs)
    W = ((0.27 if sepal else 0.34) * (1 + 0.15 * r3) * lerp(0.70, 1.0, o) * (0.3 + 0.7 * gs)
         * (1 + 0.85 * wrap))
    th0 = math.radians(lerp(9, 30 if sepal else 26, o))
    th1 = math.radians(lerp(-16, (104 if sepal else 94) + 22 * r4, o)
                       + 2.5 * o * math.sin(0.7 * t + 2.1 * k))           # the curl breathes
    u = np.linspace(0, 1, nu, dtype=F32)[:, None]
    v = np.linspace(-1, 1, nv, dtype=F32)[None, :]
    uu = np.broadcast_to(u, (nu, nv))
    vv = np.broadcast_to(v, (nu, nv))
    th = th0 + (th1 - th0) * u ** 2.2          # trumpet first, then a late curl at the tip
    r = np.array([math.cos(phi), math.sin(phi), 0], F32)
    z = np.array([0, 0, 1], F32)
    e = np.array([-math.sin(phi), math.cos(phi), 0], F32)
    dirs = np.sin(th)[..., None] * r + np.cos(th)[..., None] * z          # (nu,1,3)
    step = L / (nu - 1)
    centre = 0.05 * r + (np.cumsum(dirs, axis=0) - dirs[:1]) * step
    m = -np.cos(th)[..., None] * r + np.sin(th)[..., None] * z             # inner-face direction
    w = W * (0.14 + 0.86 * np.clip(np.sin(np.pi * u ** 0.72), 0, 1) ** 0.85)
    vw = v * w
    # Raised papillae - the dark freckles of a lily - on the lower blade.
    fu, fv = uu * 46, vv * 15 + k * 3.1
    cu, cv = np.floor(fu), np.floor(fv)
    spot = ((hash2(cu, cv) > (0.94 if sepal else 0.895))
            & (((fu - cu - 0.5) ** 2 + (fv - cv - 0.5) ** 2) < 0.06 + 0.1 * hash2(cv, cu))
            & (uu > 0.08) & (uu < 0.62 - 0.1 * np.abs(vv)) & (np.abs(vv) < 0.75))
    cup = (0.85 * (1 - u) - 0.35 * u * o) * (1 + 0.8 * wrap)
    groove = -0.09 * W * np.exp(-(v / 0.14) ** 2) * np.sin(np.pi * u)     # the nectary furrow
    off = cup * vw ** 2 / W + groove + ruffle(u, v, k, W, o) + 0.012 * W * spot
    drift = 0.022 * u ** 2 * math.sin(0.55 * t + 1.3 * k + 1.0)           # the tip drifts aside
    S = centre + (vw + drift)[..., None] * e + off[..., None] * m
    N = normalize(np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1)))
    N *= np.sign(np.sum(N * m, axis=-1, keepdims=True) + 1e-9)           # point to the inner face

    mid, tip = (SEPAL_MID, SEPAL_TIP) if sepal else (PETAL_MID, PETAL_TIP)
    a = np.clip(uu / 0.18, 0, 1)[..., None]
    b = (np.clip((uu - 0.18) / 0.82, 0, 1) ** 0.9)[..., None]
    alb = np.where(uu[..., None] < 0.18, THROAT_W + (mid - THROAT_W) * a, mid + (tip - mid) * b)
    # Fine parallel veins that fan out up the blade; they carry a glow.
    vein = vein_field(uu, vv, k)
    alb = alb * (1 - 0.08 * vein)[..., None] + SILVER * (0.06 * vein)[..., None]
    alb = alb + (26 * np.exp(-(vv / 0.1) ** 2) * (uu < 0.8))[..., None]         # pale midrib
    neck = np.exp(-(vv / 0.07) ** 2) * np.clip(1 - uu / 0.4, 0, 1)
    alb = alb + (NECTARY - alb) * (0.7 * neck)[..., None]
    alb = np.where(spot[..., None], FRECKLE, alb)
    alb = alb + (30 * np.exp(-((1 - np.abs(vv)) / 0.08) ** 2))[..., None]     # bright margins
    out = OUTER_BASE + (OUTER_TIP - OUTER_BASE) * uu[..., None]
    emit = (C(60, 110, 225) * (np.exp(-uu / 0.12) * 0.8 * o)[..., None]
            + VEIN_GLOW * (0.35 * vein * (0.45 + 0.55 * o))[..., None])
    ao = 0.45 + 0.55 * np.clip(uu / 0.3, 0, 1)
    # Where the night sky shows through: the blade, not the throat, midrib or rim.
    gal = (np.clip((uu - 0.2) / 0.12, 0, 1) * np.clip((0.95 - uu) / 0.08, 0, 1)
           * np.clip((0.86 - np.abs(vv)) / 0.12, 0, 1) * (1 - 0.85 * np.exp(-(vv / 0.07) ** 2)))
    # Unfurl light: a band of glow riding the curl as the tepal opens.
    front = np.exp(-((uu - (0.15 + 0.85 * o)) / 0.07) ** 2) * math.sin(math.pi * o)
    glow = SHIMMER_COL * (0.35 * front)[..., None]
    glow = glow + SILVER * (0.14 * vein * (0.3 + 0.7 * o))[..., None]     # silky silver sheen
    glow = glow + C(55, 110, 255) * (0.22 * np.exp(-((1 - np.abs(vv)) / 0.05) ** 2) * o)[..., None]
    if g < 1:          # still growing: full of light, brightest at the growing tip
        grow = 0.7 * (1 - gs) + 0.6 * np.exp(-((uu - 1) / 0.1) ** 2) * math.sin(math.pi * g)
        glow = glow + GROW_COL * grow[..., None]
    flat = lambda x: x.reshape(nu * nv, -1) if x.ndim == 3 else x.reshape(-1)
    return Part(flat(S), flat(N), flat(alb), flat(out), spec=0.55, trans=0.85,
                emit=flat(emit), ao=flat(ao), pid=k + 1, gal=flat(gal), glow=flat(glow))


def tube(centre, radius, ring, col, spec=0.25, trans=0.15):
    T = normalize(np.gradient(centre, axis=0))
    ref = np.where(np.abs(T[:, 1:2]) < 0.9, np.array([[0, 1, 0]], F32), np.array([[1, 0, 0]], F32))
    B1 = normalize(np.cross(T, ref))
    B2 = np.cross(T, B1)
    a = np.linspace(0, 2 * np.pi, ring, endpoint=False, dtype=F32)
    Nr = np.cos(a)[None, :, None] * B1[:, None] + np.sin(a)[None, :, None] * B2[:, None]
    P = centre[:, None] + np.asarray(radius, F32).reshape(-1, 1, 1) * Nr
    return Part(P.reshape(-1, 3), Nr.reshape(-1, 3), col, spec=spec, trans=trans)


def ellipsoid(c, axes, radii, n, col, spec=0.4, trans=0.1, pid=0):
    th = np.linspace(0, np.pi, n, dtype=F32)[:, None]
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False, dtype=F32)[None, :]
    s = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                  np.broadcast_to(np.cos(th), (n, 2 * n))], -1).reshape(-1, 3)
    r = np.asarray(radii, F32)
    P = c + (s * r) @ axes
    N = normalize((s / r) @ axes)
    return Part(P, N, col, spec=spec, trans=trans, pid=pid)


def curve(phi, th0, th1, length, n, bend=1.0):
    u = np.linspace(0, 1, n, dtype=F32)[:, None]
    th = th0 + (th1 - th0) * u ** bend
    r = np.array([math.cos(phi), math.sin(phi), 0], F32)
    z = np.array([0, 0, 1], F32)
    d = np.sin(th) * r + np.cos(th) * z
    pts = 0.03 * r + (np.cumsum(d, axis=0) - d[:1]) * (length / (n - 1))
    return pts.astype(F32), d[-1].astype(F32), r


def stamens(o, s, ppu, t):
    parts = []
    n = int(np.clip(1.1 * ppu, 12, 160))
    ring = int(np.clip(0.12 * ppu, 4, 12))
    for j in range(6):
        phi = math.radians(120 + 60 * j + 3 * math.sin(t * 0.5 + j))
        nod = 3 * math.sin(0.6 * t + 1.7 * j)                     # each one nods on its own
        pts, d, r = curve(phi, math.radians(6), math.radians(lerp(10, 62 + nod, o)),
                          lerp(0.4, 1.2, s), n, bend=1.6)         # straight, then arching out
        fil = tube(pts, np.linspace(*FILAMENT_R, n, dtype=F32), ring, FILAMENT)
        fil.pid[:] = FILAMENT_PID
        parts.append(fil)
        e = np.array([-math.sin(phi), math.cos(phi), 0], F32)
        axes = np.stack([e, d, normalize(np.cross(e, d))])      # anther hangs across the filament
        ac = pts[-1] + d * 0.016
        an = ellipsoid(ac, axes, (0.085, 0.022, 0.024),
                       int(np.clip(0.26 * ppu, 6, 28)), ANTHER, spec=0.6, pid=ANTHER_PID)
        grain = hash2(an.P[:, 0] * 731.0 + j, an.P[:, 1] * 517.0 + an.P[:, 2] * 211.0)
        pollen = ANTHER * (0.72 + 0.5 * grain)[:, None]
        x = np.clip((np.abs((an.P - ac) @ e) / 0.085 - 0.2) / 0.45, 0, 1)
        tip = (x * x * (3 - 2 * x))[:, None]
        an.alb_in = an.alb_out = (pollen + (SILVER - pollen) * tip).astype(F32)   # silver-tipped
        an.glow = (SILVER * (0.25 * tip)).astype(F32)
        parts.append(an)
    pts, d, _ = curve(0.0, math.radians(2), math.radians(lerp(3, 14, o)), lerp(0.4, 1.08, s), n)
    parts.append(tube(pts, 0.021, ring, PISTIL))
    e1 = normalize(np.cross(d, np.array([1, 0, 0], F32)))
    e2 = np.cross(d, e1)
    nn = int(np.clip(0.15 * ppu, 6, 16))
    for j in range(3):                                          # the stigma's three lobes
        a = 2 * math.pi * j / 3
        off = (math.cos(a) * e1 + math.sin(a) * e2).astype(F32)
        axes = np.stack([off, d, np.cross(off, d)])
        parts.append(ellipsoid(pts[-1] + off * 0.026 + d * 0.012, axes, (0.034, 0.024, 0.022),
                               nn, STIGMA, spec=0.5, pid=STIGMA_PID + j))
    return parts


def _stem_curve(u):
    p0, p1, p2 = (np.array(q, F32) for q in ((0, 0, -0.04), (0.05, -0.1, -1.0), (0.3, -0.45, -3.6)))
    return ((1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u * u * p2).astype(F32)


STEM_EXT = 4.5                          # stem length in units of the sculpted top curve


@functools.lru_cache(maxsize=1)
def _stem_table():
    """The sculpted top curve, then a long run that bends gently until it hangs
    straight down (in the world), so it reaches the bottom of any screen."""
    v = np.linspace(0, STEM_EXT, 1200, dtype=np.float64)
    p1, p2 = np.array((0.05, -0.1, -1.0)), np.array((0.3, -0.45, -3.6))
    tan = 2 * (p2 - p1)                                       # the curve's end velocity
    down = flower_frame().T.astype(np.float64) @ np.array([0.0, -1.0, 0.0])
    w = np.clip((v - 1) / 1.2, 0, 1)
    w = (w * w * (3 - 2 * w))[:, None]
    vel = (tan * (1 - w) + down * np.linalg.norm(tan) * w) * (v > 1)[:, None]
    seg = (vel[1:] + vel[:-1]) / 2 * np.diff(v)[:, None]
    tail = _stem_curve(np.array([[1.0]], F32))[0].astype(np.float64) + np.vstack([[0, 0, 0], np.cumsum(seg, axis=0)])
    curve = _stem_curve(np.minimum(v, 1)[:, None].astype(F32)).astype(np.float64)
    return v, np.where((v > 1)[:, None], tail, curve).astype(F32)


def _stem_point(v):
    """Point on the stem, v in [0, STEM_EXT]."""
    tv, tp = _stem_table()
    v = np.asarray(v, F32)
    flat = v.reshape(-1)
    out = np.stack([np.interp(flat, tv, tp[:, k]) for k in range(3)], -1).astype(F32)
    return out.reshape(v.shape[:-1] + (3,)) if v.ndim > 1 and v.shape[-1] == 1 else out.reshape(v.shape + (3,))


def stem_ring(ppu):
    return int(np.clip(0.35 * ppu, 12, 40))


def stem(ppu, g=1.0):
    """A fluted, glossy stem that draws itself down out of the flower, a bright
    front leading it, pale at the top and deep green below, beaded with dew."""
    if g <= 0:
        return []
    n = int(np.clip(4.0 * ppu, 120, 1000))
    ring = stem_ring(ppu)
    u = np.linspace(0, 1, n, dtype=F32)                      # 0 at the flower, 1 at the root
    v = F32(STEM_EXT) * u ** 1.8                             # samples crowd toward the flower
    c = _stem_point(v[:, None])
    T = normalize(np.gradient(c, axis=0))
    ref = np.where(np.abs(T[:, 1:2]) < 0.9, np.array([[0, 1, 0]], F32), np.array([[1, 0, 0]], F32))
    B1 = normalize(np.cross(T, ref))
    B2 = np.cross(T, B1)
    a = np.linspace(0, 2 * np.pi, ring, endpoint=False, dtype=F32)[None, :]
    base = (0.06 + 0.025 * np.minimum(v, 1.4))[:, None]
    ph = 9 * a + 4 * v[:, None]                              # nine ridges, twisting gently
    rr = base * (1 + 0.075 * np.cos(ph))
    drr = -base * 0.075 * 9 * np.sin(ph)
    Nr = np.cos(a)[..., None] * B1[:, None] + np.sin(a)[..., None] * B2[:, None]
    Ta = -np.sin(a)[..., None] * B1[:, None] + np.cos(a)[..., None] * B2[:, None]
    P = c[:, None] + rr[..., None] * Nr
    N = normalize(Nr - (drr / rr)[..., None] * Ta)
    uu = np.broadcast_to(v[:, None], rr.shape)
    alb = STEM_TOP + (STEM - STEM_TOP) * (np.clip(uu / 0.45, 0, 1) ** 0.7)[..., None]
    alb = alb * (0.78 + 0.22 * (0.5 + 0.5 * np.cos(ph)))[..., None]          # dark grooves
    alb = alb * (0.92 + 0.08 * hash2(np.floor(uu * 300), np.floor(a * 9 / np.pi)))[..., None]
    part = Part(P.reshape(-1, 3), N.reshape(-1, 3), alb.reshape(-1, 3), spec=0.6, trans=0.05)
    if g < 1:                  # silver sap runs down ahead of the growth, a faint wake behind
        d = g - u
        sap = 0.9 * np.exp(-(d / 0.015) ** 2) + 0.25 * np.exp(-np.maximum(d, 0) / 0.12) * (d > 0)
        part.glow = (SILVER * np.repeat(sap, ring)[:, None]).astype(F32)
        part = take(part, np.repeat(u <= g, ring))
    parts = [part]
    nd = int(np.clip(0.07 * ppu, 4, 10))
    for i in range(7):                                       # dew beads clinging to the stem
        ud, ad = 0.06 + 0.5 * float(hash2(i + 0.5, 3.3)), 2 * math.pi * float(hash2(i + 1.5, 8.1))
        if (ud / STEM_EXT) ** (1 / 1.8) > g:
            continue
        j = int(np.searchsorted(v, ud))
        nr = math.cos(ad) * B1[j] + math.sin(ad) * B2[j]
        rd = 0.016 + 0.01 * float(hash2(i, 5.5))
        ctr = c[j] + nr * F32(float(base[j, 0]) + 0.6 * rd)
        axes = np.stack([nr, T[j], np.cross(nr, T[j])]).astype(F32)
        parts.append(ellipsoid(ctr, axes, (rd * 0.8, rd * 1.25, rd), nd, DEW, spec=1.0, trans=0.7,
                               pid=DEW_PID))
    parts.append(ellipsoid(np.array([0, 0, -0.02], F32), np.eye(3, dtype=F32), (0.1, 0.1, 0.13),
                           int(np.clip(0.25 * ppu, 8, 24)), C(64, 122, 90), spec=0.35))
    return parts


def leaves(ppu, g=1.0):
    """Lance-shaped leaves spiralling up the top of the stem, unfurling in turn."""
    parts = []
    nu = int(np.clip(0.6 * ppu, 8, 90))
    nv = int(np.clip(0.12 * ppu, 4, 20))
    uu, vv = np.meshgrid(np.linspace(0, 1, nu, dtype=F32), np.linspace(-1, 1, nv, dtype=F32),
                         indexing="ij")
    for i, us in enumerate((0.09, 0.15, 0.21, 0.28, 0.35, 0.43)):
        gi = ease_out_cubic(float(np.clip(g * 1.6 - i * 0.12, 0, 1)))
        if gi <= 0.01:
            continue
        az = 2.4 * i + 0.4                                      # golden-angle spiral
        base = _stem_curve(np.array([[us]], F32))[0]
        up = normalize(_stem_curve(np.array([[us - 0.01]], F32))[0] - base)
        rad = np.array([math.cos(az), math.sin(az), 0], F32)
        rad = normalize(rad - up * (rad @ up))
        side = np.cross(up, rad)
        ang = (math.radians(55) - math.radians(35) * uu)[..., None]     # arches out, tip lifts to the light
        d = np.cos(ang) * up + np.sin(ang) * rad
        centre = base + 0.05 * rad + np.cumsum(d[:, :1], axis=0) * (0.62 * gi / (nu - 1))
        width = np.maximum(0.075 * (0.4 + 0.6 * gi) * np.sin(np.pi * uu ** 0.6), 0.004)
        fold = normalize(np.cross(d, side))
        P = centre + side * (vv * width)[..., None] + fold * (0.3 * width * vv ** 2)[..., None]
        N = normalize(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        alb = LEAF_BASE + (LEAF_TIP - LEAF_BASE) * uu[..., None]
        alb = alb + (22 * np.exp(-(vv / 0.12) ** 2))[..., None]          # paler midrib
        alb = alb * (0.9 + 0.1 * np.cos(vv * 9))[..., None]              # parallel veins
        parts.append(Part(P.reshape(-1, 3), N.reshape(-1, 3), alb.reshape(-1, 3),
                          spec=0.35, trans=0.3, pid=LEAF_PID))
    return parts


# --------------------------------------------------------------------------
# Frame buffer
# --------------------------------------------------------------------------
class Frame:
    __slots__ = ("ch", "fg", "bg")

    def __init__(self, h, w):
        self.ch = np.full((h, w), " ", dtype="<U1")
        self.fg = np.zeros((h, w, 3), F32)
        self.bg = np.zeros((h, w, 3), F32)


def spline(points, n):
    """Open Catmull-Rom curve through `points` (k, d), sampled n times."""
    pts = np.asarray(points, F32)
    k = len(pts)
    s = np.linspace(0, k - 1, n, dtype=F32)
    i = np.clip(np.floor(s).astype(int), 0, k - 2)
    u = (s - i)[:, None]
    p0, p1 = pts[np.maximum(i - 1, 0)], pts[i]
    p2, p3 = pts[i + 1], pts[np.minimum(i + 2, k - 1)]
    return (0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                   + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)).astype(F32)


def rodrigues(v, k, ang):
    """Rotate vectors v about unit axes k by angles ang (all broadcastable)."""
    c = np.cos(ang)[..., None]
    s = np.sin(ang)[..., None]
    k = np.broadcast_to(k, v.shape)
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, -1, keepdims=True) * (1 - c)


# --------------------------------------------------------------------------
# Act I: the shark
# --------------------------------------------------------------------------
def _profile(points):
    """Smooth (s, value) table from a few anatomical landmarks."""
    k = spline(points, 400)
    o = np.argsort(k[:, 0])
    return k[o, 0], np.maximum(k[o, 1], 0)


_DORSAL, _VENTRAL, _WIDTH = _profile(GW_DORSAL), _profile(GW_VENTRAL), _profile(GW_WIDTH)


def body_section(s):
    """Dorsal height, ventral depth and half-width (world units) at stations s."""
    L = SHARK_LEN
    return (np.interp(s, *_DORSAL) * L, np.interp(s, *_VENTRAL) * L, np.interp(s, *_WIDTH) * L)


class SharkPath:
    """The swim.  The body follows its own head along the path like a real
    fish, with a travelling wave that grows toward the tail, a head turn
    toward the viewer, and banking into turns."""

    def __init__(self):
        k = spline([(t * SHARK_PACE,) + p for t, p in SHARK_KEYS], 3000)
        self.tau = np.maximum.accumulate(k[:, 0])
        self.P = k[:, 1:]
        step = np.linalg.norm(np.diff(self.P, axis=0), axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(step)]).astype(F32)
        self.d0 = normalize(self.P[1] - self.P[0])
        self.d1 = normalize(self.P[-1] - self.P[-2])
        self.up = np.array([0, 1, 0], F32)

    def at_arc(self, a):
        out = np.stack([np.interp(a, self.arc, self.P[:, i]) for i in range(3)], -1)
        out = np.where((a < 0)[..., None], self.P[0] + a[..., None] * self.d0, out)
        out = np.where((a > self.arc[-1])[..., None],
                       self.P[-1] + (a - self.arc[-1])[..., None] * self.d1, out)
        return out.astype(F32)

    def head_arc(self, t):
        return np.interp(t, self.tau, self.arc)

    def centre(self, s, t):
        L = SHARK_LEN
        ah = self.head_arc(t)
        a = ah - s * L
        p = self.at_arc(a)
        T0 = normalize(self.at_arc(a + 0.05) - self.at_arc(a - 0.05))
        S0 = normalize(np.cross(T0, self.up))
        sp = np.clip(s, 0, None)
        lat = self.swim_wave(s, t)
        # It turns its head to look at us; the body follows a moment later.
        lag = t - 0.45 * sp
        lw = np.sin(np.pi * np.clip((lag - LOOK[0]) / (LOOK[1] - LOOK[0]), 0, 1)) ** 2
        side = np.sign(np.sum(S0 * (CAM0 - self.at_arc(ah)), -1))
        lat = lat + lw * side * 0.14 * L * np.clip(0.55 - sp, 0, None) ** 2 / 0.3025
        return p + S0 * lat[..., None]

    @staticmethod
    def swim_wave(s, t):
        """Sideways sway at body station s: an S-shaped wave that travels from the
        head to the tail, gentle at the shoulders and widest at the tail."""
        sp = np.clip(s, 0, None)
        amp = SHARK_LEN * (0.014 + 0.045 * sp ** 1.5)
        return amp * np.sin(2 * np.pi * (SWIM_HZ * np.asarray(t) - sp / 0.95))

    def roll(self, t):
        ah = self.head_arc(t)
        T1 = normalize(self.at_arc(ah + 0.4) - self.at_arc(ah + 0.1))
        T2 = normalize(self.at_arc(ah - 0.1) - self.at_arc(ah - 0.4))
        S0 = normalize(np.cross(T2, self.up))
        turn = np.sum((T1 - T2) * S0, -1) / 0.5
        return np.clip(-1.4 * turn, -0.6, 0.6)          # bank into the turn

    def frame(self, s, t):
        """Centre, forward, side and up vectors at body stations s and time(s) t."""
        s = np.asarray(s, F32)
        t = np.broadcast_to(np.asarray(t, F32), s.shape)
        c = self.centre(s, t)
        T = normalize(self.centre(s - 0.01, t) - self.centre(s + 0.01, t))
        S = normalize(np.cross(T, self.up))
        U = np.cross(S, T)
        r = self.roll(t)[..., None]
        S2 = S * np.cos(r) + U * np.sin(r)
        U2 = U * np.cos(r) - S * np.sin(r)
        return c.astype(F32), T.astype(F32), S2.astype(F32), U2.astype(F32)


SHARK = SharkPath()


def _oriented(P, up_hint=None, ctr=None):
    """Surface normals of a grid, flipped to point outward (from ctr) or along up_hint."""
    N = normalize(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
    ref = (P - ctr) if ctr is not None else up_hint
    if np.sum(N * ref) < 0:
        N = -N
    bad = np.linalg.norm(N, axis=-1) < 0.5                  # degenerate at snout / tips
    if bad.any():
        N[bad] = normalize(np.broadcast_to(ref, N.shape)[bad])
    return N


def shark_model(t, d, tips_on=0.0, pull=None, drain=0.0):
    """The great white at time t, sampled at ~d samples per world unit.

    drain (0..1): how far its moonlit glow has run down the body into the tail tips.
    Returns (Part, [(eye centre, outward direction)], look amount)."""
    L = SHARK_LEN
    s_tab = np.linspace(-0.05, 1.05, 700, dtype=F32)
    tab = np.concatenate(SHARK.frame(s_tab, t), axis=1)        # (700, 12): c, T, S, U
    ds = float(s_tab[1] - s_tab[0])

    def place(s, h, z):
        x = np.clip((s.ravel() - s_tab[0]) / ds, 0, len(s_tab) - 1.001)
        i = x.astype(np.int32)
        fr = (x - i)[:, None]
        row = tab[i] * (1 - fr) + tab[i + 1] * fr
        c, S, U = row[:, 0:3], row[:, 6:9], row[:, 9:12]
        return (c + U * h.ravel()[:, None] + S * z.ravel()[:, None]).reshape(s.shape + (3,))

    flat3 = lambda a: a.reshape(-1, 3)
    parts = []
    look = math.sin(math.pi * span(t, *LOOK)) ** 2

    # --- body: conical snout, deep chest, keeled tail stalk ------------------
    ns = int(np.clip(BODY_END * L * d, 80, 900))
    na = int(np.clip(2.1 * d, 40, 320))
    ss, aa = np.meshgrid(np.linspace(0, BODY_END, ns, dtype=F32),
                         np.linspace(0, 2 * np.pi, na, endpoint=False, dtype=F32), indexing="ij")
    top, bot, wid = body_section(ss)
    sa, ca = np.sin(aa), np.cos(aa)
    keel = 1 + 0.7 * np.exp(-((ss - 0.79) / 0.035) ** 2) * np.exp(-(sa / 0.25) ** 2)
    y = np.where(sa >= 0, top, bot) * sa
    P = place(ss, y, wid * ca * keel)
    N = _oriented(P, ctr=place(ss, 0 * ss, 0 * ss))

    # Countershading: slate-grey back, white belly, a sharp ragged border
    # that climbs up the flank behind the pectoral fin.
    line = (-0.42 + 0.22 * np.exp(-((ss - 0.09) / 0.06) ** 2) - 0.45 * np.clip((ss - 0.58) / 0.16, 0, 1)
            + 0.07 * np.sin(ss * 43 + 1.3) + 0.045 * np.sin(ss * 131 + 0.4)
            + 0.04 * np.sin(ss * 307 + aa * 3.0) + 0.05 * (hash2(np.floor(ss * 90), np.floor(aa * 6)) - 0.5))
    top_mask = np.clip((sa - line) / BELLY_BLEND + 0.5, 0, 1)[..., None]
    alb = SKIN_BELLY + (SKIN_DORSAL - SKIN_BELLY) * top_mask
    alb = alb * (1 - 0.22 * np.clip(sa, 0, 1))[..., None]                 # darker along the spine
    alb = alb * (0.95 + 0.05 * hash2(ss * 911.0, aa * 313.0))[..., None]  # skin grain
    mott = 0.5 + 0.25 * np.sin(ss * 61 + 2 * np.sin(aa * 3)) + 0.25 * np.sin(aa * 7 - ss * 23)
    alb = alb * (0.9 + 0.12 * mott * top_mask[..., 0])[..., None]       # weathered mottling

    # Underslung crescent mouth, a row of serrated teeth, gills, pores, nostrils.
    sig = max(0.0025, 0.8 / ns)
    under = np.clip((-sa - 0.25) / 0.75, 0, 1)                          # 0 at corners, 1 under chin
    mouth_s = 0.12 - 0.085 * under
    gape = 0.004 + 0.007 * look
    on_mouth = sa < -0.22
    rel = ss - mouth_s
    mouth = np.exp(-(rel / max(gape, sig)) ** 2) * on_mouth
    tri = 1 - np.abs(2 * ((aa * 24 / np.pi) % 1) - 1)                     # tooth after tooth
    teeth = (((rel < -0.3 * gape) & (rel > -0.3 * gape - (0.006 + 0.006 * look) * tri))
             | ((rel > 0.3 * gape) & (rel < 0.3 * gape + 0.004 * tri))) * on_mouth * (under > 0.05)
    gills = sum(np.exp(-((ss - (0.205 + 0.015 * j) - 0.010 * sa) / sig) ** 2)
                * (sa > -0.62 + 0.03 * j) * (sa < 0.45 - 0.04 * j) for j in range(5)) * (np.abs(ca) > 0.3)
    gs, ga = ss * 260, aa * 16
    pores = ((hash2(np.floor(gs), np.floor(ga)) > 0.75)
             * (((gs % 1) - 0.5) ** 2 + ((ga % 1) - 0.5) ** 2 < 0.06) * (ss < 0.075) * (sa > -0.4))
    nostril = np.exp(-(((ss - 0.032) / 0.006) ** 2 + ((sa + 0.35) / 0.1) ** 2)) * (np.abs(ca) > 0.3)
    alb = alb * (1 - 0.85 * np.clip(gills + mouth + nostril + 0.5 * pores, 0, 1))[..., None]
    alb = alb + (C(238, 236, 226) - alb) * np.clip(teeth, 0, 1)[..., None]
    # Old battle scars: pale scratches on head and flanks.
    scar = np.zeros_like(ss)
    for i in range(9):
        h1, h2, h3 = (float(hash2(i * 1.7 + 0.3, k)) for k in (1.1, 2.3, 3.7))
        s0, a0, ang = 0.10 + 0.5 * h1, 0.1 + 0.6 * h2 - 0.3, 0.6 + 1.6 * h3
        u = (ss - s0) * 8 * math.cos(ang) + (sa - a0) * math.sin(ang)
        v = -(ss - s0) * 8 * math.sin(ang) + (sa - a0) * math.cos(ang)
        scar += np.exp(-(v / 0.012) ** 2) * (np.abs(u) < 0.08 + 0.1 * h2) * (np.abs(ca) > 0.2)
    alb = alb * (1 + 0.45 * np.clip(scar, 0, 1))[..., None]

    lateral = np.exp(-((sa - 0.02) / 0.025) ** 2) * ((ss > 0.2) & (ss < 0.78))
    glow = GILL * (0.16 * gills)[..., None] + LATERAL * (0.09 * lateral)[..., None]     # steady, faint
    if drain > 0:              # its light gathers into a soft band and runs down to the tail
        front = 0.95 * drain
        band = np.exp(-((ss - front) / 0.06) ** 2) * math.sin(math.pi * drain)
        glow = glow * (1 - 0.8 * drain) + SILVER * (0.22 * band)[..., None]
    parts.append(Part(flat3(P), flat3(N), flat3(alb), spec=0.55, trans=0.0, glow=flat3(glow), pid=40))

    # --- fins ---------------------------------------------------------------
    def top_at(s):
        return body_section(s)[0] - 0.004 * L, 0 * s

    def bottom_at(s):
        return -body_section(s)[1] + 0.004 * L, 0 * s

    def side_at(sg, hf, zf):
        def f(s):
            _, b, w = body_section(s)
            return hf * b, sg * zf * w
        return f

    def fin(rl, rt, tip, conc, attach, pid, upper, lower, scale=1.0, flex=0.0, sweep=0.0):
        nu = int(np.clip(0.25 * L * d * scale, 8, 150))
        nv = int(np.clip(0.25 * L * d * scale, 6, 150))
        rl, rt, tip = (np.array(x, F32) for x in (rl, rt, tip))
        uu, vv = np.meshgrid(np.linspace(0, 1, nu, dtype=F32), np.linspace(0, 1, nv, dtype=F32),
                             indexing="ij")
        lead = rl + (tip - rl) * (uu ** 0.9)[..., None]
        trail = rt + (tip - rt) * uu[..., None] + conc * np.sin(np.pi * uu)[..., None] * (rl - rt)
        q = lead + (trail - lead) * vv[..., None]
        q[..., 1] += flex * uu ** 2                         # fins flex with the stroke
        q[..., 0] += sweep * uu ** 2                        # ...and feather fore and aft
        ah, az = attach(q[..., 0])
        P = place(q[..., 0], ah + q[..., 1] * L, az + q[..., 2] * L)
        N = _oriented(P, up_hint=np.array([0, 1, 0], F32))
        tipdark = (1 - 0.6 * np.clip((uu - 0.7) / 0.3, 0, 1) ** 2)[..., None]    # dark fin tips
        edge = np.exp(-((1 - vv) / 0.06) ** 2) * uu
        parts.append(Part(flat3(P), flat3(N), flat3(upper * tipdark), flat3(lower * tipdark),
                          spec=0.45, trans=0.05, glow=flat3(FIN_EDGE * (0.12 * edge)[..., None]),
                          pid=pid))

    beat = 0.010 * math.sin(2 * np.pi * SWIM_HZ * t + 1)
    steer = 0.05 * float(SHARK.roll(t))                    # one pectoral lifts, one dips, in a turn
    dark = SKIN_DORSAL * 0.9
    # Tall triangular first dorsal with a concave trailing edge.
    fin((0.35, 0, 0), (0.455, 0, 0), (0.434, 0.102, 0), 0.36, top_at, 41, dark, dark)
    fin((0.69, 0, 0), (0.715, 0, 0), (0.722, 0.020, 0), 0.25, top_at, 42, dark, dark, 0.3)
    fin((0.74, 0, 0), (0.765, 0, 0), (0.775, -0.02, 0), 0.25, bottom_at, 43, dark, dark, 0.3)
    for i, sg in enumerate((-1, 1)):
        # Long sickle-shaped pectorals, pale underneath with black tips.
        fin((0.25, 0, 0), (0.305, 0, 0), (0.335, -0.135, 0.10 * sg), 0.30, side_at(sg, -0.55, 0.75),
            44 + i, dark, SKIN_BELLY * 0.95, flex=beat * sg + steer * sg - 0.012 * look,
            sweep=0.012 * math.sin(2 * np.pi * SWIM_HZ * t + 1.6 + sg))
        fin((0.58, 0, 0), (0.63, 0, 0), (0.665, -0.05, 0.04 * sg), 0.25, side_at(sg, -0.8, 0.5),
            46 + i, dark, SKIN_BELLY * 0.9, 0.5)

    # --- caudal fin: tall and crescent-shaped; its two tips glow -------------
    nr = int(np.clip(1.1 * L * d, 30, 360))
    nu = int(np.clip(0.25 * L * d, 8, 150))
    rim = spline(CAUDAL_RIM, nr)
    root = np.array([0.80, 0.0], F32)
    uc = np.linspace(0, 1, nu, dtype=F32)[:, None, None]
    q = root + uc * (rim[None] - root)
    P = place(q[..., 0], q[..., 1] * L, np.zeros_like(q[..., 0]))
    if pull is not None:                                     # the tips are tugged like dough
        for (ts, th), pk in zip(TAIL_TIPS, pull):
            wk = np.exp(-(((q[..., 0] - ts) / 0.07) ** 2 + ((q[..., 1] - th) / 0.11) ** 2))
            P = P + wk[..., None] * pk
    N = _oriented(P, up_hint=np.broadcast_to(tab[500, 6:9], P.shape))
    U2 = np.broadcast_to(uc[..., 0], q.shape[:2])
    g = sum(np.exp(-(((q[..., 0] - ts) / 0.035) ** 2 + ((q[..., 1] - th) / 0.06) ** 2))
            for ts, th in TAIL_TIPS)
    glow = FIN_EDGE * (0.15 * np.exp(-((1 - U2) / 0.05) ** 2))[..., None]
    col = dark * (1 - 0.35 * U2 ** 3)[..., None]
    col = col + (PETAL_MID - col) * np.clip(g * tips_on, 0, 1)[..., None]
    glow = glow + SILVER * (0.9 * np.clip(g, 0, 1) * drain)[..., None]     # the light it carried
    parts.append(Part(flat3(P), flat3(N), flat3(col), spec=0.45, trans=0.05, glow=flat3(glow), pid=48))

    # --- eyes: black, glossy, with a faint glowing iris -----------------------
    se = np.array([0.058], F32)
    top_e, _, wid_e = body_section(se)
    sa_e = 0.15
    re = 0.0125 * L
    ne = int(np.clip(re * 3 * d, 8, 30))
    th = np.linspace(0, np.pi, ne, dtype=F32)[:, None]
    ph = np.linspace(0, 2 * np.pi, 2 * ne, endpoint=False, dtype=F32)[None, :]
    dirs = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                     np.broadcast_to(np.cos(th), (ne, 2 * ne))], -1)
    centre_e = place(se, 0 * se, 0 * se)[0]
    eyes = []
    for i, sg in enumerate((-1, 1)):
        ctr = place(se, top_e * sa_e, sg * wid_e * math.sqrt(1 - sa_e ** 2))[0]
        out = normalize(ctr - centre_e)
        ctr = ctr - out * F32(0.4 * re)
        Pe = ctr + re * dirs
        ring = np.exp(-(((dirs @ out) - 0.75) / 0.08) ** 2)
        glow = EYE_IRIS * ((0.25 + 1.2 * look) * ring)[..., None]
        parts.append(Part(flat3(Pe), flat3(dirs), C(4, 5, 8), spec=1.0, trans=0.0,
                          glow=flat3(glow), pid=49 + i))
        eyes.append((ctr, out))
    return merge(parts), eyes, look


# --------------------------------------------------------------------------
# Act III: moonlight inside the petals, then the moon over a lake
# --------------------------------------------------------------------------
MOON_SILVER = C(232, 238, 250)         # the moon itself: cool silver-white
MOON_HALO = C(80, 110, 190)
NIGHT_TOP, NIGHT_LOW = C(1, 2, 8), C(14, 26, 66)     # navy, deepening toward the horizon
LAKE_TOP, LAKE_LOW = C(8, 16, 42), C(2, 4, 12)
STAR_COL = C(220, 228, 250)
MIST = C(9, 13, 28)                     # low mist where the lake meets the sky
WARP_FROM, WARP_TO = C(110, 120, 255), C(225, 232, 250)   # the galaxy's violet-blue, then moonlight
STAR_RAMP = np.array(list("  .·+*"))       # sky away from the moon: only quiet stars
LAKE_RAMP = np.array(list(" .,-~="))          # the lake: ripples and glints
DOT_RAMP = np.array(list(" .·:+*o0@"))        # the white point of light
MOON_RAMP = np.array(list(" .,:;-=+*oaeO0QW#%8B&@"))   # the moon: smooth, ordered shading


def _stars(lon, lat, t, f, cut=0.86):
    """Twinkling stars on a grid of 2x2-character cells, each jittered inside its cell."""
    gx, gy = lon / (2.0 / f), lat / (4.0 / f)
    ix, iy = np.floor(gx), np.floor(gy)
    h = hash2(ix, iy + 17.0)
    ox, oy = 0.25 + 0.5 * hash2(ix + 3.3, iy), 0.25 + 0.5 * hash2(ix, iy + 7.7)
    r2 = (gx - ix - ox) ** 2 + (gy - iy - oy) ** 2
    star = (h > cut) * np.exp(-r2 / 0.03) * (0.55 + 0.45 * np.sin(t * 2.5 + h * 80)) * 2.6
    star += (h > 0.985) * np.exp(-r2 / 0.06) * 3.0
    return star


# The near side of the full moon, north up, in disc coordinates (u right/east-on-sky,
# v up), each sea as (centre u, centre v, radius u, radius v, how dark).
MARIA = (
    (-0.58, 0.10, 0.30, 0.50, 0.90),    # Oceanus Procellarum
    (-0.30, 0.44, 0.29, 0.25, 1.00),    # Mare Imbrium
    (0.02, 0.73, 0.48, 0.07, 0.70),     # Mare Frigoris
    (0.20, 0.42, 0.17, 0.16, 0.95),     # Mare Serenitatis
    (0.36, 0.13, 0.21, 0.18, 0.95),     # Mare Tranquillitatis
    (0.70, 0.30, 0.11, 0.09, 1.00),     # Mare Crisium
    (0.56, -0.12, 0.13, 0.15, 0.80),    # Mare Fecunditatis
    (0.36, -0.30, 0.09, 0.08, 0.80),    # Mare Nectaris
    (-0.17, -0.34, 0.19, 0.13, 0.80),   # Mare Nubium
    (-0.50, -0.40, 0.10, 0.09, 0.85),   # Mare Humorum
    (0.03, 0.05, 0.12, 0.10, 0.60),     # Sinus Medii and Vaporum
)
CRATERS = ((-0.11, -0.72, 0.05, 1.0), (-0.33, 0.14, 0.035, 0.7), (-0.56, 0.12, 0.025, 0.5))  # Tycho, Copernicus, Kepler


def moon_albedo(u, v):
    """How bright the full moon's face is at disc coordinates (u, v): pale cratered
    highlands, the dark seas with soft irregular shores, and bright young craters
    throwing out faint rays.  About 1 on the highlands and 0.6 in the seas."""
    u = np.asarray(u, F32)
    v = np.asarray(v, F32)
    shore = (0.11 * np.sin(9.1 * u + 4.3 * v + 1.0) * np.sin(7.7 * v - 5.9 * u + 0.4)
             + 0.06 * np.sin(23.0 * u - 17.0 * v + 2.0) * np.sin(19.0 * v + 21.0 * u))
    sea = np.zeros(np.broadcast(u, v).shape, F32)
    for cu, cv, ru, rv, k in MARIA:
        e = np.sqrt(((u - cu) / ru) ** 2 + ((v - cv) / rv) ** 2) + shore
        sea = np.maximum(sea, k * np.clip((1.15 - e) / 0.3, 0, 1))
    pits = (0.5 + 0.5 * np.sin(41 * u + 13 * np.sin(7 * v)) * np.sin(37 * v + 11 * np.sin(6 * u))) ** 6
    albedo = 1.0 - 0.4 * sea - 0.08 * pits * (1 - sea)
    for cu, cv, r, k in CRATERS:
        du, dv = u - cu, v - cv
        dist = np.hypot(du, dv)
        rays = np.cos(9 * np.arctan2(dv, du) + 2.0 * np.sin(5 * np.arctan2(dv, du))) ** 24
        albedo += k * (0.35 * np.exp(-(dist / r) ** 2) + 0.12 * rays * np.exp(-dist / (6 * r)) * (dist > r))
    return np.clip(albedo, 0, 1.25)


# The sun, seen from where we stand: off to the left and a little above, so the moon
# is a day or two from full - its right limb falls away into shadow, and along that
# terminator the craters stand out in relief, which is what makes it read as a ball.
MOON_SUN = (np.array([-0.55, 0.12, 0.83]) / np.linalg.norm([-0.55, 0.12, 0.83])).astype(F32)
MOON_TINT = C(226, 229, 236)          # the real moon's pale, faintly warm grey under a cool sky
CRATER_SCALES = ((0.12, 0.45, 1.0), (0.075, 0.5, 2.0), (0.047, 0.55, 3.0),
                 (0.03, 0.6, 4.0), (0.019, 0.62, 5.0), (0.012, 0.64, 6.0))   # (radius, density, seed)


def crater_relief(lon, lat, scale, density, seed):
    """Height (in moon radii) and fresh-ejecta brightness of a field of craters about
    `scale` radians across: bowls below the plain, raised rims, central peaks in the
    big ones, and pale ejecta around the young ones."""
    g = 3.0 * scale
    x, y = lon * np.cos(lat) / g, lat / g
    ix, iy = np.floor(x), np.floor(y)
    h = np.zeros_like(x)
    fresh = np.zeros_like(x)
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            cx, cy = ix + dx, iy + dy
            here = hash2(cx + seed * 3.1, cy - seed * 1.7) < density
            ox = 0.25 + 0.5 * hash2(cx * 1.3 + seed, cy + 4.1)
            oy = 0.25 + 0.5 * hash2(cx + 2.9, cy * 1.7 - seed)
            rr = (0.45 + 0.55 * hash2(cx + 7.7, cy * 1.1 + seed)) * scale / g
            d = np.hypot(x - cx - ox, y - cy - oy) / rr
            bowl = np.where(d < 1, d * d - 1, 0)
            rim = 0.35 * np.exp(-((d - 1) / 0.25) ** 2)
            peak = 0.4 * np.exp(-(d / 0.18) ** 2) if scale > 0.06 else 0.0
            h += here * 0.2 * rr * g * (bowl + rim + peak)
            young = here & (hash2(cx - 5.3, cy + seed * 2.3) > 0.78)
            fresh += young * (0.5 * (d < 1) + 0.6 * np.exp(-((d - 1.1) / 0.5) ** 2))
    return h, fresh


def moon_shading(u, v, R_px, t, sun=MOON_SUN):
    """The moon as a lit sphere, at disc coordinates (u, v) (unit radius) for a disc
    R_px sub-samples tall in radius.  Returns brightness ~0..1.3 (0 off the disc).

    Lommel-Seeliger reflectance (the moon's own: no darkening toward the lit limb),
    a terminator softened by the relief, craters at every scale the screen can show
    (fewer in the smooth seas), faint earthshine on the dark side, and a slow
    libration that turns the face very slightly."""
    d2 = u * u + v * v
    out = np.zeros(u.shape, F32)
    sel = d2 < 1.0
    if not sel.any():
        return out
    nz = np.sqrt(1 - d2[sel])
    n = np.stack([u[sel], v[sel], nz], axis=-1).astype(F32)
    lib = rot_y(0.07 * math.sin(0.21 * t + 1.0)) @ rot_x(0.045 * math.sin(0.17 * t))
    s = n @ lib.T                                         # selenographic: x east, y north, z to us
    lon, lat = np.arctan2(s[:, 0], s[:, 2]), np.arcsin(np.clip(s[:, 1], -1, 1))
    alb = moon_albedo(s[:, 0], s[:, 1])
    sea = np.clip((1.0 - alb) / 0.4, 0, 1)
    H = np.zeros(len(nz), F32)
    fresh = np.zeros(len(nz), F32)
    px = 1.0 / max(R_px, 1.0)                             # one sub-sample, in radians
    for scale, dens, seed in CRATER_SCALES:
        if scale < 1.3 * px:                              # finer than the screen can show
            continue
        h, fr = crater_relief(lon, lat, scale, dens, seed)
        H += h * (1 - 0.75 * sea)                         # the seas are smooth lava plains
        fresh += fr * (1 - 0.5 * sea)
    H *= np.clip((1 - d2[sel]) / 0.06, 0, 1)              # no false cliffs at the limb
    Hf = np.zeros(u.shape, F32)
    Hf[sel] = H
    if min(Hf.shape) < 2:                                 # too small to have slopes
        gy = gx = np.zeros_like(Hf)
    else:
        gy, gx = np.gradient(Hf)
    su, sv = gx[sel] * 2 * R_px, -gy[sel] * R_px          # slopes per unit of u and v
    nb = normalize(n - np.stack([su, sv, np.zeros_like(su)], axis=-1) * F32(nz)[:, None])
    mu0 = nb @ sun
    lit = np.clip(mu0, 0, None)
    ls = lit / (lit + nz + 1e-3)                          # Lommel-Seeliger
    flat = float(sun[2]) / (float(sun[2]) + 1.0)
    I = 0.75 * ls / flat + 0.25 * lit / float(sun[2])
    I *= np.clip((mu0 + 0.03) / 0.09, 0, 1)               # a terminator softened by the relief
    a = alb * (1 + 0.35 * np.clip(fresh, 0, 1.5))
    out[sel] = a * I + 0.025 * a                          # + earthshine on the dark side
    return out


def moonlit(D, basis, t, f):
    """What the open petals hold, seen along view directions D (n, 3): navy night shading
    up into a soft glow of moonlight, with a few stars twinkling gently.  Looked up by
    view direction, so the petals act as windows onto it."""
    right, up, fwd = basis
    lon = np.arctan2(D @ right, D @ fwd) + 0.010 * t
    lat = np.arcsin(np.clip(D @ up, -1, 1)) + 0.004 * t
    glow_dir = normalize(fwd * F32(0.93) + up * F32(0.37))
    c = np.clip(D @ glow_dir, -1, 1)
    glow = np.exp(-(1 - c) / 0.05) + 0.35 * np.exp(-(1 - c) / 0.4)
    mist = 0.5 + 0.5 * np.sin(lon * 2.3 + lat * 3.1 + 0.07 * t) * np.sin(lat * 4.1 - lon * 1.3 + 0.9)
    col = (C(6, 12, 36) + C(26, 44, 104) * ((0.4 + 0.6 * mist) * (0.6 + 0.4 * (D @ up)))[:, None]
           + glow[:, None] * MOON_SILVER * 0.9)
    col = col + _stars(lon, lat, 0.8 * t, f, cut=0.95)[:, None] * STAR_COL * 1.4
    return col.astype(F32)


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Renderer:
    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        self.ws, self.hs = 2 * self.w, 2 * self.h          # 2x2 sub-samples per cell
        # Sub-samples are half as wide as tall, so x focal length is doubled.
        self.f = 1.05 * min(self.hs, self.ws / 2.0)
        self.frame_rot = flower_frame()
        self.q = 1.0                                       # quality: 1 = full sampling density
        self.axis_w = AXIS.astype(F32)
        self.Y, self.X = np.indices((self.hs, self.ws), dtype=F32)
        self.side_vec = normalize(np.cross(self.axis_w, np.array([0, 0, 1], F32))).astype(F32)
        # As the shark's tail leaves the frame the two tips of its tail fin come
        # away as two petals; they glide to where the lily then grows.
        self.t_exit = NEVER
        self.t_exit = self._find_exit()
        self.t_land = self.t_exit + FLY
        te = min(self.t_exit, EXIT_LATEST)
        # Real seconds (0..LOOP) -> story seconds (0..CYCLE): the shark swims at ~0.65x,
        # the petals' flight gets ~3 s, the bloom keeps its pace, the dive slows, the
        # moon lingers at ~0.75x, and the collapse and fling play in real time.
        self._warp = pchip((0.0, 2.6, 12.0, 15.0, 27.0, 34.5, 45.0, LOOP),
                           (0.0, OPENING, te, te + FLY, HOLD[1], SKY[1], COLLAPSE[0], CYCLE))
        self.anchor = self.tail_tips(self.t_exit - STRETCH)   # where the tips cling
        self.tips0 = self.blob(self.t_exit)                    # where they break free
        h = 1 / 480                                            # ...and how fast they are moving
        self.v_snap = ((self.tips0 - self.blob(self.t_exit - h)) / h).astype(np.float64)
        self.seed = np.zeros(3, F32)                       # the flower's receptacle
        mid = (self.tips0 + self.seed) / 2
        self.ctrl = (mid + np.array([0, 0.9, 0], F32)
                     + self.side_vec * np.array([[-0.5], [0.5]], F32)).astype(F32)

    # ----- story state ----------------------------------------------------------
    @staticmethod
    def shark_head(t):
        c, T, _, _ = SHARK.frame(np.zeros(1, F32), t)
        return c[0], T[0]

    @staticmethod
    def tail_tips(t):
        """World position of the two tips of the tail fin (upper lobe, lower lobe)."""
        s = np.array([p[0] for p in TAIL_TIPS], F32)
        h = np.array([p[1] for p in TAIL_TIPS], F32) * F32(SHARK_LEN)
        c, _, _, U = SHARK.frame(s, t)
        return (c + U * h[:, None]).astype(F32)

    def on_screen(self, P, cam, basis, margin=0.0):
        right, up, fwd = basis
        d = P - cam
        zc = d @ fwd
        zs = np.where(zc > 0.05, zc, 1.0)
        sx = self.ws / 2 + 2 * self.f * (d @ right) / zs
        sy = self.hs / 2 - self.f * (d @ up) / zs
        mx, my = margin * self.ws, margin * self.hs
        return (zc > 0.05) & (sx >= mx) & (sx < self.ws - mx) & (sy >= my) & (sy < self.hs - my)

    def _find_exit(self):
        """When the tail tips leave the frame for good, after the shark has looked at us.

        On very wide screens they may never leave; the shark then fades out by EXIT_LATEST."""
        ts = np.arange(LOOK[1], EXIT_LATEST + 0.6, 1 / 60)
        gone = []
        for t in ts:
            cam, look = self.camera(float(t))[:2]
            inside = self.on_screen(self.tail_tips(float(t)), cam, self.basis(cam, look), 0.04)
            gone.append(not inside.all())
        gone = np.array(gone)
        hold = 30                                           # must stay gone for half a second
        for i in range(len(ts) - hold):
            if (i == 0 or not gone[i - 1]) and gone[i:i + hold].all():
                return float(min(ts[i], EXIT_LATEST))
        return EXIT_LATEST

    def _draw(self, t):
        return smooth(span(t, self.t_exit - STRETCH, self.t_exit)) ** 1.4

    def stretch(self, t):
        """How far the clinging tips have been drawn out of the tail (0..1); 0 once split."""
        return self._draw(t) if t < self.t_exit else 0.0

    def blob(self, t):
        """Where each petal-to-be sits while it is drawn out of the tail, (2, 3)."""
        tips = self.tail_tips(t)
        pull = self.anchor - tips
        n = np.linalg.norm(pull, axis=1, keepdims=True)
        reach = np.minimum(0.6 * n, 0.95) * F32(self._draw(t))
        return (tips + pull / np.maximum(n, 1e-6) * reach).astype(F32)

    def tip_pull(self, t):
        """How far the tail's own tips are tugged toward the petals, then spring back."""
        te = self.t_exit
        if te >= NEVER or t < te - STRETCH or t > te + 6 * RECOIL[0]:
            return None
        d = self.tips0 - self.tail_tips(te)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        if t < te:
            amt = 0.16 * self._draw(t)
        else:                                                # recoil: one soft, damped bounce
            x = t - te
            amt = 0.16 * math.exp(-x / RECOIL[0]) * math.cos(2 * math.pi * x / RECOIL[1])
        return (d * F32(amt)).astype(F32)

    def neck_radius(self, t, x):
        """Thickness along the neck (x = 0 tail .. 1 petal): it thins to a thread."""
        x = np.asarray(x, F32)
        thin = 0.35 + 0.62 * self._draw(t)
        return np.maximum((0.05 + 0.012 * x) * (1 - thin * np.abs(np.sin(np.pi * x)) ** 0.7), 0.004).astype(F32)

    def _neck(self, a, b, r, t, i, ppu, glow_amt, sag):
        """A sagging, trembling dough strand from a to b with radius profile r(x)."""
        length = float(np.linalg.norm(b - a))
        n = int(np.clip(1.2 * length * ppu, 30, 160 * self.q))
        ring = int(np.clip(0.25 * ppu, 8, 12))
        x = np.linspace(0, 1, n, dtype=F32)[:, None]
        ctrl = (a + b) / 2 + np.array([0, -1, 0], F32) * F32(sag * length)
        c = (1 - x) ** 2 * a + 2 * x * (1 - x) * ctrl + x ** 2 * b
        c = c + self.side_vec * (0.012 * glow_amt * np.sin(11 * t + 9 * x + 2 * i) * np.sin(np.pi * x))
        part = tube(c.astype(F32), r(x[:, 0]), ring, C(0, 0, 0), spec=0.6, trans=0.4)
        xs = np.repeat(x[:, 0], ring)
        part.alb_in = part.alb_out = (SKIN_DORSAL + (PETAL_MID - SKIN_DORSAL) * xs[:, None] ** 0.7).astype(F32)
        hot = np.exp(-((xs - 0.5) / 0.22) ** 2)
        part.glow = (PETAL_GLOW * (0.25 + 0.6 * xs)[:, None] + GROW_COL * (0.6 * glow_amt * hot)[:, None]).astype(F32)
        part.pid = np.full(len(part.P), STRAND_PID, np.int16)
        return part

    def _ppu(self, P, cam, dist):
        """Samples per world unit for something at P, seen from cam (or at dist)."""
        d = dist if cam is None else float(np.linalg.norm(np.asarray(P) - cam))
        return self.q * 2 * self.f / max(d, 0.35)

    def necks(self, t, base, cam=None, dist=4.0):
        """The dough necks joining tail and petals; after the snap, two recoiling stubs."""
        te = self.t_exit
        if t < te - STRETCH or t >= te + SNAP_FADE:
            return []
        tips = self.tail_tips(t)
        pull = self.tip_pull(t)
        if pull is not None:
            tips = tips + pull
        out = []
        for i in range(2):
            if t < te:
                k = self._draw(t)
                ppu = max(self._ppu(tips[i], cam, dist), self._ppu(base[i], cam, dist))
                out.append(self._neck(tips[i], base[i], lambda x: self.neck_radius(t, x), t, i, ppu,
                                      k, 0.22 * (1 - 0.6 * k)))
            else:                                            # snapped: both halves spring back
                f = 0.5 * (1 - smooth(span(t, te, te + SNAP_FADE)))   # the halves shrink back gently
                brk = (self.tail_tips(te)[i] + self.tips0[i]) / 2
                if f > 0.01:
                    for a, b in ((tips[i], brk), (base[i], brk)):
                        end = a + (b - a) * F32(2 * f)
                        ppu = self._ppu(a, cam, dist)
                        out.append(self._neck(a, end, lambda x: np.maximum(0.045 * (1 - x) ** 1.5, 0.004),
                                              t, i, ppu, 0.0, 0.09))
        return out

    def waltz(self, t):
        """Each petal's progress 0..1 into the bud; the second leaves a beat later and
        lands WALTZ_LAG after the first. Shape (..., 2)."""
        t = np.asarray(t, np.float64)[..., None]   # double precision: no jitter
        start = np.array([self.t_exit, self.t_exit + 0.1])
        end = np.array([self.t_land - WALTZ_LAG, self.t_land])
        return _ease7((t - start) / (end - start))

    def petal_path(self, t, for_camera=False):
        """The one smooth path the pair glides along, from the tail tips to the bud.
        The camera follows this, not the petals, so it never chases their circling."""
        t = np.asarray(t, np.float64)   # double precision: no jitter
        ec = _ease7((t - self.t_exit) / (self.t_land - WALTZ_LAG - self.t_exit))[..., None]
        mid0, ctrl = self.tips0.mean(axis=0, dtype=np.float64), self.ctrl.mean(axis=0, dtype=np.float64)
        path = (1 - ec) ** 2 * mid0 + 2 * ec * (1 - ec) * ctrl + ec ** 2 * self.seed
        if for_camera:                          # the camera eases into the petals' drift
            x = np.maximum(t - self.t_exit, 0.0)[..., None]
            coast = CARRY * (1 - np.exp(-(x / (1.5 * CARRY)) ** 3)) * (1 - ec)
            return (path + self.v_snap.mean(axis=0) * coast).astype(F32)
        return (path + self.carry(t).mean(axis=-2)).astype(F32)

    def petal_bases(self, t):
        """Where the two tail-tip petals are attached at time(s) t, shape (..., 2, 3).
        Like two leaves coming down together, built from plain pieces:
          path   - both glide in along petal_path (which carries their shared coast);
          spiral - the gap between them closes steadily while it turns a third of the
                   way round, so they drift together without ever crossing;
          coast  - each keeps its own momentum from the snap, fading in the water;
          sway   - each swings gently to and fro as it falls (leaf_sway).
        The first lands WALTZ_LAG early and waits while the second settles round it."""
        t = np.asarray(t, np.float64)   # double precision: no jitter
        c = self.petal_path(t)[..., None, :]                                  # (..., 1, 3)
        u = np.clip((t - self.t_exit) / (self.t_land - self.t_exit), 0, 1)[..., None]
        th = SPIRAL * _ease7(u)                                              # (..., 1)
        rel = self.tips0.astype(np.float64) - self.tips0.mean(axis=0, dtype=np.float64)   # (2, 3)
        cs, sn = np.cos(th), np.sin(th)
        rx = cs * rel[:, 0] - sn * rel[:, 2]
        rz = sn * rel[:, 0] + cs * rel[:, 2]
        spun = np.stack([rx, np.broadcast_to(rel[:, 1], rx.shape), rz], -1)  # (..., 2, 3)
        w = 1 - self.waltz(t)[..., None]                                      # (..., 2, 1)
        carry = self.carry(t)
        off, _ = self.leaf_sway(t)
        sway = off[..., None] * self.side_vec.astype(np.float64)
        return (c + w * spun + carry - carry.mean(axis=-2, keepdims=True) + sway).astype(F32)

    def carry(self, t):
        """Momentum after the snap, (..., 2, 3): each petal leaves the tail at the speed
        it had and coasts on, slowed by the water's drag (it never turns back on its own);
        the glide toward the bud then gathers the drift in."""
        t = np.asarray(t, np.float64)
        x = np.maximum(t - self.t_exit, 0.0)[..., None, None]
        coast = CARRY * (1 - np.exp(-x / CARRY))
        return self.v_snap * coast * (1 - self._glide(t)[..., None, None])

    def _glide(self, t):
        """0..1 progress of the shared glide from the tail to the bud."""
        return _ease7((np.asarray(t, np.float64) - self.t_exit) / (self.t_land - WALTZ_LAG - self.t_exit))

    def leaf_sway(self, t):
        """The falling-leaf swing of each petal: sideways offset (world units) and how
        far it tips into the swing (radians), shape (..., 2) each.  The swing grows from
        nothing after the snap and dies away as each petal settles into the bud."""
        t = np.asarray(t, np.float64)
        e = self.waltz(t)                                                     # (..., 2)
        env = np.sin(np.pi * e) ** 2
        ph = 2 * np.pi * (t - self.t_exit)[..., None] / SWAY_PERIOD + np.array([0.0, np.pi])
        off = SWAY_AMP * env * np.sin(ph)
        tilt = SWAY_TILT * env * np.cos(ph)                                  # leads the swing
        return off, tilt

    def petal_track(self, t):
        """Where the two petals are at story time t, (2, 3): drawn out of the tail,
        then free.  One continuous motion through the snap."""
        return self.blob(t) if t < self.t_exit else self.petal_bases(t)

    def touch_light(self, t):
        """One soft swell of moonlight as the two petals close into a bud (0..1)."""
        u = span(t, self.t_land - 0.15, self.t_land + 1.6)
        return math.sin(math.pi * u) ** 2 if 0 < u < 1 else 0.0

    def bud_breath(self, t):
        """The new bud breathes once, a gentle overshoot, then settles (scale - 1)."""
        x = t - self.t_land
        if x <= 0 or x >= 3.0:
            return 0.0
        return 0.035 * math.sin(2 * math.pi * x / 1.5) * math.exp(-x / 0.7)

    def trails(self, t):
        """Fine silver motes left in the water behind each flying petal."""
        ages = np.linspace(0.03, 0.9, 36)
        tt = t - ages
        ok = tt >= self.t_exit
        if not ok.any():
            return None
        ages, tt = ages[ok], tt[ok]
        pts = self.petal_bases(tt)                                   # (n, 2, 3)
        n = len(tt)
        j = np.arange(3, dtype=F32)
        jit = np.stack([hash2(np.arange(n)[:, None, None] * 3.1 + j, k + np.arange(2)[None, :, None])
                        for k in (1.7, 4.3, 8.9)], -1) - 0.5                 # (n, 2, 3, 3)
        P = pts[:, :, None, :] + jit * (0.04 + 0.08 * ages)[:, None, None, None]
        fade = np.broadcast_to(((1 - ages / 0.9) ** 2)[:, None, None], P.shape[:3])
        P = P.reshape(-1, 3)
        glow = SILVER * (0.5 * fade.reshape(-1, 1))
        N = np.broadcast_to(np.array([0, 1, 0], F32), P.shape)
        return Part(P, N, C(0, 0, 0), spec=0.0, trans=0.0, glow=glow, pid=TRAIL_PID)

    def flying_petals(self, t, dist=4.0, cam=None):
        """The two petals in flight: small and tumbling as they leave the tail,
        settling full-size into the closed two-petal bud.  None outside the flight."""
        te, tl = self.t_exit, self.t_land
        if not (te - STRETCH <= t < tl):
            return None
        drawn = self._draw(t) if t < te else 1.0             # still being drawn out of the tail
        prog = self.waltz(t) if t >= te else np.zeros(2)
        M = self.flower_rot(t)
        base = self.petal_track(t)
        tilt = self.leaf_sway(t)[1] if t >= te else np.zeros(2)
        parts = []
        for i, k in enumerate(BUD_PAIR):
            us = float(prog[i])
            scale = lerp(0.7, 1.0, us) * drawn ** 0.6
            ppu = self._ppu(base[i], cam, dist) * scale        # detail where it is, at its size
            nu = int(np.clip(1.2 * ppu, 14, 100 * self.q))
            nv = int(np.clip(0.6 * ppu, 8, 50 * self.q))
            # The first to arrive opens a little while it waits, and closes as the other wraps it.
            wait = math.sin(math.pi * span(t, tl - WALTZ_LAG - 0.1, tl)) ** 2 if i == 0 else 0.0
            m = tepal(k, 0.3 * wait, nu, nv, t, 1.0, wrap=1.0)
            # Soft as silk: a ripple runs from the base to the tip, which trails behind.
            lc = np.linalg.norm(m.P - self.seed, axis=1)
            lc = lc / max(float(lc.max()), 1e-6)
            ripple = 0.06 * (1 - us) * lc ** 2 * np.sin(2 * math.pi * 1.3 * t - 3.0 * lc + 2 * i)
            m.P = m.P + m.N * ripple[:, None].astype(F32)
            P, N = m.P @ M.T, m.N @ M.T
            spin = normalize(self.side_vec * F32(1 - 2 * i) + np.array([0, 0.45, 0.3], F32))
            ang = (1 - us) * 1.25 * math.pi                     # it slowly turns to face the bud
            ang += 0.12 * drawn * (1 - drawn) * math.sin(9 * t + 3 * i) if t < te else 0.0   # it strains
            m.P = (base[i] + scale * rodrigues(P - self.seed, spin, np.full(len(P), ang, F32))).astype(F32)
            m.N = rodrigues(N, spin, np.full(len(N), ang, F32)).astype(F32)
            # Falling like a leaf: it tips into each swing, about the way it is falling.
            fall = normalize(np.cross(self.side_vec, np.array([0, 1, 0], F32)))
            rel = m.P - base[i]
            m.P = (base[i] + rodrigues(rel, fall, np.full(len(rel), tilt[i], F32))).astype(F32)
            m.N = rodrigues(m.N, fall, np.full(len(m.N), tilt[i], F32)).astype(F32)
            # They carry the shark's moonlight, which softens as they settle.
            m.glow = m.glow + PETAL_GLOW * F32(lerp(0.6, 0.4, us)) + SILVER * F32(lerp(0.3, 0.1, us))
            parts.append(m)
        parts += self.necks(t, base, cam, dist)
        trail = self.trails(t) if t >= te else None
        if trail is not None:
            parts.append(trail)
        return merge(parts)

    def growth(self, t):
        """How far each tepal (k = 0..5), the stem and the leaves have grown.

        The two tail-tip petals arrive whole; the other four emerge inside them."""
        t1 = self.t_land
        g = np.zeros(6)
        if t < t1:
            return g, 0.0, 0.0
        g[list(BUD_PAIR)] = 1.0
        dur = max(1.5, min(3.3, OPEN[0] - 0.2 - t1))          # done before it opens
        for i, k in enumerate(k for k in (3, 5, 0, 2) if k not in BUD_PAIR):
            a = t1 + dur * (0.18 + 0.09 * i)
            g[k] = span(t, a, a + dur * 0.55)
        return g, span(t, t1 + 0.1, t1 + 0.1 + dur * 0.45), span(t, t1 + dur * 0.27, t1 + dur * 0.9)

    def bud_wrap(self, t):
        """The two bud petals start wide enough to close the bud alone."""
        return 1 - smooth(span(t, self.t_land + 1.2, OPEN[0] + 1.0))

    @staticmethod
    def rise(open_):
        return 0.18 * open_                                 # the flower lifts as it unfurls

    # ----- camera & lights over time ----------------------------------------
    # The camera blends each moment with its neighbours (a Gaussian over +-0.9 s), so
    # one move flows into the next: no move starts or stops dead, nothing brakes hard.
    CAM_SIGMA = 0.32
    _CAM_TAPS = np.linspace(-0.9, 0.9, 19)
    _CAM_W = np.exp(-0.5 * (_CAM_TAPS / CAM_SIGMA) ** 2) / np.exp(-0.5 * (_CAM_TAPS / CAM_SIGMA) ** 2).sum()

    def camera(self, t):
        """(position, look-at point, distance, key light, rim light) at time t."""
        pos = np.zeros(3)
        look = np.zeros(3)
        dist = key = rim = 0.0
        for dt, w in zip(self._CAM_TAPS, self._CAM_W):
            p, lk, d, k, rm = self._camera_raw(min(max(t + dt, 0.0), CYCLE))
            pos += w * p
            look += w * lk
            dist += w * d
            key += w * k
            rim += w * rm
        return pos.astype(F32), look.astype(F32), dist, key, rim

    def _camera_raw(self, t):
        te = self.t_exit
        a = ease_in_out(span(t, *DOLLY))
        hold = smooth(span(t, *HOLD))
        dive = ease_in_out(span(t, *DIVE))
        open_ = ease_in_out(span(t, *OPEN))
        # Push in on the bud as soon as the petals leave the tail, then into the bloom.
        push = ease_in_out(span(t, te, self.t_land + 1.2)) if te < NEVER else 0.0
        dist = lerp(6.5, 3.3, push)
        dist = lerp(dist, 2.5, ease_in_out(span(t, 14.0, 20.0)))
        dist = lerp(lerp(dist, 2.25, hold), 0.3, dive)
        az = math.radians(lerp(0, -20, ease_in_out(span(t, 10.0, OPEN[0])))
                          + lerp(0, 55, ease_in_out(span(t, OPEN[0] - 0.2, HOLD[0] + 0.7))))
        el = math.radians(lerp(6, 30, a))
        # At the end the lily turns its open face to us: we rise over it and sink in.
        d0 = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], F32)
        dirn = normalize(d0 + (self.axis_w - d0) * F32(0.9 * dive))
        target = self.axis_w * F32(lerp(0.55, 0.3, dive) + self.rise(open_))
        # The petals peel off the tail and we go with them, one unbroken move.
        follow = 0.0
        if te < NEVER:
            follow = float(_ease7(span(t, te - 0.5, te + 0.7)) * (1 - _ease7(span(t, self.t_land - 0.5, self.t_land + 1.6))))
        if follow > 0:
            target = target + (self.petal_path(t, for_camera=True) - target) * F32(follow)
            dist = lerp(dist, 2.7, follow)                   # close enough to see them turn
        pos = target + F32(dist) * dirn
        # While the shark comes at us our gaze drifts after it; once it has passed
        # we let it go, so it swims out of a steady frame and leaves its tail tips.
        w = 0.35 * smooth(span(t, 3.2, 5.0)) * (1 - smooth(span(t, 7.9, 9.0)))
        look = target + (self.shark_head(t)[0] - target) * F32(w) if w > 0 else target
        rim = smooth(span(t, *RIM_IN))
        key = smooth(span(t, *KEY_IN))
        return pos.astype(F32), look.astype(F32), dist, key, rim

    def flower_rot(self, t):
        sway = rot_x(math.radians(1.5 * math.sin(t * 0.4 + 1))) @ rot_y(math.radians(3 * math.sin(t * 0.3)))
        return sway @ self.frame_rot

    @staticmethod
    def basis(cam, look):
        fwd = normalize(look - cam)
        right = normalize(np.cross(fwd, np.array([0, 1, 0], F32)))
        return right, np.cross(right, fwd), fwd

    # ----- geometry ------------------------------------------------------------
    def build(self, t, open_, stam, dist, grow=None, with_stamens=True, wrap=0.0, q=None,
              with_stem=True):
        g, g_stem, g_leaf = grow if grow is not None else (np.ones(6), 1.0, 1.0)
        q = self.q if q is None else q
        ppu = q * 2 * self.f / max(dist, 0.5)              # samples per world unit (q = quality)
        nu = int(np.clip(1.25 * ppu * 1.15, 18, 200 * (0.5 + 0.5 * q)))
        nv = int(np.clip(0.64 * ppu * 1.15, 8, 90 * (0.5 + 0.5 * q)))
        parts = []
        for k in (1, 3, 5, 0, 2, 4):
            if g[k] <= 0:
                continue
            # Outer sepals unfurl first, the inner petals follow.
            delay = (0.0 if k % 2 else 0.22) + 0.08 * float(hash2(k + 0.3, 1.9))
            parts.append(tepal(k, ease_in_out((open_ - delay) / 0.7), nu, nv, t, float(g[k]),
                               wrap=wrap if k in BUD_PAIR else 0.0))
        if with_stamens:
            parts += stamens(open_, stam, ppu, t)
        if with_stem:
            parts += stem(ppu, g_stem)
            parts += leaves(ppu, g_leaf)
        if not parts:
            z = np.zeros((0, 3), F32)
            return Part(z, z, C(0, 0, 0))
        model = merge(parts)
        M, M0 = self.flower_rot(t), self.frame_rot
        # The flower sways; the stem bends with it, rooted below (no sway at its foot).
        w = np.clip(1 + model.P[:, 2] / 2.5, 0, 1)
        w = (w * w * (3 - 2 * w))[:, None].astype(F32)
        model.P = (model.P @ M0.T) * (1 - w) + (model.P @ M.T) * w + self.axis_w * F32(self.rise(open_))
        model.N = normalize((model.N @ M0.T) * (1 - w) + (model.N @ M.T) * w)
        return model

    def drain(self, t):
        """How far the shark's light has run down into its tail tips (0..1): it
        gathers in the last seconds before the tips begin to stretch away."""
        end = self.t_exit - STRETCH
        return smooth(span(t, max(SHARK_IN[1], end - 2.2), end))

    def shark_part(self, t, cam, basis, q=None):
        """The shark model for this frame: (Part, alpha, eye centres, look) or None."""
        # It fades into the dark as it goes (on very wide screens it is still in view).
        alpha = smooth(span(t, *SHARK_IN)) * (1 - smooth(span(t, self.t_exit - 0.1, self.t_exit + 0.7)))
        if alpha < 1e-3 or t > self.t_exit + 0.7:
            return None
        c = SHARK.frame(np.linspace(-0.05, 1.0, 28, dtype=F32), t)[0]
        zc = (c - cam) @ basis[2]
        if not (zc > 0.05).any():
            return None
        zmin = max(0.9, float(zc[zc > 0.05].min()) - 0.4)
        # Sample densely enough for the nearest point, but never far beyond what the
        # pixel grid can show (the body is ~8.6 d^2 points): close-ups stay fast.
        d = min(1.15 * 2 * self.f / zmin, math.sqrt(1.2 * self.hs * self.ws / 8.57))
        d *= self.q if q is None else q
        m, eyes, look = shark_model(t, d, tips_on=smooth(span(t, self.t_exit - 1.6, self.t_exit - 0.3)),
                                    pull=self.tip_pull(t), drain=self.drain(t))
        m.pid = (m.pid + SHARK_PID).astype(np.int16)
        rv = ease_in_out(span(t, *REVEAL))
        if rv < 1:
            # The white point that was the moon glows on its tail tip; its light runs up
            # the body to the head, and the shark exists only where it has reached.
            front = rv * 1.3 * SHARK_LEN
            dist = np.linalg.norm(m.P - self.tail_tips(t)[0], axis=1)
            m = take(m, dist < front)
            if len(m.P) == 0:
                return None
            band = np.exp(-((front - dist[dist < front]) / 0.12) ** 2)
            m.glow = m.glow + C(170, 196, 255) * F32(0.9) * band[:, None].astype(F32)
        return m, alpha, eyes, look

    # ----- lighting ------------------------------------------------------------
    subset = staticmethod(take)

    def shade(self, m, cam, key, rim, basis, t, gal):
        V = normalize(cam - m.P)
        ndv = np.sum(m.N * V, axis=-1)
        inner = ndv > 0
        n = np.where(inner[:, None], m.N, -m.N)
        alb = np.where(inner[:, None], m.alb_in, m.alb_out) / 255.0
        d = m.P - self.axis_w * F32(0.55)
        att = np.exp(-np.sum(d ** 2, axis=-1) / 2.6)           # light only reaches the flower...
        stemlike = (m.pid == 0) | (m.pid == DEW_PID)
        if stemlike.any():                                       # ...and a soft column of it runs down the stem
            below = np.maximum(-(d[stemlike] @ self.axis_w), 0)
            att[stemlike] = np.maximum(att[stemlike], 0.55 * np.exp(-below / 10.0))
        att = att[:, None]
        diff = (np.clip((n @ KEY_DIR + 0.12) / 1.12, 0, 1) ** 1.3)[:, None]
        ao = np.where(inner, m.ao, 1.0)[:, None]
        Hv = normalize(KEY_DIR + V)
        spec = (np.clip(np.sum(n * Hv, axis=-1), 0, 1) ** 36 * m.spec)[:, None]
        trans = (np.clip(-(n @ RIM_DIR), 0, 1) * m.trans)[:, None]
        fres = ((1 - np.abs(ndv)) ** 3)[:, None]
        rgb = (alb * 255 * (AMBIENT * max(key, rim) + KEY_COL * diff * ao * key)
               + spec * KEY_COL * 255 * key
               + trans * TRANS_COL * rim
               + fres * RIM_COL * 0.9 * rim
               + np.where(inner[:, None], m.emit, 0) * key) * att + m.glow
        tep = (m.pid >= 1) & (m.pid <= 6)
        if tep.any() and max(key, rim) > 0:             # iridescence: hue shifts with angle
            hue = (0.5 + 0.5 * np.sin(7 * ndv + 2.1 * m.pid + 0.6 * t + 3 * (m.P @ KEY_DIR)))[:, None]
            irid = (((1 - np.abs(ndv)) ** 1.6) * tep)[:, None]
            rgb += (IRID_A * (1 - hue) + IRID_B * hue) * irid * F32(0.55 * max(key, rim)) * att
        if gal > 1e-3:
            G = m.gal * gal * inner
            sel = G > 1e-3
            if sel.any():
                sky = moonlit(-V[sel], basis, t, self.f)
                g = G[sel][:, None]
                sky = 255 * (1 - np.exp(-(sky * 1.8) / 220))    # bright, but never blown out
                rgb[sel] = rgb[sel] * (1 - 0.9 * g) + (sky + fres[sel] * RIM_COL * 0.6 * rim) * g
        return rgb

    @staticmethod
    def shade_shark(m, cam, t, z, alpha):
        """Moonlight from above through moving water, a soft fill from our side
        so the form reads, wet sheen and a cool rim."""
        V = normalize(cam - m.P)
        ndv = np.sum(m.N * V, axis=-1)
        front = ndv >= 0
        n = m.N * np.where(front, 1, -1)[:, None]
        alb = np.where(front[:, None], m.alb_in, m.alb_out) / 255.0
        ndv = np.abs(ndv)
        up = n[:, 1]
        diff = np.clip((n @ MOON_DIR + 0.25) / 1.25, 0, 1)[:, None]
        x, y = m.P[:, 0], m.P[:, 2]
        ca = (np.sin(x * 3.1 + t * 1.3 + np.sin(y * 2.3 - t * 0.9))
              * np.sin(y * 2.7 - t * 1.1 + np.sin(x * 1.9 + t * 0.7)))
        caust = (np.clip(0.5 + 0.5 * ca, 0, 1) ** 3 * np.clip(up, 0, 1))[:, None]
        Hv = normalize(MOON_DIR + V)
        spec = (np.clip(np.sum(n * Hv, axis=-1), 0, 1) ** 40 * m.spec)[:, None]
        fres = ((1 - ndv) ** 3)[:, None]
        fill = (0.62 * ndv ** 1.1)[:, None] * C(0.78, 0.84, 0.98)
        bounce = (0.55 * np.clip(-up, 0, 1))[:, None] * C(0.62, 0.72, 0.95)   # light off the sand
        rgb = (alb * 255 * (0.07 + fill + bounce + MOON_COL * diff * (0.55 + 1.0 * caust))
               + spec * MOON_COL * 170 + fres * SHARK_RIM * 0.8 + m.glow)
        fog = np.exp(-np.maximum(z - 6, 0) / 10)[:, None]
        return (rgb * fog * F32(alpha)).astype(F32)

    # ----- rasterise ------------------------------------------------------------
    def project(self, P, cam, basis):
        """Screen position of every point; returns (on-screen mask, pixel index, depth)."""
        right, up, fwd = basis
        d = P - cam
        zc = d @ fwd
        ok = zc > 0.05
        zs = np.where(ok, zc, 1.0)
        sx = self.ws / 2 + 2 * self.f * (d @ right) / zs
        sy = self.hs / 2 - self.f * (d @ up) / zs
        ok &= (sx >= 0) & (sx < self.ws) & (sy >= 0) & (sy < self.hs)
        ix, iy = sx[ok].astype(np.int64), sy[ok].astype(np.int64)
        return ok, iy * self.ws + ix, zc[ok]

    def splat(self, idx, z, rgb, pid):
        """idx/z/rgb/pid are already one (nearest) sample per pixel."""
        n = self.hs * self.ws
        buf = np.zeros((n, 3), F32)
        mask = np.zeros(n, bool)
        zb = np.full(n, 1e6, F32)
        pb = np.zeros(n, np.int16)
        buf[idx], mask[idx], zb[idx], pb[idx] = rgb, True, z, pid
        buf = buf.reshape(self.hs, self.ws, 3)
        mask = mask.reshape(self.hs, self.ws)
        zb, pb = zb.reshape(self.hs, self.ws), pb.reshape(self.hs, self.ws)
        # Ink line: darken a pixel when a neighbour is a *different, nearer*
        # surface - this is what separates overlapping petals.
        ink = np.zeros_like(mask)
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            nm, nz, npid = shift(mask, sh, ax), shift(zb, sh, ax), shift(pb, sh, ax)
            ink |= mask & nm & (nz < zb - 0.02) & ((npid != pb) | (zb - nz > 0.08 * zb))
        buf[ink] *= 0.28
        # Close one-sample pinholes between neighbours.
        for ax in (0, 1):
            a = shift(mask, 1, ax) & shift(mask, -1, ax) & ~mask
            buf[a] = ((shift(buf, 1, ax) + shift(buf, -1, ax)) / 2)[a]
            mask |= a
        return buf, mask

    def accumulate(self, idx, rgb):
        """Additive light (flares, seeds, dust): sum per sub-pixel, then a soft glow."""
        n = self.hs * self.ws
        acc = np.stack([np.bincount(idx, rgb[:, i], n) for i in range(3)], -1)
        acc = acc.reshape(self.hs, self.ws, 3).astype(F32)
        soft = np.stack([box_blur(acc[..., i], 1, 1) for i in range(3)], -1)
        return 0.45 * acc + 0.55 * soft

    def compose(self, buf, mask, surface=None, ramp=RAMP_SURFACE):
        h, w = self.h, self.w
        col = buf.reshape(h, 2, w, 2, 3).mean(axis=(1, 3))
        sub = mask.reshape(h, 2, w, 2)
        cov = sub.mean(axis=(1, 3))
        lum = (0.3 * col[..., 0] + 0.55 * col[..., 1] + 0.15 * col[..., 2]) / 255.0
        g = np.clip(lum * 1.25, 0, 1) ** 0.78
        idx = np.clip((g * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)
        ch = RAMP[idx]
        sc = (np.zeros((h, w), bool) if surface is None
              else surface.reshape(h, 2, w, 2).any(axis=(1, 3)))
        if ramp is RAMP_SKY:            # scattered, like dust, never ruled rows of one glyph
            yy, xx = np.indices((h, w), dtype=F32)
            ks = np.clip((g * (len(ramp) - 1) + 0.15 + 0.85 * hash2(yy * 1.7, xx * 0.9 + 5.0)).astype(int),
                         0, len(ramp) - 1)
        else:
            ks = np.clip((g * (len(ramp) - 1) + 0.5).astype(int), 0, len(ramp) - 1)
        ch = np.where(sc, ramp[ks], ch)
        # Silhouette cells that are only partly covered: exact sub-cell braille.
        bits = (sub[:, 0, :, 0] * BRAILLE_BITS[0] + sub[:, 0, :, 1] * BRAILLE_BITS[1]
                + sub[:, 1, :, 0] * BRAILLE_BITS[2] + sub[:, 1, :, 1] * BRAILLE_BITS[3])
        edge = (cov > 0) & (cov < 1) & (g < 0.45) & (lum > 0.01)
        if edge.any():
            ch = np.where(edge, BRAILLE_GLYPHS[bits], ch)
        ch = np.where(lum < 0.012, " ", ch)
        f = Frame(h, w)
        f.ch = ch
        f.fg = np.clip(col / np.maximum(cov, 0.25)[..., None] * 1.15, 0, 255).astype(F32)
        f.fg[ch == " "] = 0
        halo = box_blur(np.minimum(lum, 1.5).astype(F32), 7, 3)[..., None] * GLOW_BG * 0.6
        # A dim wash of the surface colour behind each glyph, so solid shapes read solid.
        tone = np.minimum(f.fg * 0.09, 22) * (sc & (ch != " "))[..., None]
        f.bg = np.clip(np.maximum(halo, tone), 0, 255).astype(F32)
        return f

    # ----- layers -----------------------------------------------------------------
    def opaque(self, t, open_, stam, cam, basis, dist, key, rim, gal, story=True, shark=None):
        """The lily and the shark, depth-tested and lit.  Returns (buf, mask) or None."""
        parts = []
        if story:
            fly = self.flying_petals(t, dist, cam)
            if fly is not None:
                parts.append(fly)
        if not story or t >= self.t_land:
            grow = self.growth(t) if story else None
            m = self.build(t, open_, stam, dist, grow, with_stamens=not story or t >= OPEN[0] - 0.5,
                           wrap=self.bud_wrap(t) if story else 0.0,
                           with_stem=not story or ease_in_out(span(t, *DIVE)) < 0.75)   # hidden once we're inside
            tep = (m.pid >= 1) & (m.pid <= 6)
            fade = 1 - smooth(span(t, 12.0, 15.0)) if story else 0.0
            if fade > 0:                                 # the bud keeps the petals' glow a while
                m.glow[tep] += PETAL_GLOW * F32(0.35 * fade)
            if story:
                A = self.axis_w
                breath = self.bud_breath(t)
                if breath:                               # the new bud breathes once
                    m.P[tep] = self.seed + (m.P[tep] - self.seed) * F32(1 + breath)
                ring = self.touch_light(t)
                if ring > 0:                             # one ring of moonlight climbs the bud
                    su = span(t, self.t_land - 0.15, self.t_land + 1.6)
                    h = (m.P[tep] - A * F32(self.rise(open_))) @ A
                    band = np.exp(-((h - (1.4 * su - 0.1)) / 0.16) ** 2)
                    m.glow[tep] += SILVER * (0.55 * ring * band)[:, None]
            dive = smooth(span(t, *DIVE)) if story else 0.0
            if dive > 0:                                 # the galaxy floods the flower as we enter
                m.gal[tep] += (1 - m.gal[tep]) * F32(0.85 * dive)
            parts.append(m)
        if shark is not None:
            parts.append(shark[0])
        if not parts:
            return None
        m = parts[0] if len(parts) == 1 else merge(parts)
        if len(m.P) == 0:
            return None
        ok, idx, z = self.project(m.P, cam, basis)
        # Depth-test first, then shade only the samples that are actually seen.
        order = np.lexsort((z, idx))
        idx_s = idx[order]
        first = np.ones(len(idx_s), bool)
        first[1:] = idx_s[1:] != idx_s[:-1]
        seen = self.subset(m, np.flatnonzero(ok)[order[first]])
        zs = z[order][first]
        is_shark = seen.pid >= SHARK_PID
        rgb = np.zeros((len(zs), 3), F32)
        if (~is_shark).any():
            rgb[~is_shark] = self.shade(self.subset(seen, ~is_shark), cam, key, rim, basis, t, gal)
        if is_shark.any():
            rgb[is_shark] = self.shade_shark(self.subset(seen, is_shark), cam, t, zs[is_shark], shark[1])
        return self.splat(idx_s[first], zs, rgb, seen.pid)

    def water(self, t):
        """Background colour of every cell (h, w, 3): pure black. The film lives on
        black; only light from the flower (its halo) ever colours the background."""
        return np.zeros((self.h, self.w, 3), F32)

    def sky_amount(self, t):
        return smooth(span(t, *SKY))

    @staticmethod
    def warp_travel(t):
        """How far we have flown through the galaxy (0..1 over WARP): our speed swells
        and eases off again, never stopping or reversing."""
        s = span(t, *WARP)
        return s - math.sin(2 * math.pi * s) / (2 * math.pi)

    def tunnel(self, t):
        """How much of the flower is still around us (hs, ws, 0..1): its throat opens
        from the centre of the screen outward as we pass through it, or None."""
        s = span(t, *TUNNEL)
        if s <= 0:
            return None
        x = (self.X + 0.5 - self.ws / 2) / (2 * self.f)
        y = -(self.Y + 0.5 - self.hs / 2) / self.f
        rmax = math.hypot(self.hs / (2 * self.f), self.ws / (4 * self.f))
        edge = 0.55 * rmax                                  # a wide, soft edge: the petals melt away
        rho = -edge + (1.0 * rmax + 2 * edge) * smooth(s)    # widens evenly, lingers at the end
        crumble = 0.9 * (hash2(self.Y * 1.37, self.X * 0.71 + 3.0) - 0.5)   # grain by grain, not a cut
        d = np.clip((np.hypot(x, y) - rho) / edge + 0.5 + crumble, 0, 1)
        return (d * d * (3 - 2 * d)).astype(F32)

    def warp_streaks(self, t):
        """The galaxy streaming past (brightness (hs, ws) 0..1, colour (3,)): stars on
        rays out from the point we fly toward, accelerating as they near the edge of
        the screen and stretching into streaks with our speed; violet-blue at first,
        moonlight by the end.  None outside WARP."""
        a, b = WARP
        env = smooth(span(t, a, a + 0.9)) * (1 - smooth(span(t, b - 1.1, b)))
        if env <= 1e-3:
            return None
        s = span(t, a, b)
        speed = math.sin(math.pi * s) ** 2                   # warp_travel's rate, 0..1
        travel = 0.9 * self.warp_travel(t)                   # unhurried: stars glide, never strobe
        x = (self.X + 0.5 - self.ws / 2) / (2 * self.f)
        y = -(self.Y + 0.5 - self.hs / 2) / self.f
        r = np.hypot(x, y)
        th = np.arctan2(y, x)
        rmax = math.hypot(self.hs / (2 * self.f), self.ws / (4 * self.f))
        nb = int(np.clip(2 * math.pi * rmax * self.f / 2.5, 60, 420))   # rays around the circle
        k = np.floor((th + math.pi) / (2 * math.pi) * nb)
        out = np.zeros_like(r, dtype=F32)
        near = np.clip(r / (0.12 * rmax), 0, 1)                # nothing at the vanishing point
        for layer in range(3):
            h1 = hash2(k * 1.0, layer * 13.0 + 3.0)
            h2 = hash2(k + 5.3, layer * 7.0)
            ray = (k + 0.5 + 0.6 * (h2 - 0.5)) / nb * 2 * math.pi - math.pi
            perp = r * np.abs((th - ray + np.pi) % (2 * np.pi) - np.pi)
            phase = np.mod(h1 + travel * (0.55 + 0.9 * h2), 1.0)
            head = phase ** 2.2 * 1.15 * rmax                  # stars speed up toward the edge
            tail = (0.08 + 0.55 * speed) * head + 1.5 / self.f
            along = np.clip((r - (head - tail)) / tail, 0, 1) * (r <= head)
            core = np.exp(-(perp * self.f / 0.7) ** 2)
            live = h1 > 0.4                                    # not every ray has a star
            born_, dying = np.clip(phase / 0.25, 0, 1), np.clip((phase - 0.8) / 0.2, 0, 1)
            life = born_ * born_ * (3 - 2 * born_) * (1 - dying * dying * (3 - 2 * dying))   # fade in, fade out
            out = np.maximum(out, along ** 1.5 * core * near * live * life * (0.55 + 0.45 * h2))
        col = lerp(WARP_FROM, WARP_TO, smooth(s))
        return (out * env).astype(F32), col

    def throat_glow(self, t):
        """The light deep in the throat, behind the streaming stars (h, w, 3): a soft
        violet-blue glow around where we are heading, cooling to the night's navy and
        fading as we come out under the moon."""
        a, b = WARP
        env = smooth(span(t, a, a + 0.8)) * (1 - smooth(span(t, b - 1.6, b)))
        if env <= 1e-3:
            return np.zeros((self.h, self.w, 3), F32)
        yc = -((np.arange(self.h, dtype=F32) * 2 + 1) - self.hs / 2) / self.f
        xc = ((np.arange(self.w, dtype=F32) * 2 + 1) - self.ws / 2) / (2 * self.f)
        rmax = math.hypot(self.hs / (2 * self.f), self.ws / (4 * self.f))
        r = np.hypot(xc[None, :], yc[:, None]) / rmax
        col = lerp(PETAL_GLOW * F32(0.32), NIGHT_LOW, smooth(span(t, a, b)))
        return (col * (env * (0.35 + 0.65 * np.exp(-(r / 0.55) ** 2)))[..., None]).astype(F32)

    def draw_streaks(self, f, t, seen=1.0):
        """Draw the streaming stars over the frame as rays: - | / \\ by direction."""
        w = self.warp_streaks(t)
        if w is None:
            return
        b, col = w
        cb = b.reshape(self.h, 2, self.w, 2).max(axis=(1, 3)) * seen   # only through the opening
        yc = -((np.arange(self.h, dtype=F32) * 2 + 1) - self.hs / 2) / self.f
        xc = ((np.arange(self.w, dtype=F32) * 2 + 1) - self.ws / 2) / (2 * self.f)
        ang = np.degrees(np.arctan2(yc[:, None], xc[None, :])) % 180
        glyph = np.array(list("-/|\\-"))[np.round(ang / 45).astype(int)]
        lum = f.fg.mean(axis=2)
        on = (cb > 0.12) & (cb * 255 > lum)
        f.ch = np.where(on, glyph, f.ch)
        f.fg = np.where(on[..., None], col * (0.35 + 0.65 * cb)[..., None], f.fg)

    def ending_layout(self):
        """Where everything settles in the moon scene, in screen rows: the title block,
        the horizon below it, and the moon in the sky above.  (big logo?, title top row,
        horizon row, moon centre y, moon radius) - the last two in view units."""
        lw = max(len("".join(LOGO[c][i] for c in "BLOOM")) for i in range(6))
        big = self.w >= lw + 4 and self.h >= 40
        block = (6 if big else 1) + 4                     # logo, gap, subtitle, rule, name
        lake_rows = max(3, round(0.36 * self.h))
        hz_row = self.h - lake_rows
        top = max(0, hz_row - block - 1)
        rows_up = max(4, top - 1)                         # sky above the title for the moon
        R = 0.92 * rows_up / self.f                       # a row is two sub-samples tall
        R = min(R, 0.42 * self.w / self.f, 0.6 * min(self.hs / (2 * self.f), self.ws / (4 * self.f)))
        cy = (rows_up - 1) / 2
        my = -(2 * cy + 1 - self.hs / 2) / self.f
        return big, top, hz_row, my, R

    def row_y(self, row):
        """View-space y of the top edge of a screen row."""
        return -(2 * row - self.hs / 2) / self.f

    def moon_geometry(self, t):
        """(centre x, centre y, radius, horizon y) of the moon scene at story time t."""
        ymax = self.hs / (2 * self.f)
        sc = min(ymax, self.ws / (4 * self.f))
        _, _, hz_row, my2, R2 = self.ending_layout()
        born = smooth(span(t, *MOON_BORN))                          # a star grows into the moon
        lake = ease_in_out(span(t, *HORIZON_UP))                     # the lake rises from below
        drift = ease_in_out(span(t, *DRIFT))                         # ...then down toward the lake
        R = lerp(sc * 0.42 * born, R2, drift)
        my = lerp(0.22 * ymax * smooth(span(t, MOON_BORN[0] + 0.6, DRIFT[0])), my2, drift)
        hz = lerp(lerp(-ymax - 0.15, -0.45 * ymax, lake), self.row_y(hz_row), drift)
        R *= self.collapse_scale(t)
        return 0.0, my, R, hz

    @staticmethod
    def collapse_phase(t):
        return span(t, *COLLAPSE)

    def collapse_scale(self, t):
        """The moon's radius during the collapse: a slow shrink, then a rush to a point."""
        c = self.collapse_phase(t)
        if c <= 0:
            return 1.0
        slow = 1 - 0.3 * smooth(span(c, 0.0, 0.72))
        rush = 1 - span(c, 0.6, 1.0) ** 2.6
        return max(slow * rush, 0.0)

    def fin_position(self, t):
        """Where the shark's dorsal fin cuts the lake (view x, y of its waterline), or
        None.  It glides steadily across the moon's path, left to right."""
        if not FIN_DRIFT[0] <= t <= FIN_DRIFT[1]:
            return None
        ymax, xmax = self.hs / (2 * self.f), self.ws / (4 * self.f)
        hz = self.moon_geometry(t)[3]
        x = lerp(-0.95, 0.9, span(t, *FIN_DRIFT)) * xmax
        y = hz - self._fin_layout()[0] * (hz + ymax) + 0.003 * math.sin(1.1 * t + 0.4)
        return x, y

    def _fin_layout(self):
        """(how far down the lake the fin's waterline is, 0 horizon .. 1 bottom; its
        height in rows).  It swims below the title, which can reach into the water,
        and leaves room under its waterline for its reflection."""
        big, top, hz_row, _, _ = self.ending_layout()
        name_row = top + (6 if big else 1) + 3              # the title block's last line
        free = max(name_row + 2, hz_row + 1)                # the first row clear of it all
        room = self.h - free                                # water rows below that
        rows = max(min(0.15 * self.h, 0.55 * room), 1.5)
        water = max(min(free + rows + 0.6, self.h - 0.25 * rows - 1), hz_row + 0.5)
        lake = max(self.h - hz_row, 1)
        depth = FIN_DEPTH if room <= 2 else min(max((water - hz_row) / lake, 0.05), 0.95)
        return depth, rows

    def lake_fin_size(self):
        """(height above the water, length at the waterline) of the fin, view units."""
        H = max(self._fin_layout()[1], 1.5) * 2 / self.f
        return H, 1.1 * H

    def fin_emerged(self, t):
        """How far the fin has risen out of the water (0..1): up, glide, then under."""
        a, b = FIN_DRIFT
        return smooth(span(t, a, a + FIN_RISE)) * (1 - smooth(span(t, b - FIN_RISE, b)))

    def _fin_mesh(self):
        """A shark's dorsal fin, built once per window (points, normals), height 1:
        airfoil sections from root to tip, its leading edge curving back to a swept
        tip, its trailing edge hollowed (falcate), thick at the root, thin at the tip.
        X points the way it travels, Y up, Z across."""
        cached = getattr(self, "_fin_cache", None)
        if cached is not None:
            return cached
        H = self.lake_fin_size()[0]
        px_tall = H * self.f                                 # sub-sample rows it spans
        nu = int(np.clip(4 * px_tall, 40, 220))
        nt = int(np.clip(3 * px_tall, 36, 160))
        u = np.linspace(-0.25, 1.0, nu)[:, None]            # a little below the waterline too
        uc = np.clip(u, 0, 1)
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False)[None, :]
        chord = 1.08 * (1 - uc) ** 0.8 + 0.035
        sweep = 0.78 * uc ** 1.45                            # the tip rakes back
        x_le = 0.55 - sweep
        x_te = x_le - chord + 0.16 * np.sin(np.pi * uc ** 0.75) * (1 - uc) ** 0.3   # hollowed
        s = (1 - np.cos(th)) / 2                             # 0 leading edge .. 1 trailing edge
        side = np.where(np.sin(th) >= 0, 1.0, -1.0)
        naca = 5 * (0.2969 * np.sqrt(s) - 0.126 * s - 0.3516 * s ** 2 + 0.2843 * s ** 3 - 0.1036 * s ** 4)
        thick = 0.24 * (x_le - x_te) * (1 - 0.5 * uc)
        X = x_le - s * (x_le - x_te)
        Y = np.broadcast_to(u, X.shape)
        Z = side * naca * thick + 0.035 * uc ** 2            # the tip leans a touch
        P = np.stack([X, Y, Z], -1)
        du = np.gradient(P, axis=0)
        dt = (np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)) / 2
        N = np.cross(du, dt)
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
        outward = P - P.mean(axis=1, keepdims=True)          # away from each section's centre
        N *= np.sign(np.sum(N * outward, axis=-1, keepdims=True) + 1e-12)
        self._fin_cache = (P.reshape(-1, 3), N.reshape(-1, 3))
        return self._fin_cache

    def lake_fin(self, t, px, py):
        """The shark's dorsal fin gliding through the lake at view (px, py): a real 3D
        fin, swaying as the shark swims, cut cleanly by the water, backlit by the moon
        (dark grey, its edges rimmed with silver, a wet sheen) over its own dim,
        wavering reflection.  Returns (rgb at sub-sample resolution, fin pixels,
        reflection pixels)."""
        img = np.zeros((self.hs, self.ws, 3), F32)
        empty = np.zeros((self.hs, self.ws), bool)
        H = self.lake_fin_size()[0]
        up = self.fin_emerged(t)
        if up <= 1e-3:
            return img, empty, empty.copy()
        P, N = self._fin_mesh()
        # The shark swims: its fin yaws gently with each tail beat and banks a little.
        beat = 2 * math.pi * FIN_BEAT * t
        R = (rot_y(0.2 + 0.13 * math.sin(beat)).astype(np.float64)
             @ rot_x(0.045 * math.sin(beat - 1.1)).astype(np.float64))
        P, N = P * H @ R.T, N @ R.T
        P = P + np.array([0.0, (up - 1) * 1.15 * H, 0.0])  # rising out of / sinking into the lake
        dry = P[:, 1] >= 0                                  # the water cuts it
        if not dry.any():
            return img, empty, empty.copy()
        el = math.radians(FIN_VIEW_EL)
        ce, se = math.cos(el), math.sin(el)
        V = np.array([0.0, se, -ce])
        mx, my, _, hz = self.moon_geometry(t)
        L = normalize(np.array([(mx - px) * 0.8, max(my - hz, 0.2) * 0.8, 1.0]))   # behind, above
        sky = normalize(np.array([0.5, 0.75, -0.55]))      # the moonlit sky, ahead and above

        def project(Q):
            sx = px + Q[:, 0]
            sy = py + Q[:, 1] * ce + Q[:, 2] * se
            col = np.round(self.ws / 2 + 2 * self.f * sx - 0.5).astype(int)
            row = np.round(self.hs / 2 - self.f * sy - 0.5).astype(int)
            return row, col, Q[:, 2] * ce - Q[:, 1] * se

        def splat(row, col, depth, rgb):
            ok = (row >= 0) & (row < self.hs) & (col >= 0) & (col < self.ws)
            mask = np.zeros(self.hs * self.ws, bool)
            out = np.zeros((self.hs * self.ws, 3), F32)
            if not ok.any():                                       # all of it off-screen
                return out.reshape(self.hs, self.ws, 3), mask.reshape(self.hs, self.ws)
            row, col, depth, rgb = row[ok], col[ok], depth[ok], rgb[ok]
            pix = row * self.ws + col
            order = np.lexsort((depth, pix))                       # nearest first per pixel
            pix, rgb = pix[order], rgb[order]
            first = np.r_[True, pix[1:] != pix[:-1]]
            mask[pix[first]] = True
            out[pix[first]] = rgb[first]
            return out.reshape(self.hs, self.ws, 3), mask.reshape(self.hs, self.ws)

        P, N = P[dry], N[dry]
        # Lit softly by the sky ahead of it, so the rounded leading edge is brighter than
        # the trailing one, a little by the bright water below, and from behind by the
        # moon: a silver rim on its edges and a wet glint where it tilts toward the light.
        n = N * np.sign(N @ V + 1e-9)[:, None]                       # the side we see
        fill = np.clip(n @ sky, 0, 1)
        bounce = np.clip(-n[:, 1], 0, 1)
        rim = (1 - np.abs(N @ V)) ** 2.4
        spec = np.clip(n @ normalize(L + V), 0, 1) ** 30
        height = np.clip(P[:, 1] / H, 0, 1)
        alb = SKIN_DORSAL.astype(np.float64)
        rgb = (alb * ((0.1 + 1.7 * fill ** 1.8 + 0.35 * bounce) * (0.8 + 0.3 * height))[:, None]
               + MOON_SILVER * (1.25 * rim)[:, None]
               + MOON_SILVER * (0.9 * spec)[:, None]).astype(F32)
        # Where it meets the water it is lost in foam (drawn by fin_wake), not skin.
        clear = P[:, 1] >= 0.15 * H
        row, col, depth = project(P)
        fimg, fmask = splat(row[clear], col[clear], depth[clear], rgb[clear])
        # Its reflection: mirrored in the water line, dimmer, broken up by the ripples.
        Q = P * np.array([1.0, -1.0, 1.0])
        rrow, rcol, rdepth = project(Q)
        rcol = rcol + np.round(1.4 * np.sin(0.9 * rrow + 2.6 * t)).astype(int)
        rimg, rmask = splat(rrow, rcol, rdepth, rgb * F32(0.32))
        rmask &= ~fmask
        img = np.where(fmask[..., None], fimg, np.where(rmask[..., None], rimg, img))
        return img, fmask, rmask

    def fin_shadow(self, t):
        """The shark's body under the surface (hs, ws, 0..1): a long dark shape from
        just ahead of the dorsal fin back to the tail, blotting out the moonlight."""
        out = np.zeros((self.hs, self.ws), F32)
        fp = self.fin_position(t)
        up = self.fin_emerged(t)
        if fp is None or up <= 1e-3:
            return out
        px, py = fp
        H, Lf = self.lake_fin_size()
        x = (self.X + 0.5 - self.ws / 2) / (2 * self.f)
        y = -(self.Y + 0.5 - self.hs / 2) / self.f
        nose, tail = px + 0.9 * Lf, px - FIN_BODY * Lf
        s = np.clip((nose - x) / (nose - tail), 0, 1)           # 0 at the nose .. 1 at the tail
        girth = 0.3 * H * np.sqrt(np.clip(s, 0, 1)) * (1 - s) ** 0.6 * 2.4 + 1e-6
        body = (x <= nose) & (x >= tail)
        d = np.abs(y - (py - 0.3 * H)) / girth
        out = body * np.clip(1 - d, 0, 1) ** 0.8 * up
        return out.astype(F32)

    def fin_wake(self, t):
        """Moonlight caught by the fin's wake (hs, ws, 0..1): a V of diverging ripples
        spreading behind it at the Kelvin angle, little crests riding along each arm,
        and a bright curl of foam where the fin cuts the water."""
        out = np.zeros((self.hs, self.ws), F32)
        fp = self.fin_position(t)
        up = self.fin_emerged(t)
        if fp is None or up <= 1e-3:
            return out
        px, py = fp
        _, Lf = self.lake_fin_size()
        hz = self.moon_geometry(t)[3]
        se = math.sin(math.radians(FIN_VIEW_EL))
        x = (self.X + 0.5 - self.ws / 2) / (2 * self.f)
        y = -(self.Y + 0.5 - self.hs / 2) / self.f
        along = (px + 0.3 * Lf) - x                       # distance behind the fin's nose
        across = (y - py) / se                            # depth on the water, toward / away from us
        speed = 1.85 * (self.ws / (4 * self.f)) / (FIN_DRIFT[1] - FIN_DRIFT[0])
        travelled = max(t - FIN_DRIFT[0], 0.0) * speed
        on = (along > 0) & (along < travelled) & (y < hz)
        a = np.maximum(along, 0)
        width = 0.05 * Lf + 0.07 * a
        arm = np.exp(-((np.abs(across) - 0.36 * a) / width) ** 2)
        crests = 0.55 + 0.45 * np.sin(2 * np.pi * a / (0.45 * Lf) - 5.0 * t) ** 2
        inner = (np.abs(across) < 0.36 * a) * 0.35 * np.cos(2 * np.pi * a / (0.6 * Lf) - 4.0 * t) ** 8
        fade = np.exp(-a / (3.2 * Lf)) * np.clip(a / (0.25 * Lf), 0, 1)
        wake = (arm * crests + inner) * fade
        foam = np.exp(-(((x - px) / (0.6 * Lf)) ** 2 + (across / (0.12 * Lf)) ** 2))
        foam *= 0.75 + 0.25 * np.sin(23 * x / max(Lf, 1e-3) + 7 * t)
        out = (on * wake * 0.8 + foam * (y < py + 0.02 * Lf) * 0.9) * up
        return np.clip(out, 0, 1).astype(F32)

    def moon_scene(self, t, k):
        """Through the lily's throat and out: one star ahead grows into a real moon, a
        day or two from full, as the lake rises out of the mist; the camera drifts down so the lake and the moon's
        rippling reflection fill more of the frame, a shark's fin gliding across it.
        Then the moon slowly shrinks and rushes in to a white point while the navy
        drains from sky and water.

        Returns (image at sub-sample resolution, lake cells, open-sky cells, background
        colour per cell, star brightness per cell, fin cells)."""
        ymax = self.hs / (2 * self.f)
        mx, my, R, hz = self.moon_geometry(t)
        c = self.collapse_phase(t)
        whiten = smooth(span(c, 0.1, 0.8))                  # the face burns to white
        env = 1 - smooth(span(c, 0.3, 0.92))                # sky, water and stars go dark
        sat = 1 - smooth(span(c, 0.0, 0.55))                # ...after the blue drains out
        flare = 1 + 0.3 * math.exp(-((t - MOON_BORN[0] - 1.2) / 0.6) ** 2)   # as it comes close
        star = smooth(span(t, MOON_BORN[0] - 0.4, MOON_BORN[0] + 0.5))       # the star is bright at once
        gone = t >= COLLAPSE[1]
        mk = 0.0 if gone else max(k, star) * flare * (1 + 1.4 * span(c, 0.55, 1.0))
        lk = k * env

        def tone(col):                                       # drain the colour toward grey
            col = np.asarray(col, F32)
            g = col.mean(axis=-1, keepdims=True)
            return g + (col - g) * F32(sat)

        x = (self.X + 0.5 - self.ws / 2) / (2 * self.f)
        y = -(self.Y + 0.5 - self.hs / 2) / self.f
        img = np.zeros((self.hs, self.ws, 3), F32)
        sky_px = y >= hz
        if mk > 0:
            # The moon: lit from one side, its seas and craters, crisp at the limb.
            Rd = max(R, 1.2 / self.f)                         # it never shrinks below a point
            u, v = (x - mx) / Rd, (y - my) / Rd
            d = np.hypot(u, v)
            edge = np.clip((1 - d) * Rd * self.f + 0.5, 0, 1)
            near = d < 1.05
            face = np.zeros_like(d)
            if near.any():                                     # shade only the moon's box
                rr, cc = np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))
                box = np.s_[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
                face[box] = moon_shading(u[box], v[box], Rd * self.f, t)
            face = lerp(face, 1.15, whiten) * edge * sky_px
            col = lerp(tone(MOON_TINT), C(255, 255, 255), whiten)
            halo = (0.45 * np.exp(-np.maximum(d - 1, 0) * Rd / 0.03) * (1 - span(c, 0.55, 0.95))
                    + 0.16 * np.exp(-np.maximum(d - 1, 0) * Rd / 0.12) * env) * (d > 1) * sky_px
            img += face[..., None] * col * F32(0.74 * mk) + halo[..., None] * tone(MOON_HALO) * F32(mk)
        # The lake: a rippled mirror of the moon, and a glittering path of light toward us.
        lake = ~sky_px
        if lk > 0.01:
            q = np.clip((hz - y) / max(hz + ymax, 1e-3), 0, 1)
            rx = 0.012 * np.sin(y * self.f * 0.9 + 2.1 * t) + 0.008 * np.sin(y * self.f * 0.37 - 1.3 * t + 3 * x)
            ux = (x + rx - mx) / max(R, 1e-3)
            dr = np.hypot(ux, (2 * hz - y - my) / max(R, 1e-3))
            bands = (0.5 + 0.5 * np.sin(y * self.f * 1.6 + 3.0 * t)) ** 2
            mirror = (dr < 1) * bands * 0.38 * np.clip(0.75 - 0.6 * ux, 0.1, 1)   # its dark side too
            wp = R * (0.55 + 1.5 * q) + 1e-3
            path = np.exp(-((x - mx) / wp) ** 2)
            frame_no = math.floor(t * 8)
            spark = hash2(self.Y * 1.0, np.floor(self.X / 3) + frame_no * 7.3) > (0.9 - 0.1 * path)
            glints = path * (0.25 + 0.75 * spark) * (0.35 + 0.65 * spark)
            img += (lake * (mirror + 0.55 * glints * path))[..., None] * tone(MOON_SILVER) * F32(lk)
        # The shark's dorsal fin glides through the moon's path, its wake catching
        # the light behind it.
        fin_px = np.zeros((self.hs, self.ws), bool)
        fp = self.fin_position(t)
        if fp is not None and lk > 0.01:
            img *= (1 - 0.65 * lake * self.fin_shadow(t))[..., None]
            wake = self.fin_wake(t)
            img += (lake * wake)[..., None] * tone(MOON_SILVER) * F32(0.6 * lk)
            fimg, inside, refl = self.lake_fin(t, *fp)
            inside &= lake
            refl &= lake
            img = np.where(inside[..., None], tone(fimg) * F32(lk), img)
            img = np.where(refl[..., None], np.maximum(img, tone(fimg) * F32(lk)), img)
            fin_px = inside

        # Cells: where the lake is, and where the open sky is (away from the moon).
        yc = -((np.arange(self.h, dtype=F32) * 2 + 1) - self.hs / 2) / self.f
        xc = ((np.arange(self.w, dtype=F32) * 2 + 1) - self.ws / 2) / (2 * self.f)
        lake_c = np.broadcast_to((yc < hz)[:, None], (self.h, self.w)) & (lk > 0.05)
        dc = np.hypot((xc[None, :] - mx) / max(R, 1e-3), (yc[:, None] - my) / max(R, 1e-3))
        open_sky = ~lake_c & (dc > 1.12) & (lk > 0.05)
        fin_c = fin_px.reshape(self.h, 2, self.w, 2).any(axis=(1, 3))
        # Background: a navy gradient deepening toward the horizon, the lake darker below.
        # Sky and water meet softly, under a band of low mist that is thick as the lake
        # first rises and thins to a haze once we have settled.
        s_up = np.clip((yc - hz) / max(ymax - hz, 1e-3), 0, 1) ** 0.7
        qc = np.clip((hz - yc) / max(hz + ymax, 1e-3), 0, 1)
        band = 0.07 * ymax
        w_sky = np.clip((yc - hz) / (8 * band) + 0.5, 0, 1)[:, None]
        w_sky = w_sky * w_sky * (3 - 2 * w_sky)
        bg_row = (w_sky * (NIGHT_LOW + (NIGHT_TOP - NIGHT_LOW) * s_up[:, None])
                  + (1 - w_sky) * (LAKE_TOP + (LAKE_LOW - LAKE_TOP) * qc[:, None]))
        thick = 0.45 + 0.55 * (1 - smooth(span(t, HORIZON_UP[1] - 0.5, DRIFT[1])))
        bg_row = bg_row + MIST * (thick * np.exp(-((yc - hz) / (4.0 * band)) ** 2))[:, None]
        bg_row = tone(bg_row) * F32(k * env)
        bg = np.broadcast_to(np.floor(bg_row / 3 + 0.5)[:, None, :] * 3, (self.h, self.w, 3))
        # Sparse stars, one crisp character each, twinkling gently, never over the moon.
        gy, gx = np.indices((self.h // 2 + 1, self.w // 2 + 1), dtype=F32)
        hs_ = hash2(gx, gy + 17.0)
        oy = (hash2(gx + 3.3, gy) > 0.5).astype(int)
        ox = (hash2(gx, gy + 7.7) > 0.5).astype(int)
        tw = (0.55 + 0.45 * np.sin(2.0 * t + hs_ * 80)) * np.where(hs_ > 0.985, 1.5, 1.0)
        star_b = np.zeros((self.h, self.w), F32)
        rows = np.clip(gy.astype(int) * 2 + oy, 0, self.h - 1)
        cols = np.clip(gx.astype(int) * 2 + ox, 0, self.w - 1)
        on = hs_ > 0.93
        star_b[rows[on], cols[on]] = tw[on]
        star_b *= open_sky & (dc > 1.3)
        return img, lake_c, open_sky, bg.astype(F32), star_b * F32(lk), fin_c

    def spark_at(self, t):
        """The white point of light: where it is (sub-sample Y, X) and a short comet tail
        of (Y, X, brightness) behind it - or None.  It streaks from where the moon died
        to the shark's tail tip, then glows there as the light runs up the shark."""
        def tip_px(tt):
            cam, look, *_ = self.camera(tt)
            right, up, fwd = self.basis(cam, look)
            d = self.tail_tips(tt)[0] - cam
            z = max(float(d @ fwd), 0.05)
            return self.hs / 2 - self.f * float(d @ up) / z, self.ws / 2 + 2 * self.f * float(d @ right) / z
        if t >= FLING[0]:
            mx, my, _, _ = self.moon_geometry(FLING[0] - 1e-3)
            y0, x0 = self.hs / 2 - my * self.f - 0.5, self.ws / 2 + 2 * self.f * mx - 0.5
            y1, x1 = tip_px(0.0)
            pts = []
            for kk in range(14):
                sk = span(t - kk * 0.03, *FLING)
                e = sk * sk * (3 - 2 * sk)
                bow = 0.18 * math.sin(math.pi * e) * math.hypot(x1 - x0, 2 * (y1 - y0))
                py = y0 + (y1 - y0) * e - bow * 0.5
                px = x0 + (x1 - x0) * e
                pts.append((py, px, (1 - kk / 14) ** 1.6 * (1.0 if kk == 0 else 0.8)))
            return pts
        if t < OPENING + 0.6:
            y, x = tip_px(t)
            b = 1 - 0.75 * smooth(span(t, REVEAL[0] + 0.4, OPENING + 0.6))
            return [(y, x, b)]
        return None

    def draw_spark(self, f, pts):
        """Draw the white point and its comet tail straight onto the cells, the same way
        whatever scene is behind it, so the loop's last frame and its first match."""
        Yc = (np.arange(self.h, dtype=F32) * 2 + 1)[:, None]
        Xc = (np.arange(self.w, dtype=F32) * 2 + 1)[None, :]
        I = np.zeros((self.h, self.w), F32)
        for py, px, b in pts:
            r2 = (Yc - py) ** 2 + ((Xc - px) / 2) ** 2
            I = np.maximum(I, b * (np.exp(-r2 / 1.4) + 0.22 * np.exp(-r2 / 7.0)))   # the tail never piles up
        on = I > 0.07
        if not on.any():
            return
        k = np.clip((I * (len(DOT_RAMP) - 1)).astype(int), 1, len(DOT_RAMP) - 1)
        f.ch = np.where(on, DOT_RAMP[k], f.ch)
        f.fg = np.where(on[..., None], np.maximum(f.fg, (255 * np.minimum(I * 1.25, 1))[..., None] * C(1, 1, 1)), f.fg)

    def render_flower_only(self, open_, dist, t=33.0, galaxy=0.0):
        """Fully lit flower seen from slightly above (used by tests and stills)."""
        target = self.axis_w * F32(0.55 + self.rise(open_))
        cam = target + normalize(np.array([0, 0.6, 1], F32)) * F32(dist)
        basis = self.basis(cam, target)
        res = self.opaque(t, open_, open_, cam, basis, dist, 1.0, 1.0, galaxy, story=False)
        if res is None:
            return Frame(self.h, self.w)
        return self.compose(res[0], res[1], res[1])

    # ----- overlays -------------------------------------------------------------
    def text(self, f, r, c, s, color):
        if not (0 <= r < self.h):
            return
        for i, chr_ in enumerate(s):
            if 0 <= c + i < self.w and chr_ != " ":
                f.ch[r, c + i] = chr_
                f.fg[r, c + i] = color

    def title(self, f, t):
        """BLOOM, the subtitle and the signature rise out of the moon's reflection:
        wavering and dim while under the water, crisp and still once in the sky; they
        leave again as the moon begins to collapse."""
        if not TITLE_RISE[0] <= t < COLLAPSE[0] + 1.3:
            return
        big, top, hz_row, _, _ = self.ending_layout()
        rows = ["".join(LOGO[c][i] for c in "BLOOM") for i in range(6)] if big else ["B L O O M"]
        lw = max(len(r) for r in rows)
        sign = f"{SIGNATURE}  ·  {YEAR}"
        rise = ease_out_cubic(span(t, *TITLE_RISE))
        alpha = smooth(span(t, TITLE_RISE[0], TITLE_RISE[0] + 0.9)) * (1 - smooth(span(t, COLLAPSE[0], COLLAPSE[0] + 1.2)))
        block = len(rows) + 4
        lift = int(round((1 - rise) * (block + 2)))                 # rows still to rise
        sweep = (t - TITLE_RISE[1] + 0.3) / 1.1                      # a shine runs across once settled
        sub_y, rule_y, name_y = top + len(rows) + 1, top + len(rows) + 2, top + len(rows) + 3
        lines = [(top + i, (self.w - lw) // 2, r, "logo") for i, r in enumerate(rows)]
        lines += [(sub_y, (self.w - len(SUBTITLE)) // 2, SUBTITLE, "sub")]
        rule = "─" * 12 + "  ◇  " + "─" * 12
        lines += [(rule_y, (self.w - len(rule)) // 2, rule, "rule"), (name_y, (self.w - len(sign)) // 2, sign, "name")]
        k_blue = SUBTITLE.index("b l u e")
        for row, col0, text, kind in lines:
            r = row + lift
            if not 0 <= r < self.h:
                continue
            under = r >= hz_row
            wave = (1.6 if under else 1.0 - rise) * math.sin(0.9 * r + 3.1 * t)
            shift = int(round(wave))
            if not under and alpha > 0.5:                    # a clean field behind the words
                a0, a1 = max(0, col0 + shift - 1), min(self.w, col0 + shift + len(text) + 1)
                f.ch[r, a0:a1] = " "
                f.fg[r, a0:a1] = 0
            for i, ch in enumerate(text):
                c = col0 + i + shift
                if ch == " " or not 0 <= c < self.w:
                    continue
                u = i / max(1, len(text) - 1)
                if kind == "logo":
                    col = lerp(C(232, 238, 248), C(150, 166, 198), u) if (ch == "█" or not big) else C(44, 58, 96)
                    col = col * (1 + 0.35 * math.exp(-((u - sweep) / 0.08) ** 2))
                elif kind == "sub":
                    col = C(96, 140, 240) if k_blue <= i < k_blue + 7 else C(150, 165, 198)
                elif kind == "rule":
                    col = C(96, 112, 150)
                else:
                    col = C(222, 230, 244)
                if under:                                    # seen through the water
                    col = col * C(0.32, 0.4, 0.62)
                f.ch[r, c] = ch
                f.fg[r, c] = np.minimum(col, 255) * alpha

    # ----- frame entry point -------------------------------------------------------
    def story_time(self, t):
        """Story time for real time t (seconds into the 40 s loop)."""
        t = float(t)
        if not math.isfinite(t):
            t = 0.0
        return float(min(max(self._warp(t % LOOP), 0.0), CYCLE - 1e-9))

    def render_at(self, t, q=1.0):
        """The frame at real time t (0..LOOP)."""
        return self.render(self.story_time(t), q)

    def lay_grain(self, f, t):
        """Lay the GRAIN runs into the frame over glyphs of dense texture only,
        keeping their colours; where there is no room, skip.  A run stays put
        through its moment while its spot is still dense texture: one that
        jumped about would catch the eye."""
        spots = self.__dict__.setdefault("_grain_spots", {})
        for k, (a, b, word, where) in enumerate(GRAIN):
            if not a <= t < b:
                spots.pop(k, None)
                continue
            n = len(word)
            letters = [i for i, c in enumerate(word) if c != " "]

            def fits(y, x):
                return all(f.ch[y, x + i] in GRAIN_ON for i in letters)

            if where == "moon":
                mx, my, R = self.moon_geometry(t)[:3]
                cy, cx = (self.hs / 2 - self.f * my) / 2, (self.ws / 2 + 2 * self.f * mx) / 2
                ry, rx = max(R * self.f / 2, 1e-3), max(R * self.f, 1e-3)     # the disc, in cells

                def ok(y, x):
                    on = ((x + n / 2 - cx) / rx) ** 2 + ((y + 0.5 - cy) / ry) ** 2 < 0.5
                    return on and fits(y, x)
            else:
                cy, cx = where[0] * self.h, where[1] * self.w
                ok = fits
            spot = spots.get(k)
            if spot is None or not ok(*spot):
                ys = sorted(range(self.h), key=lambda y: abs(y + 0.5 - cy))[:max(1, self.h // 4)]
                xs = sorted(range(self.w - n + 1), key=lambda x: abs(x + n / 2 - cx))[:max(1, self.w // 3)]
                spot = next(((y, x) for y in ys for x in xs if ok(y, x)), None)
                spots[k] = spot
            if spot is not None:
                y, x = spot
                for i in letters:
                    f.ch[y, x + i] = word[i]

    def render(self, t, q=1.0):
        """The frame at time t.  q < 1 samples the geometry more sparsely (faster);
        the player lowers it only when frames would otherwise arrive late."""
        self.q = float(np.clip(q, 0.3, 1.0))
        t = float(t) % CYCLE
        cam, look, dist, key, rim = self.camera(t)
        basis = self.basis(cam, look)
        open_ = ease_in_out(span(t, *OPEN))
        stam = smooth(span(t, *STAMENS))
        gal = smooth(span(t, *GALAXY_IN)) * (1 - smooth(span(t, *SKY)))
        sky = self.sky_amount(t)
        shark = self.shark_part(t, cam, basis)
        op = None
        if sky < 0.995 and t < TUNNEL[1]:              # once through it, the flower is gone
            op = self.opaque(t, open_, stam, cam, basis, dist, key, rim, gal, shark=shark)
        spark = self.spark_at(t)                       # the white point of light, if any
        warp = WARP[0] < t < WARP[1]
        if op is None and sky <= 1e-3 and not warp:
            f = Frame(self.h, self.w)
        else:
            if op is None:
                op = (np.zeros((self.hs, self.ws, 3), F32), np.zeros((self.hs, self.ws), bool))
            buf, mask = op
            hole = self.tunnel(t)
            deep = smooth(span(t, TUNNEL[0] - 0.6, TUNNEL[0] + 2.2))
            if deep > 0:                                 # the deeper we sink, the darker the throat
                buf = np.minimum(buf, F32(222)) * F32(1 - 0.8 * deep)   # cap first: headroom would hide it
            if hole is not None:                         # the throat opens around us,
                ring = 4 * hole * (1 - hole) * mask      # ...light spilling round its edge
                buf = buf * hole[..., None] + (ring * 0.18)[..., None] * SILVER
                mask = mask & (hole > 0.35)
            surface = mask
            scene = None
            if sky > 1e-3 or t >= MOON_BORN[0] - 0.4:    # out into the night, a star ahead
                scene = self.moon_scene(t, sky)
                buf = buf * F32(1 - sky) + scene[0]
                mask = mask | (scene[0].max(axis=2) > 2)
                surface = mask
            f = self.compose(buf, mask, surface, RAMP_SKY if sky > 0.3 else RAMP_SURFACE)
            if scene is not None:
                into = smooth(span(sky, 0.15, 0.6))       # the night's look settles in gradually
                _, lake, open_sky, bg, star_b, fin = scene
                lake = lake & ~fin
                lum = np.clip(f.fg.mean(axis=2) / 255.0, 0, 1)
                lit = f.ch != " "
                li = np.clip((lum * 2.2 * (len(LAKE_RAMP) - 1) + 0.6).astype(int), 1, len(LAKE_RAMP) - 1)
                li = np.where(lum < 0.05, 0, li)                     # dark water stays bare navy
                dim = F32(1 - 0.28 * into)                           # a reflection is dimmer than the moon
                f.fg = np.where(lake[..., None], f.fg * dim, f.fg)
                f.ch = np.where(lake & lit, LAKE_RAMP[li], f.ch)
                si = np.clip((lum * 1.8 * (len(STAR_RAMP) - 1) + 0.5).astype(int), 0, len(STAR_RAMP) - 1)
                f.ch = np.where(open_sky & lit, STAR_RAMP[si], f.ch)
                face = ~lake & ~open_sky & ~fin & lit          # the moon and its glow
                # The fin is solid: dense glyphs even in shadow, densest where the
                # moonlight catches it; its colour carries the shading.
                pg = np.clip(0.4 + 0.75 * lum, 0, 1)
                pk = np.clip((pg * (len(RAMP_SURFACE) - 1) + 0.5).astype(int), 1, len(RAMP_SURFACE) - 1)
                f.ch = np.where(fin & lit, RAMP_SURFACE[pk], f.ch)
                f.fg = np.where(fin[..., None], np.maximum(f.fg, 24), f.fg)
                mi = np.clip((lum * (len(MOON_RAMP) - 1) * 1.05 + 0.5).astype(int), 0, len(MOON_RAMP) - 1)
                f.ch = np.where(face, MOON_RAMP[mi], f.ch)
                star = star_b > 0.05
                f.ch = np.where(star, np.where(star_b < 0.5, "·", np.where(star_b < 0.85, "+", "*")), f.ch)
                f.fg = np.where(star[..., None], STAR_COL * np.minimum(star_b, 1.15)[..., None] * F32(0.55), f.fg)
                f.fg[f.ch == " "] = 0
                f.bg = np.maximum(f.bg * F32(1 - smooth(clamp01(sky * 2))), bg)
            if warp:
                seen = 1 - hole.reshape(self.h, 2, self.w, 2).max(axis=(1, 3))   # TUNNEL opens before WARP
                f.bg = np.maximum(f.bg, self.throat_glow(t) * seen[..., None])
                self.draw_streaks(f, t, seen)
            if sky > 0.02:
                # Coarser colour steps keep runs long, so the terminal is never flooded.
                step = F32(4 + 6 * sky)
                f.fg = np.floor(f.fg / step + 0.5) * step
        water = self.water(t)
        f.bg = np.maximum(f.bg, water)
        stage = smooth(span(t, OPEN[0] - 0.6, OPEN[1] + 0.5)) * (1 - smooth(span(t, DIVE[0], DIVE[0] + 2.0)))
        if stage > 0.01:
            blank = f.ch == " "
            near = box_blur(box_blur((~blank).astype(F32), 5, 2), 5, 2)
            glow = STAGE_HALO * (0.42 * stage * np.clip(near * 1.6, 0, 1) ** 0.8)[..., None]
            f.bg = np.where(blank[..., None], np.maximum(f.bg, water + glow), f.bg)
        if spark:
            self.draw_spark(f, spark)
        self.lay_grain(f, t)
        self.title(f, t)
        np.clip(f.fg, 0, 255, out=f.fg)
        np.clip(f.bg, 0, 255, out=f.bg)
        return f


# --------------------------------------------------------------------------
# Output: ANSI (truecolor or 256) with cell diffing, and HTML export
# --------------------------------------------------------------------------
def _to256(q):
    q6 = np.clip(np.round(q / 255.0 * 5), 0, 5).astype(np.int32)
    return 16 + 36 * q6[..., 0] + 6 * q6[..., 1] + q6[..., 2]


def _rgb_of(key):
    """Truecolor keys back to (..., 3) int channels."""
    return np.stack([(key >> 16) & 255, (key >> 8) & 255, key & 255], axis=-1)


class AnsiEncoder:
    """Turns frames into terminal output, sending only the cells that changed.

    Terminals (especially the ones built into apps) fall behind when flooded, so
    the encoder remembers what is already on screen and the colours the terminal
    is currently set to: it jumps the cursor to each changed stretch and only
    sends a colour code when the colour really changes."""
    GAP = 6     # runs of up to GAP-1 unchanged cells are cheaper to resend than to jump over
    FG_TOL, FG_REL, BG_TOL = 4, 0.06, 2     # colour shifts below these are invisible

    def __init__(self, truecolor=True):
        self.truecolor = truecolor
        self._codes = {}
        self.reset()

    def reset(self):
        """Forget the screen: the next frame is drawn in full."""
        self.prev = None
        self.cur = (None, None)                 # the terminal's current fg / bg
        if len(self._codes) > 50_000:
            self._codes.clear()

    def cells(self, f):
        """(glyphs, glyph-colour keys, background keys) of a frame: small arrays the
        render workers hand back to the player."""
        ch = np.where((f.fg < 4).all(axis=2), " ", f.ch)     # glyphs faded to black are blanks
        fg = (np.clip(f.fg, 0, 255).astype(np.int32) // 4) * 4
        bg = (np.clip(f.bg, 0, 255).astype(np.int32) // 2) * 2
        if self.truecolor:
            fk = (fg[..., 0] << 16) | (fg[..., 1] << 8) | fg[..., 2]
            bk = (bg[..., 0] << 16) | (bg[..., 1] << 8) | bg[..., 2]
        else:
            fk, bk = _to256(fg), _to256(bg)
        return ch, fk.astype(np.int32), bk.astype(np.int32)

    def _sgr(self, key, ground):
        if self.truecolor:
            return f"{ground};2;{(key >> 16) & 255};{(key >> 8) & 255};{key & 255}"
        return f"{ground};5;{key}"

    def _fcode(self, key):
        """Foreground code for a colour key (cached: the same colours recur constantly)."""
        s = self._codes.get(key)
        if s is None:
            s = self._codes[key] = self._sgr(key, 38)
        return s

    def _bcode(self, key):
        s = self._codes.get(~key)
        if s is None:
            s = self._codes[~key] = self._sgr(key, 48)
        return s

    def encode_cells(self, cells):
        """Terminal output that turns the screen as last drawn into these cells."""
        ch, fk, bk = cells
        prev = self.prev
        if prev is None or prev[0].shape != ch.shape:
            changed = np.ones(ch.shape, bool)
        else:
            pch, pfk, pbk = prev
            if self.truecolor:
                # A shift too small to see is not worth sending: the cell keeps the
                # colour already on screen (compared with that, so drift can't add up).
                was = _rgb_of(pfk)
                tol = np.maximum(self.FG_TOL, self.FG_REL * was.max(axis=-1))
                f_moved = np.abs(_rgb_of(fk) - was).max(axis=-1) > tol
                b_moved = np.abs(_rgb_of(bk) - _rgb_of(pbk)).max(axis=-1) > self.BG_TOL
            else:
                f_moved, b_moved = fk != pfk, bk != pbk
            # A blank's glyph colour is invisible, so only a glyph's colour counts.
            changed = (ch != pch) | b_moved | (f_moved & (ch != " "))
            fk, bk = np.where(changed, fk, pfk), np.where(changed, bk, pbk)
        self.prev = (ch, fk, bk)                    # what the screen shows after this
        out = []
        cf, cb = self.cur
        fcode, bcode = self._fcode, self._bcode
        for y in np.flatnonzero(changed.any(axis=1)).tolist():
            xs = np.flatnonzero(changed[y])
            cut = np.flatnonzero(np.diff(xs) > self.GAP)
            starts = xs[np.r_[0, cut + 1]].tolist()
            ends = (xs[np.r_[cut, len(xs) - 1]] + 1).tolist()
            crow, frow, brow = ch[y].tolist(), fk[y].tolist(), bk[y].tolist()
            for a, b in zip(starts, ends):
                out.append(f"\x1b[{y + 1};{a + 1}H")
                for x in range(a, b):
                    c, fx, bx = crow[x], frow[x], brow[x]
                    if c != " " and fx != cf:
                        cf = fx
                        if bx != cb:
                            cb = bx
                            out.append(f"\x1b[{fcode(fx)};{bcode(bx)}m")
                        else:
                            out.append(f"\x1b[{fcode(fx)}m")
                    elif bx != cb:
                        cb = bx
                        out.append(f"\x1b[{bcode(bx)}m")
                    out.append(c)
        self.cur = (cf, cb)
        return "".join(out)

    def encode(self, f):
        return self.encode_cells(self.cells(f))


def _span(key, run):
    (fr, fg_, fb), (br, bg_, bb) = key
    return (f'<span style="color:rgb({fr},{fg_},{fb});background:rgb({br},{bg_},{bb})">'
            f"{html.escape(''.join(run))}</span>")


def frame_to_html(f):
    fg = np.clip(f.fg, 0, 255).astype(int)
    bg = np.clip(f.bg, 0, 255).astype(int)
    lines = []
    for r in range(f.ch.shape[0]):
        parts, run, key = [], [], None
        for c in range(f.ch.shape[1]):
            k = (tuple(fg[r, c].tolist()), tuple(bg[r, c].tolist()))
            if k != key and run:
                parts.append(_span(key, run))
                run = []
            key = k
            run.append(f.ch[r, c])
        if run:
            parts.append(_span(key, run))
        lines.append("".join(parts))
    return "\n".join(lines)


def export_html(path, times, w, h):
    r = Renderer(w, h)
    blocks = [f"<figure><pre>{frame_to_html(r.render(t))}</pre>"
              f"<figcaption>t = {t:.1f}s</figcaption></figure>" for t in times]
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>Bloom frames</title>
<style>body{{background:#000;color:#8aa0d0;font-family:system-ui;margin:24px}}
pre{{font-family:'Cascadia Mono',Consolas,monospace;font-size:11px;line-height:1.18;margin:0;
display:inline-block;background:#000}}figure{{margin:0 0 28px}}figcaption{{font-size:12px;opacity:.7;margin-top:4px}}</style>
</head><body><h1 style="font-weight:300;letter-spacing:.3em">BLOOM</h1>{''.join(blocks)}</body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)


# --------------------------------------------------------------------------
# Terminal runtime
# --------------------------------------------------------------------------
def enable_vt():
    """Turn on ANSI escape processing for the Windows console."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, mode.value | 0x0004 | 0x0001)
    except Exception:
        pass


def terminal_size():
    try:   # ask the console directly so stale COLUMNS/LINES can't freeze the size
        return tuple(os.get_terminal_size(sys.__stdout__.fileno()))
    except (OSError, AttributeError, ValueError):
        return tuple(shutil.get_terminal_size((120, 40)))


# Every frame depends only on its time, so frames are rendered ahead in
# parallel worker processes and shown in order at a steady pace.
_WORKER_RENDERERS = {}


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl-C is handled by the player


def _render_job(job):
    """(w, h, t, quality, truecolor) -> the frame's cells (glyphs and colour keys)."""
    w, h, t, q, truecolor = job
    r = _WORKER_RENDERERS.get((w, h))
    if r is None:
        _WORKER_RENDERERS.clear()
        r = _WORKER_RENDERERS[(w, h)] = Renderer(w, h)
    return AnsiEncoder(truecolor).cells(r.render_at(t, q))


class QualityController:
    """Keeps playback on time: when too few of the frames queued ahead are ready,
    geometry is sampled a little more sparsely; with headroom it creeps back up.
    Steps are small so the change is never visible as a pop."""
    MIN = 0.45

    def __init__(self, hold=0):
        self.q = 1.0
        self.hold = hold            # frames a change takes to show (the render-ahead queue)
        self.wait = 0

    def update(self, slack):
        """slack: fraction of the queued frames already rendered (0..1)."""
        if self.wait > 0:           # a change is still on its way through the queue
            self.wait -= 1
        elif slack < 0.35:
            self.q -= 0.05
            self.wait = self.hold
        elif slack > 0.6:
            self.q += 0.01
        self.q = round(min(1.0, max(self.MIN, self.q)), 3)
        return self.q


def _start_pool(workers):
    if workers <= 1:
        return None
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")              # one core per worker, no oversubscription
    try:
        return multiprocessing.Pool(workers, initializer=_worker_init)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------
# Web export: the whole loop rendered ahead of time, played back by a browser
# --------------------------------------------------------------------------
# bloom.txt = base64(gzip( b"BLM1", u32 header length, JSON header, frames ).  Each frame
# is 8 byte-planes of w*h cells - glyph index (high byte, low byte), foreground
# R G B and background R G B, colours divided by WEB_QUANT - stored as the
# difference from the previous frame (mod 256), so still areas cost nothing.
WEB_QUANT = 4
WEB_MAGIC = b"BLM1"
WEB_PLAYER = Path(__file__).with_name("bloom_player.html")


def _web_cells(f):
    """A frame as (codepoints (h, w) uint32, fg (h, w, 3) uint8, bg (h, w, 3) uint8)."""
    blank = (f.fg < 4).all(axis=2)                       # faded to black: invisible
    codes = np.where(blank, " ", f.ch).astype("<U1").view(np.uint32).reshape(blank.shape)
    fg = np.clip(f.fg + 0.5, 0, 255).astype(np.uint8)
    fg[blank] = 0
    bg = np.clip(f.bg + 0.5, 0, 255).astype(np.uint8)
    return codes, fg, bg


def pack_web(frames, w, h, fps):
    """Frames from _web_cells -> the compressed film bytes (gzip)."""
    table = np.unique(np.concatenate([c.ravel() for c, _, _ in frames]))
    if len(table) > 65536:
        raise ValueError("too many distinct glyphs")
    q = lambda a: np.minimum((a.astype(np.uint16) + WEB_QUANT // 2) // WEB_QUANT, 255 // WEB_QUANT)
    planes = np.empty((len(frames), 8, h * w), np.uint8)
    for i, (codes, fg, bg) in enumerate(frames):
        idx = np.searchsorted(table, codes.ravel())
        planes[i, 0], planes[i, 1] = idx >> 8, idx & 255
        planes[i, 2:5] = q(fg.reshape(-1, 3)).T
        planes[i, 5:8] = q(bg.reshape(-1, 3)).T
    delta = planes.copy()
    delta[1:] -= planes[:-1]                                 # uint8 arithmetic wraps
    meta = {"w": w, "h": h, "fps": fps, "n": len(frames), "quant": WEB_QUANT,
            "glyphs": "".join(map(chr, table.tolist())), "cycle": LOOP,
            "title": "Bloom", "by": "Siddharth Nandy"}
    head = json.dumps(meta, ensure_ascii=True).encode("ascii")
    return gzip.compress(WEB_MAGIC + struct.pack("<I", len(head)) + head + delta.tobytes(), 9, mtime=0)


def unpack_web(data):
    """Film bytes (gzip, or its base64 text) -> (header, [(codepoints, fg, bg), ...]); mirrors the player."""
    if data[:4] == b"H4sI":                                  # base64 text of the gzip (bloom.txt)
        data = base64.b64decode(data)
    raw = gzip.decompress(data)
    if raw[:4] != WEB_MAGIC:
        raise ValueError("not a Bloom web file")
    (n_head,) = struct.unpack("<I", raw[4:8])
    meta = json.loads(raw[8:8 + n_head])
    w, h, n = meta["w"], meta["h"], meta["n"]
    planes = np.frombuffer(raw, np.uint8, n * 8 * w * h, 8 + n_head).reshape(n, 8, w * h)
    planes = np.cumsum(planes, axis=0, dtype=np.uint8)       # undo the differences
    table = np.array([ord(c) for c in meta["glyphs"]], np.uint32)
    out = []
    for p in planes:
        codes = table[(p[0].astype(np.int64) << 8) | p[1]].reshape(h, w)
        fg = (p[2:5].T * meta["quant"]).astype(np.int32).reshape(h, w, 3)
        bg = (p[5:8].T * meta["quant"]).astype(np.int32).reshape(h, w, 3)
        out.append((codes, fg, bg))
    return meta, out


def _web_job(job):
    w, h, t = job
    r = _WORKER_RENDERERS.get((w, h))
    if r is None:
        _WORKER_RENDERERS.clear()
        r = _WORKER_RENDERERS[(w, h)] = Renderer(w, h)
    return _web_cells(r.render_at(t))


def _render_web_frames(w, h, fps, workers, progress):
    n = int(round(LOOP * fps))
    jobs = [(w, h, i / fps) for i in range(n)]
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 2))
    pool = _start_pool(workers)
    try:
        it = pool.imap(_web_job, jobs, chunksize=4) if pool else map(_web_job, jobs)
        frames = []
        for i, cells in enumerate(it):
            frames.append(cells)
            if progress and (i % 30 == 0 or i == n - 1):
                progress(i + 1, n)
    finally:
        if pool is not None:
            pool.terminate()
    return frames


# Screen shapes (width / height) the web page has a film for: from a phone held upright
# (9:19.5) to an ultrawide monitor (21:9), each about 17% from the next.  The player
# picks the nearest and stretches it to fill the window exactly, so nothing is cropped
# and nothing is stretched by more than about 8%.
WEB_SHAPES = (0.46, 0.54, 0.63, 0.75, 0.88, 1.0, 1.18, 1.39, 1.64, 1.94, 2.33)
WEB_CELLS = 5000                       # characters per frame: the same detail in every film


def web_grids(cells=WEB_CELLS, shapes=WEB_SHAPES):
    """(w, h) in characters for each screen shape; a character cell is twice as tall as wide."""
    grids = []
    for a in shapes:
        h = max(8, round(math.sqrt(cells / (2 * a))))
        grids.append((max(20, round(2 * a * h)), h))
    return grids


def export_web(out_dir, films=None, fps=30, workers=0, progress=None):
    """Render the whole loop at fps once per film size (default: web_grids()) into
    out_dir/bloom-WxH.txt, list them in out_dir/films.json, and put the player page
    beside them as out_dir/index.html.  Returns the paths written."""
    out_dir = Path(out_dir)
    if not WEB_PLAYER.exists():
        raise FileNotFoundError(f"{WEB_PLAYER.name} must sit next to bloom.py")
    films = list(dict.fromkeys(tuple(f) for f in (films or web_grids())))   # each size once
    out_dir.mkdir(parents=True, exist_ok=True)
    listing = [{"file": f"bloom-{fw}x{fh}.txt", "w": fw, "h": fh} for fw, fh in films]
    # Saved as base64 text: web hosts serve .txt everywhere, but not arbitrary binary files.
    staged = []                                              # nothing replaces the old files until all are done
    try:
        for f in listing:
            report = (lambda i, n, name=f["file"]: progress(name, i, n)) if progress else None
            data = base64.b64encode(pack_web(_render_web_frames(f["w"], f["h"], fps, workers, report),
                                             f["w"], f["h"], fps))
            tmp = out_dir / (f["file"] + ".tmp")
            staged.append((tmp, out_dir / f["file"]))
            tmp.write_bytes(data)
        tmp = out_dir / "films.json.tmp"
        staged.append((tmp, out_dir / "films.json"))
        tmp.write_text(json.dumps({"films": listing}, indent=1), encoding="utf-8")
        staged.append((out_dir / "index.html.tmp", out_dir / "index.html"))
        shutil.copyfile(WEB_PLAYER, out_dir / "index.html.tmp")
        while staged:                                        # films first, then the list, then the page
            tmp, final = staged[0]
            os.replace(tmp, final)
            staged.pop(0)
    finally:
        for tmp, _ in staged:                                # a failed export leaves no litter behind
            tmp.unlink(missing_ok=True)
    return [out_dir / "index.html", out_dir / "films.json"] + [out_dir / f["file"] for f in listing]


def play(args):
    enable_vt()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out = sys.stdout
    enc = AnsiEncoder(truecolor=not args.c256)
    workers = args.workers if args.workers else max(1, min(12, (os.cpu_count() or 2) - 2))
    pool = _start_pool(workers)
    ahead = max(2 * workers, int(args.fps * 1.5)) if pool else 0     # bank a lead in calm moments
    quality = QualityController(hold=ahead // 6)
    size, renderer = None, None
    dt = 1.0 / args.fps
    pending = deque()
    frame_no = next_n = 0
    buffering = True
    clock0 = time.perf_counter()
    last_full = clock0
    began, late, shown, q_low = clock0, [], 0, 1.0

    def time_of(n):
        return (n * dt * args.speed + args.start) % LOOP

    try:
        out.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[0m\x1b[2J")
        out.flush()
        while True:
            cols, rows = terminal_size()
            if (cols, rows) != size:
                size = (cols, rows)
                enc.reset()
                pending.clear()                          # frames for the old size are useless
                frame_no, buffering = next_n, True
                out.write("\x1b[0m\x1b[2J")
                renderer = None
                if cols >= 20 and rows >= 8 and pool is None:
                    renderer = Renderer(cols, rows)
            if cols < 20 or rows < 8:
                out.write("\x1b[1;1H\x1b[0menlarge the window to see Bloom")
                out.flush()
                time.sleep(0.2)
                continue
            if pool is not None:
                while len(pending) < ahead:
                    job = (cols, rows, time_of(frame_no), quality.q, enc.truecolor)
                    pending.append((frame_no, pool.apply_async(_render_job, (job,))))
                    frame_no += 1
                n, job = pending.popleft()
                cells = job.get()
                if buffering:                            # let a few frames buffer, then (re)start the clock
                    for _, j in list(pending)[:min(len(pending), 3 * workers)]:
                        j.wait()
                    clock0 = time.perf_counter() - n * dt
                    buffered_at, buffering = time.perf_counter(), False
                elif time.perf_counter() - buffered_at > 1.0:   # the buffer fills during the first second
                    quality.update(sum(j.ready() for _, j in pending) / len(pending))
            else:
                n = frame_no
                started = time.perf_counter()
                cells = enc.cells(renderer.render_at(time_of(n), quality.q))
                quality.update(1.0 if time.perf_counter() - started < 0.7 * dt else 0.0)
                frame_no += 1
            next_n = n + 1
            due = clock0 + n * dt
            now = time.perf_counter()
            if due > now:
                time.sleep(due - now)
            elif now - due > 0.25:                       # fell behind: slow down, never stutter
                clock0 = now - n * dt
            if now - due > 0.5 * dt:
                late.append(round(time_of(n), 1))
            shown += 1
            q_low = min(q_low, quality.q)
            if args.seconds and now - began > args.seconds:
                break
            if time.perf_counter() - last_full > 3.0:   # self-heal any glitches
                last_full = time.perf_counter()
                enc.reset()
            s = enc.encode_cells(cells)
            if s:
                out.write("\x1b[?2026h" + s + "\x1b[?2026l")
                out.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if pool is not None:
            pool.terminate()
        if args.stats:
            sys.stderr.write(f"{shown} frames, {len(late)} late {sorted(set(late))[:20]}, lowest quality {q_low:.2f}\n")
        try:
            out.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
            out.flush()
        except OSError:
            pass


def parser():
    p = argparse.ArgumentParser(description="BLOOM - an ASCII nocturne in blue, by Siddharth Nandy.")
    p.add_argument("--fps", type=float, default=30.0,
                   help="frames per second (30 keeps terminals from falling behind)")
    p.add_argument("--workers", type=int, default=0,
                   help="render processes (0 = automatic, 1 = no parallelism)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds within the 50 s loop")
    p.add_argument("--256", dest="c256", action="store_true", help="use 256 colours instead of 24-bit")
    p.add_argument("--export-html", metavar="PATH", help="write still frames to an HTML file and exit")
    p.add_argument("--times", default="2.2,5,7.8,9.5,12,16,20,23,25.5,27",
                   help="comma-separated times for --export-html")
    p.add_argument("--size", default="140x44", help="WxH for --export-html")
    p.add_argument("--export-web", metavar="DIR",
                   help="pre-render the loop into DIR (index.html, films.json, one film per screen shape) and exit")
    p.add_argument("--web-films", default="",
                   help="comma-separated WxH film sizes for --export-web "
                        "(default: one per common screen shape, about 5000 characters each)")
    p.add_argument("--web-fps", type=int, default=30,
                   help="frames stored per second for --export-web (the player blends between them)")
    p.add_argument("--seconds", type=float, default=0, help=argparse.SUPPRESS)   # benchmarking
    p.add_argument("--stats", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not all(math.isfinite(v) for v in (args.fps, args.speed, args.start)) \
            or args.fps <= 0 or args.speed <= 0:
        p.error("--fps and --speed must be finite numbers greater than 0")
    if args.export_html:
        try:
            w, h = (int(v) for v in args.size.lower().split("x"))
            times = [float(x) for x in args.times.split(",")]
        except ValueError:
            p.error("--size must look like 140x44 and --times like 5,10,20")
        if w < 1 or h < 1 or not all(math.isfinite(t) for t in times):
            p.error("--size must be positive and --times finite")
        export_html(args.export_html, times, w, h)
        print(f"wrote {args.export_html}")
        return
    if args.export_web:
        def size_of(text, flag):
            try:
                fw, fh = (int(v) for v in text.lower().split("x"))
            except ValueError:
                p.error(f"{flag} must look like 120x40")
            if not (20 <= fw <= 240 and 8 <= fh <= 120):
                p.error(f"{flag} must be between 20x8 and 240x120")
            return fw, fh

        films = [size_of(x, "--web-films") for x in args.web_films.split(",") if x.strip()] or None
        if not 1 <= args.web_fps <= 60:
            p.error("--web-fps must be between 1 and 60")
        fps = args.web_fps
        def report(name, i, n):
            print(f"\rrendering {name}: frame {i}/{n}", end="\n" if i == n else "", flush=True)

        paths = export_web(args.export_web, films, fps, args.workers, report)
        print("wrote " + ", ".join(f"{p} ({p.stat().st_size / 1e6:.1f} MB)" for p in paths))
        return
    play(args)


if __name__ == "__main__":
    main()
