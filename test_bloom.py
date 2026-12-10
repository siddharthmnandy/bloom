"""Tests for bloom.py — run with:  python -m pytest -q"""
import json
import math
import os
import unicodedata

import numpy as np
import pytest

import bloom

SIZES = [(80, 24), (120, 40), (200, 60)]
# One sample inside every phase of the 40 s story, plus the edges.
TIMES = [0.0, 1.8, 2.7, 4.0, 5.5, 6.5, 7.3, 8.0, 8.8, 9.4, 10.0, 11.0, 12.5,
         14.0, 16.0, 18.0, 20.0, 21.0, 22.5, 24.0, 25.5, 27.0, 28.5, 30.0, 31.5,
         33.0, 35.5, 37.0, 38.1, 38.6, 39.3, 39.99]


def lit_cells(f, thresh=40):
    return int((f.fg.max(axis=2) > thresh).sum())


# --- easing / timeline helpers -------------------------------------------

def test_easing_endpoints_and_monotonic():
    for fn in (bloom.smooth, bloom.ease_in_out, bloom.ease_out_cubic):
        assert fn(0.0) == pytest.approx(0.0)
        assert fn(1.0) == pytest.approx(1.0)
        xs = np.linspace(0, 1, 50)
        ys = [fn(x) for x in xs]
        assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))


def test_easing_clamps_outside_range():
    assert bloom.smooth(-3) == 0.0
    assert bloom.smooth(7) == 1.0
    assert bloom.span(5, 0, 10) == pytest.approx(0.5)
    assert bloom.span(-1, 0, 10) == 0.0
    assert bloom.span(11, 0, 10) == 1.0


def test_story_is_forty_seconds():
    assert bloom.CYCLE == pytest.approx(40.0)


# --- rendering ------------------------------------------------------------

@pytest.mark.parametrize("w,h", SIZES)
def test_every_phase_renders_valid_frame(w, h):
    r = bloom.Renderer(w, h)
    for t in TIMES:
        f = r.render(t)
        assert f.ch.shape == (h, w)
        assert f.fg.shape == (h, w, 3) and f.bg.shape == (h, w, 3)
        for arr in (f.fg, f.bg):
            assert np.isfinite(arr).all(), f"non-finite colour at t={t}"
            assert arr.min() >= 0 and arr.max() <= 255, f"colour out of range at t={t}"


def test_only_single_width_characters_are_used():
    r = bloom.Renderer(140, 44)
    seen = set()
    for t in np.arange(0, bloom.CYCLE, 0.5):
        seen.update(np.unique(r.render(float(t)).ch).tolist())
    assert seen, "nothing rendered"
    for c in seen:
        assert len(c) == 1
        assert unicodedata.east_asian_width(c) not in ("W", "F"), f"wide glyph {c!r}"


def test_title_card_shows_logo_and_signature():
    r = bloom.Renderer(120, 40)
    f = r.render(33.0)
    text = "\n".join("".join(row) for row in f.ch)
    assert "█" in text                      # the BLOOM logo
    assert "Siddharth Nandy" in text        # the signature


def test_loop_is_seamless_on_black_at_both_ends():
    r = bloom.Renderer(120, 40)
    start, end = r.render(0.0), r.render(bloom.CYCLE - 0.01)
    for f in (start, end):
        assert f.fg.mean() < 3, "only the white dot"
        assert f.bg.mean() < 1, "on black"
    assert np.abs(start.bg - end.bg).mean() < 3, "the end hands over to the start without a cut"
    assert r.render(20.5).fg.mean() > start.fg.mean() + 5


# --- act 1: the great white -------------------------------------------------

def test_shark_has_great_white_proportions():
    L = bloom.SHARK_LEN
    s = np.linspace(0, bloom.BODY_END, 400)
    top, bot, wid = bloom.body_section(s)
    depth = (top + bot) / L
    # Measured from a NOAA Fisheries side-view illustration of a great white.
    assert 0.16 < depth.max() < 0.20, "a torpedo, not a stocky whale"
    assert 0.28 < s[depth.argmax()] < 0.42, "deepest about a third of the way back"
    d2 = float(np.interp(0.02, s, depth))
    assert depth[0] == pytest.approx(0) and 0.02 < d2 < 0.045, "a blunt bullet head, not a needle"
    assert float(np.interp(0.36, s, bot)) > float(np.interp(0.36, s, top)), "belly deeper than back"
    (ts1, th1), (ts2, th2) = bloom.TAIL_TIPS
    assert th1 > 0 > th2 and 0.2 < th1 - th2 < 0.3, "crescent tail, about a quarter of the length"
    assert ts1 > ts2 + 0.03, "the upper lobe reaches further back than the lower"


def test_shark_is_not_coloured_like_an_orca():
    lum = lambda c: float(0.3 * c[0] + 0.55 * c[1] + 0.15 * c[2])
    assert 60 < lum(bloom.SKIN_DORSAL) < 95, "charcoal grey back, never orca black"
    assert float(np.ptp(bloom.SKIN_DORSAL)) < 12, "a neutral grey, not tinted"
    assert 90 < lum(bloom.SKIN_BELLY) - lum(bloom.SKIN_DORSAL) < 135, "grey over white, like the reference"
    assert bloom.BELLY_BLEND >= 0.08, "a mottled border instead of a crisp patch"


def test_shark_swims_out_of_the_dark_toward_camera():
    r = bloom.Renderer(120, 40)
    counts = [lit_cells(r.render(t), 20) for t in (4.5, 6.5, 7.8)]
    assert counts[0] < counts[1] < counts[2], counts
    assert counts[2] > 400, "the shark should be large when it passes us"


def test_shark_is_moonlit_and_fills_the_frame():
    f = bloom.Renderer(120, 40).render(7.8)
    lit = f.fg.max(axis=2) > 40
    assert lit.sum() > 700
    assert f.fg[..., 2][lit].mean() > f.fg[..., 0][lit].mean() + 15, "cool, underwater light"


def test_shark_turns_to_look_at_camera_then_passes_close():
    r = bloom.Renderer(120, 40)
    head, fwd = r.shark_head(6.5)
    cam = r.camera(6.5)[0]
    to_cam = (cam - head) / np.linalg.norm(cam - head)
    assert float(fwd @ to_cam) > 0.5, "the shark should swim toward the viewer"
    head, _ = r.shark_head(7.2)
    assert np.linalg.norm(r.camera(7.2)[0] - head) < 5.5, "it should pass close by"


# --- act 2: the two tail tips become the two petals of the bud --------------------

def test_two_tail_tips_become_two_petals():
    r = bloom.Renderer(120, 40)
    te, tl = r.t_exit, r.t_land
    assert 7.0 < te <= bloom.EXIT_LATEST
    t0 = te - bloom.STRETCH
    assert np.allclose(r.blob(t0), r.tail_tips(t0), atol=1e-4), "the stretch starts on the tips"
    assert np.allclose(r.petal_bases(te), r.blob(te), atol=1e-4), "petals fly from where they split"
    assert np.allclose(r.petal_bases(tl), r.seed, atol=1e-4), "and meet where the lily grows"
    cam, look = r.camera(te - 0.2)[:2]
    assert r.on_screen(r.tail_tips(te - 0.2), cam, r.basis(cam, look)).all(), "tips visible until then"
    m = r.flying_petals(te + 0.7)
    assert m is not None and {k + 1 for k in bloom.BUD_PAIR} <= set(np.unique(m.pid).tolist())
    assert r.flying_petals(tl + 0.01) is None, "after landing they are part of the flower"


def test_no_stars_or_lights_come_off_the_shark():
    r = bloom.Renderer(120, 40)
    for name in ("drop_layer", "stardust", "drops"):
        assert not hasattr(r, name), f"{name} should be gone: the petals themselves are the show"


def test_camera_keeps_the_petals_in_view():
    r = bloom.Renderer(120, 40)
    for dt in (0.5, 1.0, 1.4):
        t = r.t_exit + dt
        cam, look = r.camera(t)[:2]
        assert r.on_screen(r.petal_bases(t), cam, r.basis(cam, look)).all(), f"petals lost at +{dt}s"


def test_bud_is_two_petals_then_grows_into_six():
    r = bloom.Renderer(120, 40)
    tl = r.t_land
    g, g_stem, _ = r.growth(tl + 0.05)
    pair = list(bloom.BUD_PAIR)
    others = [k for k in range(6) if k not in pair]
    assert (g[pair] == 1).all() and (g[others] == 0).all() and g_stem < 0.2
    g, _, _ = r.growth(tl + 0.5 * min(3.3, bloom.OPEN[0] - 0.2 - tl))   # halfway through growing
    assert 0 < g[others].max() < 1, "inner tepals emerging from inside the two"
    g, g_stem, g_leaf = r.growth(bloom.OPEN[0])
    assert (g == 1).all() and g_stem == 1 and g_leaf == 1, "fully grown before it opens"
    assert lit_cells(r.render(tl + 1.0), 30) > 60


def test_bud_fills_the_frame_before_it_opens():
    f = bloom.Renderer(120, 40).render(13.5)
    rows = np.flatnonzero((f.fg.max(axis=2) > 30).any(axis=1))
    assert rows.max() - rows.min() > 0.3 * 40


def test_lily_anatomy():
    m = bloom.Renderer(120, 40).build(20.0, 1.0, 1.0, 3.0)
    assert (m.pid == bloom.LEAF_PID).any(), "leaves on the stem"
    lobes = m.pid[(m.pid >= bloom.STIGMA_PID) & (m.pid < bloom.STIGMA_PID + 3)]
    assert len(np.unique(lobes)) == 3, "a three-lobed stigma"
    assert (m.pid == bloom.DEW_PID).any(), "dew beads on the stem"


def test_stem_has_ridges():
    parts = bloom.stem(120.0, 1.0)
    P = parts[0].P
    n_ring = bloom.stem_ring(120.0)
    ring = P[5 * n_ring:6 * n_ring]
    r = np.linalg.norm(ring - ring.mean(axis=0), axis=1)
    assert (r.max() - r.min()) / r.mean() > 0.06, "fluted, ridged stem, not a smooth pipe"


def test_surfaces_have_tone_behind_the_glyphs():
    f = bloom.Renderer(120, 40).render(20.5)
    solid = f.ch != " "
    assert 4 < f.bg[solid].mean() < 14, "a soft wash behind the glyphs, not hard tiles on the black"


# --- act 3: the bloom ----------------------------------------------------------

def test_flower_grows_and_camera_zooms_in():
    r = bloom.Renderer(120, 40)
    counts = [lit_cells(r.render(t)) for t in (12.0, 16.0, 20.5)]
    assert counts[0] < counts[1] < counts[2], counts
    assert counts[2] > 600, "close-up should fill a large part of the frame"


def test_flower_is_blue():
    f = bloom.Renderer(120, 40).render(20.5)
    lit = f.fg.max(axis=2) > 40
    blue = lit & (f.fg[..., 2] > f.fg[..., 0] + 30)
    assert blue.sum() > 0.6 * lit.sum()


def test_moonlight_lives_inside_the_petals():
    r = bloom.Renderer(120, 40)
    plain = r.render_flower_only(open_=1.0, dist=3.0, galaxy=0.0)
    cosmic = r.render_flower_only(open_=1.0, dist=3.0, galaxy=1.0)

    def white(f):
        return int((f.fg.min(axis=2) > 170).sum())

    def glow(f):
        lit = f.fg.max(axis=2) > 40
        return float(f.fg[lit].mean())

    def blue_share(f):
        lit = f.fg.max(axis=2) > 40
        return float((f.fg[..., 2][lit] > f.fg[..., 0][lit]).mean())

    assert white(cosmic) > white(plain) + 5, "stars should shine inside the petals"
    assert glow(cosmic) > glow(plain) + 3, "moonlight should glow through the petals"
    assert blue_share(cosmic) > 0.6, "the glow sits on top; petals stay blue"


def test_environment_is_only_black():
    """Only the flower is lit: away from it there is nothing but black."""
    r = bloom.Renderer(120, 40)
    for t in (14.0, 17.0, 20.5):
        f = r.render(t)
        flower = (f.ch != " ").astype(np.float32)
        near = bloom.box_blur(flower, 10, 5) > 0          # within ~10 cols / 5 rows of the flower
        extra = f.bg - r.water(t)
        assert np.abs(extra[~near]).max(initial=0) < 4, f"environment lit at t={t}"
        assert extra.max() < 60, f"halo too bright at t={t}"
        assert f.fg[~near].max(initial=0) == 0


def test_bud_opens_into_bloom():
    """The flower's silhouette widens as it opens (measured at equal zoom)."""
    r = bloom.Renderer(120, 40)
    bud = r.render_flower_only(open_=0.0, dist=3.0)
    bloom_ = r.render_flower_only(open_=1.0, dist=3.0)
    assert lit_cells(bloom_) > 1.5 * lit_cells(bud)


def test_petals_have_glowing_veins_and_iridescence():
    r = bloom.Renderer(120, 40)
    m = r.build(20.0, 1.0, 1.0, 3.0)
    tep = (m.pid >= 1) & (m.pid <= 6)
    e = m.emit[tep].max(axis=1)
    assert e.std() > 3, "veins glow in lines across the blade"
    cam = r.axis_w * 0.7 + np.array([0, 1.2, 2.6], np.float32)
    basis = r.basis(cam, r.axis_w * 0.7)
    rgb = r.shade(bloom.take(m, tep), cam, 1.0, 1.0, basis, 20.0, 0.0)
    hue = rgb[:, 0] - rgb[:, 1]
    assert hue.std() > 8, "the sheen shifts colour with angle"


# --- the ending: into the flower, out under the moon, back to black ------------------

def test_camera_dives_into_the_flower():
    r = bloom.Renderer(120, 40)
    cam, look, dist, *_ = r.camera(25.0)
    fwd = r.basis(cam, look)[2]
    assert dist < 0.8, "the camera goes right into the throat"
    assert float(fwd @ r.axis_w) < -0.75, "looking down into the open face"


def test_we_come_out_under_the_moon_then_black():
    r = bloom.Renderer(120, 40)
    f = r.render(27.0)
    assert (_lum(f) > 170).mean() > 0.02, "the moon is up"
    tail = r.render(bloom.CYCLE - 0.3)
    assert tail.fg.mean() < 3, "at the end only the white dot is left"


def test_render_is_deterministic():
    a = bloom.Renderer(100, 30).render(9.3)
    b = bloom.Renderer(100, 30).render(9.3)
    assert (a.ch == b.ch).all()
    assert np.allclose(a.fg, b.fg) and np.allclose(a.bg, b.bg)


# --- ANSI encoder -----------------------------------------------------------

def test_encoder_draws_full_frame_then_only_diffs():
    r = bloom.Renderer(60, 20)
    enc = bloom.AnsiEncoder()
    f = r.render(20.5)
    first = enc.encode(f)
    assert first.count("\x1b[") > 20
    assert "38;2;" in first and "48;2;" in first     # truecolor fg + bg
    again = enc.encode(f)
    assert again == "", "unchanged frame must produce no output"


def test_encoder_256_colour_mode():
    r = bloom.Renderer(60, 20)
    out = bloom.AnsiEncoder(truecolor=False).encode(r.render(20.5))
    assert "38;5;" in out and "38;2;" not in out


def test_shark_detail_is_capped_to_the_screen():
    r = bloom.Renderer(160, 50)
    for t in (7.0, 7.6, 8.2):
        cam, look, *_ = r.camera(t)
        s = r.shark_part(t, cam, r.basis(cam, look))
        assert s is not None and len(s[0].P) < 3 * r.hs * r.ws, "no wasted points off the pixel grid"


def test_parallel_workers_render_the_same_frames():
    import multiprocessing as mp
    jobs = [(80, 24, 7.0, 1.0, True), (80, 24, 20.0, 0.7, False)]
    with mp.Pool(2) as pool:
        results = pool.map(bloom._render_job, jobs)
    for cells, (w, h, t, q, tc) in zip(results, jobs):
        expect = bloom.AnsiEncoder(truecolor=tc).cells(bloom.Renderer(w, h).render_at(t, q))
        assert all(np.array_equal(a, b) for a, b in zip(cells, expect)), \
            "workers hand back each cell's glyph and colours"


# --- smooth shark-to-lily transition ------------------------------------------

def test_screen_never_goes_dark_between_shark_and_lily():
    r = bloom.Renderer(120, 40)
    for t in np.arange(r.t_exit - 0.2, r.t_land + 2.0, 0.3):
        assert lit_cells(r.render(float(t)), 30) >= 150, f"near-empty frame at t={t:.1f}"


def test_camera_follows_the_petals_in_flight():
    r = bloom.Renderer(120, 40)
    for dt in (0.4, 0.75, 1.1, 1.45):
        t = r.t_exit + dt
        cam, look = r.camera(t)[:2]
        mid = r.petal_bases(t).mean(axis=0)[None]
        assert r.on_screen(mid, cam, r.basis(cam, look), 0.3).all(), f"petals not centred at +{dt}s"


def test_nothing_on_the_lily_pulses_or_flashes():
    """The lily's light comes and goes gently: no pulses up the stem, no ripples, so
    the overall brightness changes smoothly from one frame to the next."""
    assert not hasattr(bloom.Renderer, "stem_pulse") and not hasattr(bloom, "SHIMMER")
    r = bloom.Renderer(120, 40)
    ts = np.arange(r.t_land + 0.5, bloom.HOLD[1], 1 / 15)
    lum = np.array([np.clip(r.render(float(t)).fg, 0, 255).sum() for t in ts])
    step = np.abs(np.diff(lum)) / lum.mean()
    bump = np.abs(np.diff(lum, 2)) / lum.mean()
    assert step.max() < 0.07, ("brightness jumps", ts[step.argmax()], step.max())
    assert bump.max() < 0.045, ("brightness flickers", ts[bump.argmax() + 1], bump.max())


def test_shark_glow_is_steady():
    d = 40.0
    glow = [bloom.shark_model(t, d)[0] for t in (5.0, 5.6, 6.3)]
    g = [m.glow[m.pid == 40] for m in glow]          # the body (pid 40) carries gills and lateral line
    assert len(g[0]) > 1000
    assert np.allclose(g[0], g[1]) and np.allclose(g[1], g[2]), "gills and lateral line do not pulse"


def test_camera_glides_without_jolts():
    """Moves flow into one another: no hard braking, and no dead stop mid-story."""
    r = bloom.Renderer(120, 40)
    ts = np.arange(2.0, 27.0, 1 / 60)
    P = np.array([r.camera(float(t))[0] for t in ts], np.float64)
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) * 60
    acc = np.abs(np.diff(v)) * 60
    assert acc.max() < 5.0, ("camera jolts", ts[acc.argmax() + 1], acc.max())
    mid = (ts[:-1] > r.t_land) & (ts[:-1] < bloom.DIVE[1])
    assert v[mid].min() > 0.02, ("camera stops dead", ts[:-1][mid][v[mid].argmin()])


def test_halo_swells_behind_the_opening_flower():
    r = bloom.Renderer(120, 40)

    def halo(t):
        f = r.render(t)
        extra = np.clip(f.bg - r.water(t), 0, None)          # the halo on top of the water
        return extra[f.ch == " "].sum() / max(1, (f.ch != " ").sum())

    before, after = bloom.OPEN[0] - 0.8, bloom.OPEN[1] + 0.5
    assert halo(after) > 2.0 * halo(before), (halo(before), halo(after))


def test_camera_orbits_while_the_lily_opens():
    r = bloom.Renderer(120, 40)

    def az(t):
        cam, look = r.camera(t)[:2]
        d = cam - look
        return math.degrees(math.atan2(d[0], d[2]))

    assert abs(az(bloom.OPEN[1]) - az(bloom.OPEN[0])) > 40


# --- smooth playback -------------------------------------------------------------

def test_quality_setting_cuts_work_without_opening_holes():
    r = bloom.Renderer(160, 50)
    full, lean = r.build(20.0, 1.0, 1.0, 2.3), r.build(20.0, 1.0, 1.0, 2.3, q=0.6)
    assert len(lean.P) < 0.5 * len(full.P)
    cam, look, *_ = r.camera(7.8)
    b = r.basis(cam, look)
    assert len(r.shark_part(7.8, cam, b, q=0.6)[0].P) < 0.5 * len(r.shark_part(7.8, cam, b)[0].P)
    for t in (7.8, 12.0, 20.5, 25.0):
        a, c = lit_cells(r.render(t), 30), lit_cells(r.render(t, 0.6), 30)
        assert c > 0.9 * a, f"holes at reduced quality, t={t}: {c} vs {a}"


def test_quality_controller_backs_off_and_recovers_gently():
    c = bloom.QualityController()
    assert c.q == 1.0
    qs = []
    for _ in range(80):
        qs.append(c.update(slack=0.0))                   # frames are not ready in time
    assert c.MIN <= min(qs) and qs[-1] == c.MIN
    for _ in range(400):
        qs.append(c.update(slack=1.0))                   # plenty of headroom again
    assert qs[-1] == 1.0
    assert max(abs(a - b) for a, b in zip(qs, qs[1:])) <= 0.05 + 1e-9, "no visible popping"


def test_encoder_cells_and_diffs():
    f = bloom.Renderer(60, 20).render(20.5)
    enc = bloom.AnsiEncoder()
    cells = enc.cells(f)
    first = enc.encode_cells(cells)
    assert first.count("\x1b[") > 20 and enc.encode_cells(cells) == ""


class _VirtualTerminal:
    """Just enough of a terminal to replay the encoder's output: cursor moves,
    truecolor / 256-colour SGR, and printing."""
    def __init__(self, w, h):
        self.ch = [[" "] * w for _ in range(h)]
        self.fg = [[None] * w for _ in range(h)]
        self.bg = [[None] * w for _ in range(h)]
        self.r = self.c = 0
        self.cf = self.cb = None

    def feed(self, s):
        import re
        for m in re.finditer(r"\x1b\[([0-9;?]*)([A-Za-z])|([^\x1b])", s):
            if m.group(3) is not None:
                self.ch[self.r][self.c] = m.group(3)
                self.fg[self.r][self.c], self.bg[self.r][self.c] = self.cf, self.cb
                self.c += 1
                continue
            args, op = m.group(1), m.group(2)
            if op == "H":
                r, c = (args.split(";") + ["1", "1"])[:2]
                self.r, self.c = int(r or 1) - 1, int(c or 1) - 1
            elif op == "m":
                v = [int(x) for x in args.split(";") if x != ""] or [0]
                i = 0
                while i < len(v):
                    if v[i] in (38, 48):
                        n = 5 if v[i + 1] == 2 else 3
                        col = tuple(v[i + 2:i + n])
                        if v[i] == 38:
                            self.cf = col
                        else:
                            self.cb = col
                        i += n
                    else:
                        if v[i] == 0:
                            self.cf = self.cb = None
                        i += 1


def test_encoder_output_reproduces_every_frame_exactly():
    for truecolor in (True, False):
        r = bloom.Renderer(50, 16)
        enc = bloom.AnsiEncoder(truecolor=truecolor)
        vt = _VirtualTerminal(50, 16)
        def col(k):
            return ((k >> 16) & 255, (k >> 8) & 255, k & 255) if truecolor else (int(k),)
        for t in (5.0, 5.03, 20.5, 20.53, 20.56, 23.5, 26.0, 26.03, 26.06, 30.0):
            f = r.render(t)
            ch, fk, bk = enc.cells(f)
            vt.feed(enc.encode_cells((ch, fk, bk)))
            sch, sfk, sbk = enc.prev                     # what the encoder believes is on screen
            for y in range(16):
                for x in range(50):
                    assert vt.ch[y][x] == ch[y, x] == sch[y, x], (t, y, x)
                    assert vt.bg[y][x] == col(int(sbk[y, x])), (t, y, x, "background")
                    if ch[y, x] != " ":
                        assert vt.fg[y][x] == col(int(sfk[y, x])), (t, y, x, "glyph colour")
            if truecolor:                                # and that is never visibly off
                want, got = bloom._rgb_of(fk), bloom._rgb_of(sfk)
                glyph = ch != " "
                slack = np.maximum(enc.FG_TOL, enc.FG_REL * got.max(-1))
                assert (np.abs(want - got).max(-1)[glyph] <= slack[glyph]).all()
                assert (np.abs(bloom._rgb_of(bk) - bloom._rgb_of(sbk)).max(-1) <= enc.BG_TOL).all()
            else:
                assert np.array_equal(sfk[ch != " "], fk[ch != " "]) and np.array_equal(sbk, bk)


def test_encoder_sends_only_the_cells_that_changed():
    f = bloom.Renderer(60, 20).render(20.5)
    enc = bloom.AnsiEncoder()
    enc.encode(f)
    y, x = 7, 33
    f.ch[y, x] = "@" if f.ch[y, x] != "@" else "#"
    f.fg[y, x] = 200
    out = enc.encode(f)
    assert out.startswith(f"\x1b[{y + 1};{x + 1}H"), "jumps straight to the changed cell"
    assert len(out) < 60, repr(out)


def test_terminal_data_rate_is_gentle():
    """The Terminal panel lags when flooded: across the whole film at its default
    frame rate the player should send well under half a megabyte a second."""
    r = bloom.Renderer(120, 30)
    fps = bloom.parser().parse_args([]).fps
    total = 0
    times = [i * 0.8 for i in range(50)]
    for t in times:
        enc = bloom.AnsiEncoder()
        enc.encode(r.render(t))
        total += len(enc.encode(r.render(t + 1 / fps)).encode())
    rate = total / len(times) * fps
    assert rate < 350_000, f"{rate / 1e6:.2f} MB/s"


def test_player_defaults_to_a_gentle_frame_rate():
    assert bloom.parser().parse_args([]).fps == 30


def test_moon_scene_does_not_flood_the_terminal():
    r = bloom.Renderer(160, 50)
    enc = bloom.AnsiEncoder()
    worst = 0
    for i in range(6):
        out = enc.encode(r.render(26.0 + i / 60))
        if i:
            worst = max(worst, len(out.encode()))
    assert worst < 150_000, worst          # was ~240 KB; the terminal takes ~37 MB/s


def test_frames_are_always_finite():
    r = bloom.Renderer(120, 40)
    for t in np.arange(0, 30, 0.37):
        f = r.render(float(t))
        assert np.isfinite(f.fg).all() and np.isfinite(f.bg).all(), t


# --- the split: tail tips stretch like dough --------------------------------------

def test_tail_tips_stretch_like_dough_then_snap():
    r = bloom.Renderer(120, 40)
    te = r.t_exit
    assert r.stretch(te - bloom.STRETCH - 0.1) == 0
    pull = [float(np.linalg.norm(r.blob(te - dt) - r.tail_tips(te - dt), axis=1).min())
            for dt in (0.8, 0.4, 0.05)]
    assert pull[0] < pull[1] < pull[2] and pull[2] > 0.25, pull
    m = r.flying_petals(te - 0.3)
    assert m is not None and (m.pid == bloom.STRAND_PID).any(), "a neck still joins petal and tail"
    neck = m.P[m.pid == bloom.STRAND_PID]
    assert len(neck) > 200
    assert r.flying_petals(te + 0.6) is not None
    assert not (r.flying_petals(te + 0.6).pid == bloom.STRAND_PID).any(), "it has snapped"


def test_neck_thins_in_the_middle():
    r = bloom.Renderer(120, 40)
    radius = r.neck_radius(r.t_exit - 0.1, np.linspace(0, 1, 11))
    assert radius[5] < 0.5 * min(radius[0], radius[-1])


# --- the stem runs down the whole screen ------------------------------------------

@pytest.mark.parametrize("w,h", [(120, 40), (80, 24), (60, 60)])
def test_stem_runs_off_the_bottom_of_the_screen(w, h):
    r = bloom.Renderer(w, h)
    for t in (12.0, 15.0, 20.5):
        f = r.render(t)
        assert (f.fg[-1].max(axis=1) > 15).any(), f"stem stops short of the bottom at t={t}"


# --- full-screen speed: the shark is drawn with no wasted points ---------------------

def test_shark_looks_the_same_after_the_speed_work():
    """shark_reference.npz holds frames from before the optimisation (regenerate it only
    when the shark's design is meant to change)."""
    ref = np.load("shark_reference.npz")
    r = bloom.Renderer(120, 40)
    for t in (6.0, 7.8, 8.6):
        a = ref[f"fg_{t}"].astype(np.float32)
        b = np.clip(r.render(t).fg, 0, 255)
        la, lb = a.max(axis=2) > 30, b.max(axis=2) > 30
        assert abs(int(lb.sum()) - int(la.sum())) < 0.04 * la.sum(), (t, la.sum(), lb.sum())
        both = la | lb
        assert np.abs(a[both] - b[both]).mean() < 14, (t, np.abs(a[both] - b[both]).mean())


# --- pre-rendered web player ------------------------------------------------------

def test_web_frames_pack_and_unpack_exactly():
    """Frames survive the compact web format: glyphs exact, colours within quantisation."""
    r = bloom.Renderer(60, 20)
    frames = [bloom._web_cells(r.render(t)) for t in (1.0, 6.5, 16.0, 16.0 + 1 / 30)]
    data = bloom.pack_web(frames, 60, 20, 30)
    meta, back = bloom.unpack_web(data)
    assert (meta["w"], meta["h"], meta["fps"], meta["n"]) == (60, 20, 30, 4)
    for (c0, f0, b0), (c1, f1, b1) in zip(frames, back):
        assert (c0 == c1).all(), "every glyph comes back"
        assert np.abs(f0.astype(int) - f1).max() <= bloom.WEB_QUANT // 2 + 1
        assert np.abs(b0.astype(int) - b1).max() <= bloom.WEB_QUANT // 2 + 1


def test_web_cells_blank_out_invisible_glyphs():
    r = bloom.Renderer(60, 20)
    f = r.render(5.0)
    f.fg[:] = 2                                           # every glyph faded to black
    codes, fg, bg = bloom._web_cells(f)
    assert codes.shape == (20, 60) and fg.shape == bg.shape == (20, 60, 3)
    assert (codes == ord(" ")).all()


def test_web_player_is_written(tmp_path):
    paths = bloom.export_web(tmp_path, films=[(40, 12), (20, 22), (40, 12)], fps=1, workers=1)
    assert not list(tmp_path.glob("*.tmp")), "nothing half-written is left behind"
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "films.json" in html and "requestAnimationFrame" in html and "webgl" in html
    assert "Siddharth Nandy" in html
    listing = json.loads((tmp_path / "films.json").read_text(encoding="utf-8"))["films"]
    assert [(f["w"], f["h"]) for f in listing] == [(40, 12), (20, 22)]
    for f in listing:
        meta, frames = bloom.unpack_web((tmp_path / f["file"]).read_bytes())
        assert (meta["w"], meta["h"]) == (f["w"], f["h"])
        assert meta["n"] == int(bloom.LOOP) and len(frames) == meta["n"]
    assert set(paths) == {tmp_path / n for n in ["index.html", "films.json"] + [f["file"] for f in listing]}


def test_web_films_cover_every_screen_shape():
    """Every common screen, from an upright phone to an ultrawide monitor, has a film
    within a few percent of its shape, so filling the window edge to edge never crops
    anything and barely stretches it."""
    grids = bloom.web_grids()
    shapes = sorted(w / (2 * h) for w, h in grids)          # a cell is twice as tall as wide
    for screen in np.geomspace(9 / 19.5, 21 / 9, 200):
        nearest = min(shapes, key=lambda a: abs(math.log(screen / a)))
        assert abs(math.log(screen / nearest)) < math.log(1.1), (screen, nearest)
    for w, h in grids:
        assert 3500 < w * h < 6500, "every film has about the same detail"


def test_player_fills_the_window_without_cropping():
    html = bloom.WEB_PLAYER.read_text(encoding="utf-8")
    assert "background:#000" in html and "#04091c" not in html, "black around and behind the film"
    assert "Math.floor(Math.min(vw / meta.w" not in html, "no letterboxing to whole-pixel cells"
    assert "bloom-tall.txt" not in html, "films come from films.json"


# --- 50 s pacing ------------------------------------------------------------------

def test_loop_lasts_fifty_seconds_and_paces_gently():
    """Real time runs 50 s; the 40 s story is laid over it with a pace that changes
    smoothly: slower for the shark, the petals' flight and the moon, never a jolt."""
    assert bloom.LOOP == 50.0
    r = bloom.Renderer(120, 40)
    ts = np.arange(0, bloom.LOOP + 1e-9, 1 / 60)
    s = np.array([r.story_time(t) for t in ts[:-1]] + [bloom.CYCLE])
    assert s[0] == 0.0 and abs(s[-1] - bloom.CYCLE) < 1e-6
    rate = np.diff(s) * 60
    assert (rate > 0.3).all() and (rate < 1.3).all(), (rate.min(), rate.max())
    assert np.abs(np.diff(rate)).max() < 0.01, "the pace never jumps"
    real = lambda story: ts[np.searchsorted(s, story)]
    assert real(r.t_land) - real(r.t_exit) >= 2.8, "the petals' dance has room"
    assert real(r.t_exit) - real(bloom.SHARK_IN[0]) > 1.3 * (r.t_exit - bloom.SHARK_IN[0]), "the shark is slower"
    assert real(bloom.COLLAPSE[0]) - real(bloom.SKY[0] + 1.0) >= 9.0, "the moon lingers"


def test_frames_follow_real_time():
    r = bloom.Renderer(60, 20)
    a, b = r.render_at(13.0), r.render(r.story_time(13.0))
    assert (a.ch == b.ch).all() and np.allclose(a.fg, b.fg)


# --- a more graceful shark ------------------------------------------------------------

def test_shark_swims_with_a_slow_sinuous_wave():
    """An S-shaped wave runs down the whole body (not just the tail), slowly."""
    L = bloom.SHARK_LEN
    ts = np.arange(3.0, 7.0, 1 / 120)
    mid = np.array([bloom.SHARK.swim_wave(0.45, t) for t in ts])
    tail = np.array([bloom.SHARK.swim_wave(0.95, t) for t in ts])
    assert np.ptp(mid) > 0.05 * L, "the middle of the body sways too"
    beats = (np.diff(np.sign(tail)) != 0).sum() / 2 / (ts[-1] - ts[0])
    assert beats < 1.0, f"tail beats {beats:.2f}/s: slow and unhurried"


def test_shark_light_drains_into_its_tail_tips():
    r = bloom.Renderer(120, 40)
    assert r.drain(bloom.SHARK_IN[1]) == 0.0 and r.drain(r.t_exit - bloom.STRETCH) == 1.0
    ds = [r.drain(t) for t in np.linspace(bloom.SHARK_IN[1], r.t_exit, 200)]
    assert all(b >= a for a, b in zip(ds, ds[1:]))
    tips = lambda dr: bloom.shark_model(8.0, 30.0, drain=dr)[0]
    m0, m1 = tips(0.0), tips(1.0)
    caudal = lambda m: m.glow[m.pid == 48].sum()
    assert caudal(m1) > 3 * caudal(m0), "the tail tips fill with light"
    body = lambda m: m.glow[m.pid == 40].sum()
    assert body(m1) < body(m0), "it leaves the body"


# --- the petals' waltz --------------------------------------------------------------

def _arrivals(r):
    ts = np.linspace(r.t_exit, r.t_land, 600)
    d = np.linalg.norm(r.petal_bases(ts) - r.seed, axis=-1)          # (600, 2)
    return [ts[np.argmax(d[:, i] < 1e-3)] for i in range(2)]


def test_petals_arrive_one_after_the_other():
    r = bloom.Renderer(120, 40)
    a0, a1 = _arrivals(r)
    assert abs(a1 - a0) >= 0.2, "one arrives first and waits for the other"
    assert max(a0, a1) <= r.t_land + 1e-6


def test_petals_drift_together_without_crossing():
    """Like two leaves coming down together: the gap between them closes steadily
    (no whipping round each other, which looked erratic)."""
    r = bloom.Renderer(120, 40)
    ts = np.linspace(r.t_exit + 0.6, r.t_land - 0.35, 400)
    b = r.petal_bases(ts).astype(np.float64)
    gap = np.linalg.norm(b[:, 1] - b[:, 0], axis=-1)
    assert gap[-1] < 0.35 * gap[0]
    assert (np.diff(gap) < 0.01).all(), "they never swing apart again"
    rel = b[:, 1] - b[:, 0]
    first = rel[0] / np.linalg.norm(rel[0])
    assert (rel @ first > 0).all(), "neither passes the other"


def test_petal_flight_is_smooth_and_settles_softly():
    r = bloom.Renderer(120, 40)

    def jolt(dt):
        ts = np.arange(r.t_exit, r.t_land + 1e-9, dt)
        acc = np.diff(r.petal_bases(ts).astype(np.float64), 2, axis=0) / dt ** 2
        return np.linalg.norm(np.diff(acc, axis=0), axis=-1).max(), acc
    # A kink in the motion jumps by the same amount however finely we sample it;
    # a smooth curve's per-step change halves when the step halves.
    j120, acc = jolt(1 / 120)
    j240, _ = jolt(1 / 240)
    assert j240 < 0.6 * j120, "acceleration builds and fades, never jolts"
    assert j120 < 0.1 * np.linalg.norm(acc, axis=-1).max(), "an unhurried turn"
    dt = 1 / 120
    ts = np.arange(r.t_exit, r.t_land + 1e-9, dt)
    b = r.petal_bases(ts)
    v_end = np.linalg.norm(b[-1] - b[-2], axis=-1) / dt
    assert (v_end < 0.05).all(), "they come to rest, not to a stop"


def test_petals_keep_their_momentum_when_they_snap_free():
    """No dead stop at the snap: each petal leaves the tail at the speed it had."""
    r = bloom.Renderer(120, 40)
    te, h = r.t_exit, 1 / 240
    before = (r.petal_track(te - h) - r.petal_track(te - 2 * h)) / h
    after = (r.petal_track(te + 2 * h) - r.petal_track(te + h)) / h
    for i in range(2):
        vb, va = np.linalg.norm(before[i]), np.linalg.norm(after[i])
        assert vb > 0.5, vb
        assert 0.75 < va / vb < 1.33, (i, vb, va)
        assert before[i] @ after[i] / (vb * va) > 0.95, "same direction"


def test_the_whole_split_and_fall_moves_without_jolts():
    """From the first tug through the snap to landing, as it plays (30 fps): the speed
    never jumps from one frame to the next."""
    r = bloom.Renderer(120, 40)
    rts = np.arange(9.5, 15.5, 1 / 30)
    ts = [r.story_time(x) for x in rts]
    ts = [t for t in ts if r.t_exit - bloom.STRETCH <= t <= r.t_land]
    P = np.array([r.petal_track(t) for t in ts], np.float64)
    v = np.linalg.norm(np.diff(P, axis=0), axis=-1)                  # per frame
    dv = np.abs(np.diff(v, axis=0))
    assert dv.max() < 0.2 * v.max(), (dv.max(), v.max())


def test_falling_petals_sway_like_leaves():
    r = bloom.Renderer(120, 40)
    te, tl = r.t_exit, r.t_land
    ts = np.linspace(te, tl, 400)
    off, tilt = r.leaf_sway(ts)                                       # (n, 2) each
    assert np.abs(off[0]).max() < 1e-6 and np.abs(off[-1]).max() < 1e-6, "starts and ends still"
    for i in range(2):
        s = np.sign(off[:, i][np.abs(off[:, i]) > 0.01])
        assert (np.diff(s) != 0).sum() >= 2, "it swings to and fro"
        assert np.abs(tilt[:, i]).max() > 0.2, "it tips into each swing"
    swings = (np.diff(np.sign(off[:, 0][np.abs(off[:, 0]) > 0.01])) != 0).sum()
    assert swings / (tl - te) < 2.5, "slow, like a leaf, not a flutter"


def test_the_snap_recoils_softly():
    r = bloom.Renderer(120, 40)
    te = r.t_exit
    ts = np.linspace(te, te + 1.5, 300)
    amt = np.array([0.0 if (p := r.tip_pull(t)) is None else float(p[0] @ (r.tips0[0] - r.tail_tips(te)[0]))
                    for t in ts])
    first_cross = ts[np.argmax(amt < 0)]
    assert first_cross - te > 0.14, "a soft spring back, not a twitch"


def test_petals_leave_silver_trails():
    r = bloom.Renderer(120, 40)
    m = r.flying_petals(r.t_exit + 0.8)
    trail = m.pid == bloom.TRAIL_PID
    assert trail.sum() > 40 and (m.glow[trail].sum(axis=1) > 0).all()
    g = m.glow[trail]
    assert g[:, 2].mean() > 0 and np.ptp(g[:, 0] / np.maximum(g[:, 2], 1e-6)) < 0.2, "silver, not coloured"


def test_one_soft_ring_of_light_when_they_touch():
    r = bloom.Renderer(120, 40)
    ts = np.linspace(r.t_land - 1.0, r.t_land + 3.0, 400)
    ring = np.array([r.touch_light(t) for t in ts])
    assert ring.max() > 0.5 and ring[0] == 0 and ring[-1] == 0
    peak = ring.argmax()
    assert (np.diff(ring[:peak + 1]) >= -1e-9).all() and (np.diff(ring[peak:]) <= 1e-9).all(), "one swell"


def test_bud_breathes_once_then_settles():
    r = bloom.Renderer(120, 40)
    ts = np.linspace(r.t_land, r.t_land + 3.0, 300)
    br = np.array([r.bud_breath(t) for t in ts])
    assert br.max() > 0.015 and br.min() < -0.005 and abs(br[-1]) < 0.002


# --- the refined lily ---------------------------------------------------------------

def test_veins_are_fine_and_many():
    v = np.linspace(-1, 1, 2001)
    vein = bloom.vein_field(np.full_like(v, 0.5), v, 0)
    peaks = np.flatnonzero((vein[1:-1] > vein[:-2]) & (vein[1:-1] >= vein[2:]) & (vein[1:-1] > 0.5))
    assert len(peaks) >= 18, len(peaks)
    width = (vein > 0.5).sum() / len(peaks) / len(v) * 2            # mean width in v units
    assert width < 0.03, width


def test_veins_carry_a_silver_sheen():
    m = bloom.tepal(0, 1.0, 120, 60, 18.0)
    u = np.repeat(np.linspace(0, 1, 120), 60)
    v = np.tile(np.linspace(-1, 1, 60), 120)
    vein = bloom.vein_field(u, v, 0) > 0.6
    warm = lambda g: (g[:, 0] / np.maximum(g[:, 2], 1e-6)).mean()
    assert warm(m.glow[vein]) > warm(m.glow[~vein]) + 0.05, "veins shine silver, the blade stays blue"


def test_ruffles_are_soft_and_uneven():
    u = np.linspace(0, 1, 512)
    edges = [bloom.ruffle(u, np.ones_like(u), k, 1.0, 1.0) for k in range(6)]
    for e in edges:
        assert np.abs(e).max() < 0.08, "soft, not crinkled"
        power = np.abs(np.fft.rfft((e - e.mean()) * np.hanning(len(e)))) ** 2
        assert power[7:].sum() < 0.03 * power.sum(), "long soft waves, no fine crinkle"
    assert abs(np.corrcoef(edges[0], edges[2])[0, 1]) < 0.8, "every tepal ruffles its own way"
    assert np.abs(bloom.ruffle(u, np.zeros_like(u), 0, 1.0, 1.0)).max() < 1e-6, "only the margins"


def _stamen_parts():
    return bloom.merge(bloom.stamens(1.0, 1.0, 60, 18.0))


def test_stamens_are_long_and_slender():
    m = _stamen_parts()
    fil = m.P[m.pid == bloom.FILAMENT_PID]
    assert np.linalg.norm(fil, axis=1).max() > 1.1, "long filaments"
    assert bloom.FILAMENT_R[0] <= 0.01, "slender"


def test_anthers_are_silver_tipped():
    m = _stamen_parts()
    an = m.pid == bloom.ANTHER_PID
    P, alb = m.P[an], m.alb_in[an]
    silver = np.linalg.norm(alb - bloom.SILVER, axis=1)
    assert silver.min() < 40, "the tips are silver"
    assert (alb[:, 2] > alb[:, 0] * 0.9).mean() > 0.3, "no longer plain orange"


def test_each_tepal_sways_on_its_own():
    tip = lambda k, t: bloom.tepal(k, 1.0, 40, 20, t).P.reshape(40, 20, 3)[-1, 10]
    d0 = tip(0, 18.0) - tip(0, 19.0)
    d2 = tip(2, 18.0) - tip(2, 19.0)
    assert 0.005 < np.linalg.norm(d0) < 0.08 and 0.005 < np.linalg.norm(d2) < 0.08
    cos = d0 @ d2 / np.linalg.norm(d0) / np.linalg.norm(d2)
    assert cos < 0.9, "not one rigid wobble"


def test_stem_sways_from_its_base():
    r = bloom.Renderer(120, 40)
    a = r.build(17.0, 1.0, 1.0, 3.0, with_stamens=False)
    b = r.build(19.5, 1.0, 1.0, 3.0, with_stamens=False)
    stem = a.pid == 0
    lo = stem & (a.P[:, 1] < np.percentile(a.P[stem, 1], 5))
    hi = stem & (a.P[:, 1] > np.percentile(a.P[stem, 1], 95))
    move = np.linalg.norm(b.P - a.P, axis=1)
    assert move[hi].mean() > 1e-3
    assert move[lo].mean() < 0.5 * move[hi].mean(), "rooted below, moving above"


# --- navy and silver -------------------------------------------------------------

def test_background_is_pure_black():
    r = bloom.Renderer(120, 40)
    for tt in (1.0, 5.0, 12.0, 20.5, 26.0):
        assert r.water(tt).shape == (40, 120, 3) and r.water(tt).max() == 0, "black, no water"
    f = r.render(5.0)
    assert np.median(f.bg) == 0, "the film sits on black"


def test_title_is_silver():
    f = bloom.Renderer(120, 40).render(33.0)
    logo = f.ch == "█"
    rgb = f.fg[logo]
    assert logo.sum() > 50
    assert (rgb[:, 0] / rgb[:, 2]).mean() > 0.75, "silver, not blue"


def test_title_rises_slowly():
    assert bloom.TITLE_RISE[1] - bloom.TITLE_RISE[0] >= 2.5


# --- moonlight inside the lily -------------------------------------------------------

def _moonlit_sample(t, n=20000):
    basis = (np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32), np.array([0, 0, 1], np.float32))
    D = np.random.default_rng(1).normal(size=(n, 3)).astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return bloom.moonlit(D, basis, t, 10.0)


def test_petals_hold_soft_moonlight_and_a_few_stars():
    c = _moonlit_sample(18.0)
    r, g, b = c.T
    lum = c.mean(axis=1)
    assert (b >= r).mean() > 0.97, "navy and silver, cool"
    assert np.percentile(lum, 99) > 3 * np.median(lum), "a soft glow of moonlight within the navy"
    D = np.random.default_rng(1).normal(size=(20000, 3)).astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    away = D @ np.array([0, 0.37, 0.93], np.float32) < 0.7          # away from the moon-glow
    stars = (lum > np.median(lum) + 80) & away
    assert stars.sum() >= 10 and stars.mean() < 0.05, f"a few stars, sparse ({stars.mean():.3f})"
    later = _moonlit_sample(19.5).mean(axis=1)
    assert (np.abs(later - lum)[stars] > 15).mean() > 0.2, "the stars twinkle, gently"
    assert not hasattr(bloom, "galaxy") and not hasattr(bloom, "aurora"), "the galaxy is gone"


def test_moonlight_glows_clearly_through_the_petals():
    r = bloom.Renderer(120, 40)
    plain = r.render_flower_only(open_=1.0, dist=3.0, galaxy=0.0)
    cosmic = r.render_flower_only(open_=1.0, dist=3.0, galaxy=1.0)
    lit = cosmic.fg.max(axis=2) > 40
    assert cosmic.fg[lit].mean() > plain.fg[lit].mean() + 12, "a dreamlike glow, not a faint tint"
    assert lit_cells(cosmic) > 0.95 * lit_cells(plain), "the flower's shape still reads"


# --- final polish ---------------------------------------------------------------------

def test_subtitle_is_a_nocturne_in_blue():
    assert bloom.SUBTITLE == "a   n o c t u r n e   i n   b l u e"
    f = bloom.Renderer(120, 40).render(33.0)
    rows = ["".join(row) for row in f.ch]
    hit = [i for i, s in enumerate(rows) if "b l u e" in s]
    assert hit, "the subtitle is on screen"
    b = rows[hit[0]].index("b l u e")
    blue = f.fg[hit[0], b:b + 7:2]
    assert (blue[:, 2] > blue[:, 0] + 20).all(), "'blue' is written in blue"


def test_subtitle_is_safe_on_narrow_screens():
    for w, h in ((68, 24), (40, 20)):
        f = bloom.Renderer(w, h).render(33.0)
        assert f.ch.shape == (h, w) and np.isfinite(f.fg).all() and f.fg.max() <= 255


# --- the moon over the lake --------------------------------------------------------

def _lum(f):
    return np.where(f.ch != " ", f.fg.mean(axis=2), 0)


def _moon(f, level=70):
    """The moon: the largest connected patch of light (stars and glints are small)."""
    lit = _lum(f) > level
    seen = np.zeros_like(lit)
    best = []
    for y0, x0 in zip(*np.nonzero(lit)):
        if seen[y0, x0]:
            continue
        stack, comp = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v, u = y + dy, x + dx
                if 0 <= v < lit.shape[0] and 0 <= u < lit.shape[1] and lit[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    stack.append((v, u))
        if len(comp) > len(best):
            best = comp
    m = np.zeros_like(lit)
    if best:
        ys, xs = np.array(best).T
        m[ys, xs] = True
    ys, xs = np.nonzero(m)
    return m, ys, xs


NIGHT = 27.6   # through the flower and out: the full moon over the lake


def test_the_lily_opens_onto_a_full_moon():
    f = bloom.Renderer(120, 40).render(NIGHT)
    m, ys, xs = _moon(f)
    assert 0.03 < m.mean() < 0.2, f"a big, bright moon ({m.mean():.3f})"
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    assert 1.4 < w / h < 2.8, "round (a cell is twice as tall as it is wide)"
    assert 0.6 < m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean() < 0.95, "a disc, not a box"
    assert ys.mean() < 0.55 * f.ch.shape[0], "high in the sky, above the lake"
    rgb = f.fg[m]
    assert np.median(rgb[:, 2]) >= np.median(rgb[:, 0]) and np.median(rgb[:, 0]) > 140, "silver-white"


def test_moonlight_glitters_on_the_lake():
    r = bloom.Renderer(120, 40)
    a, b = r.render(NIGHT), r.render(NIGHT + 0.1)
    cx = _moon(a)[2].mean()
    low = slice(30, 40)
    x = np.arange(120)
    near, far = np.abs(x - cx) < 10, np.abs(x - cx) > 35
    fp = r.fin_position(NIGHT)                                       # the fin and its wake are not still water
    boat = np.zeros((r.h, r.w), bool)[low]
    if fp is not None:
        _, pm, pr = r.lake_fin(NIGHT, *fp)
        wk = r.fin_wake(NIGHT) > 0.02
        boat = (pm | pr | wk).reshape(r.h, 2, r.w, 2).any(axis=(1, 3))[low]
    La, Lb = _lum(a)[low], _lum(b)[low]
    still = ~boat                                                   # only the cells the fin leaves alone
    assert La[still & near].mean() > 3 * La[still & far].mean() + 2, "a path of moonlight across the water"
    assert (np.abs(La - Lb)[:, near] > 30).mean() > 0.05, "it glitters: sparkles change from frame to frame"
    ch = a.ch[low]
    drawn = ch[(ch != " ") & still]
    assert drawn.size and np.isin(drawn, list(".-~=_,'`")).mean() > 0.8, "drawn as ripples"


def test_stars_twinkle_around_the_moon():
    r = bloom.Renderer(120, 40)
    f, g = r.render(NIGHT), r.render(NIGHT + 0.3)
    m, ys, xs = _moon(f)
    sky = np.zeros_like(m)
    sky[:24] = True
    sky[max(0, ys.min() - 3):ys.max() + 4, max(0, xs.min() - 8):xs.max() + 9] = False
    Lf, Lg = _lum(f), _lum(g)
    stars = sky & (Lf > 50)
    assert 8 <= stars.sum() < 0.25 * sky.sum(), "scattered stars around the moon"
    assert (np.abs(Lf - Lg)[stars] > 20).mean() > 0.15, "they twinkle"


def test_the_night_sky_is_a_navy_gradient_over_black():
    f = bloom.Renderer(120, 40).render(NIGHT)
    top, low = f.bg[0:3].mean(axis=(0, 1)), f.bg[22:26].mean(axis=(0, 1))
    assert low[2] > top[2] + 8, "deepening navy toward the horizon"
    assert low[2] > low[0] + 15 and f.bg.max() < 90, "navy, quiet"


def test_the_moon_has_its_real_face():
    """Realism: the dark seas sit where they do on the real moon (mostly north and
    west, i.e. upper left), the southern highlands are bright, and Tycho shines near
    the southern limb - on the moon's own surface map, and visibly on screen."""
    v, u = np.mgrid[1:-1:200j, -1:1:200j]
    disc = u * u + v * v < 0.95
    a = bloom.moon_albedo(u, v)
    dark = disc & (a < 0.8)
    assert 0.15 < dark.sum() / disc.sum() < 0.5, "seas cover about a third of the face"
    assert u[dark].mean() < -0.05 and v[dark].mean() > 0.0, "the seas lie mostly to the north-west"
    assert a[disc & (v < -0.4)].mean() > a[disc].mean(), "bright, cratered southern highlands"
    assert bloom.moon_albedo(-0.11, -0.72) > 1.1, "Tycho"
    f = bloom.Renderer(120, 40).render(NIGHT)
    m, ys, xs = _moon(f, level=110)
    L = _lum(f)[m]
    assert np.percentile(L, 80) > 1.3 * np.percentile(L, 20), "the seas show on screen"


def test_the_moon_is_shaded_smoothly_not_speckled():
    f = bloom.Renderer(120, 40).render(NIGHT)
    m, ys, xs = _moon(f)
    L = _lum(f)
    rank = {c: i for i, c in enumerate(bloom.MOON_RAMP)}
    idx = np.vectorize(lambda c: rank.get(c, -1))(f.ch)
    pairs = m[:, :-1] & m[:, 1:] & (idx[:, :-1] >= 0) & (idx[:, 1:] >= 0)
    dL, dI = (L[:, 1:] - L[:, :-1])[pairs], (idx[:, 1:] - idx[:, :-1])[pairs]
    clear = np.abs(dL) > 15
    assert clear.sum() > 30
    assert (np.sign(dI[clear]) == np.sign(dL[clear])).mean() > 0.95, "brighter is always denser: no random speckle"


# --- the long moon ending: a real moon, the title from the lake, collapse and fling --------

def _row_of(f, text):
    for i, row in enumerate(f.ch):
        if text in "".join(row):
            return i
    return None


def _cell_of_world(r, P, t):
    """Screen cell (row, col) of a world point at story time t."""
    cam, look, *_ = r.camera(t)
    right, up, fwd = r.basis(cam, look)
    d = P - cam
    zc = d @ fwd
    sx = r.ws / 2 + 2 * r.f * (d @ right) / zc
    sy = r.hs / 2 - r.f * (d @ up) / zc
    return sy / 2, sx / 2


def _brightest_cell(f):
    L = f.fg.max(axis=2)
    y, x = np.unravel_index(int(L.argmax()), L.shape)
    return y, x


def _moon_profile(r, t):
    """Luminance across the moon's equator, from its left limb to its right limb."""
    img = r.moon_scene(t, 1.0)[0].mean(axis=2)
    mx, my, R, hz = r.moon_geometry(t)
    Y = r.hs / 2 - my * r.f - 0.5
    X0 = r.ws / 2 + 2 * r.f * mx - 0.5
    Rx, Ry = 2 * r.f * R, r.f * R
    band = img[int(Y - 0.25 * Ry):int(Y + 0.25 * Ry) + 1]
    u = (np.arange(r.ws) - X0) / Rx
    keep = np.abs(u) < 0.97
    return u[keep], band.mean(axis=0)[keep], img, (X0, Y, Rx, Ry)


def test_the_ending_is_long_and_ordered():
    assert bloom.CYCLE == 40.0 and bloom.LOOP == 50.0
    assert bloom.SKY[1] < bloom.TITLE_RISE[0] < bloom.TITLE_RISE[1] < bloom.COLLAPSE[0]
    assert bloom.COLLAPSE[1] == bloom.FLING[0] and bloom.FLING[1] == bloom.CYCLE
    assert bloom.YEAR == "2026"


def test_there_is_no_title_at_the_start_any_more():
    f = bloom.Renderer(120, 40).render(1.0)
    text = "\n".join("".join(row) for row in f.ch)
    assert "█" not in text and bloom.SIGNATURE not in text and "B L O O M" not in text


def test_the_moon_is_a_lit_sphere_not_a_flat_disc():
    """A real moon a day or two from full: lit from one side, it stays bright right
    out to its lit limb, while the far side falls away across the terminator."""
    r = bloom.Renderer(160, 50)
    u, L, *_ = _moon_profile(r, 33.0)
    centre = L[np.abs(u) < 0.15].mean()
    lit_limb = L[(u > -0.92) & (u < -0.78)].mean()
    dark_limb = L[(u > 0.82) & (u < 0.95)].mean()
    assert centre > 120, centre
    assert lit_limb > 0.6 * centre, "the lit limb stays bright, as on the real moon"
    assert dark_limb < 0.4 * centre, "the far side falls away into shadow: a ball, lit from one side"
    assert dark_limb > 2, "a faint earthshine, not a hole"


def test_craters_stand_out_in_relief_near_the_terminator():
    """Where the sun is low the craters cast shadows and show their rims; where it is
    high they almost vanish - the signature of a real moon."""
    r = bloom.Renderer(160, 50)
    u, L, img, (X0, Y, Rx, Ry) = _moon_profile(r, 33.0)
    yy, xx = np.indices(img.shape)
    uu, vv = (xx - X0) / Rx, (yy - Y) / Ry
    blur = img.copy()
    for ax in (0, 1):
        blur = (np.roll(blur, 1, ax) + blur + np.roll(blur, -1, ax)) / 3
    hp = img - blur
    disc = uu ** 2 + vv ** 2 < 0.9 ** 2
    near = disc & (uu > 0.45) & (uu < 0.8)
    mid = disc & (np.abs(uu) < 0.3)
    rel_near = hp[near].std() / max(img[near].mean(), 1)
    rel_mid = hp[mid].std() / max(img[mid].mean(), 1)
    assert rel_near > 1.4 * rel_mid, (rel_near, rel_mid)


def test_the_camera_drifts_down_to_the_lake():
    r = bloom.Renderer(120, 40)
    _, my0, _, hz0 = r.moon_geometry(27.6)
    _, my1, _, hz1 = r.moon_geometry(32.0)
    assert hz1 > hz0 + 0.05, "the horizon rises: more lake"
    assert my1 > my0, "the moon rides higher in the frame"


def test_the_title_rises_out_of_the_lake():
    r = bloom.Renderer(120, 40)
    early, settled = r.render(29.6), r.render(33.0)
    final = _row_of(settled, "Siddharth Nandy")
    assert final is not None and "2026" in "".join(settled.ch[final])
    hz_row = (r.hs / 2 - r.moon_geometry(33.0)[3] * r.f) / 2
    assert final < hz_row, "it settles in the sky, above the lake"
    assert (settled.ch == "█").sum() > 50 and "b l u e" in "\n".join("".join(x) for x in settled.ch)
    rising = _row_of(early, "B")
    logo_rows = [i for i, row in enumerate(early.ch) if "█" in "".join(row)]
    assert logo_rows and max(logo_rows) > max(i for i, row in enumerate(settled.ch) if "█" in "".join(row)), \
        "earlier, the title is lower: still coming up out of the water"
    gone = r.render(36.8)
    assert bloom.SIGNATURE not in "\n".join("".join(x) for x in gone.ch), "it leaves as the moon collapses"


def _fin(r, t):
    """(rgb, fin pixels, reflection pixels) of the shark fin at story time t."""
    return r.lake_fin(t, *r.fin_position(t))


def test_a_shark_fin_cuts_across_the_lake():
    r = bloom.Renderer(120, 40)
    assert not hasattr(r, "lake_petal") and not hasattr(bloom, "PETAL_DRIFT"), "the petal is gone"
    a, b = r.fin_position(29.0), r.fin_position(33.0)
    assert a is not None and b is not None
    hz = r.moon_geometry(31.0)[3]
    assert a[1] < hz and b[1] < hz, "in the water"
    assert b[0] - a[0] > 0.15, "it glides across, left to right"
    fin = r.moon_scene(31.0, 1.0)[5]
    assert 10 <= fin.sum() < 120, fin.sum()
    _, m, _ = _fin(r, 31.0)
    rows = np.argwhere(m)[:, 0]
    assert rows.min() > (r.hs / 2 - hz * r.f), "it stays below the horizon"


def test_the_fin_is_a_lit_3d_fin():
    """A real dorsal fin: tall, swept back to a point, shark-grey, backlit by the
    moon (a silver rim on its edges), shaded across its curved surface and drawn
    with the shading glyphs of everything else that is solid."""
    r = bloom.Renderer(120, 40)
    t = 31.0
    img, m, _ = _fin(r, t)
    assert m.sum() > 80, m.sum()
    yx = np.argwhere(m)
    top, bot = yx[:, 0].min(), yx[:, 0].max()
    h = bot - top + 1

    def width(lo, hi):
        sel = yx[(yx[:, 0] >= lo) & (yx[:, 0] <= hi), 1]
        return np.ptp(sel) + 1
    assert width(top, top + h // 4) < 0.45 * width(bot - h // 4, bot), "tapers to a tip"
    tip_x = yx[yx[:, 0] <= top + 1, 1].mean()
    base_x = yx[yx[:, 0] >= bot - 1, 1].mean()
    assert tip_x < base_x, "swept back, behind the direction it travels"
    lum = img[m].mean(axis=1)
    assert lum.std() / lum.mean() > 0.3, "shaded, not flat"
    assert np.percentile(lum, 97) > 2.5 * np.median(lum), "a bright moonlit rim"
    rgb = img[m]
    assert np.median(np.ptp(rgb, axis=1) / np.maximum(rgb.mean(axis=1), 1)) < 0.5, "grey, not lily-blue"
    f = r.render(t)
    cells = r.moon_scene(t, 1.0)[5]
    chars = set(f.ch[cells])
    assert len(chars) >= 4, chars


def test_the_fin_has_a_reflection_and_a_wake():
    r = bloom.Renderer(120, 40)
    t = 32.0                                               # mid-glide, with water behind it
    img, m, refl = _fin(r, t)
    assert refl.sum() > 20
    assert np.argwhere(refl)[:, 0].mean() > np.argwhere(m)[:, 0].mean(), "below the fin"
    assert not (refl & m).any()
    assert img[refl].mean() < 0.6 * img[m].mean(), "dimmer than the fin itself"
    wake = r.fin_wake(t)                                   # light on the water, (hs, ws)
    px, py = r.fin_position(t)
    col = int(r.ws / 2 + 2 * r.f * px)
    row = int(r.hs / 2 - r.f * py)
    L = max(int(r.lake_fin_size()[1] * 2 * r.f), 2)        # a fin's length, in sub-samples
    behind = wake[row - 3:row + 8, max(0, col - 4 * L):col - L].mean()
    ahead = wake[row - 3:row + 8, col + 2 * L:min(r.ws, col + 5 * L)].mean()
    assert behind > 3 * ahead + 1e-3, (behind, ahead)
    # the wake fans out: wider further behind
    near = (wake[:, max(0, col - 2 * L):col - L] > 0.05).any(axis=1)
    far = (wake[:, max(0, col - 5 * L):col - 4 * L] > 0.05).any(axis=1)
    assert far.sum() > near.sum(), (far.sum(), near.sum())


def test_the_fin_rises_glides_and_sinks():
    r = bloom.Renderer(120, 40)

    def size(t):
        return 0 if r.fin_position(t) is None else _fin(r, t)[1].sum()
    a, b = bloom.FIN_DRIFT
    assert size(a + 0.1) < 0.3 * size(31.0), "it rises out of the water"
    assert size(b - 0.1) < 0.3 * size(31.0), "it slips back under"
    assert r.fin_position(bloom.COLLAPSE[0] + 1.0) is None, "gone before the moon dies"


def test_the_fin_glides_smoothly():
    r = bloom.Renderer(120, 40)
    real = np.arange(33.0, 42.0, 1 / 30)
    ts = [r.story_time(x) for x in real]
    ts = [t for t in ts if bloom.FIN_DRIFT[0] + 1.6 <= t <= bloom.FIN_DRIFT[1] - 1.6]
    assert len(ts) > 30
    cs = []
    for t in ts:
        _, m, _ = _fin(r, t)
        cs.append(np.argwhere(m).mean(axis=0))
    step = np.linalg.norm(np.diff(np.array(cs), axis=0), axis=1)
    assert step.max() < 2.0, ("the fin jumps", step.max())
    assert np.abs(np.diff(step)).max() < 1.5, "no lurches"


def test_the_moon_collapses_into_a_white_dot():
    r = bloom.Renderer(120, 40)
    calm, draining = r.render(33.0), r.render(36.6)
    sat = lambda f: (f.bg.max(axis=2) - f.bg.min(axis=2)).mean()
    assert sat(draining) < 0.6 * sat(calm), "the navy drains away"
    dot = r.render(bloom.COLLAPSE[1] - 0.05)
    lit = dot.fg.max(axis=2) > 40
    assert 1 <= lit.sum() <= 10, f"only a point of light is left ({lit.sum()})"
    y, x = _brightest_cell(dot)
    rgb = dot.fg[y, x]
    assert rgb.min() > 200 and rgb.max() - rgb.min() < 30, f"white: {rgb}"
    assert dot.bg.max() < 8, "on black"


def test_the_dot_streaks_back_with_a_tail_and_lands_on_the_shark_tail_tip():
    r = bloom.Renderer(120, 40)
    mid = r.render(39.0)
    lit = mid.fg.max(axis=2) > 25
    ys, xs = np.nonzero(lit)
    assert lit.sum() >= 4 and np.ptp(xs) >= 4, "a comet tail behind the dot"
    ty, tx = _cell_of_world(r, r.tail_tips(0.0)[0], 0.0)
    my, mx = (r.hs / 2 - r.moon_geometry(38.0)[1] * r.f) / 2, (r.ws / 2 + 2 * r.f * r.moon_geometry(38.0)[0]) / 2
    by, bx = _brightest_cell(mid)
    assert min(mx, tx) - 2 <= bx <= max(mx, tx) + 2, "on its way from the moon to the shark"
    for t in (bloom.CYCLE - 0.01, 0.0):
        y, x = _brightest_cell(r.render(t))
        assert abs(y - ty) <= 2 and abs(x - tx) <= 3, (t, (y, x), (ty, tx))


def test_light_runs_up_the_shark_from_its_tail_tip():
    r = bloom.Renderer(120, 40)
    t = 1.8
    f = r.render(t)
    lit = f.fg.max(axis=2) > 25
    ys, xs = np.nonzero(lit)
    ty, tx = _cell_of_world(r, r.tail_tips(t)[0], t)
    hy, hx = _cell_of_world(r, r.shark_head(t)[0], t)
    d_tail = np.hypot(ys - ty, (xs - tx) / 2).mean()
    d_head = np.hypot(ys - hy, (xs - hx) / 2).mean()
    assert d_tail < d_head, "revealed from the tail first"
    assert lit_cells(r.render(5.0)) > 2 * lit.sum(), "then the whole shark"


def test_the_loop_closes_seamlessly():
    r = bloom.Renderer(120, 40)
    end, start = r.render_at(bloom.LOOP - 1 / 30), r.render_at(0.0)
    (y0, x0), (y1, x1) = _brightest_cell(end), _brightest_cell(start)
    assert abs(y0 - y1) <= 2 and abs(x0 - x1) <= 3, "the dot is where the next loop begins"
    for f in (end, start):
        assert f.fg.mean() < 3 and f.bg.mean() < 1, "a single light on black"


def test_the_ending_survives_tiny_windows():
    for w, h in ((1, 1), (2, 2), (3, 3), (20, 8)):
        r = bloom.Renderer(w, h)
        for t in (10.0, 18.0, 23.0, 24.5, 25.5, 26.0, 27.0, 28.2, 29.0, 29.25, 30.5, 30.75, 33.0, 37.0, 38.15, 39.5):
            f = r.render(t)
            assert np.isfinite(f.fg).all() and f.fg.max() <= 255
        for t in (27.0, 31.0, 35.5):                       # the shark fin, even off-screen
            assert np.isfinite(r.fin_wake(t)).all()
            img, m, refl = r.lake_fin(t, *r.fin_position(t))
            assert img.shape == (r.hs, r.ws, 3) and np.isfinite(img).all()


def test_the_fin_never_crosses_the_title():
    """The fin swims below the title on every screen shape the web player uses,
    and is still there to see."""
    for w, h in bloom.web_grids() + [(120, 40), (80, 24)]:
        r = bloom.Renderer(w, h)
        big, top, _, _, _ = r.ending_layout()
        name_row = top + (6 if big else 1) + 3
        for t in (31.8, 32.6, 33.6):
            cells = r.moon_scene(t, 1.0)[5]
            assert cells.sum() >= 3, (w, h, t, cells.sum())
            assert np.argwhere(cells)[:, 0].min() > name_row, (w, h, t)


# --- the way out of the lily: through its throat, through its galaxy, to the moon --

STREAKS = set("-|/\\")


def _streak_cells(f):
    return np.isin(f.ch, list(STREAKS))


def test_we_fly_through_the_throat_into_streaming_stars():
    """Mid-way, the flower has opened like a tunnel around us and the galaxy inside
    it streams past: streaks pointing out from the centre of the screen."""
    r = bloom.Renderer(120, 40)
    f = r.render(25.8)                                 # mid-warp: the petals gone, the moon not yet
    s = _streak_cells(f)
    assert s.sum() > 40, s.sum()
    ys, xs = np.nonzero(s)
    dy, dx = (ys + 0.5 - 20) * 2.0, xs + 0.5 - 60            # a cell is twice as tall as wide
    ang = np.degrees(np.arctan2(-dy, dx)) % 180
    want = {"-": 0, "/": 45, "|": 90, "\\": 135}
    err = np.array([min(abs(a - want[c]), 180 - abs(a - want[c])) for a, c in zip(ang, f.ch[s])])
    far = np.hypot(dy, dx) > 6
    assert (err[far] < 30).mean() > 0.75, "they point away from the centre, like a warp"
    # the middle of the screen is open: we are through the flower, not looking at it
    mid = f.fg[14:26, 45:75].mean(axis=2)
    assert (mid > 140).mean() < 0.15


def test_the_warp_swells_and_eases_off():
    r = bloom.Renderer(120, 40)
    a, b = bloom.WARP
    ts = np.linspace(a, b, 400)
    trav = np.array([r.warp_travel(t) for t in ts])
    v = np.diff(trav) / np.diff(ts)
    assert (v >= -1e-9).all(), "always forward"
    assert v[:8].max() < 0.15 * v.max() and v[-8:].max() < 0.15 * v.max(), "starts and ends gently"
    counts = [_streak_cells(r.render(t)).sum() for t in (a - 0.2, (a + b) / 2, b + 0.3)]
    assert counts[0] < 0.2 * counts[1] and counts[2] < 0.2 * counts[1], counts


def test_one_star_grows_into_the_moon():
    r = bloom.Renderer(120, 40)
    ymax = r.hs / (2 * r.f)
    R_final = r.ending_layout()[4]
    ts = np.arange(24.6, 31.4, 0.05)
    geo = np.array([r.moon_geometry(t) for t in ts])
    R, my = geo[:, 2], geo[:, 1]
    assert R[0] < 0.08 * R_final, "a star at first"
    born = ts <= 27.4
    assert (np.diff(R[born]) >= -1e-9).all(), "it only grows while it is born"
    assert abs(my[0]) < 0.12 * ymax and abs(geo[0, 0]) < 1e-6, "born where we were heading"
    assert my[-1] > my[0] + 0.2 * ymax, "then rises into the sky"
    assert np.abs(np.diff(R)).max() < 0.06 * R_final and np.abs(np.diff(my)).max() < 0.03 * ymax, "no jumps"


def test_the_lake_rises_out_of_mist_without_a_hard_line():
    r = bloom.Renderer(120, 40)
    ts = np.arange(24.6, 31.4, 0.05)
    hz = np.array([r.moon_geometry(t)[3] for t in ts])
    ymax = r.hs / (2 * r.f)
    assert hz[0] < -ymax, "the water starts below the screen"
    assert (np.diff(hz) >= -1e-9).all() and np.abs(np.diff(hz)).max() < 0.03 * ymax, "it rises smoothly"
    f = r.render(28.0)
    row = f.bg.mean(axis=(1,)).sum(axis=1)               # background brightness per row
    hz_row = int((r.hs / 2 - r.moon_geometry(28.0)[3] * r.f) / 2)
    near = row[max(0, hz_row - 4):hz_row + 4]
    assert np.abs(np.diff(near)).max() <= 16, ("a soft horizon: ~5 levels a channel per row", np.diff(near))
    assert row[hz_row - 1:hz_row + 1].mean() > row[max(0, hz_row - 10)] + 3, "a glow of mist on the water"


def test_the_colours_drift_instead_of_jumping():
    """From the throat opening to the night: the frame's overall colour changes
    gradually (the old crossfade moved ~19 levels in a quarter second)."""
    r = bloom.Renderer(100, 32)
    start = next(x for x in np.arange(25.0, 40.0, 1 / 60) if r.story_time(x) >= bloom.TUNNEL[0] + 0.25)
    real = np.arange(start, start + 9.0, 1 / 15)
    means = np.array([(lambda f: np.r_[f.fg.mean(axis=(0, 1)), f.bg.mean(axis=(0, 1))])(r.render_at(x))
                      for x in real])
    win = means[: len(means) // 4 * 4].reshape(-1, 4, 6).mean(axis=1)   # ~quarter-second looks
    step = np.abs(np.diff(win, axis=0)).max(axis=1)
    # no faster than the dive itself brightens as we close in (~18): a fade, not a cut
    assert step.max() < 24.0, (step.max(), real[4 * int(step.argmax())])


# --------------------------------------------------------------------------
# Grain: short runs laid into the texture for a moment
# --------------------------------------------------------------------------
def _find_word(f, word):
    """(row, col) of word written left to right in the frame's glyphs, or None."""
    for y, row in enumerate(f.ch):
        x = "".join(row).find(word)
        if x >= 0:
            return y, x
    return None


def test_the_grain_appears_in_the_film():
    r = bloom.Renderer(120, 40)
    assert len(bloom.GRAIN) >= 3, "in several places"
    words = [w for _, _, w, _ in bloom.GRAIN]
    assert all(part in words for part in bloom.SIGNATURE.split())
    for a, b, word, _ in bloom.GRAIN:
        assert b < bloom.TITLE_RISE[0] or a > bloom.TITLE_RISE[1], "never beside the visible title"
        f = r.render((a + b) / 2)
        at = _find_word(f, word)
        assert at is not None, (word, a, b)
        assert _find_word(r.render(a - 0.6), word) is None, "only for a moment"


def test_the_grain_blends_in():
    """Its letters keep the colour of the texture they sit in and replace only
    glyphs that were already there: no box, no gap, nothing brighter."""
    r = bloom.Renderer(120, 40)
    for a, b, word, _ in bloom.GRAIN:
        t = (a + b) / 2
        f = r.render(t)
        y, x = _find_word(f, word)
        cells = [x + i for i, c in enumerate(word) if c != " "]
        assert all(f.ch[y, c] != " " for c in cells)
        lum = f.fg.mean(axis=2)
        around = np.r_[lum[y, max(0, x - 4):x], lum[y, x + len(word):x + len(word) + 4],
                       lum[max(0, y - 1), x:x + len(word)], lum[min(r.h - 1, y + 1), x:x + len(word)]]
        assert abs(lum[y, cells].mean() - around.mean()) < 40, (word, lum[y, cells].mean(), around.mean())
        # the same moment without the name differs only in those letters
        plain = bloom.Renderer(120, 40)
        plain.lay_grain = lambda f, t: None
        g = plain.render(t)
        diff = f.ch != g.ch
        assert diff.sum() <= len(word.replace(" ", "")) and not diff[:, :x].any()
        assert np.array_equal(f.fg, g.fg), "same colours: only the letters change"


def test_the_grain_survives_small_windows():
    for size in ((80, 24), (68, 74), (154, 33), (40, 12)):
        r = bloom.Renderer(*size)
        for a, b, word, _ in bloom.GRAIN:
            r.render((a + b) / 2)                      # never crashes, even with no room for it


def test_the_grain_holds_still():
    """Through its moment a run keeps its place, so it never flickers about."""
    r = bloom.Renderer(109, 46)
    for a, b, word, where in bloom.GRAIN:
        found = [_find_word(r.render(t), word) for t in np.linspace(a, b, 12)[1:-1]]
        found = [p for p in found if p is not None]
        assert found, word
        moves = sum(p != q for p, q in zip(found, found[1:]))
        assert moves <= len(found) // 2, (word, found)


def test_the_grain_cannot_be_read_in_the_source():
    """The words laid into the texture appear nowhere as plain text in the code."""
    words = {w for _, _, w, _ in bloom.GRAIN}
    here = os.path.dirname(os.path.abspath(__file__))
    for path in ("bloom.py", "test_bloom.py"):
        src = open(os.path.join(here, path), encoding="utf-8").read()
        assert not any(f'"{w}"' in src or f"'{w}'" in src for w in words), path
