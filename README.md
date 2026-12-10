# BLOOM

*An ASCII nocturne in blue.*  By Siddharth Nandy.

**[Watch it in your browser](https://siddharthmnandy.github.io/bloom/)**: works on phones, tablets and computers.

A 50-second looping animation that plays right in your terminal, drawn entirely
in coloured text characters but rendered from real 3D models with proper
lighting.

1. A point of white light glows on a shark's tail tip and runs up its body,
   revealing a great white gliding through moonlit water. It turns its eye to
   you and sweeps past the lens.
2. As its tail leaves the frame, the two tips of the tail fin draw out like
   dough, snap free and drift down like falling leaves into a bud. Four more
   petals grow inside it while a stem and leaves grow below.
3. The bud unfurls into a lily with glowing veins, freckled petals and a galaxy
   shining through them.
4. The lily turns its face to you and you sink into its throat, deep into the
   galaxy inside it. The throat darkens and crumbles away into stars that stream
   past you; one of them grows into a full moon as a lake rises out of the mist.
   The shark's dorsal fin rises and glides through the moon's reflection,
   trailing a wake, as the title rises out of the water.
5. The moon slowly collapses into a white point that streaks back to the
   shark's tail tip, and the loop begins again.

## Run it

Needs Python 3.9+ and numpy.

```bash
pip install numpy
python bloom.py
```

Press `Ctrl+C` to exit. It looks best in Windows Terminal (or any truecolor
terminal) at 120x40 or larger.

| Option | What it does |
|---|---|
| `--256` | 256-colour mode for older consoles |
| `--speed 0.5` | slow motion |
| `--start 35` | start partway in (seconds into the loop; 35 is the moon) |
| `--fps 30` | frame rate |
| `--export-html frames.html --times 2,8,13,20,30,33` | save still frames to an HTML page |
| `--export-web site/` | pre-render the whole loop into a web page that plays smoothly on any screen, phones too |

To watch it in a browser, export it and serve the folder:

```bash
python bloom.py --export-web site
python -m http.server --directory site 8000
```

then open http://localhost:8000.

## How it works

- Every character cell is shaded from 2x2 sub-samples of lit 3D geometry: the
  shark, each lily petal, the stem and leaves are point-sampled surfaces with
  key and rim lights, specular highlights, translucency and falloff to black.
- Partly covered edge cells use braille dots, for detail finer than a
  character.
- The moon is a sphere with lunar seas and craters at several scales, lit from
  the side so the craters stand out near the shadow line.
- The terminal player only redraws the cells that changed, so it stays smooth
  even in large windows.

## Tests

```bash
pip install pytest
python -m pytest test_bloom.py
```

The tests check the story beats (the reveal, the snap, the bloom, the moon,
the loop closing on itself), the smoothness of the motion, and the terminal
output.
