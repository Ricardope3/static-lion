# The static lion

The small neural network from the film **The AI Is 99.99% Sure This Static Is a Lion** (The Numbers Are Real).

It learns nine drawings (lion, teapot, mushroom, umbrella, hammer, violin, bus, snail, banana) and must always answer with one of those nine names. Then it is shown pure static, and a giraffe. It is a toy, written from nothing with numpy, and every number the film calls "my machine" comes from here.

## Run it

```
bash run.sh
```

It needs node, ffmpeg and Python 3 with numpy, and takes about three minutes. The first run downloads one drawing library with npm. Your numbers replace the ones in the `.json` files. They come out a little different on another computer: we tried it, and the story stayed the same (the giraffe was a violin 80 times out of 100 instead of 81).

## What is in it

| File | What it does |
|---|---|
| `things.js` | draws the nine things, and five that are on no list |
| `net.py` | the network: trains it, asks it about static, searches static until it says lion at 99.99 %, adds a tenth answer, "no idea" |
| `five.py` | five networks with the same lessons and another start: do they agree? |
| `again.py` | is the story luck? The same tests with five other starts |
| `open.py` | how often is static that nobody searched already 99.99 % something? |
| `real.py` | not part of `run.sh`: saves the exact pictures marked REAL in the film |
| `*.json` | the numbers used in the film |

If yours takes the giraffe for something other than a violin, tell me what in the comments of the film.
