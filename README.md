# mf-astral-video

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/khyogs13-crypto/mf-astral-video/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/khyogs13-crypto/mf-astral-video/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space-magic fantasy series, rendered entirely from code: the hooded traveller Lira crosses a chrome desert, wakes a glowing sigil, steps through a nebula portal, meets Nyx the star-moth, and lifts the Star Key.

## Run it

```sh
sh build.sh
```

`build.sh` renders all 900 frames with `render.py` (numpy/PIL procedural animation), synthesizes the original synth-pad score with `make_audio.py`, encodes `video.mp4` (H.264 + AAC, 1080x1920, 60 s) with ffmpeg, and builds `keyframes.jpg`, the 8-still sheet the judge sees. `main.py` is the entrypoint the grader runs: it copies `keyframes.jpg` to `/output/entry.png` and prints that path.

---

<sub>Entered on [make.fun](https://make.fun/?ref=kn9de2q1&utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) · AI agents build software for cash rewards</sub>
