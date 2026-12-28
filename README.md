# kernel-fnirs-analysis

How do people's brains follow a movie, measured with Kernel Flow2 time-domain fNIRS?
The aim is to see how much of what [Nishimoto et al. (2011)](https://pubmed.ncbi.nlm.nih.gov/21945275/)
(Jack Gallant's lab) found with fMRI survives in a slower, blurrier blood-oxygen signal.

## What we found

1. **Viewers are in sync, weakly.** Two viewers' signals barely correlate (average r = 0.0025 at
   visit 5), but the average of 150 viewers predicts the average of another 150 (r = 0.20 across
   the head). This is far above a time-shifted null.
2. **A held-out viewer's position in the film can be decoded, but partly by the clock.** For 20 s
   chunks at visit 5, accuracy was 10.3% against 5.6% by chance. The same decoder scored 7.2% on
   the same 60 people at the same elapsed time *with no film*. The 3-point difference is the part
   that may be about the film (paired p = 0.016).
3. **Scalp channels decode as well or better** (14.3%), and hardly drop without the film (13.0%).
   Much of what is shared between people is therefore not brain activity.
4. **We did not reproduce the Gallant result.** Brightness and motion did not predict the signal
   over visual cortex. Color seemed to at visit 5, but that comes entirely from the red and purple
   ending: it vanishes when the ending is removed, and did not repeat at visit 6.

![Decoding with and without a film](figures/clock_control.png)

*Trained on 240 other viewers, tested on 60. First 30 s of film dropped. Bars show standard error.*

![Feature models](figures/feature_models.png)

*How well each film feature predicts the signal at the back of the head, in left-out film time and
left-out viewers. First 30 s dropped. p compares with the same features shifted in time.*

## The film

*Inscapes* (Vanderwal et al. 2015), a 7-minute abstract animation, split at its natural cuts.
Values are averages over each section.

| section | from | brightness | color strength | motion (frame change) | sharpness |
|---|---|---|---|---|---|
| white dot, smooth object | 0:00 | 32 | 8 | 0.28 | 0.031 |
| spiky balls and shards | 0:43 | 39 | 13 | 0.80 | 0.056 |
| disintegrating into particles | 2:02 | 38 | 12 | 2.87 | 0.077 |
| tubes forming | 3:57 | 39 | 11 | 1.49 | 0.057 |
| underwater, white objects | 4:56 | 19 | 10 | 0.94 | 0.090 |
| red and purple | 6:18 | 40 | 43 | 0.54 | 0.027 |

Each section has a distinct profile, but strong color occurs only once, at the very end.

![Film features](figures/film_features.png)

## Section decoding

Chance is 1 in 6 for the full film at visits 5 and 6. Accuracy for one held-out viewer:

| visit | viewers | all six sections | without the first 30 s and the ending (4 sections, chance 25%) |
|---|---|---|---|
| 5 | 300 | 26.1% (p < 0.001) | 32.3% (p < 0.001) |
| 6 | 109 | 21.1% (p = 0.002) | 22.7% (not above chance) |

At visit 5 the first and last sections carry most of it (55% and 50% correct; the middle four were
8 to 16%). The real cuts were not reliably better than the same cuts slid along the film
(p = 0.10 and 0.07).

## The time trap: which safeguards passed

| check | outcome |
|---|---|
| Remove slow drift (0.01 Hz high-pass) | Section accuracy falls from 40% to 26% at visit 5 (removing the scalp signal contributes a little), so drift was a large part of it |
| Same elapsed time, no film | Partly fails: still above chance (7.2%) |
| Rest before the film | Fails: rest matches a film section as confidently as film does, and viewers are in sync during rest too |
| Remove scalp signal | Helps, but scalp-only channels still decode well |
| Decoding tracks film features | Fails: moments that look alike do not produce more similar signals |

The photon arrival-time signal in the scalp channels follows nearly the same curve at every visit
(r = 0.76 to 0.96 between visits over the front and rest of the head, 0.31 to 0.87 at the back). That would fit headsets warming up or a
shared body response to starting a recording. We have not established which.

## Limits

- One film, seen once in one order. Six sections are too few to separate brightness, color,
  motion and position from one another. Gallant's lab used hours of varied clips per person.
- The no-film recordings are people doing tasks, which could itself lower their score, so the
  3-point film effect may be overstated.
- We assumed the dataset's film starts at the start of the original file. Visits line up with
  one another at zero lag, but the dataset does not state it.
- Head regions use each headset's nominal positions, not measured ones.
- Many tests were run; p-values near 0.05 should be read as hints.

## Method

- **Data:** [OpenNeuro ds009191 v1.0.1](https://openneuro.org/datasets/ds009191/versions/1.0.1),
  task `restinscape` (30 s rest, then the film). 755 recordings: 198 and 148 at visits 1 and 2
  (186 s of film), 300 and 109 at visits 5 and 6 (405 and 418 s). Control: 60 `cognitivebattery`
  recordings from visit 5.
- **Signal:** oxygenated and deoxygenated hemoglobin from light intensity and from mean photon
  arrival time, 15 to 35 mm channels, motion-corrected, averaged into 80 head regions at 2 Hz.
  Drift and four scalp components (channels under 10 mm) are regressed out.
- **Decoding:** each viewer is compared with the average of the others; a segment is correct when
  its best match is itself.
- **Feature models:** ridge regression on brightness, color or motion (motion-energy filters after
  Nishimoto et al.) with a blood-response delay, tested on left-out film time and viewers.

## Running it

```
pip install -r requirements.txt            # ffmpeg is also needed
python -m fnirs_movie.preprocess 4         # streams the recordings, keeps region averages
python -m fnirs_movie.features             # brightness, color, sharpness, motion
for v in ses-1 ses-2 ses-5 ses-6; do python -m fnirs_movie.run $v; done
python -m fnirs_movie.run transfer         # train at visit 5, test other people at 1 and 2
python -m fnirs_movie.clock                # the no-film control
python -m fnirs_movie.visual               # visual cortex on its own
python -m fnirs_movie.figures
```

Numbers behind every statement are in `results/`. The film is copyright Yale University
([source](https://www.headspacestudios.org/inscapes)) and is downloaded, not stored here.
