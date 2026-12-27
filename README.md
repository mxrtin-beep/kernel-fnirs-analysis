# kernel-fnirs-analysis

How do people's brains follow a movie, measured with Kernel Flow2 time-domain fNIRS?
The aim is to see how much of what [Nishimoto et al. (2011)](https://pubmed.ncbi.nlm.nih.gov/21945275/)
(Jack Gallant's lab) found with fMRI survives in a slower, blurrier blood-oxygen signal.

**Status: in progress.** Preprocessing is running; no results yet.

## Data

- Brain data: [OpenNeuro ds009191 v1.0.1](https://openneuro.org/datasets/ds009191/versions/1.0.1),
  task `restinscape`: 30 s of rest, then the abstract film *Inscapes*. 755 recordings.

  | visit | recordings | film shown |
  |---|---|---|
  | ses-1 | 198 | 186 s |
  | ses-2 | 148 | 186 s |
  | ses-5 | 300 | 405 s |
  | ses-6 | 109 | 418 s |

- Film: the original 420 s file from its [authors](https://www.headspacestudios.org/inscapes)
  (Vanderwal et al. 2015). It is copyright Yale University and is downloaded, not committed.

## Questions

1. Are different viewers' brains in sync during the film?
2. Can a decoder tell which segment of the film someone is watching, trained only on other people?
3. Do brightness, color and motion predict the signal, and where on the head?

## Guarding against the time trap

Everyone sees the film once, in the same order, so film position and elapsed time are the
same number. The safeguards are high-pass filtering, scalp regression with short channels,
the rest period as a no-film test, and comparing the film's real features with time-shifted ones.

## Running it

```
pip install -r requirements.txt        # ffmpeg is also needed
python -m fnirs_movie.preprocess 4     # streams about 43 GB, keeps only region averages
python -m fnirs_movie.features         # brightness, color, motion of the film
```
