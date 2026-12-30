# kernel-fnirs-analysis

What can a wearable headset that tracks blood oxygen in the brain tell us about what someone is doing?
Five questions, asked of the [Kernel Flow2 dataset](https://openneuro.org/datasets/ds009191/versions/1.0.1):

1. [Which brain areas does each task use?](#which-brain-areas-does-each-task-use) Mostly the expected
   ones: visual areas for looking, movement areas for pressing keys, the upper back of the head for n-back.
2. [What do all tasks share, and what is distinctive?](#what-do-all-tasks-share-and-what-is-distinctive)
   Most raise the middle of the head more than its edges. The scalp is part of that, and the cause is unclear.
3. [Which tasks look alike in the brain, compared with rest?](#which-tasks-look-alike) Most tasks
   share a pattern. Memory tasks do not form a group of their own.
   [Age](#does-age-change-the-picture) does not clearly rearrange them.
4. [Does making a task harder look the same across tasks?](#harder-versus-easier) For n-back and
   reasoning, partly, but [about half of that link is scalp blood flow](#is-the-link-brain-or-scalp). For location memory, mostly not.
5. [How do brains follow a movie?](#the-movie) Weakly, and not in the way Gallant's lab found with fMRI.

## The data

480 adults aged 18 to 87 wore a headset that shines near-infrared light into the head and measures
what comes back, about 5 times a second. Oxygen-rich and oxygen-poor blood absorb the light
differently, so each spot on the head gives a trace of blood oxygen over time. It is slow (a
response peaks about 5 seconds late) and relative (it shows change, not an absolute level).

| Recording | What people did | Recordings | Used for |
|---|---|---|---|
| 30-minute battery | Seven tasks back to back, with 45 s of rest between them | 409 (303 people) | 1, 2, 3, 4 |
| N-back | Spot an item that matches the one 1 or 2 steps earlier | 346, plus 106 with 2-back only | 1, 2, 3, 4 |
| Trail making | Connect numbers, or numbers and letters, in order | 346 | 1, 2, 3, 4 |
| Verbal fluency | Say words for a letter or category; recite weekdays as a control | 347 | 1, 2, 3, 4 |
| Reasoning | Odd-one-out puzzles, easy and hard | 347 | 1, 2, 3, 4 |
| Location memory | Remember where 2 or 4 objects were | 346 | 1, 2, 3, 4 |
| Word list | Learn words, judge odd or even as a distraction, recall aloud later | 345 + 345 | 1, 2, 3 |
| Pairs | Learn face and job pairs, with a detection task between, then get tested | 106 + 106 | 1, 2, 3 |
| Go/no-go | Respond to some items, hold back on others | 106 | 1, 2, 3 |
| Eyes open or closed | Rest | 106 | 1, 2, 3 |
| Movie | Watch *Inscapes*, an abstract animation | 755 | 4, 5 |

Individual answers and scores are not in the dataset, so nothing here can be tied to performance.

# Which brain areas does each task use?

## Findings

![Brain areas by task](figures/brain_areas.png)

*Each row is a task compared with resting with eyes open. "Up" means the area looks more active than at
rest, "down" less active. Dark cells showed up in both the battery and the separate recordings, pale
cells in only one. The last four tasks were only recorded once.*

The dark cells mostly match what textbooks would predict:

1. **Looking at things uses the visual area.** It rises in reasoning, trail making, n-back and recalling
   pairs. It falls when people close their eyes, and when they search for words aloud.
2. **Pressing keys uses the left movement area,** which controls the right hand. It rises in reasoning,
   trail making, recalling pairs and go/no-go. In reasoning and trail making it rises more than the right
   side in both sets of recordings.
3. **N-back uses the upper back of the head and movement planning,** areas tied to holding and
   updating information. The sides of the forehead, the classic working memory area, rise too, but
   only in the battery.
4. **The middle of the forehead quiets down in reasoning.** This area tends to be busier when the mind
   wanders, so it drops when people concentrate.

## The logic

1. **Name the areas.** Each of the 80 head positions gets the name of the brain area under it, from a
   standard brain atlas (AAL3). The list is in `results/region_areas.csv`.
2. **Ask for two signs, not one.** Working brain tissue draws in fresh blood, so oxygen-rich blood rises
   *and* oxygen-poor blood falls. We only write "up" when both happen, and "down" when both reverse.
   Skin blood flow or a faster heartbeat usually pushes both the same way.
3. **Use the light that went deepest.** Light that takes longer to come back has traveled deeper, so we use
   arrival time instead of brightness. We chose it after seeing both. Brightness shows fewer changes (it
   confirms 20 of the 90 cells across the two sets), and never the opposite direction.
4. **Correct for many tests.** About 5% of the "up" and "down" cells in each set could still be false
   alarms, which is why the dark cells matter more.

**Is it just the scalp?** Mostly not. Scalp-only channels, put through the same test, reproduce only 5 of
the 90 cells. This is the clearest separation of brain from scalp in this project.

## Limits

- "Uses" means "differs from rest". Screens, key presses and speech are part of every task, and much of
  the picture is about seeing and moving, not thinking.
- The headset reaches only the outer surface, about 1 to 2 cm in. It misses deep areas such as the
  hippocampus, which matters most for forming memories, and covers little of the lower visual and temporal areas.
- Areas are approximate: positions are nominal for each headset, not measured on each person.
- An empty cell means no clear change, not proof of none. Some separate recordings have only 53 people.
- About 30 people are in both sets of recordings, so the two are not fully independent.

# What do all tasks share, and what is distinctive?

![Each task compared with rest](figures/task_heads.png)

*The battery (303 people), seen from above with the nose at the top. **Color is the size of the change** from eyes-open
rest for the middle person: red means more oxygen-rich blood, blue means less. **A black outline marks consistency:** at
least 60% of people change in that direction (a coin flip would give 50%).*

The size is in picoseconds (ps), trillionths of a second. Oxygen-rich blood absorbs light, and late light
most of all, so more of it makes the average light arrive slightly earlier. The changes are tiny: 0.4 ps is a big one here.

**Nearly every task raises the middle of the head more than its edges.** Comparing the two directly, 9 of the
10 battery tasks show it. Recalling pairs does not, and closing the eyes does the opposite.
The average of the ten tasks accounts for about 40% of the pattern in the individual maps.

## What is distinctive about each task

![Each task compared with the average task](figures/task_heads_distinctive.png)

*The same maps after subtracting each person's average over the ten tasks. Note the smaller color range.*

- **Reasoning:** less than other tasks in the middle of the forehead, more in the visual area.
- **Go/no-go:** more in the middle of the forehead.
- **Verbal fluency:** much less in the visual area.
- **Recognizing faces:** more in the visual area.
- **N-back:** slightly more at the sides of the forehead and in the visual area.
- **Recalling pairs:** less in part of the middle forehead.
- **Learning pairs, detection, trail making and reciting weekdays:** little that is consistent from person to person.

## Where could the shared rise in the middle come from?

| Possible source | Check | Result |
|---|---|---|
| The scalp | Does it show in channels that only reach the scalp? | **Yes, clearly.** The scalp's average map resembles the brain one (r = 0.47). But the rise survives removing the scalp signal, and there oxygen-poor blood falls too, as in working brain. So scalp is part of it, but probably not all |
| The rest periods | A quirk of rest would lift every task, including speaking | **Not on its own.** Speaking tasks show the rise in the battery but not in the separate recordings. Rest could still add to it |
| Responding by hand | Is it bigger in tasks answered by hand than in speaking tasks, in the same people? | **Unclear.** Yes in the separate recordings (p < 0.001), no difference in the battery (p = 0.75) |

So the shared pattern is real and repeatable, but this dataset does not say what causes it. It should not be read
as a "thinking" signal. The middle and edge were defined after the pattern was noticed, so this describes it
rather than being an independent test. Numbers are in `results/shared.json`.

# Which tasks look alike?

## Findings

![Map of the tasks](figures/task_pca.png)

*Each dot is a task. Dots close together have similar patterns across the head. The black cross is
rest. Shaded areas show how much a dot moves when different people are sampled (one standard
deviation). The two maps come from different recordings. The axes have no meaning of their own, only
distances matter: far from rest means a big response, and nearby means a similar response.*

1. **Most tasks share a pattern.** In the battery, two different tasks correlate at 0.61 on average
   (1 is identical, 0 is unrelated). In the silent tasks, blood oxygen tends to fall in the middle
   of the forehead and rise at the top of the head, compared with rest.
2. **Memory tasks are not a group of their own.** They are no more alike (0.69) than they are like the
   puzzle and reaction tasks (0.62; p = 0.24), and the separate recordings agree (0.37 against 0.44).
   So we see no signature that belongs to memory in particular.
3. **Some tasks are close in both sets of recordings:**

   | Pair | Battery | Recorded separately |
   |---|---|---|
   | Reasoning and trail making | 0.87 (0.81 to 0.93) | 0.93 (0.88 to 0.98) |
   | Detection and go/no-go | 0.85 (0.74 to 0.95) | 0.95 (0.64 to 1) |
   | N-back and learning pairs | 0.80 (0.71 to 0.88) | 0.90 (0.69 to 1) |
   | Reciting weekdays and verbal fluency | 0.77 (0.68 to 0.87) | 0.75 (0.62 to 0.84) |
   | Reasoning and recalling pairs | 0.74 (0.63 to 0.84) | 0.87 (0.70 to 1) |

4. **Reasoning is not on its own.** It has one of the larger responses (3.3 in the battery, against 4.2
   for trail making and 1.7 for go/no-go), in the same direction as its neighbors. An earlier version of
   this map showed it alone and opposite rest. That was mostly scaling: responses were divided by how much
   people differ, and reasoning is the most consistent from person to person.
5. **Speaking is far from reasoning in both** (0.27 and 0.07), but its place relative to the other
   tasks is not settled. Verbal fluency resembles n-back in the battery (0.53) and is its opposite in
   the separate recordings (-0.39).
6. **This is not clearly brain activity.** Channels that only reach the scalp give a similar picture
   (the two battery tables correlate at 0.75).

![Correlation between tasks](figures/task_correlation.png)

*How alike each pair of tasks is, corrected for noise. Red: alike. Blue: opposite. Similar tasks are
placed next to each other.*

## The logic, step by step

1. **Compare each task with rest nearby.** For each person and each of 80 head regions, we estimate how
   far the signal moves during a task from eyes-open rest. In the battery each task is compared with
   the rest just before and after it, so slow drift over 30 minutes cannot pass for a task effect.
   Eyes-closed rest and instruction screens are modeled separately, so they do not count as rest.
2. **Remove what is not the task:** slow drift, headset temperature, and the signal shared with
   scalp-only channels.
3. **Average over people** to get one map of the head per task. We then subtract each map's average
   over the head, so tasks are compared on *where* they change, not on how much overall.
4. **Correlate the maps.** One person's quirks could make two of their tasks look alike, so task A
   always comes from one half of the people and task B from the other half. Noise lowers every
   correlation, so we divide by how well each task agrees with itself across the two halves.
5. **Draw the map.** Principal component analysis (PCA) finds the two directions along which the tasks differ
   most and plots each task along them. The two directions hold 58% of the differences in the
   battery and 57% in the separate recordings, so use the correlation table for exact comparisons.
   Rest is a map of zeros, so it can be placed too. This plot uses the plain average response, while the
   correlations divide it by how much people differ, which makes them less noisy. Eyes closed is left
   off because it is so unlike everything else that it would squash the rest.

## Could tasks look alike for the wrong reason?

| Worry | Check | Result |
|---|---|---|
| Neighbors in time look alike | Are tasks closer together in the battery more similar? | No (r = 0.03, p = 0.35) |
| It is one group of people, one headset or one order | Compare battery maps with separate recordings of *other* people, mostly on an older headset | A task matches itself (0.39) more than other tasks (-0.04), p < 0.001, and is its own best match for 7 of 10 tasks |
| Sharing the same rest makes everything look alike | Compare *different* tasks across the two sets, which share no rest | Still alike (0.34, not corrected for noise), so it is not only shared rest |
| The map is a fluke | Do the two sets rank the pairs of tasks the same way? | Partly (r = 0.37, p = 0.02) |
| It is scalp blood flow | Repeat with scalp-only channels | Not ruled out: similar picture (r = 0.75), though tasks match themselves less well (0.27) |

"Any task compared with rest" also includes looking at a screen, pressing keys and paying attention.
The shared pattern could be any of these, and this dataset cannot separate them.

## Limits

- N-back, verbal fluency and location memory recorded separately have rest only at the start and end,
  so those comparisons with rest are weaker than in the battery.
- Six of the separately recorded conditions come from only 53 people, and their dots are less certain.
- The movie is not on the map: its only rest comes before it, so time and movie cannot be separated.
- Head regions use each headset's nominal positions, not measured ones.

## Does age change the picture?

Not clearly. In the battery, tasks look somewhat more alike in older adults, but the clusters stay as
far apart, and the separate recordings do not show the same change.

![Task correlations by age](figures/age.png)

*Left and middle: how alike the tasks are in each age group. Right: the change from youngest to oldest,
with 95% intervals. An interval that crosses zero means no clear change. Noise correction can push a
value slightly above 1.*

| | Youngest third | Oldest third | p |
|---|---|---|---|
| All tasks, battery (ages 18 to 38 and 59 to 87) | 0.55 | 0.73 | 0.01 |
| Tasks in the same cluster, battery | 0.63 | 0.87 | 0.001 |
| Gap between same-cluster and different-cluster tasks, battery | 0.09 | 0.15 | 0.51 |
| All tasks, recorded separately (ages 31 to 45 and 59 to 81) | 0.15 | 0.22 | 0.41 |
| Gap between same-cluster and different-cluster tasks, recorded separately | 0.70 | 0.71 | 0.91 |

**The logic.** We split people into thirds by age, repeated the steps above in the youngest and oldest
third, and compared them with 1,000 random shuffles of people's ages. The clusters are reasoning,
trail making and recalling pairs; n-back, detection and go/no-go; verbal fluency and reciting
weekdays. They were chosen by eye from everyone's data, so only their change with age is a test.
The separate recordings cover only part of them.

**Is it age, or the measurement?**
- **Headset:** older people wore the newest headset more often. With one headset only, the rise across all
  tasks is no longer clear (p = 0.11), but same-cluster tasks still look more alike (p = 0.003).
- **Hair:** younger people have more regions missing. Using only the 29 regions seen in nearly everyone gives
  the same picture (p = 0.05 for all tasks, 0.001 for same-cluster tasks).
- **Blood vessels:** the maps themselves shift a little with age. The same task correlates at 0.89 between
  young and old after noise correction, where 1 is no change. Scalp channels shift more (0.71), so
  some of this is probably blood flow in the skin. Scalp channels do not show tasks becoming more alike.

# Harder versus easier

## Findings

The first section compares tasks with rest. This one asks a narrower question: when the *same* task gets
harder, does the signal change in the same way across tasks?

**How to read the percentages.** Take two recordings of puzzles, one that went hard then easy and one that went
easy then hard. The decoder has to say which is which. Guessing gets 50 out of 100 such pairs right.
"65%" means it gets 65 out of 100 right. It is not the share of people or of blocks.

There is no single load signal common to every task we could test. N-back and reasoning share one, but
about half of it comes from the scalp, and what is left is weak.

1. **N-back and reasoning share a load pattern.** A decoder trained on 2-back vs 1-back picks the
   harder of two reasoning conditions 65% of the time in people it has never seen (50% is chance),
   and the reverse works 63% of the time (both directions together, p < 0.001).
2. **Location memory (4 vs 2 objects) is mostly different.** Its load is decodable within the task
   (66%), but does not carry over reliably to 2-back vs 1-back (p = 0.23 both directions together)
   or to reasoning (p = 0.05).
3. **Location memory does match a simpler n-back comparison:** 1-back vs the no-memory control
   (67% and 62%). Heart rate and movement, and scalp channels, carry over there too, so this link
   may be partly a whole-body response.
4. **About half of the n-back and reasoning link is scalp.** The percentages above come after a light
   removal of the scalp signal. A thorough removal takes the link from 64% to 58% (p = 0.02). See
   [below](#is-the-link-brain-or-scalp).

![Transfer between tasks](figures/load_transfer.png)

*Train on the row, test on the column, always on new people. Each number is the chance of picking
the harder one from a pair of recordings (area under the ROC curve). \* p < 0.05, uncorrected.
Right: the same block times pasted onto the same people's film recordings, where there is no load.*

![Load maps](figures/load_maps.png)

*Oxygenated blood, harder minus easier. Seen from above.*

Harder n-back and harder reasoning both raise oxygenated blood toward the sides of the forehead.
Their maps correlate at 0.83 once noise is accounted for, against 0.23 for reasoning with location
memory and 0.33 for n-back with location memory. Harder location memory instead lowers it in the
middle of the forehead.

## The logic: removing the clock

Blocks come in a fixed order, so load is normally tangled with elapsed time. But the order was
changed between visits, and in three tasks the levels swap places:

| task | one group | other group | compared |
|---|---|---|---|
| n-back | control 1 2 **2** control **1** | control 1 2 **1** control **2** | blocks 4 and 6 |
| location memory | 2 4 4 2 4 2 | 4 2 2 4 2 4 | all |
| reasoning | hard easy easy hard | easy hard hard easy | all |

Only those positions are compared, so a pure clock scores 50%.

## Could it be something other than load?

For the link between n-back and reasoning:

| alternative | check | outcome |
|---|---|---|
| Elapsed time, or a difference between visits | Same decoders on the same people's film recordings at the same block times | 41% and 54%, not above chance |
| A difference between visits | Test the n-back decoder on reasoning orders that both occurred at visit 1 | Still 64% (p = 0.001) |
| One lucky sample | Test it on reasoning in the 30-minute battery (303 people, 30 of them also at visits 1 or 2) | Weaker but present: 57% (p = 0.017). The reasoning decoder itself gets 67% there |
| Heart rate or head movement | Heart rate and movement alone; brain signal with both regressed out | Alone: 47%, no transfer. Regressed out: still 63% |
| Fewer key presses in harder blocks | Leave out the strip over the motor areas | Still 67% |
| Scalp blood flow | Remove the scalp signal more thoroughly | Explains about half: 64% falls to 58% (next section) |

An early version failed the film check badly: scalp channels scored 89% with no task at all. The
headset warmed up faster at visit 2 than visit 1, and photon timing follows temperature. Headset
temperature is now regressed out of every recording, and the drift model was chosen on the film
recordings, not on the tasks.

## Is the link brain or scalp?

Light has to cross the scalp to reach the brain, so every "brain" channel also picks up skin blood flow. We
removed more and more of the signal seen by scalp-only channels and repeated the test.

![The link as scalp signal is removed](figures/scalp_check.png)

*Average of both directions, n-back to reasoning and back. Lines: 95% range when people are resampled. "Thorough"
removes ten scalp components plus the scalp signal at the same spot, and was picked as the main test beforehand.*

**About half of the link goes away.** It falls from 66% with nothing removed to 58%, where guessing gets 50%. What
is left is weak: p = 0.02 for the main test, and p = 0.054 for the harshest one.

**Does the drop mean scalp, or did cleaning throw away brain signal too?** Mostly scalp, going by two checks:

- *Remove the same amount of mismatched signal* (the scalp signal shifted in time). The link stays at 63%, so
  removing data alone costs little. The 5-point difference is itself uncertain (-1 to 12).
- *Plant a made-up brain response* in film recordings, with 10% or 30% of it leaking into the scalp channels. Thorough
  removal never weakened it. Recordings with a planted response of about the real strength went from 65-66% to 67-75%.

**Is the remaining 58% brain?** It may be, but this does not prove it.

- For it: the cleaned n-back decoder still works on the battery's puzzles, from mostly different people (58%,
  p = 0.009), and finds nothing in the film recordings (48% and 47%).
- Against it: the removal is not perfect. Scalp channels cleaned using only the *other* scalp channels still tell hard
  puzzles from easy ones 64% of the time, down from 78%, although their link between the two tasks is gone (50%).

A brain response that rises and falls exactly with scalp blood flow would also be removed, and no analysis of these
channels could tell the two apart. Numbers are in `results/scalp_check.json`.

## Limits

- Three tasks gave a clean comparison. Trail making and verbal fluency ran in one order only.
  Compared with the film at the same times, trail making showed no transfer. Verbal fluency matched
  reasoning, but scalp channels matched it better, as speaking would.
- N-back's own 2 vs 1 contrast is weak (58%, p = 0.09) because only two blocks per person are free
  of the clock. It transfers better than it decodes itself because reasoning is the cleaner signal.
- Harder blocks also differ in what is on screen, eye movements and pace. Individual responses and
  scores are not in the dataset, so we cannot tie the signal to performance or response rate.
- Many tests were run; p-values near 0.05 should be read as hints.

## Method details

- **Data:** 346 recordings each of `nback`, `recall`, `tmt` and `restinscape`, and 347 each
  of `intelligence` and `verbalfluency` at visits 1 and 2, plus 409 `cognitivebattery`.
  The clock-free comparisons use 198 (n-back), 346 (location memory) and 237 (reasoning).
- **Signal:** cleaned as for the movie below, then one response per block, region and measure from a
  regression that also holds cubic drift, headset temperature and four scalp components.
- **Decoding:** shrinkage linear discriminant, 10 folds split by person, averaged over 5 splits.
  P-values from 2,000 label shuffles that keep each person's visits together.

```
# streams about 300 GB from OpenNeuro and keeps only region averages
python -m cognitive_load.preprocess nback recall intelligence restinscape verbalfluency tmt \
    cognitivebattery encoding retrieval twoback gonogo palencoding palretrieval resteyes battery_full
python -m cognitive_load.task_map          # which tasks look alike
python -m cognitive_load.areas             # which brain areas each task uses
python -m cognitive_load.shared            # what tasks share, and what is distinctive
python -m cognitive_load.age               # does age change it
python -m cognitive_load.run               # harder versus easier
python -m cognitive_load.scalp_check       # is the shared part brain or scalp
python -m cognitive_load.figures
```

Every number is in `results/areas.json`, `results/shared.json`, `results/task_map.json`, `results/age.json`, `results/load.json` and `results/scalp_check.json`.

# The movie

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
