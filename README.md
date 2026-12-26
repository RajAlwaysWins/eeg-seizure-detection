# Detecting Seizures from Brain-Wave Recordings

A scalp electroencephalogram (EEG) records the brain’s electrical activity. Seizures can change the strength or rhythm of that signal, and similar changes can happen between seizures. I wanted to see whether a model could pick up seizure-related changes in recordings from people it hadn’t trained on.

I worked with excerpts from 22 people in the CHB-MIT dataset, which marks when each seizure starts and ends. The models score four-second pieces of EEG using features such as signal strength and how much activity falls in different frequency bands. I joined consecutive flagged pieces into alerts and checked them against the recorded seizure times.

I was interested in how many whole seizures the models would catch and how often they’d raise an alarm outside a seizure. I used short clips from around seizures and from seizure-free recordings, so the false-alarm rate describes those sampled hours.

[Interactive project page](https://rajalwayswins.github.io/eeg-seizure-detection/) · [Aggregate results](reports/metrics.json) · [Reproduce the study](#reproduce-the-study)

![Mean and range of average precision across held-out folds](docs/results.png)

## Results

The benchmark includes 22 people, 46 excerpts, and 10,350 four-second windows. Of those windows, 383 overlap an annotated seizure. The excerpts contain 23 annotated seizure events across 11.5 hours.

| Model | Mean window ROC-AUC | Mean window average precision | Seizures detected | False alerts per sampled hour |
| --- | ---: | ---: | ---: | ---: |
| Class-prior baseline | 0.500 | 0.037 | — | — |
| Logistic regression | 0.674 | 0.226 | 13 / 23 | 29.3 |
| Gradient boosting | 0.682 | 0.194 | 14 / 23 | 28.7 |

Logistic regression scored higher on mean window average precision, while gradient boosting detected one more event at its selected threshold. Both produced frequent false alerts. The result illustrates the difference between ranking short windows and detecting whole seizure events with a tolerable alert rate.

## Data and evaluation

- **Recording selection.** For each eligible case, take an excerpt of up to 15 minutes around the first annotated seizure in the first suitable seizure recording and an excerpt from the start of the first suitable seizure-free recording. Four common bipolar channels are required. One case lacked a usable excerpt pair under this rule. Case 21 and case 1 belong to the same person and share a fold.
- **Window features.** Nonoverlapping four-second windows are described by amplitude, average sample-to-sample change, and energy in five EEG frequency bands. A window is positive if it overlaps an annotated seizure.
- **Patient holdout.** Five grouped folds rotate through test duty. One other fold selects the decision threshold by maximizing window-level F1. The remaining three folds train the models. The script checks that no person overlaps the partitions.
- **Event scoring.** Adjacent positive windows within a clip form one alert. A seizure is counted as detected if at least one alert overlaps it. An alert that overlaps no seizure is false. The false-alert denominator is all sampled recording time.
- **Scope.** Sampling around annotated events changes the distribution compared with uninterrupted monitoring. Clip-level metrics describe this cohort and sampling design. They are not evidence of suitability for clinical use.

## Reproduce the study

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
uv sync --locked --python 3.12
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 uv run --locked python benchmark.py
uv run --locked python build_site.py
```

The benchmark retrieves annotations and the required byte ranges from PhysioNet on the first run, then reads local copies from the ignored `data/` directory. No EEG recordings, participant-level outputs, or downloaded files are published.

Dataset citation: [Guttag, CHB-MIT Scalp EEG Database v1.0.0](https://doi.org/10.13026/C2K01R) and [Shoeb’s thesis](https://hdl.handle.net/1721.1/54669).

## Related studies

An EEG can contain a seizure at a specific point in time, while the ECG project assigns one label to a whole recording. In both projects, I kept the people used for testing separate from the people used for training.

- [Blood–brain barrier prediction](https://rajalwayswins.github.io/blood-brain-barrier-prediction/)
- [ECG heart rhythm classification](https://rajalwayswins.github.io/ecg-heart-rhythm-classification/)
- [3D CT spleen segmentation](https://rajalwayswins.github.io/ct-organ-segmentation/)
