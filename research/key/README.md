# Key, tempo and stem-quality measurements (v1.6)

Research scripts behind `analyze_key()` in `app/analysis.py`. No audio and no datasets are stored here.

## Results
MIREX key score: 1 exact, 0.5 a fifth off (same mode), 0.3 relative, 0.2 parallel.

| | before (v1.5) | v1.6 |
|---|---|---|
| Key, EDM (mix only) | 0.456 (36 % exact) | 0.669 (59 % exact), 5-fold CV |
| Key, GTZAN | 0.551 (44 % exact) | 0.696 (63 % exact), 5-fold CV |
| Key, EDM, real app path (SCNet stems), 38 tracks | 0.416 (32 %) | 0.645 (58 %) |
| Tempo GTZAN, exact / within ½×, 2× | 71 % / 91 % | unchanged (no method found that helps) |

The shipped templates are trained on all 1,037 labelled tracks, so scores measured on these datasets with the app are
optimistic. The cross-validated figures above are on unseen tracks.

Findings:
1. The old chroma (energy-weighted `chroma_cqt` + Krumhansl) was the weak point. Log compression, spectral whitening, a
   tuning-aligned 36-bin CQT and learned major/minor templates (2 x 12 numbers + a minor bias, logistic regression) do
   much better.
2. The bass-histogram / chord-root resolver made the new key worse (0.645 -> 0.439), so the job no longer uses it.
3. The key from the harmonic part of the full mix beats the key from the summed stems (0.645 vs 0.558).
4. The top probability works as a confidence: 0.8+ is right 92 % of the time, 0.5-0.6 68 %, under 0.4 about 35 %. The
   true key is among the top 3 for 83 % of tracks.
5. Tempo: retuning the prior / keep threshold and a learned half/double classifier both stayed at 71 %.
6. Stems: Wiener re-mask, residual hand-back and channel-swap TTA do not help SCNet small; 50 % chunk overlap gives
   +0.1 dB at 2.3x the time. SCNet large vs small: drums +0.9, vocals +0.8, other +0.4, bass -0.4 dB at 4.5x the time.

## Datasets (get them yourself)
- GiantSteps key (Knees et al. 2015): 200 EDM previews used.
- GTZAN with Lerch key labels (837 labelled clips).
- GTZAN tempo annotations (Marchand / Böck).
- MUSDB18-HQ test set (6 songs, 60 s each, for stem SDR).

## Reproduce
The scripts are kept as they were run. They expect this folder at `/home/user/eval`, the app at `/home/user/stemlab`, and
the data under `/home/user/data` (`gsaudio/` + `gs_labels.tsv` as `filename<TAB>Eb minor`, `genres/`, `gtzan_key/`,
`gtzan_tempo_beat/`, `musdb/songs/`); edit the paths otherwise.

| step | command |
|---|---|
| cache the training features | `python feat11.py gs` and `python feat11.py gtzan` |
| cross-validate | `python cvvar11.py` (the "treble only" line is what ships) |
| confidence calibration, top-3 | `python calib11.py` |
| train and write the templates | `python train11.py` -> `key_templates11.json` |
| baseline, pipeline, tempo, stems | `run_eval.py`, `score.py`; `pipe_eval.py`, `score2.py`; `tempoexp.py`, `tempo2.py`; `sep_eval.py` |

`run_eval.py` and `pipe_eval.py` call the app's key functions, so the "before" numbers need the app at commit 79e4928.
`keyv2.py` is the 22.05 kHz prototype; the app and the training use the 11.025 kHz path of `feat11.py`.

## Known issue
When the strongest third of a semitone is the lowest-flat one (sub-bin 2, about 33 cents flat of the next note),
`key_features()` folds it into the semitone below, as the training features did. Such tracks are usually read a semitone
low. Correcting the roll for that case alone, with the same templates, on the cached training features (not
cross-validated): GTZAN 0.703 -> 0.729, EDM 0.670 -> 0.691. Fixing it should go with retraining.
