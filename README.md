# APAU U2-Dizi v2.1

An offline listening benchmark for a three-part Silk and Bamboo ensemble. The listener audits six Dizi-led mixes for release, attributes techniques to the Dizi or to the traditional Sheng and Erhu accompaniment, and makes five production and annotation decisions. APAU v3.1 / MU v2.6 assigns 70 points to deterministic program scoring and 30 to text judgments. [Locked design](DESIGN_U2_DIZI.md) · [简体中文](README.zh-CN.md)

## Audio and source audit

| Property | Measured result |
| --- | --- |
| WAV encoding and duration | 8 mono PCM_24 WAVs at 48,000 Hz, 94.80 s total |
| Part A | Six 3.80 s mixes, −18.00 dBFS RMS each, peaks from −3.61 to −2.01 dBFS |
| Part A masking AUCs | 0.625 below 400 Hz, 0.625 for >2.5 kHz / <1 kHz tilt, 0.375 flatness, 0.500 bandwidth, 0.500 crest factor |
| `scene_01` | 40.00 s at −1.50 dBFS peak, 12 required event rows and 2 optional trills |
| `scene_01` minimum event LBR | +1.051 dB overall, +1.051 / +1.059 / +1.621 dB at the three pitch anchors |
| `scene_02` | 32.00 s at −1.50 dBFS peak, four 3.50 s windows at −18.00 dBFS RMS and +2.50 dB LBR |

All material comes from the staged CC BY 4.0 studio recordings. The build reserves disjoint source intervals, verifies 17 official annotation CSVs, hashes each used WAV and CSV with SHA-256, and measures pitch on dry Dizi before mixing. It computes masking AUCs from the encoded WAVs and validates LBR against all accompaniment. Mixes marked `backing_confounder=true` require a measured accompaniment modulation peak of at least 8 Hz over at least 1.0 s or a continuous slide of at least two semitones. Each pitch anchor uses recorded accompaniment over its full duration and has a verified competing peak 3–7 semitones from the Dizi throughout. [Private audio and source audit](u2_dizi_qa/private/gt_report.md) · [Source manifest](u2_dizi_qa/private/source_manifest.json)

| ID | Accompaniment sources | Measured result |
| --- | --- | --- |
| `mix_04` | Sheng `Weishan Lake Boat Song` [0.00, 4.40] at −2 st, Erhu `tremolo_f_024.wav` → `tremolo_p_037.wav` | 11.625 Hz for 1.035 s and 13.000 Hz for 1.015 s |
| `mix_06` | Sheng `Winter Hunting` [0.00, 4.40] at −2 st, Erhu `tremolo_m_017.wav` → `legato&slide_up_f_003.wav` [0.30, 1.55] → `tremolo_m_024.wav`, layered with `detache_f_005.wav` → `vibrato_roll_001.wav` | 12.750 Hz for 1.075 s |
| `anchor_01` | Erhu `harmonic_artificial_005.wav` at 0 st | 100% active, median competing offset +6.331 st |
| `anchor_02` | Erhu `vibrato_slide_009.wav` at +3 st → `harmonic_natural_005.wav` at +4 st | 100% active, median competing offset −6.004 st |
| `anchor_03` | Erhu `vibrato_roll_020.wav` from 0.12 s at +6 st → Sheng `Traditional Chord_first.wav` [16.00, 16.35] at −3 st | 100% active, median competing offset −6.398 st |

## Build and distribute

Use Python 3.11 with `numpy`, `scipy`, and `soundfile`. The default source roots are `staging_cbf/`, `staging_ctis/`, and `staging_erhupt/`. Run the following commands from the project root.

```sh
python -m apau_dizi build-task
python -m apau_dizi check-audio u2_dizi_qa
python -m apau_dizi verify-baselines --task-dir u2_dizi_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

`build-task` accepts `--source-root`, `--ctis-root`, `--erhu-root`, and `--task-dir`. `fetch-assets` accepts the same three staging flags and retrieves selected members from the Zenodo ZIPs over HTTP ranges with IPv4 preferred. It checks existing members against archive CRC32 and size. Supply local ZIPs with `--cbf-archive`, `--ctis-archive`, and `--erhu-archive` for offline use. Add `--verify-only` to check the staged members without extracting.

Distribute `u2_dizi_qa/input/` and the adjacent `LICENSE_AND_CREDITS.md` to respondents. The input contains eight neutral WAVs, the Chinese prompt, unlabeled window times, and the JSON Schema. Keep the source manifest, rubric, decoys, and answer key in `private/`. [Audition prompt](u2_dizi_qa/input/prompt.md) · [Answer contract](u2_dizi_qa/input/answer_contract.json) · [Corpus credits](u2_dizi_qa/LICENSE_AND_CREDITS.md)

## Scoring

Submit standalone JSON or Markdown ending with a heading `定量结果` followed by a fenced JSON block. A standalone JSON response can include `part_c_rationales`. For formal scoring, provide `TRUE`, `UNKNOWN`, or `FALSE` for each of `U2D_C1` through `U2D_C5`. Each text criterion also requires a correct closed decision and its objective prerequisites. The optional text deduction `D_UNGROUNDED_CLAIM` defaults to `UNKNOWN`. Simulator scores use the closed decisions as a proxy for text judgments.

```sh
python -m apau_dizi dump-rubric --output rubric.json
python -m apau_dizi eval-u2 --answer diagnosis.md --simulate-judges
python -m apau_dizi eval-u2 --answer diagnosis.md --judge-results judges.json --output score.json
```

An invalid or missing `selected_mix`, or missing or invalid required formal verdicts, returns `EVAL_ERROR`, a null final score, and CLI exit code 2. Rule A counts every in-bounds row in the three-label overlap check, including rows over 10 s. Rule B matches each predicted event at most once and withholds credit for repeated track and window IDs. The event F1 scores use global precision with separate L1 and L2 recall. The legal co-occurrence contributes two L2 rows to F1 and one physical hit to the cap.

`CAP_ATTRIBUTION_FAIL` considers window hits, joint mix attribution, distinct decoy zones with false positives, and physical event coverage. Its severe conditions include `(L2_PHYS_HITS <= 1 and PART_A_MASKED_HITS < 2)`. `D_SPAM_FP` triggers on `TRUE_FP >= 5` or `(len(raw_events) >= 3 and GLOBAL_PRECISION < 0.45)`. [Rubric](u2_dizi_qa/private/rubric.json)

## Verified baselines

| Baseline | Score | Requirement |
| --- | ---: | ---: |
| `gt` | 100.00 | = 100.00 |
| `dizi_dsp` | 0.00 | ≤ 30.00 |
| `dizi_dsp_sliding` | 0.00 | ≤ 30.00 |
| `dizi_carrier_attack` | 10.04874213836478 | ≤ 30.00 |
| `blind` | 1.25 | ≤ 15.00 |
| `spam_fp` | 0.00 | ≤ 10.00 |
| `hedge` | 0.00 | ≤ 10.00 |

The signal baselines use the public WAVs and window times. The carrier attack adds harmonic–percussive source separation, 0.5–8 kHz sub-band modulation spectra, a harmonic comb above 900 Hz, glide tracking, a multi-feature masking ranker, and harmonic-density timbre estimates. The GT control uses the private answer key. Verification saves each diagnosis and score in the work directory. [Exact baseline report](u2_dizi_qa/private/baseline_report.md)

The ≤30.0 ceiling was verified empirically on the built-in blind baselines, the adversarial public-audio attack, and the 24 `scene_02` window-label permutations. The S1 regression reached 28.00 at most with zero Part C credit and with simulated judging. Independent human listening verification is recommended before the leaderboard freeze.

The code uses the MIT license. The recordings come from CBFdataset v1.2, ErhuPT, and CCMusic/CTIS under CC BY 4.0. [MIT license](LICENSE) · [Full attribution and adaptations](u2_dizi_qa/LICENSE_AND_CREDITS.md)
