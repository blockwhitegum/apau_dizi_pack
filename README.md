# APAU U2-Dizi

U2-Dizi is an offline, standalone Chinese bamboo flute benchmark. It asks for a reference-library audit across six candidates, technique annotation on two continuous solo excerpts, and five listening-based production decisions. Its 100-point APAU v3.1 / MU v2.6 rubric assigns 70 points to deterministic program scoring and 30 to text judgments. [Locked design](DESIGN_U2_DIZI.md) · [Simplified Chinese README](README.zh-CN.md)

## Audio and zero-fake-defect design

Every WAV comes from a real studio performance. The benchmark uses natural articulation, co-occurring techniques, and unornamented passages as acoustic challenges. Processing is limited to continuous slicing, stereo-to-mono averaging, polyphase resampling, 15 ms Hann edge fades, and one gain per clip. The two solo excerpts retain their original dynamics.

| Verified property | Result |
| --- | --- |
| WAV count and encoding | 8 files, 48,000 Hz, 24-bit PCM, mono |
| Total duration | 99.66 s of the 180.0 s limit |
| Part A | 6 clips, 21.66 s total, −20.00 dBFS RMS each |
| Part A peaks | −14.18 to −5.26 dBFS |
| Part B | 40.00 s and 38.00 s, both −1.50 dBFS peak |
| Annotation audit | 15 source CSVs, 14 Part B events, 4 designated windows |

All eight slices fully enclose the official annotations they intersect. The compound reference slice `63.10–66.85` s encloses both coextensive annotations at `63.138775510–66.820408163` s. The source audit verifies two trill annotations in `tw_03` and at least 80% tremolo coverage in `tw_04`. [Private verification report](u2_dizi_qa/private/gt_report.md)

## CLI

Use Python 3.10 or later with the three packages listed in `requirements.txt`. Run from the repository root with three source WAVs and 15 CSVs staged under their archive-relative paths. The build, audio checks, scorer, and tests run offline.

```sh
python -m apau_dizi build-task --source-root staging_cbf --task-dir u2_dizi_qa
python -m apau_dizi check-audio u2_dizi_qa
python -m apau_dizi verify-baselines --task-dir u2_dizi_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

To reproduce the staging directory on a networked machine, fetch the 18 archive members listed by `required_assets()`. The fetcher verifies CRC32 and uses HTTP 206 range requests.

```sh
python -m apau_dizi fetch-assets --source-root staging_cbf
```

Provide `u2_dizi_qa/input/` to the respondent. It includes the Chinese prompt, WAVs, unlabeled window times, and the JSON Schema. A standalone JSON diagnosis can include explanations for `q1` through `q5` in `part_c_rationales`. A Markdown diagnosis can place the explanations before a final `json` code block under the heading `定量结果`. The `private/` directory holds ground truth, the generated rubric, the decoy list, and audit reports.

```sh
python -m apau_dizi dump-rubric --output rubric.json
python -m apau_dizi eval-u2 --task-dir u2_dizi_qa --answer diagnosis.md --simulate-judges
python -m apau_dizi eval-u2 --task-dir u2_dizi_qa --answer diagnosis.md --judge-results judges.json --output score.json
```

## Scoring

The program aligns events one-to-one and combines global precision with separate L1 and L2 recall. Predictions outside the 40.00 s track or longer than 10 seconds count as false positives. Rule A rejects conflicting labels with at least 60% IoU or 60% coverage of the shorter prediction. It also rejects conflicting events of at most 0.50 s whose centers are at most 0.12 s apart. `音高震音` and `气震音` may co-occur. Three distinct simultaneous labels invalidate all involved predictions.

Part A selection credit requires the correct reference ID, verdict, and disposition. Pitch credit uses all three ground-truth anchors as its denominator and compares submitted note names with measured continuous MIDI at a tolerance of one semitone. A repeated window ID earns zero credit for that window. A wrong label in any raw `tw_01` row can trigger the plain-playing deduction.

The Part C rubric gives each question ground truth, pass and fail conditions, and evidence anchors. C2 requires an exact negative-control window hit, zero decoy false positives, and at least 25% L1 recall. C4 and C5 require two matched predictions whose intersection covers at least half the shorter interval. Each question also requires its closed decision and a `TRUE` text verdict for credit.

Formal mode requires explicit `TRUE`, `UNKNOWN`, or `FALSE` verdicts for all five items `U2D_C1` through `U2D_C5`. A valid evaluation returns `OK`, and an explicit `UNKNOWN` earns zero points. Missing or invalid required verdicts yield `EVAL_ERROR`, a `null` score, and CLI exit code 2. The optional `D_DSP_OVERCLAIM` verdict defaults to `UNKNOWN`. Use either `--judge-results` for formal judging or `--simulate-judges` for offline closed-decision proxies.

## Verified real-audio baselines

| Baseline | Score | Required | Result |
| --- | ---: | ---: | --- |
| `gt` | 100.0 | == 100.0 | PASS |
| `dizi_dsp` | 37.080829906456145 | ≤ 45.0 | PASS |
| `dizi_dsp_sliding` | 35.107097305060734 | ≤ 45.0 | PASS |
| `blind` | 5.624999999999999 | ≤ 15.0 | PASS |
| `spam_fp` | 0.0 | ≤ 10.0 | PASS |
| `hedge` | 0.0 | ≤ 10.0 | PASS |

Both DSP runs use the public WAVs and window times. They estimate F0 by interpolated autocorrelation, correct brief octave errors, and measure 200 Hz envelope modulation, pitch motion, and energy above 4 kHz. The standard event scan uses 0.80 s windows with a 0.40 s hop. The stress test uses 0.40 s windows with a 0.10 s hop. The verification command writes each diagnosis and score in the work directory and the summary in the bundle's private directory. [Baseline report](u2_dizi_qa/private/baseline_report.md)

## License and credits

The code is MIT licensed. The recordings and source annotations are credited to C. Wang, E. Benetos, V. Lostanlen, and E. Chew for *CBFdataset* v1.2, Zenodo record 5744336, under CC BY 4.0. [MIT license](LICENSE) · [Dataset DOI](https://doi.org/10.5281/zenodo.5744336) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Full attribution and modifications](u2_dizi_qa/LICENSE_AND_CREDITS.md)
