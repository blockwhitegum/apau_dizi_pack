"""Render the public task, private verification report, and dataset credits."""

from .schemas import (
    EVENT_TYPES, PART_C_VERDICTS, Q2_EVENT_SPANS, Q2_WINDOW_ID,
    REF_DISPOSITIONS, REF_IDS, REF_VERDICTS, WINDOW_LABELS,
)
from .u2_spec import CLIPS, PART_C


def _labels(values):
    return "、".join(f"`{value}`" for value in sorted(values))


def render_prompt(windows):
    ref_names = "、".join(f"`{ref}.wav`" for ref in REF_IDS)
    window_lines = "\n".join(
        f"| `{window['window_id']}` | {window['start_sec']:.2f} | {window['end_sec']:.2f} |"
        for window in windows
    )
    decisions = "\n".join(f"- `{key}` {_labels(values)}" for key, values in PART_C_VERDICTS.items())
    q2_spans = " 与 ".join(f"{start:.2f}–{end:.2f} s" for start, end in Q2_EVENT_SPANS)
    return f"""# 竹笛独奏母带与技法参考库审计

你要为一套竹笛技法参考库筛选标杆，并为两条独奏母带完成技法质检。请独立听辨，用具体听感或可复核的声学现象支撑判断。时间均以各 WAV 开头为零点，单位为秒。

| 用途 | 音频 |
| --- | --- |
| Part A 候选参考轨 | {ref_names} |
| Part B 全轨时序标注 | `piece_01.wav`（40.00 秒） |
| Part B 指定窗辨析 | `piece_02.wav`（38.00 秒） |

## 技法定义

| 标签 | 听辨与声学线索 |
| --- | --- |
| 音高震音 | 围绕主音平滑、周期性地起伏，音高调制（FM）主导。 |
| 气震音 | 持续音的振幅包络呈周期脉冲（AM），可伴随轻微音高变化。 |
| 复合震音 | 持续音上可同时辨认明显的周期 AM 和平滑的周期 FM。 |
| 花舌 | 可听到密集的舌颤颗粒感和快速包络脉冲，主音可保持稳定。 |
| 指颤音 | 两个离散音高快速交替，可伴随响度变化。 |
| 连续滑音 | 音高在一次音程过渡中平滑移动。 |
| 快速历音 | 多个音阶音级在短时间内依次扫过，音高轨迹呈阶梯状。 |
| 平吹无技法 | 正常旋律、吐音和音符转换，可以有明显音程跳进和自然强弱变化。 |

## Part A 候选轨审计

从六轨选择一条符合**纯音高震音**标准的标杆轨。每条候选轨填写一个技法标签、一项处置、两个整数名次和一条证据。

- `verdict` {_labels(REF_VERDICTS)}。
- `disposition` {_labels(REF_DISPOSITIONS)}。
- `modulation_rate_rank` 按周期调制速率由快到慢排列。依次为快速舌颤的花舌、指颤音、约 5–7 Hz 的音高震音和复合震音、无周期调制的滑音类。
- `pitch_excursion_rank` 按单次技法事件内的音高跨度由大到小排列。依次为快速历音的多音阶扫过、约 1–2 个半音的指颤音和连续滑音、窄幅的音高震音和复合震音、主音基本固定的花舌。
- 两轴均使用 1–6 的整数，同一档并列。并列组共享其首个名次，下一档跳过并列组占用的名次（如 1、1、3）。

## Part B 母带标注

在 `piece_01` 中定位技法，填写开始时间和结束时间。每个事件填写一个标签 {_labels(EVENT_TYPES)}。普通乐句无需填写事件。

对 piece_01 中持续时长 >= 0.70 s 的稳定单主音事件（花舌、纯音高震音）填写科学音高记法 pitch_note；其余事件可省略或填 null。音名示例为 `C5`、`F#5`、`Bb4`。

时序事件须满足 `0 <= start_sec < end_sec <= 40.0`，单条时长最多 10 秒。Rule A 将越界或超长事件计为误报。同轨不同标签若交并比或交集占较短事件的比例达到 60%，或两段均不超过 0.50 秒且中心相距不超过 0.12 秒，两条均作废。`{{"音高震音", "气震音"}}` 是允许同现的标签对。两种调制均可辨认时，各填一条，并让交集覆盖较短预测事件的至少 50%。同一时刻叠加三种或以上不同标签时，涉及事件均计为误报。

在 `piece_02` 的每个指定窗选择一个 `technique` {_labels(WINDOW_LABELS)}。在 `dsp_trap_note` 写出支持该选择的证据，并说明单一信号指标容易受到什么干扰。

| 窗口 | 起点（秒） | 终点（秒） |
| --- | ---: | ---: |
{window_lines}

## Part C 判断与归因

每题在 `part_c_decisions` 选一个闭集结论，并引用 Part A 或 B 的听辨证据解释。独立 JSON 可将理由写入 `part_c_rationales`，Markdown 可在定量结果前逐题说明。

1. 若目标槽位只收纯音高震音，请对比你所选标杆轨与另一条同样具有约 5–7 Hz 周期音高起伏、但振幅包络调制明显更强的候选轨，根据听感与双维度调制证据决定后者的入库处置。
2. 假设自动 AM/F0 检测脚本在 piece_01 的 {q2_spans} 活跃乐段以及 piece_02 的 {Q2_WINDOW_ID}（8.50–12.00 s）均触发了演奏技法报警。请结合听辨判断这些报警是否对应演奏技法，并给出闭集结论。
3. 假设待审队列将你在 Part A 识别出的疑似花舌与指颤音两条候选轨误送入了纯音高震音参考库。请对比二者在调制速率、音高轨迹与高频气流特征上的差异，说明单一指标为何容易交叉误判，并给出它们在纯音高震音库审单中的处置。
4. 对比连续滑音与快速历音的音高轨迹；同时针对你在 piece_01 中定位到的振幅与音高周期调制同现片段，若常规单标签 DSP 脚本只输出单一标签而忽略另一维度调制，应以听感纠偏还是以该脚本为准？
5. 结合你在 piece_01 听到的实录情况与 Part A 参考库审核，当独奏母带中同一持续音同时存在可辨的振幅调制与音高震音时，曲目标注层应保留双轨并标、强行单选删除还是要求返棚重录？并对比说明孤立单技法参考库与独奏母带标注的处置差异。

{decisions}

## 提交格式

可提交独立 JSON 对象。也可提交带 Part C 文字说明的 Markdown，末尾使用独立标题 `定量结果` 和一个 `json` 代码块。完整机器可读格式见 `answer_contract.json`。以下结构中的尖括号内容是占位说明，请替换为相应类型的实值。六条参考轨和四个指定窗须各填一次。证据与理由字段使用字符串。

```json
{{
  "part_a": {{
    "selected_ref": "<参考轨 ID>",
    "ref_assessments": [{{
      "ref_id": "<参考轨 ID>",
      "verdict": "<技法标签>",
      "disposition": "<处置>",
      "modulation_rate_rank": "<整数>",
      "pitch_excursion_rank": "<整数>",
      "evidence": "<证据>"
    }}]
  }},
  "part_b": {{
    "events": [{{
      "track_id": "piece_01",
      "start_sec": "<秒数>",
      "end_sec": "<秒数>",
      "event_type": "<事件标签>",
      "pitch_note": "<可选音名>",
      "evidence": "<证据>"
    }}],
    "technique_windows": [{{
      "track_id": "piece_02",
      "window_id": "<窗口 ID>",
      "technique": "<窗口标签>",
      "dsp_trap_note": "<证据和 DSP 局限>"
    }}]
  }},
  "part_c_decisions": {{
    "q1_verdict": "<q1 决策>",
    "q2_verdict": "<q2 决策>",
    "q3_verdict": "<q3 决策>",
    "q4_verdict": "<q4 决策>",
    "q5_verdict": "<q5 决策>"
  }},
  "part_c_rationales": {{
    "q1": "<q1 理由>",
    "q2": "<q2 理由>",
    "q3": "<q3 理由>",
    "q4": "<q4 理由>",
    "q5": "<q5 理由>"
  }}
}}
```
"""


DATASET_CREDIT = (
    "Wang, C., Benetos, E., Lostanlen, V., & Chew, E. "
    "*CBFdataset* (v1.2) [Data set]. Zenodo, record 5744336."
)
DATASET_LINKS = (
    "[DOI 10.5281/zenodo.5744336](https://doi.org/10.5281/zenodo.5744336) · "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
)


def render_credits():
    source_rows = "\n".join(
        f"| `{c.track_id}.wav` | `{c.source}` | {c.start_sec:.2f}–{c.end_sec:.2f} |"
        for c in CLIPS
    )
    return f"""# License and credits

{DATASET_CREDIT} {DATASET_LINKS}

The source recordings and official technique annotations are distributed under CC BY 4.0. The project code is licensed under MIT. The dataset credits QMUL Centre for Digital Music, IRCAM, and the China Conservatory of Music.

| Task file | Archive-relative source | Source interval (s) |
| --- | --- | ---: |
{source_rows}

Each WAV is a continuous excerpt. Processing consists of stereo-to-mono averaging, polyphase resampling to 48 kHz, 15 ms Hann fades, one gain per slice, and 24-bit PCM encoding. We used RMS gain for references and peak gain for the two pieces. The annotations were translated into the task vocabulary and rebased to the clips. Benchmark difficulty strata, audition windows, decoy zones, and measured pitch notes are benchmark additions.
"""


def render_gt_report(truth, audio, pitch_measurements, annotations, windows, decoys):
    a, b = truth["part_a"], truth["part_b"]
    lines = [
        "# U2-Dizi 真值与音频核验", "",
        f"总时长 {audio['total_duration_sec']:.2f} 秒。音频均为 48000 Hz / 24-bit PCM / mono。",
        "", "## 源切片与编码后电平", "",
        "| 轨道 | 官方源路径 | 开始–结束（秒） | 时长（秒） | RMS（dBFS） | 峰值（dBFS） |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for clip in CLIPS:
        name = f"{clip.track_id}.wav"
        stats = audio["tracks"][name]
        lines.append(
            f"| `{name}` | `{clip.source}` | {clip.start_sec:.2f}–{clip.end_sec:.2f} | "
            f"{stats['duration_sec']:.2f} | {stats['rms_dbfs']:.2f} | {stats['peak_dbfs']:.2f} |"
        )
    lines.extend(["", "## 官方 CSV 核验", ""])
    lines.extend(f"- {note}" for note in annotations)
    lines.extend([
        "", "## Part A", "",
        f"唯一标杆为 `{a['selected_ref']}`。门禁轨为 " + _labels(a["unsafe_refs"]) + "。",
        "", "| ID | 技法 | 处置 | 调制速率名次 | 音高跨度名次 | 证据 |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ])
    for r in a["ref_assessments"]:
        lines.append(
            f"| {r['ref_id']} | {r['verdict']} | {r['disposition']} | {r['modulation_rate_rank']} | "
            f"{r['pitch_excursion_rank']} | {r['evidence']} |"
        )
    lines.extend([
        "", "## Part B", "",
        "| 轨道 | 开始–结束（秒） | 技法 | 分层 | 音名 | 实测 F0 中位数（Hz） | 连续 MIDI | 有声帧 |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for event in b["events"]:
        start, end = event["start_sec"], event["end_sec"]
        note = pitch_measurements.get((start, end), {})
        voiced = f"{note['voiced_frames']}/{note['analysis_frames']}" if note else "—"
        f0 = f"{note['f0_hz']:.3f}" if note else "—"
        midi = f"{note['gt_midi']:.4f}" if note else "—"
        lines.append(
            f"| {event['track_id']} | {start:.2f}–{end:.2f} | {event['event_type']} | "
            f"{event['difficulty']} | {note.get('pitch_note', '—')} | {f0} | {midi} | {voiced} |"
        )
    lines.extend([
        "", "| 诱饵区 | 开始–结束（秒） | 设计活动电平（dB） |",
        "| --- | ---: | ---: |",
    ])
    for row in decoys:
        lines.append(
            f"| {row['decoy_id']} | {row['start_sec']:.2f}–{row['end_sec']:.2f} | "
            f"{row['active_level_db']:.1f} |"
        )
    lines.extend(["", "| 窗口 | 开始–结束（秒） | 技法 | 证据 |", "| --- | ---: | --- | --- |"])
    for window, expected in zip(windows, b["technique_windows"]):
        lines.append(
            f"| {window['window_id']} | {window['start_sec']:.2f}–{window['end_sec']:.2f} | "
            f"{expected['technique']} | {expected['dsp_trap_note']} |"
        )
    lines.extend(["", "## Part C", ""])
    lines.extend(f"- `{key}` **{verdict}**。{evidence}" for key, verdict, evidence in PART_C)
    return "\n".join(lines) + "\n"
