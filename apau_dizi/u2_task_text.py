"""Render the public audition brief, private audit and corpus-level credits."""

from .schemas import (
    EVENT_TYPES, LEAD_PROMINENCE_LABELS, MIX_DISPOSITIONS, MIX_IDS, MIX_VERDICTS, PART_C_VERDICTS,
    WINDOW_LABELS,
)


def _labels(values):
    return "、".join(f"`{value}`" for value in sorted(values))


def render_prompt(windows):
    names = "、".join(f"`{identifier}.wav`" for identifier in MIX_IDS)
    window_lines = "\n".join(
        f"| `{w['window_id']}` | {w['start_sec']:.2f} | {w['end_sec']:.2f} |" for w in windows
    )
    decisions = "\n".join(f"- `{key}` {_labels(values)}" for key, values in PART_C_VERDICTS.items())
    return f"""# 丝竹三声部跨乐器技法归属与竹笛母带审计

审听竹笛主奏、传统笙与二胡伴奏的八条合奏录音。沿各声部的音色和旋律走向追踪技法，再给出制作处置。请用具体听感或可复核的声学现象支持判断。所有时间均以各 WAV 开头为零点，单位为秒。

| 用途 | 音频 |
| --- | --- |
| Part A 母带放行审计 | {names}，各 3.80 秒 |
| Part B 连续母带时序标注 | `scene_01.wav`，40.00 秒 |
| Part B 指定窗归属 | `scene_02.wav`，32.00 秒 |

## Part A 母带放行审计

在 `selected_mix` 填写唯一符合纯音高震音主奏标准且主奏清晰可核验的标杆轨 ID。其余五轨从五种缺陷状态中抽取，每类可出现 0、1 或 2 次。六个 ID 各提交一条 `mix_assessments`，并填写以下字段。

- `verdict` {_labels(MIX_VERDICTS)}。
- `disposition` {_labels(MIX_DISPOSITIONS)}。
- `lead_prominence` {_labels(LEAD_PROMINENCE_LABELS)}。判断竹笛的音色、音高轨迹和演奏细节能否从伴奏中稳定听辨。
- `backing_confounder` 使用 JSON 布尔值 `true` 或 `false`。二胡或笙清晰演奏持续 ≥ 1.0 秒的 ≥ 8 Hz 快调制（如抖弓、花舌、长颤或双吐），或出现 ≥ 2 半音的明显滑音时填 `true`。其余情况填 `false`。
- `evidence` 简述主奏、伴奏与处置的听辨依据。

## Part B 母带标注

在 `scene_01` 中仅标注竹笛声部的技法。普通平吹、常规换音与伴奏技法留空。

| 标签 | 听辨线索 |
| --- | --- |
| 花舌 | 密集舌颤和快速振幅脉冲，主音可以保持稳定。 |
| 指颤音 | 两个离散音高快速交替，可伴随响度变化。 |
| 音高震音 | 围绕主音平滑、周期性地起伏。 |
| 气震音 | 持续音的振幅包络呈周期脉冲。 |
| 连续滑音 | 音高在过渡中连续滑动。 |
| 快速历音 | 多个音阶音级在短时间内依次扫过。 |

`events` 中每条事件填写一个标签 {_labels(EVENT_TYPES)}，并给出起止时间和听辨证据。对持续至少 0.70 秒、可辨稳定主音的花舌或音高震音，填写竹笛音名 `pitch_note`，如 `C5`、`F#5` 或 `Bb4`。其余事件可省略该字段。

**Rule A**　事件须在 0–40 秒内，起点早于终点，时长最多 10 秒。同轨不同标签的 IoU 或交集占较短事件的比例达到 60% 时，两条均计误报。两条均不超过 0.50 秒且中心相距不超过 0.12 秒时，同样判作冲突。竹笛的音高震音与气震音可共现并分两行提交。两条预测的交集至少覆盖较短事件的 50% 才计为双标命中。同一时刻叠加三种或以上标签时，涉及的事件均计误报。

**Rule B**　预测与真值按同标签一对一匹配。同一事件的重复预测会留下误报，重复的候选轨或指定窗 ID 无该项命中。事件命中要求 IoU ≥ 0.40，或覆盖真值 ≥ 60% 且预测时长不超过真值的 2.5 倍。连续滑音和快速历音还可用起点或中心误差 ≤ 0.35 秒且预测时长 ≤ 2.00 秒命中。

对 `scene_02` 的每个指定窗在 `technique_windows` 填写一条记录。选择一个 `technique` {_labels(WINDOW_LABELS)}，在 `dsp_trap_note` 说明哪一声部产生听到的变化及单音 DSP 可能遇到的干扰。

| 窗口 | 起点（秒） | 终点（秒） |
| --- | ---: | ---: |
{window_lines}

## Part C 工程决策

每题选择一个闭集结论，并引用你在前两部分找到的时间点或听辨证据。

1. 复核你选出的标杆轨。竹笛主奏的周期起伏是否符合纯音高震音槽位，伴奏有哪些可辨纹理，整轨如何处置？
2. 当单音检测在合奏母带中报告快速调制或滑变，请找出可用于核对的乐段与指定窗。跟听竹笛及伴奏后，说明哪些现象支持你的归属判断，并给出闭集结论。
3. 审计发现主奏细节难以核验时，应如何处置？结合你听到的候选轨，说明总线 RMS 与单一频谱倾斜各能提供什么证据。
4. 对比两条母带中你听到的花舌或滑音。若不同声部在同一频带出现相似的 AM 或音高轨迹，应该怎样采纳或纠正单音 DSP 的归属提示？
5. 结合 `scene_01` 实听结果与 Part A 槽位审核，若你在母带中定位到同一持续音同时出现两种可辨调制的片段，请给出具体时间段并判定母带标注应如何处置（同时对比其与纯音高震音参考槽位审核的处置边界）。

{decisions}

## 提交格式

按 `answer_contract.json` 提交一个 JSON 对象。若提交 Markdown，可在正文写理由，并在末尾以独立标题 `定量结果` 和一个 `json` 代码块提交对象。独立 JSON 可在可选的 `part_c_rationales` 写入 `q1` 至 `q5` 的理由。以下字段示意中的占位字符串请换成所选词表值、ID 或证据。

```json
{{
  "part_a": {{
    "selected_mix": "<候选轨 ID>",
    "mix_assessments": [{{
      "mix_id": "<候选轨 ID>",
      "verdict": "<主奏混音判定>",
      "disposition": "<工程处置>",
      "lead_prominence": "<主奏清晰度>",
      "backing_confounder": false,
      "evidence": "<听辨证据>"
    }}]
  }},
  "part_b": {{
    "events": [{{
      "track_id": "scene_01",
      "start_sec": 0.10,
      "end_sec": 0.20,
      "event_type": "<事件标签>",
      "evidence": "<听辨证据>"
    }}],
    "technique_windows": [{{
      "track_id": "scene_02",
      "window_id": "<窗口 ID>",
      "technique": "<跨声部标签>",
      "dsp_trap_note": "<听辨证据与 DSP 局限>"
    }}]
  }},
  "part_c_decisions": {{
    "q1_verdict": "<q1 决策>",
    "q2_verdict": "<q2 决策>",
    "q3_verdict": "<q3 决策>",
    "q4_verdict": "<q4 决策>",
    "q5_verdict": "<q5 决策>"
  }}
}}
```
"""


def render_credits():
    return """# License and credits

The U2-Dizi v2.1 recordings are adaptations of three professional studio corpora, each distributed under Creative Commons Attribution 4.0 International. The official CBFdataset technique annotations are credited under the same license. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

- C. Wang, E. Benetos, V. Lostanlen, and E. Chew, *CBFdataset* v1.2. QMUL Centre for Digital Music, IRCAM, and China Conservatory of Music. [Zenodo 5744336](https://doi.org/10.5281/zenodo.5744336)
- China Conservatory of Music, Digital Center for Music Informatics, *ErhuPT*. [Zenodo 4320991](https://doi.org/10.5281/zenodo.4320991)
- CCMusic, *CTIS*, Traditional Sheng studio recordings. [Zenodo 5676893](https://doi.org/10.5281/zenodo.5676893)

The adaptations use excerpting, mono conversion, polyphase sample-rate conversion, accompaniment transposition by resampling, mixing, gain calibration, fades and crossfades, and 24-bit PCM encoding. Annotation labels and times were adapted for the audition and scorer. The project code retains its MIT license.
"""


def render_gt_report(truth, audio, annotations, manifest, decoys):
    a, b = truth["part_a"], truth["part_b"]
    lines = [
        "# U2-Dizi v2.1 真值与音频核验", "",
        f"总时长 {audio['total_duration_sec']:.2f} 秒。所有轨均为 48000 Hz、24-bit PCM、单声道 WAV。",
        "", "## 编码后电平", "",
        "| 轨道 | 时长（秒） | RMS（dBFS） | 峰值（dBFS） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, track in audio["tracks"].items():
        lines.append(f"| `{name}` | {track['duration_sec']:.2f} | {track['rms_dbfs']:.5f} | {track['peak_dbfs']:.5f} |")
    lines.extend(["", "## 官方 CSV 核验", ""])
    lines.extend(f"- {note}" for note in annotations)
    lines.extend([
        "", "## Part A", "",
        f"标杆 `{a['selected_mix']}`。不安全轨为 {_labels(a['unsafe_mixes'])}。",
        "", "| ID | 判定 | 处置 | 主奏 | 伴奏干扰 | 证据 |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for row in a["mix_assessments"]:
        lines.append(f"| {row['mix_id']} | {row['verdict']} | {row['disposition']} | {row['lead_prominence']} | "
                     f"{str(row['backing_confounder']).lower()} | {row['evidence']} |")
    lines.extend(["", "| 掩蔽判别特征 | 编码后 AUC |", "| --- | ---: |"])
    lines.extend(f"| {feature} | {auc:.3f} |" for feature, auc in audio["masking_auc"].items())
    lines.extend(["", "| 伴奏干扰轨 | 实测依据 | 起点（秒） | 时长（秒） |", "| --- | ---: | ---: | ---: |"])
    for identifier, stat in audio["backing_confounders"].items():
        evidence = (f"调制峰 {stat['frequency_hz']:.3f} Hz" if stat["method"] == "modulation"
                    else f"连续滑音 {stat['semitones']:.3f} 半音")
        lines.append(f"| `{identifier}` | {evidence} | {stat['start_sec']:.3f} | {stat['duration_sec']:.3f} |")
    lines.extend([
        "", "## Part B", "",
        f"笙铺底与竹笛的色度余弦相关为 {audio['scene_01_bed_chroma_corr']:.4f}。"
        f"必报事件最低局部 LBR 为 {audio['scene_01_min_local_lbr_db']:+.3f} dB。",
        "", "| 起止（秒） | 技法 | 分层 | 音名 | 干声 F0（Hz） | 连续 MIDI | 局部 LBR（dB） | 笙闪避（dB） | 叠加声部相对竹笛 700–1700 Hz（dB） |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in b["events"]:
        f0 = f"{row['f0_hz']:.3f}" if "f0_hz" in row else "—"
        midi = f"{row['gt_midi']:.4f}" if "gt_midi" in row else "—"
        band = f"{row['overlay_band_relative_db']:+.2f}" if "overlay_band_relative_db" in row else "—"
        lines.append(f"| {row['start_sec']:.2f}–{row['end_sec']:.2f} | {row['event_type']} | {row['difficulty']} | "
                     f"{row.get('pitch_note', '—')} | {f0} | {midi} | {row['local_lbr_db']:+.3f} | "
                     f"{row['sheng_duck_db']:.2f} | {band} |")
    lines.extend([
        "", "音名锚点的叠加声部由实录交叉淡化，按 5 ms 区块核验有效覆盖。"
        "用 40 ms 窗逐窗核验同一侧的竞争谱峰，以下半音差均相对竹笛干声。",
        "", "| 锚点 | 有效覆盖 | 二胡 F0 半音差 | 竞争谱峰半音差中位数 | 半音差范围 | 竞争峰最低相对电平（dB） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in b["events"]:
        if "anchor_overlay" in row:
            stat = row["anchor_overlay"]
            lines.append(f"| `{stat['id']}` | {stat['active_coverage']:.0%} | {stat['erhu_f0_delta_semitones']:+.3f} | "
                         f"{stat['peak_delta_median_semitones']:+.3f} | "
                         f"{stat['peak_delta_min_semitones']:+.3f} 至 {stat['peak_delta_max_semitones']:+.3f} | "
                         f"{stat['min_peak_relative_db']:+.3f} |")
    optional = "、".join(f"{row['start_sec']:.2f}–{row['end_sec']:.2f} {row['event_type']}"
                        for row in b["optional_events"])
    lines.extend(["", f"可选事件为 {optional}。", "", "| 诱饵 | 起止（秒） | 干扰相对主奏（dB） |",
                  "| --- | ---: | ---: |"])
    for row in decoys:
        lines.append(f"| {row['decoy_id']} | {row['start_sec']:.2f}–{row['end_sec']:.2f} | {row['active_level_db']:+.2f} |")
    lines.extend(["", "| 窗口 | 判断 | RMS（dBFS） | 局部 LBR（dB） | 证据 |", "| --- | --- | ---: | ---: | --- |"])
    for row in b["technique_windows"]:
        stat = audio["scene_02_windows"][row["window_id"]]
        lines.append(f"| {row['window_id']} | {row['technique']} | {stat['rms_dbfs']:.5f} | "
                     f"{stat['local_lbr_db']:+.3f} | {row['dsp_trap_note']} |")
    lines.extend(["", "## Part C", ""])
    for key, verdict in truth["part_c_decisions"].items():
        lines.append(f"- `{key}` **{verdict}**。{truth['part_c_rationales'][key.removesuffix('_verdict')]}")
    lines.extend(["", "## 素材区间", "",
                  "预留的原始采样区间包含移调前的裁剪余量。同一文件哈希的区间均无交集。"
                  "完整 SHA-256 与原始采样帧见 [source_manifest.json](source_manifest.json)。",
                  "", "| 输出轨 | 用途 | 数据集 | 归档相对路径 | 原始秒数 | 移调（半音） |",
                  "| --- | --- | --- | --- | ---: | ---: |"])
    for row in sorted(manifest["intervals"], key=lambda item: item["track_id"]):
        lines.append(f"| {row['track_id']} | {row['role']} | {row['corpus']} | `{row['archive_relative_path']}` | "
                     f"{row['start_sec']:.3f}–{row['end_sec']:.3f} | {row['pitch_shift_semitones']:+d} |")
    return "\n".join(lines) + "\n"
