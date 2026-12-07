"""Locked source and annotation tables. This module is used during building."""

from dataclasses import dataclass
from pathlib import PurePosixPath

from .schemas import EVENT_TRACK, WINDOW_TRACK

ANNOTATION_LABELS = {
    "Acciacatura": None,
    "FT": "花舌",
    "Glissando": "快速历音",
    "Portamento": "连续滑音",
    "Tremolo": "气震音",
    "Trill": "指颤音",
    "Vibrato": "音高震音",
}


@dataclass(frozen=True)
class Clip:
    track_id: str
    source: str
    start_sec: float
    end_sec: float

    @property
    def is_reference(self):
        return self.track_id.startswith("ref_")

    def annotation_files(self):
        stem = PurePosixPath(self.source).with_suffix("").as_posix()
        if "/Iso/" in stem:
            return {stem.rsplit("_", 1)[1]: stem + ".csv"}
        return {name: f"{stem}_tech_{name}.csv" for name in ANNOTATION_LABELS}


CLIPS = (
    Clip("ref_01", "Player9/Piece/9C_Piece_Mo.wav", 289.70, 293.18),
    Clip("ref_02", "Player1/Iso/1C_Iso_Portamento.wav", 4.27, 8.90),
    Clip("ref_03", "Player9/Piece/9C_Piece_Mo.wav", 63.10, 66.85),
    Clip("ref_04", "Player1/Piece/1C_Piece_Mo.wav", 215.15, 217.20),
    Clip("ref_05", "Player1/Piece/1C_Piece_Mo.wav", 68.95, 72.25),
    Clip("ref_06", "Player9/Piece/9C_Piece_Mo.wav", 257.10, 261.55),
    Clip(EVENT_TRACK, "Player9/Piece/9C_Piece_Mo.wav", 203.00, 243.00),
    Clip(WINDOW_TRACK, "Player1/Piece/1C_Piece_Mo.wav", 232.00, 270.00),
)

SELECTED_REF = "ref_05"
REFERENCES = (
    ("ref_01", "花舌", "重分大类入库", 1, 6,
     "主音上的快速舌颤约 31 Hz，以密集的振幅脉冲为主要线索。"),
    ("ref_02", "连续滑音", "重分大类入库", 5, 2,
     "单次音程内能听到连续、平滑的音高移动，缺少周期性往复。"),
    ("ref_03", "复合震音", "拆分复合标注", 3, 4,
     "约 5–7 Hz 的音高起伏与明显的周期包络起伏同现，官方两路标注同起同止。"),
    ("ref_04", "指颤音", "重分大类入库", 2, 2,
     "两级离散音高反复切换，约 7 Hz 的交替在包络上也能听辨。"),
    ("ref_05", "音高震音", "核验入库", 3, 4,
     "主音附近的约 7 Hz 平滑周期音高起伏占主导，振幅起伏温和。"),
    ("ref_06", "快速历音", "重分大类入库", 5, 1,
     "多个音阶级在短时内阶梯式连续经过，单次扫描方向明确。"),
)

EVENTS = (
    (2.02, 2.45, "气震音", "L2"),
    (2.02, 2.45, "音高震音", "L2"),
    (4.21, 4.69, "气震音", "L2"),
    (7.30, 8.07, "花舌", "L1"),
    (9.17, 9.55, "花舌", "L1"),
    (14.37, 14.67, "连续滑音", "L2"),
    (19.24, 21.30, "音高震音", "L1"),
    (21.39, 23.17, "指颤音", "L1"),
    (23.40, 24.72, "指颤音", "L2"),
    (26.59, 28.17, "音高震音", "L1"),
    (28.33, 30.01, "指颤音", "L1"),
    (30.12, 31.13, "指颤音", "L2"),
    (37.38, 38.04, "快速历音", "L1"),
    (39.09, 39.75, "快速历音", "L1"),
)
PITCH_EVENT_SPANS = frozenset({(7.30, 8.07), (19.24, 21.30), (26.59, 28.17)})

DECOYS = (
    ("plain_melody_01", 5.04, 6.95, -21.0),
    ("plain_melody_02", 9.90, 14.02, -21.2),
    ("plain_melody_03", 15.02, 18.89, -21.1),
    ("plain_melody_04", 31.48, 37.03, -19.3),
)
WINDOWS = (
    ("tw_01", 8.50, 12.00, "平吹无技法", "按旋律走向出现常规换音和音头，窗口内无技法标注。"),
    ("tw_02", 14.00, 17.50, "花舌", "持续快速舌颤覆盖整个窗口。"),
    ("tw_03", 31.95, 33.15, "指颤音", "窗口内为两段纯净连续短促指颤，无花舌或其他技法重叠。"),
    ("tw_04", 34.15, 36.25, "气震音", "长音有持续的振幅脉冲，官方只有 Tremolo 标注。"),
)

PART_C = (
    ("q1_verdict", "拆分复合标注",
     "ref_05 的平滑 FM 占主导，ref_03 同时有明显的周期 AM 和音高 FM。"
     "将两个调制维度分别标注，保留各自的证据。"),
    ("q2_verdict", "确认无技法",
     "快速换音与音程跳进扩大 F0 跨度，句内音头和吐音也加深 AM。"
     "跟听旋律分句与每个音的稳定段，确认这些变化随音符推进，缺少持续的装饰性调制。"),
    ("q3_verdict", "重分大类入库",
     "花舌的振幅脉冲约 31 Hz，单次事件内主音可保持稳定，"
     "中低音的高频气流能量也可能很弱。指颤约 7–14 Hz，有离散音高切换，"
     "包络也会随指法变化。两者须按各自的声学特征归类。"),
    ("q4_verdict", "听感纠偏DSP",
     "连续滑音在单音程内平滑移动，快速历音经过多个清楚的阶梯音级。"
     "piece_01 约 2.02–2.45 s 同时可见振幅包络脉冲和平滑音高往复，须分别标注。"),
    ("q5_verdict", "双轨并标保留",
     "实录母带中的周期 AM 与平滑 FM 可以独立辨认，曲目标注应保留两套证据。"
     "孤立参考库按技法纯度审核，花舌或指颤应退回按实际大类重新入库。"),
)


def required_assets():
    return sorted({path for clip in CLIPS for path in (clip.source, *clip.annotation_files().values())})
