"""Locked v2.1 studio sources and private annotation tables."""

from dataclasses import dataclass
from pathlib import PurePosixPath

CBF, CTIS, ERHU = "CBFdataset", "CCMusic/CTIS", "ErhuPT"
STAGING = {CBF: "staging_cbf", CTIS: "staging_ctis", ERHU: "staging_erhupt"}
P1 = "Player1/Piece/1C_Piece_Mo.wav"
P9 = "Player9/Piece/9C_Piece_Mo.wav"
VIBRATO = "Player1/Iso/1C_Iso_Vibrato.wav"
PORTAMENTO = "Player1/Iso/1C_Iso_Portamento.wav"
TRILL = "Player1/Iso/1C_Iso_Trill.wav"

ANNOTATION_LABELS = {
    "Acciacatura": None, "FT": "花舌", "Glissando": "快速历音",
    "Portamento": "连续滑音", "Tremolo": "气震音", "Trill": "指颤音", "Vibrato": "音高震音",
}


@dataclass(frozen=True)
class Source:
    corpus: str
    path: str
    start: float = 0.0
    end: float | None = None
    semitones: int = 0

    def annotation_files(self):
        stem = PurePosixPath(self.path).with_suffix("").as_posix()
        if "/Iso/" in stem:
            return {stem.rsplit("_", 1)[1]: stem + ".csv"}
        return {name: f"{stem}_tech_{name}.csv" for name in ANNOTATION_LABELS}


def dizi(path, start, end):
    return Source(CBF, path, start, end)


def sheng(title, start, end, *, technique=False, semitones=-2):
    category = "Performance Technique" if technique else "Music pieces"
    return Source(CTIS, f"[Traditional Sheng] {category}_{title}.wav", start, end, semitones)


def erhu(*stems):
    return tuple(Source(ERHU, f"{name}.wav") for name in stems)


@dataclass(frozen=True)
class Mix:
    id: str
    lead: Source
    lead_type: str
    sheng: Source
    erhu_groups: tuple
    sheng_weight: float
    lbr: float
    verdict: str
    disposition: str
    prominence: str
    confounder: bool
    evidence: str
    sheng_trim_fraction: float = 0.0
    erhu_trim_fraction: float = 0.0
    erhu_take_gains: tuple[tuple[float, ...], ...] = ()


SELECTED_MIX = "mix_03"
_MASKED = ("伴奏掩蔽主奏", "调整混音比例重混", "伴奏掩蔽")
_RESELECT = ("退回重选主奏轨", "主奏清晰")
_FLUTTER = "Tongue flutter_first"
_CHORD = "Traditional Chord_first"
_DOUBLE = "Double-tonguing_first"
_SLIDE = "Slide up_first pass"
MIXES = (
    Mix("mix_01", dizi(VIBRATO, 19.20, 23.00), "Vibrato", sheng("Taihang", 0, 4.40),
        ((0.50, erhu("detache_p_005")),), 1, -6, *_MASKED, False,
        "笙的和声与二胡持续音盖过竹笛，窄幅周期音高起伏难以独立追踪。"),
    Mix("mix_02", dizi(P9, 285.55, 289.35), "FT", sheng("Abacus ring", 0, 4.40),
        ((0.55, erhu("detache_f_001", "detache_f_003")),), 1, 2.5,
        "主奏花舌混入", *_RESELECT, False, "尖亮的竹笛主音带密集舌颤，笙与二胡相对平稳。"),
    Mix("mix_03", dizi(P1, 68.80, 72.60), "Vibrato", sheng(_FLUTTER, 0, 4.40, technique=True),
        ((0.90, erhu("tremolo_f_001", "tremolo_f_005")),), 1, 2.5,
        "合格纯震主奏混音", "核验放行", "主奏清晰", True,
        "竹笛主音窄幅、平滑地周期起伏，快速颗粒另属笙与二胡伴奏。"),
    Mix("mix_04", dizi(PORTAMENTO, 12.20, 16.00), "Portamento",
        sheng("Weishan Lake Boat Song", 0, 4.40),
        ((0.75, erhu("tremolo_f_024", "tremolo_p_037")),), 1.05, 2.5,
        "主奏滑历音无震音", *_RESELECT, True, "竹笛主音作单向连续滑动，快速抖弓来自伴奏二胡。",
        sheng_trim_fraction=1.0, erhu_trim_fraction=0.5, erhu_take_gains=((0.45, 1.05),)),
    Mix("mix_05", dizi(TRILL, 0.10, 3.90), "Trill", sheng(_CHORD, 0, 4.40, technique=True),
        ((0.55, erhu("detache_p_003")),), 1, 2.5,
        "主奏指颤混入", *_RESELECT, False, "竹笛在两个离散音高间交替，笙的和声未作同样交替。"),
    Mix("mix_06", dizi(VIBRATO, 6.30, 10.10), "Vibrato", sheng("Winter Hunting", 0, 4.40),
        ((1.05, (*erhu("tremolo_m_017"), Source(ERHU, "legato&slide_up_f_003.wav", 0.30, 1.55),
                 *erhu("tremolo_m_024"))),
         (0.45, erhu("detache_f_005", "vibrato_roll_001"))), 0.45, -6, *_MASKED, True,
        "明亮的二胡快速起伏与滑动遮住竹笛的音高细节，需降低伴奏比重。",
        sheng_trim_fraction=1.0, erhu_trim_fraction=0.5, erhu_take_gains=((0.55, 1.00, 1.05), (0.75, 0.55))),
)

SCENE_01_LEAD = dizi(P9, 203.00, 243.00)
SCENE_01_BED = (
    sheng("Weishan Lake Boat Song", 4.60, 24.50),
    sheng("Taihang", 4.60, 21.20),
    sheng(_CHORD, 4.60, 15.50, technique=True),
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
    (26.59, 28.17, "音高震音", "L1"),
    (28.33, 30.01, "指颤音", "L1"),
    (37.38, 38.04, "快速历音", "L1"),
    (39.09, 39.75, "快速历音", "L1"),
)
OPTIONAL_EVENTS = ((23.40, 24.72, "指颤音"), (30.12, 31.13, "指颤音"))


@dataclass(frozen=True)
class Overlay:
    id: str
    start: float
    end: float
    sources: tuple[Source, ...]


DECOYS = (
    Overlay("decoy_01", 5.04, 6.95, (sheng(_DOUBLE, 0, 2.30, technique=True),)),
    Overlay("decoy_02", 9.90, 14.02, (sheng(_FLUTTER, 4.60, 9.50, technique=True),
                                      *erhu("tremolo_f_025"))),
    Overlay("decoy_03", 15.02, 18.89, (*erhu("legato&slide_up_f_001"),
                                      sheng(_SLIDE, 0, 4.50, technique=True))),
    Overlay("decoy_04", 31.48, 37.03, (*erhu("trill_long_m_025", "vibrato_roll_003"),
                                      sheng(_DOUBLE, 2.50, 5.20, technique=True))),
)
PITCH_ANCHORS = (
    Overlay("anchor_01", 7.30, 8.07, erhu("harmonic_artificial_005")),
    Overlay("anchor_02", 19.24, 21.30, (Source(ERHU, "vibrato_slide_009.wav", semitones=3),
                                      Source(ERHU, "harmonic_natural_005.wav", semitones=4))),
    Overlay("anchor_03", 26.59, 28.17, (Source(ERHU, "vibrato_roll_020.wav", start=0.12, semitones=6),
                                      sheng(_CHORD, 16.00, 16.35, technique=True, semitones=-3))),
)

SCENE_02_BED = (
    sheng("Qin Wang Po Zhen Yue", 0, 20.50, semitones=3),
    sheng("Winter Hunting", 4.60, 15.40),
    sheng("Abacus ring", 4.60, 11.00),
)


@dataclass(frozen=True)
class Window:
    id: str
    start: float
    end: float
    lead: Source
    annotations: tuple
    sources: tuple[Source, ...]
    label: str
    evidence: str


WINDOWS = (
    Window("tw_01", 3.00, 6.50, dizi(P1, 40.00, 45.50), (),
           (*erhu("legato&slide_up_f_005"), sheng(_SLIDE, 4.70, 8.70, technique=True)),
           "伴奏滑音_主奏平吹", "滑动由二胡与笙演奏，竹笛旋律按音级推进。总线 F0 会跳到伴奏。"),
    Window("tw_02", 11.00, 14.50, dizi(P1, 245.00, 250.50),
           (("FT", 245.73, 249.80),), erhu("detache_m_001"),
           "主奏花舌_伴奏平稳", "快速舌颤随竹笛主音，笙的和声和二胡弓音维持平稳。"),
    Window("tw_03", 19.00, 22.50, dizi(P1, 17.00, 22.50), (),
           (sheng(_FLUTTER, 9.70, 13.70, technique=True),),
           "伴奏花舌_主奏平吹", "快速包络脉冲来自笙，竹笛只有常规音头和旋律变化。"),
    Window("tw_04", 26.50, 30.00, dizi(PORTAMENTO, 17.90, 23.40),
           (("Portamento", 19.00, 19.73), ("Portamento", 21.78, 22.37)), (),
           "主奏滑音_伴奏平稳", "竹笛在两个过渡段连续滑动，笙的和声保持平稳。"),
)

PART_C = (
    ("q1_verdict", "核验放行", "标杆中的竹笛只有窄幅的平滑音高震音。笙的花舌颗粒与二胡抖弓属于伴奏，竹笛主线仍清晰。"),
    ("q2_verdict", "确认伴奏干扰_主奏无技法", "连续母带的平吹段与两条伴奏技法窗仍可跟听竹笛旋律。"
     "笙花舌、二胡抖弓会提高包络调制，伴奏滑音会牵动单音 F0，均可触发误报。"),
    ("q3_verdict", "调整混音比例重混", "受掩蔽的候选轨用不同色温的伴奏覆盖竹笛细节。"
     "等 RMS 仍可有不同声部比例，单一频谱倾斜也不能识别是哪一轨盖住了竹笛。应重设主伴比例后复听。"),
    ("q4_verdict", "听感流分离纠偏DSP", "比较主奏花舌、滑音窗与伴奏的对应技法窗。"
     "同频带内的调制脉冲和 F0 斜率可以测量，需沿竹笛连贯的音色与旋律复核归属。"),
    ("q5_verdict", "双轨并标保留", "连续母带开头的竹笛实录同时有振幅脉冲和周期音高起伏，"
     "应保留双标。纯震音槽位遇主奏花舌或指颤应重选，比例掩蔽应重混。"),
)


def source_assets():
    leads = [mix.lead for mix in MIXES] + [SCENE_01_LEAD] + [window.lead for window in WINDOWS]
    sources = leads + [*SCENE_01_BED, *SCENE_02_BED]
    for mix in MIXES:
        sources.append(mix.sheng)
        sources.extend(source for _, group in mix.erhu_groups for source in group)
    for overlay in (*DECOYS, *PITCH_ANCHORS, *WINDOWS):
        sources.extend(overlay.sources)
    paths = {corpus: set() for corpus in STAGING}
    for source in sources:
        paths[source.corpus].add(source.path)
    for lead in leads:
        paths[CBF].update(lead.annotation_files().values())
    return {corpus: sorted(members) for corpus, members in paths.items()}


def required_assets():
    """Archive-relative CBFdataset members for the original staging interface."""
    return source_assets()[CBF]
