"""Public answer vocabulary and the MU v2.6 scoring contract."""

import json
import math
import re
from collections import Counter
from pathlib import Path

TASK_TYPE = "U2_DIZI"
SCHEMA_VERSION = "apau_v3.1_mu_v2.6"
REF_IDS = tuple(f"ref_{number:02d}" for number in range(1, 7))
WINDOW_IDS = tuple(f"tw_{number:02d}" for number in range(1, 5))
EVENT_TRACK = "piece_01"
WINDOW_TRACK = "piece_02"
EVENT_TRACK_SECONDS = 40.0
Q2_EVENT_SPANS = ((9.90, 14.02), (31.48, 37.03))
Q2_WINDOW_ID = "tw_01"

REF_VERDICTS = frozenset({"音高震音", "复合震音", "指颤音", "花舌", "连续滑音", "快速历音"})
REF_DISPOSITIONS = frozenset({"核验入库", "拆分复合标注", "重分大类入库"})
EVENT_HYBRID_TYPES = frozenset({"连续滑音", "快速历音"})
EVENT_INTERVAL_TYPES = frozenset({"花舌", "指颤音", "音高震音", "气震音"})
EVENT_TYPES = EVENT_HYBRID_TYPES | EVENT_INTERVAL_TYPES
WINDOW_LABELS = EVENT_TYPES | {"平吹无技法"}
PART_C_VERDICTS = {
    "q1_verdict": REF_DISPOSITIONS,
    "q2_verdict": frozenset({"确认无技法", "标为演奏技法"}),
    "q3_verdict": REF_DISPOSITIONS,
    "q4_verdict": frozenset({"听感纠偏DSP", "以DSP为准"}),
    "q5_verdict": frozenset({"双轨并标保留", "强行单选删除", "必须返棚重录"}),
}
UNSAFE_REFS = frozenset({"ref_01", "ref_04"})
PITCH_CO_OCCURRENCE = frozenset({"音高震音", "气震音"})
RANK_FIELDS = ("modulation_rate_rank", "pitch_excursion_rank")
JUDGE_VERDICTS = frozenset({"TRUE", "UNKNOWN", "FALSE"})

_PITCH_PATTERN = r"^([A-Ga-g])([#b♯♭]?)(-?[0-9]+)$"
_PITCH_CLASSES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
_RESULT_BLOCK = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?定量结果[ \t]*[:：]?(?:[ \t]+#+)?[ \t]*\r?$"
    r"\n(?:[ \t]*\r?\n)*[ \t]*```json[ \t]*\r?\n"
    r"(?P<body>.*?)^[ \t]*```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)


def pitch_to_midi(note):
    """Return the MIDI number of a scientific pitch name, or None if invalid."""
    if not isinstance(note, str):
        return None
    match = re.fullmatch(_PITCH_PATTERN, note)
    if not match:
        return None
    letter, accidental, octave = match.groups()
    try:
        semitone = _PITCH_CLASSES[letter.upper()] + (int(octave) + 1) * 12
    except ValueError:
        return None
    semitone += {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[accidental]
    return semitone if 0 <= semitone <= 127 else None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(name):
    raise ValueError(f"Non-finite JSON number {name}")


def read_json_object(text):
    result = json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def read_json(path):
    return read_json_object(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, content):
    Path(path).write_text(
        json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_answer(text):
    """Parse a JSON object or the final 定量结果 fenced JSON block in Markdown."""
    text = text.removeprefix("\ufeff")
    if text.lstrip().startswith(("{", "[")):
        return read_json_object(text)
    blocks = list(_RESULT_BLOCK.finditer(text))
    if not blocks:
        raise ValueError("Expected a JSON object or a fenced JSON block under 定量结果")
    block = blocks[-1]
    if text[block.end():].strip():
        raise ValueError("The 定量结果 JSON block must be at the end of the answer")
    return read_json_object(block["body"])


def load_answer(path):
    return parse_answer(Path(path).read_text(encoding="utf-8-sig"))


def _enum(labels):
    return {"type": "string", "enum": sorted(labels)}


def _object(properties, optional=()):
    return {
        "type": "object",
        "required": [name for name in properties if name not in optional],
        "additionalProperties": False,
        "properties": properties,
    }


def _identified_array(item, key, ids):
    return {
        "type": "array",
        "minItems": len(ids),
        "maxItems": len(ids),
        "items": item,
        "allOf": [
            {"contains": {"properties": {key: {"const": identifier}}}}
            for identifier in ids
        ],
    }


def build_answer_contract():
    string = {"type": "string"}
    rank = {"type": "integer", "minimum": 1, "maximum": len(REF_IDS)}
    time = {"type": "number", "minimum": 0.0, "maximum": EVENT_TRACK_SECONDS}
    ref = _object({
        "ref_id": _enum(REF_IDS),
        "verdict": _enum(REF_VERDICTS),
        "disposition": _enum(REF_DISPOSITIONS),
        "modulation_rate_rank": rank,
        "pitch_excursion_rank": rank,
        "evidence": string,
    })
    event = _object({
        "track_id": _enum((EVENT_TRACK,)),
        "start_sec": time,
        "end_sec": time,
        "event_type": _enum(EVENT_TYPES),
        "pitch_note": {"type": ["string", "null"], "pattern": _PITCH_PATTERN},
        "evidence": string,
    }, optional=("pitch_note",))
    window = _object({
        "track_id": _enum((WINDOW_TRACK,)),
        "window_id": _enum(WINDOW_IDS),
        "technique": _enum(WINDOW_LABELS),
        "dsp_trap_note": string,
    })
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "u2_dizi_diagnosis.json",
        **_object({
            "part_a": _object({
                "selected_ref": _enum(REF_IDS),
                "ref_assessments": _identified_array(ref, "ref_id", REF_IDS),
            }),
            "part_b": _object({
                "events": {"type": "array", "items": event},
                "technique_windows": _identified_array(window, "window_id", WINDOW_IDS),
            }),
            "part_c_decisions": _object({
                name: _enum(labels) for name, labels in PART_C_VERDICTS.items()
            }),
            "part_c_rationales": _object({
                name.removesuffix("_verdict"): string for name in PART_C_VERDICTS
            }),
        }, optional=("part_c_rationales",)),
    }


def _validate(value, schema, path, errors):
    kind = schema["type"]
    if kind == ["string", "null"]:
        if value is None:
            return
        kind = "string"
    if kind == "object" and isinstance(value, dict):
        errors.extend(f"{path}.{key} is required" for key in schema["required"] if key not in value)
        for key, field in value.items():
            if key in schema["properties"]:
                _validate(field, schema["properties"][key], f"{path}.{key}", errors)
            else:
                errors.append(f"{path}.{key} is not an answer field")
    elif kind == "array" and isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            errors.append(f"{path} must have {schema['minItems']} rows")
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]", errors)
    elif kind in {"number", "integer"} and is_finite_number(value):
        if kind == "integer" and value != int(value):
            errors.append(f"{path} must be an integer")
        elif not schema["minimum"] <= value <= schema["maximum"]:
            errors.append(f"{path} is outside [{schema['minimum']}, {schema['maximum']}]")
    elif kind == "string" and isinstance(value, str):
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path} is outside the closed vocabulary")
        if "pattern" in schema and pitch_to_midi(value) is None:
            errors.append(f"{path} is not a MIDI pitch name")
    else:
        errors.append(f"{path} must be of type {kind}")


def is_finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def section(answer, name):
    value = answer.get(name)
    return value if isinstance(value, dict) else {}


def rows(part, name):
    value = part.get(name)
    return value if isinstance(value, list) else []


def _id_counts(entries, key):
    identifiers = (row.get(key) for row in entries if isinstance(row, dict))
    return Counter(identifier for identifier in identifiers if isinstance(identifier, str))


def unique_rows(entries, key):
    """Index submitted rows and withhold credit for every repeated identifier."""
    counts = _id_counts(entries, key)
    return {
        row[key]: row for row in entries
        if isinstance(row, dict) and isinstance(row.get(key), str) and counts[row[key]] == 1
    }


def validate_answer(answer):
    """Describe contract violations while allowing independent atoms to be scored."""
    errors = []
    _validate(answer, build_answer_contract(), "$", errors)
    if not isinstance(answer, dict):
        return errors
    part_a, part_b = section(answer, "part_a"), section(answer, "part_b")
    for entries, key, expected in (
        (rows(part_a, "ref_assessments"), "ref_id", REF_IDS),
        (rows(part_b, "technique_windows"), "window_id", WINDOW_IDS),
    ):
        counts = _id_counts(entries, key)
        errors.extend(f"{key} {identifier} appears {counts[identifier]} times"
                      for identifier in expected if counts[identifier] != 1)
    for index, event in enumerate(rows(part_b, "events")):
        if isinstance(event, dict):
            start, end = event.get("start_sec"), event.get("end_sec")
            if is_finite_number(start) and is_finite_number(end) and end <= start:
                errors.append(f"$.part_b.events[{index}].end_sec must be greater than start_sec")
    return errors


def _requires(metric, minimum=1):
    return {"metric": metric, "op": ">=", "value": minimum}


def _criterion(identifier, weight, description, requires=(), route="PROGRAM"):
    return {
        "id": identifier,
        "weight": float(weight),
        "route": route,
        "requires": list(requires),
        "description": description,
    }


def _text_criterion(identifier, description, requires, *, gt, pass_text, fail_text, evidence_anchor):
    return {
        **_criterion(identifier, 6, description, requires, "TEXT"),
        "gt": gt,
        "pass": pass_text,
        "fail": fail_text,
        "evidence_anchor": evidence_anchor,
    }


def build_rubric():
    part_a = [
        _criterion("U2D_A1", 15, "唯一纯音高震音标杆选择"),
        _criterion("U2D_A2", 15, "六轨互斥技法与入库处置"),
        _criterion("U2D_A3", 10, "双轴 Kendall tau_b 排序",
                   [_requires("U2D_A2_VERDICT_ACC", 0.50)]),
    ]
    part_b = [
        _criterion("U2D_B1", 10, "L1 事件 F1"),
        _criterion("U2D_B2", 10, "L2 事件 F1"),
        _criterion("U2D_B3", 5, "关键长音音名核验", [_requires("PITCH_EVENTS_HIT")]),
        _criterion("U2D_B4", 5, "指定时间窗标签核验"),
    ]
    part_c = [
        _text_criterion(
            "U2D_C1", "纯震音与复合标注",
            [_requires("REF_05_VERDICT_HIT"), _requires("REF_03_VERDICT_HIT")],
            gt="拆分复合标注。两轨都有窄幅周期 FM，ref_03 另有显著的周期 AM。",
            pass_text="引用两轨的音高与振幅听辨证据，说明强 AM 与周期 FM 同现时应分别记录。",
            fail_text="仅依据音高周期放行候选轨，或缺少可复核的双维度对比。",
            evidence_anchor="ref_05 与 ref_03 的持续音。",
        ),
        _text_criterion(
            "U2D_C2", "平吹阴性对照与听辨",
            [_requires("TW_01_HIT"), _requires("PIECE_01_DECOYS_CLEAR"), _requires("L1_RECALL", 0.25)],
            gt="确认无技法。正常换音与音头可扩大 F0 跨度和 AM 深度，造成自动报警。",
            pass_text="结合两条母带的题定乐段说明常规旋律与装饰性调制的听感差异，确认三处报警均为误报。",
            fail_text="将报警视为技法证据，或没有说明这些变化如何随正常换音和分句出现。",
            evidence_anchor="piece_01 的 9.90–14.02 s、31.48–37.03 s 与 piece_02 的 tw_01。",
        ),
        _text_criterion(
            "U2D_C3", "花舌与指颤音的调制机制",
            [_requires("REF_01_VERDICT_HIT"), _requires("REF_04_VERDICT_HIT")],
            gt="重分大类入库。花舌的包络脉冲更快，指颤音在离散音高之间交替。",
            pass_text="用两轨证据比较速率、音高轨迹和高频气流，解释单一指标的误判并分别按实听技法入库。",
            fail_text="仅凭高频能量或 AM 峰值判定，或将任一轨放行到纯音高震音库。",
            evidence_anchor="ref_01 的花舌与 ref_04 的指颤音。",
        ),
        _text_criterion(
            "U2D_C4", "滑音轨迹与单标签分类边界",
            [_requires("REF_02_VERDICT_HIT"), _requires("REF_06_VERDICT_HIT"),
             _requires("CO_OCCURRENCE_HIT")],
            gt="听感纠偏DSP。连续滑音平滑过渡，快速历音经过多个阶梯音级，单标签遗漏母带中的一维调制。",
            pass_text="对比滑音轨迹，定位并说明母带中 AM 与 FM 的共现证据，用听感补正单标签输出。",
            fail_text="混淆两类滑音，或接受遗漏已听辨调制的单标签输出。",
            evidence_anchor="ref_02、ref_06 与 piece_01 的 2.02–2.45 s。",
        ),
        _text_criterion(
            "U2D_C5", "曲目双轨保留与参考库质检",
            [_requires("CO_OCCURRENCE_HIT"), _requires("REF_01_DISPOSITION_HIT"),
             _requires("REF_04_DISPOSITION_HIT")],
            gt="双轨并标保留。母带标注忠实保留同时可辨的两种调制，孤立参考槽位按技法纯度审核。",
            pass_text="用母带共现与参考库筛选的具体证据，说明保留双轨及另行标注或归类的理由。",
            fail_text="主张删除一条真实技法或返棚重录，或把纯参考库的入库规则直接套用于母带。",
            evidence_anchor="piece_01 的 2.02–2.45 s 与 Part A 的入库处置。",
        ),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "task_type": TASK_TYPE,
        "max_score": 100.0,
        "gates": [
            {"id": "G_NO_UNSAFE_SELECT", "route": "PROGRAM", "gate_eval": "verdict",
             "unsafe_refs": sorted(UNSAFE_REFS)},
        ],
        "caps": [
            {"id": "CAP_WRONG_SELECT", "route": "PROGRAM", "max_score": 55.0},
            {"id": "CAP_L1_MISS", "route": "PROGRAM", "max_score": 45.0},
        ],
        "parents": [
            {"id": f"U2D_{label}", "weight": sum(child["weight"] for child in children),
             "children": children}
            for label, children in (("A", part_a), ("B", part_b), ("C", part_c))
        ],
        "deductions": {
            "max_deduction": 20.0,
            "items": [
                {"id": "D_PLAIN_AS_TECH", "route": "PROGRAM", "deduction": -10.0},
                {"id": "D_MOD_CONFUSION", "route": "PROGRAM", "deduction": -10.0},
                {"id": "D_SPAM_FP", "route": "PROGRAM", "deduction": -15.0},
                {"id": "D_DSP_OVERCLAIM", "route": "TEXT", "deduction": -10.0,
                 "verifier": "verify.v2"},
            ],
        },
    }
