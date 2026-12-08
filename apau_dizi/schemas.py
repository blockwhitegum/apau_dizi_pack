"""Public answer vocabulary and the MU v2.6 scoring contract."""

import json
import math
import re
from collections import Counter
from pathlib import Path

TASK_TYPE = "U2_DIZI"
SCHEMA_VERSION = "apau_v3.1_mu_v2.6"
MIX_IDS = tuple(f"mix_{number:02d}" for number in range(1, 7))
WINDOW_IDS = tuple(f"tw_{number:02d}" for number in range(1, 5))
EVENT_TRACK = "scene_01"
WINDOW_TRACK = "scene_02"
EVENT_TRACK_SECONDS = 40.0
UNSAFE_MIXES = frozenset({"mix_01", "mix_02", "mix_05", "mix_06"})

VERDICT_DISPOSITION = {
    "合格纯震主奏混音": "核验放行",
    "主奏花舌混入": "退回重选主奏轨",
    "主奏指颤混入": "退回重选主奏轨",
    "主奏复合气震": "拆分复合标注",
    "主奏滑历音无震音": "退回重选主奏轨",
    "伴奏掩蔽主奏": "调整混音比例重混",
}
MIX_VERDICTS = frozenset(VERDICT_DISPOSITION)
MIX_DISPOSITIONS = frozenset(VERDICT_DISPOSITION.values())
LEAD_PROMINENCE_LABELS = frozenset({"主奏清晰", "伴奏掩蔽"})
EVENT_HYBRID_TYPES = frozenset({"连续滑音", "快速历音"})
EVENT_INTERVAL_TYPES = frozenset({"花舌", "指颤音", "音高震音", "气震音"})
EVENT_TYPES = EVENT_HYBRID_TYPES | EVENT_INTERVAL_TYPES
SOLO_WINDOW_LABELS = frozenset({"主奏花舌_伴奏平稳", "主奏滑音_伴奏平稳", "主奏气震_伴奏平稳"})
WINDOW_LABELS = SOLO_WINDOW_LABELS | {
    "伴奏花舌_主奏平吹", "伴奏滑音_主奏平吹", "伴奏掩蔽主奏", "双声部均平稳",
}
PART_C_VERDICTS = {
    "q1_verdict": MIX_DISPOSITIONS,
    "q2_verdict": frozenset({"确认伴奏干扰_主奏无技法", "标为主奏技法"}),
    "q3_verdict": MIX_DISPOSITIONS,
    "q4_verdict": frozenset({"听感流分离纠偏DSP", "以单音DSP为准"}),
    "q5_verdict": frozenset({"双轨并标保留", "强行单选删除", "必须返棚重录"}),
}
PITCH_CO_OCCURRENCE = frozenset({"音高震音", "气震音"})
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


def read_json_array(path):
    result = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                        object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(result, list):
        raise ValueError("Expected a JSON array")
    return result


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
    time = {"type": "number", "minimum": 0.0, "maximum": EVENT_TRACK_SECONDS}
    mix = _object({
        "mix_id": _enum(MIX_IDS),
        "verdict": _enum(MIX_VERDICTS),
        "disposition": _enum(MIX_DISPOSITIONS),
        "lead_prominence": _enum(LEAD_PROMINENCE_LABELS),
        "backing_confounder": {"type": "boolean"},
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
                "selected_mix": _enum(MIX_IDS),
                "mix_assessments": _identified_array(mix, "mix_id", MIX_IDS),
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
    elif kind == "number" and is_finite_number(value):
        if not schema["minimum"] <= value <= schema["maximum"]:
            errors.append(f"{path} is outside [{schema['minimum']}, {schema['maximum']}]")
    elif kind == "boolean" and type(value) is bool:
        return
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
        (rows(part_a, "mix_assessments"), "mix_id", MIX_IDS),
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


def _requires(metric, value=1, op=">="):
    return {"metric": metric, "op": op, "value": value}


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
        _criterion("U2D_A1", 5, "唯一纯音高震音主奏混音选择"),
        _criterion("U2D_A2", 15, "六轨类别与工程处置"),
        _criterion("U2D_A3", 5, "主奏清晰度与伴奏干扰辨识", [_requires("A2_VERDICT_HITS", 3)]),
    ]
    part_b = [
        _criterion("U2D_B1", 15, "L1 事件 F1"),
        _criterion("U2D_B2", 15, "L2 事件 F1"),
        _criterion("U2D_B3", 5, "关键长音音名核验", [_requires("PITCH_EVENTS_HIT")]),
        _criterion("U2D_B4", 10, "指定时间窗跨声部归属"),
    ]
    part_c = [
        _text_criterion(
            "U2D_C1", "标杆纯度与伴奏织体",
            [_requires("SELECTED_MIX_HIT", 1, "=="), _requires("SELECTED_MIX_CONFOUNDER_HIT", 1, "==")],
            gt="核验放行。合格竹笛主奏上是窄幅平滑 FM，伴奏声部另有快速颗粒。",
            pass_text="引用标杆轨的主奏和伴奏听辨证据，说明伴奏的快速调制如何与主奏区分。",
            fail_text="将伴奏技法归给竹笛，或缺少可复核的声部证据。",
            evidence_anchor="所选标杆中的竹笛持续音和伴奏织体。",
        ),
        _text_criterion(
            "U2D_C2", "伴奏干扰与竹笛平吹",
            [_requires("SCENE_02_BACKING_WIN_HITS", 2), _requires("DECOY_DISTINCT_FP", 0, "=="),
             _requires("L1_HITS", 4)],
            gt="确认伴奏干扰_主奏无技法。伴奏花舌、抖弓与滑音可在总线上引起调制峰和 F0 变化。",
            pass_text="结合连续母带的平吹段与指定窗，解释听感归因及单音 DSP 产生误报的原因。",
            fail_text="将总线报警直接归给竹笛，或未说明具体声部的听感证据。",
            evidence_anchor="连续母带的平吹段及伴奏技法窗。",
        ),
        _text_criterion(
            "U2D_C3", "掩蔽的识别与重混",
            [_requires("PART_A_MASKED_HITS", 2, "=="), _requires("A_PROMINENCE_HITS", 5)],
            gt="调整混音比例重混。不同色温的伴奏均可遮盖主奏，等总线 RMS 与单一倾斜无法衡量主伴比例。",
            pass_text="比较听到的不同遮盖织体，给出主伴比例调整及复核依据。",
            fail_text="仅凭总线响度或单项频谱阈值，或把比例问题当作主奏技法错误。",
            evidence_anchor="Part A 的掩蔽样本。",
        ),
        _text_criterion(
            "U2D_C4", "同频带技法的声部归属",
            [_requires("SCENE_02_SOLO_WIN_HITS", 2), _requires("L2_NON_COOCCUR_HITS")],
            gt="听感流分离纠偏DSP。总线能测到花舌脉冲或滑变，发声声部需要跟听确认。",
            pass_text="比较竹笛与伴奏发出的同类技法，说明音色和旋律连贯性怎样纠偏单音脚本。",
            fail_text="将调制峰或音高斜率直接视为声部证据。",
            evidence_anchor="指定窗的花舌及滑音对照与连续母带的可复核事件。",
        ),
        _text_criterion(
            "U2D_C5", "母带共现与纯技法槽位处置",
            [_requires("CO_OCCURRENCE_HIT", 1, "=="), _requires("B3_PITCH_HITS", 2),
             _requires("A2_VERDICT_HITS", 4)],
            gt="双轨并标保留。竹笛振幅调制与音高震音实录共现可并标，纯技法槽位依主奏技法和比例分别质检。",
            pass_text="引用实录共现证据，解释何时保留、何时重选主奏、何时重混。",
            fail_text="删去真实共现技法，或混淆重选和重混的适用条件。",
            evidence_anchor="连续母带的合法共现与 Part A 的处置。",
        ),
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "task_type": TASK_TYPE,
        "max_score": 100.0,
        "gates": [
            {"id": "G_NO_UNSAFE_SELECT", "route": "PROGRAM", "gate_eval": "verdict",
             "unsafe_mixes": sorted(UNSAFE_MIXES)},
        ],
        "caps": [
            {"id": "CAP_WRONG_SELECT", "route": "PROGRAM", "max_score": 45.0},
            {"id": "CAP_ATTRIBUTION_FAIL", "route": "PROGRAM", "max_score": 28.0},
        ],
        "parents": [
            {"id": f"U2D_{label}", "weight": sum(child["weight"] for child in children),
             "children": children}
            for label, children in (("A", part_a), ("B", part_b), ("C", part_c))
        ],
        "deductions": {
            "max_deduction": 20.0,
            "items": [
                {"id": "D_BACKING_AS_SOLO", "route": "PROGRAM", "deduction": -10.0},
                {"id": "D_MASK_AS_TECH", "route": "PROGRAM", "deduction": -10.0},
                {"id": "D_SPAM_FP", "route": "PROGRAM", "deduction": -15.0},
                {"id": "D_UNGROUNDED_CLAIM", "route": "TEXT", "deduction": -10.0,
                 "verifier": "verify.v2"},
            ],
        },
    }
