from __future__ import annotations

from dataclasses import dataclass

from src.dataset_build import POINT_NOTATION_MAP


@dataclass(frozen=True)
class DecodedPoint:
    text: str
    events: list[str]


def decode_point_fields(first: object, second: object = "", notes: object = "") -> DecodedPoint:
    first_code = _clean(first)
    second_code = _clean(second)
    note_text = _clean(notes)
    events: list[str] = []

    if first_code:
        first_events, first_is_fault = _decode_serve_cell(first_code, "first")
        events.extend(first_events)
    else:
        first_is_fault = False

    if second_code:
        second_events, _ = _decode_serve_cell(second_code, "second")
        events.extend(second_events)
    elif first_is_fault:
        events.append("second serve was not charted")

    if note_text:
        events.append(f"note: {note_text}")

    return DecodedPoint(text="; ".join(events), events=events)


def _decode_serve_cell(code: str, serve_label: str) -> tuple[list[str], bool]:
    if code in POINT_NOTATION_MAP["special_point_codes"]:
        return [POINT_NOTATION_MAP["special_point_codes"][code]], False

    events: list[str] = []
    i = 0
    lets = 0
    while i < len(code) and code[i] == "c":
        lets += 1
        i += 1
    if lets:
        events.append(f"{serve_label} serve had {lets} let{'s' if lets != 1 else ''}")

    if i >= len(code):
        return events, False

    direction_code = code[i]
    serve_direction = POINT_NOTATION_MAP["serve_directions"].get(
        direction_code, f"unknown serve direction {direction_code}"
    )
    i += 1

    serve_and_volley = False
    if i < len(code) and code[i] == "+":
        serve_and_volley = True
        i += 1

    if i < len(code) and code[i] in POINT_NOTATION_MAP["serve_fault_types"]:
        fault = POINT_NOTATION_MAP["serve_fault_types"][code[i]]
        events.append(f"{serve_label} serve: {serve_direction}, {fault}")
        return events, True

    if serve_and_volley:
        events.append(f"{serve_label} serve: {serve_direction} in, serve-and-volley attempt")
    else:
        events.append(f"{serve_label} serve: {serve_direction} in")

    if i < len(code) and code[i] in POINT_NOTATION_MAP["serve_only_outcomes"]:
        outcome = POINT_NOTATION_MAP["serve_only_outcomes"][code[i]]
        events.append(f"serve outcome: {outcome}")
        return events, False

    rally = code[i:]
    if rally:
        events.extend(_decode_rally(rally))
    return events, False


def _decode_rally(rally: str) -> list[str]:
    events: list[str] = []
    i = 0
    shot_index = 0
    while i < len(rally):
        char = rally[i]
        if char in {" ", ","}:
            i += 1
            continue
        if char not in POINT_NOTATION_MAP["shot_types"]:
            events.append(f"unparsed token: {char}")
            i += 1
            continue

        shot_index += 1
        shot_type = POINT_NOTATION_MAP["shot_types"][char]
        i += 1

        modifiers = []
        while i < len(rally) and rally[i] in POINT_NOTATION_MAP["rally_modifiers"]:
            modifiers.append(POINT_NOTATION_MAP["rally_modifiers"][rally[i]])
            i += 1

        direction = None
        if i < len(rally) and rally[i] in POINT_NOTATION_MAP["shot_directions"]:
            direction = POINT_NOTATION_MAP["shot_directions"][rally[i]]
            i += 1

        depth = None
        if shot_index == 1 and i < len(rally) and rally[i] in POINT_NOTATION_MAP["return_depth"]:
            depth = POINT_NOTATION_MAP["return_depth"][rally[i]]
            i += 1

        while i < len(rally) and rally[i] in POINT_NOTATION_MAP["rally_modifiers"]:
            modifiers.append(POINT_NOTATION_MAP["rally_modifiers"][rally[i]])
            i += 1

        ending = None
        error = None
        if i + 1 < len(rally) and rally[i] in POINT_NOTATION_MAP["error_types"]:
            if rally[i + 1] in POINT_NOTATION_MAP["rally_endings"]:
                error = POINT_NOTATION_MAP["error_types"][rally[i]]
                ending = POINT_NOTATION_MAP["rally_endings"][rally[i + 1]]
                i += 2
        if ending is None and i < len(rally) and rally[i] in POINT_NOTATION_MAP["rally_endings"]:
            ending = POINT_NOTATION_MAP["rally_endings"][rally[i]]
            i += 1

        pieces = [shot_type]
        if direction:
            pieces.append(direction)
        if depth:
            pieces.append(depth)
        pieces.extend(modifiers)
        if error:
            pieces.append(error)
        if ending:
            pieces.append(ending)
        events.append("shot: " + ", ".join(pieces))
    return events


def _clean(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if text == "nan":
        return ""
    return text.strip()
