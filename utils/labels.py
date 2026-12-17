import math
import re

NAME = re.compile(r"[a-z]([a-z0-9_]*[a-z0-9])?")  # snake_case: starts with a letter, no trailing underscore


def parse_part(part):
    """'rice_hull_10' -> ('rice_hull', 10.0)"""
    if "_" not in part:
        raise ValueError(f"Invalid label part: {part!r} (expected <adulterant>_<percent>, e.g. rice_hull_10)")
    name, number = part.rsplit("_", 1)
    name = name.lower()
    if not NAME.fullmatch(name):
        raise ValueError(
            f"Invalid adulterant name in {part!r}: use letters, digits and underscores, "
            "starting with a letter (e.g. rice_hull_10)"
        )

    try:
        value = float(number)
    except ValueError as error:
        raise ValueError(f"The part after the last underscore must be a number: {part!r}") from error
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"Label percentage must be between 0 and 100: {part!r}")
    return name, value


def parse_label(text):
    """'rice_hull_5 salt_0' -> {'rice_hull': 5.0, 'salt': 0.0}"""
    values = {}
    for part in str(text).split():
        name, value = parse_part(part)
        if name in values:
            raise ValueError(f"Adulterant {name!r} appears twice in label {text!r}")
        values[name] = value
    if not values:
        raise ValueError("Label must contain at least one adulterant")
    return values


def infer_label_keys(labels):
    """The model's output order: the adulterant names, sorted alphabetically."""
    key_sets = [set(parse_label(label)) for label in labels]
    if not key_sets:
        raise ValueError("Cannot infer outputs from an empty manifest")
    keys = key_sets[0]
    for label, label_keys in zip(labels, key_sets):
        if label_keys != keys:
            raise ValueError(
                f"Every folder in a training run must name the same adulterants. "
                f"Expected {sorted(keys)}, but {label!r} has {sorted(label_keys)}. "
                "Write an absent adulterant as zero, e.g. rice_hull_5 salt_0."
            )
    return tuple(sorted(keys))
