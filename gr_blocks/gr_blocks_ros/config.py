"""The layered config: the parent json (config/gr_blocks.json, every key with its default) + an experiment's json
(experiments/<name>/experiment.json, only the keys it changes) + per-run overrides ("mode=sim"). No ROS needed, except
default_parent(), which finds the installed parent json.

    python3 -m gr_blocks_ros.config [--parent P] [--experiment DIR] [--out FILE] [key=value ...]

prints the resolved config (or writes it to FILE). Nothing is written back to a source file.

Layers, in order: the parent, the experiment's json, the calibration (mode real only), the overrides. The calibration is the
newest file of each kind under CALIBRATION_DIR (env GR_BLOCKS_CALIBRATION_DIR, default ~/.config/gr_blocks/calibration):
<kind>/<YYYY-MM-DD_HHMMSS>.json, e.g. table/ (gr_blocks_ros.tools.table_calibrate, each morning), kinect/ (later). Only
the file's "config" object is merged (same rules as an experiment's json); the rest of the file is the measurement record.

Merge rules (merge()):
  - dicts merge key by key, recursively; lists and scalars replace;
  - a DATA_MAP (a dict whose keys are data, e.g. the columns of "towers.sim") is replaced as a whole;
  - a key the parent does not have is an error (a typo fails loudly), except inside a FREE section ("custom");
  - "_key" (a doc string) is allowed when "key" is known, "_comment" anywhere;
  - the type must match the parent's (int and float are interchangeable; a parent null accepts anything).
"""
import argparse
import copy
import json
import os
import sys

EXPERIMENT_JSON = "experiment.json"  # in each experiment folder; optional (no file = no overrides)
DATA_MAPS = {"towers.sim", "towers.real", "placed.sim", "placed.real", "cubes", "calibration"}  # replaced as a whole by a child or an override
FREE = {"custom"}  # a sub-experiment's own settings: any keys
CALIBRATION_ENV = "GR_BLOCKS_CALIBRATION_DIR"
CALIBRATION_DEFAULT = os.path.join("~", ".config", "gr_blocks", "calibration")
RESOLVED = "_resolved"  # added to the result: where it came from (parent, experiment, overrides)


class ConfigError(ValueError):
    pass


def default_parent():
    """The installed config/gr_blocks.json (what the launch reads today)."""
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("gr_blocks_ros"), "config", "gr_blocks.json")


def load_json(path):
    with open(path) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as error:
            raise ConfigError(f"{path}: not valid json: {error}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a json object at the top")
    return data


def _check_type(path, parent, child):
    if parent is None:
        return
    numbers = (int, float)
    if isinstance(parent, bool) or isinstance(child, bool):
        ok = isinstance(parent, bool) and isinstance(child, bool)
    elif isinstance(parent, numbers):
        ok = isinstance(child, numbers)
    else:
        ok = isinstance(child, type(parent))
    if not ok:
        raise ConfigError(f"{path}: expected {type(parent).__name__} like the parent, got {type(child).__name__} ({child!r})")


def merge(parent, child, path=""):
    """parent with child's values on top (new dicts; the inputs are not changed). Raises ConfigError (see the module doc)."""
    result = copy.deepcopy(parent)
    for key, value in child.items():
        full = f"{path}.{key}" if path else key
        if path in FREE or path.split(".")[0] in FREE:
            result[key] = copy.deepcopy(value)
            continue
        if key.startswith("_"):
            if key != "_comment" and key[1:] not in parent and key[1:] not in child:
                raise ConfigError(f"{full}: a doc string for an unknown key {key[1:]!r}")
            result[key] = copy.deepcopy(value)
            continue
        if key not in parent:
            if key in FREE and not path:
                result[key] = copy.deepcopy(value)
                continue
            raise ConfigError(f"{full}: unknown key (not in the parent json)")
        _check_type(full, parent[key], value)
        if isinstance(value, dict) and full not in DATA_MAPS and isinstance(parent[key], dict):  # a parent null takes it whole
            result[key] = merge(parent[key], value, full)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_override(text):
    """"a.b=value" -> (["a", "b"], value); value is json if it parses ("true", "3", '"x"', '{"2": "AB"}'), else the text."""
    if "=" not in text:
        raise ConfigError(f"override {text!r}: expected key=value")
    key, raw = text.split("=", 1)
    if not key:
        raise ConfigError(f"override {text!r}: empty key")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.split("."), value


def apply_override(cfg, text):
    """Set one "a.b=value" in cfg (in place), with the same rules as merge(): the key must exist (except inside a data map
    or a free section), the type must match."""
    keys, value = parse_override(text)
    nested = value
    for key in reversed(keys[1:]):
        nested = {key: nested}
    # the parent for merge is cfg itself, so unknown keys and wrong types are caught the same way; inside a data map
    # the map is copied and changed, so the override edits it rather than replacing it
    for i in range(1, len(keys)):
        if ".".join(keys[:i]) in DATA_MAPS:
            data_map = copy.deepcopy(_get(cfg, keys[:i]))
            _set(data_map, keys[i:], value)
            nested = data_map
            for key in reversed(keys[1:i]):
                nested = {key: nested}
            break
    merged = merge(cfg, {keys[0]: nested})
    cfg.clear()
    cfg.update(merged)


def _get(cfg, keys):
    for key in keys:
        cfg = cfg[key]
    return cfg


def _set(cfg, keys, value):
    for key in keys[:-1]:
        cfg = cfg.setdefault(key, {})
    cfg[keys[-1]] = value


def calibration_dir():
    """The folder of the calibration files (env GR_BLOCKS_CALIBRATION_DIR, else ~/.config/gr_blocks/calibration)."""
    return os.path.expanduser(os.environ.get(CALIBRATION_ENV) or CALIBRATION_DEFAULT)


def calibration_files(folder=None):
    """{kind: path of its newest file} under the calibration folder (kinds = its sub-folders; names sort by time)."""
    folder = folder or calibration_dir()
    if not os.path.isdir(folder):
        return {}
    newest = {}
    for kind in sorted(os.listdir(folder)):
        files = sorted(f for f in os.listdir(os.path.join(folder, kind)) if f.endswith(".json")) \
            if os.path.isdir(os.path.join(folder, kind)) else []
        if files:
            newest[kind] = os.path.join(folder, kind, files[-1])
    return newest


def _mode(cfg, overrides):
    """The mode after the overrides (the calibration layer depends on it, and goes before them)."""
    trial = copy.deepcopy(cfg)
    for text in overrides:
        apply_override(trial, text)
    return trial.get("mode")


def resolve(experiment_dir=None, overrides=(), parent=None):
    """The resolved config: the parent json (default_parent() if None), merged with experiment_dir/experiment.json
    (if there is one), then the overrides ("key=value"). Adds RESOLVED: {"parent", "experiment", "overrides"}."""
    parent = parent or default_parent()
    cfg = load_json(parent)
    child_path = None
    if experiment_dir is not None:
        if not os.path.isdir(experiment_dir):
            raise ConfigError(f"experiment folder {experiment_dir!r} does not exist")
        child_path = os.path.join(experiment_dir, EXPERIMENT_JSON)
        if os.path.isfile(child_path):
            try:
                cfg = merge(cfg, load_json(child_path))
            except ConfigError as error:
                raise ConfigError(f"{child_path}: {error}") from None
        else:
            child_path = None
    used = {}
    if _mode(cfg, overrides) == "real":
        for kind, path in calibration_files().items():
            try:
                cfg = merge(cfg, load_json(path).get("config", {}))
            except ConfigError as error:
                raise ConfigError(f"{path}: {error}") from None
            used[kind] = os.path.abspath(path)
    for text in overrides:
        apply_override(cfg, text)
    cfg[RESOLVED] = {"parent": os.path.abspath(parent),
                     "experiment": os.path.abspath(experiment_dir) if experiment_dir else None,
                     "experiment_json": os.path.abspath(child_path) if child_path else None,
                     "overrides": list(overrides)}
    if used:
        cfg[RESOLVED]["calibration"] = used
    return cfg


def write(cfg, path):
    """Write the resolved config to `path` (its folder is created); returns path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Resolve gr_blocks.json + an experiment's json + overrides.")
    parser.add_argument("--parent", help="the parent json (default: the installed config/gr_blocks.json)")
    parser.add_argument("--experiment", help="the experiment folder (with an optional experiment.json)")
    parser.add_argument("--out", help="write the resolved config here instead of printing it")
    parser.add_argument("overrides", nargs="*", help="key=value (dotted keys for nested values)")
    args = parser.parse_args(argv)
    try:
        cfg = resolve(args.experiment, args.overrides, args.parent)
    except ConfigError as error:
        print(f"config: {error}", file=sys.stderr)
        return 1
    if args.out:
        print(write(cfg, args.out))
    else:
        json.dump(cfg, sys.stdout, indent=2)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
