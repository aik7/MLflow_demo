
import re
import yaml
import copy
from ray import tune
from omegaconf import OmegaConf


def load_search_space(path: str):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    raw = cfg["search_space"]
    space = {}

    for key, spec in raw.items():
        t = spec["type"]
        if t == "loguniform":
            low = to_number(spec["min"])
            high = to_number(spec["max"])
            space[key] = tune.loguniform(low, high)

        elif t == "uniform":
            low = to_number(spec["min"])
            high = to_number(spec["max"])
            space[key] = tune.uniform(low, high)

        elif t == "randint":
            low = int(to_number(spec["low"]))
            high = int(to_number(spec["high"]))
            space[key] = tune.randint(low, high)

        elif t == "choice":
            # assume values is a list; elements can be str/int/float – Ray is fine
            space[key] = tune.choice(spec["values"])

        else:
            raise ValueError(f"Unknown search type: {t}")

        print("added to search space:", key, "->", space[key])

    return space


def to_number(x):
    """Convert YAML values to Python numbers if possible."""
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, str):
        # Try int first
        try:
            return int(x)
        except ValueError:
            pass
        # Then float 
        try:
            return float(x)
        except ValueError:
            pass
    raise TypeError(f"Cannot convert {x!r} (type {type(x)}) to number")


def get_nested(d, path, default=None):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def load_search_yaml(path: str) -> dict:

    with open(path, "r") as f:
        return yaml.safe_load(f)


def format_hp_value(key, value, search_space):
    spec = search_space[key]
    hp_type = spec.get("type", "")

    if hp_type == "loguniform":
        return format(float(value), ".2e").replace("+", "")
    else:
        return str(value)


def make_run_name(config, search_yaml, max_len=80):
    ss = search_yaml.get("search_space", search_yaml)
    order = ss.get("order") or [k for k in ss.keys() if k != "order"]

    parts = []
    for k in order:
        if k not in config:
            continue
        val_str = format_hp_value(k, config[k], ss)
        parts.append(f"{k}_{val_str}")

    name = "_".join(parts)

    # safe for MLflow UI + files
    name = re.sub(r"[^A-Za-z0-9._=-]+", "_", name)

    if max_len and len(name) > max_len:
        name = name[:max_len].rstrip("_-.")

    return name


def find_param_section(base_cfg: dict, param: str):
    """
    Find which top-level section (model/data/train/...) contains param.
    """
    for section, values in base_cfg.items():
        if isinstance(values, dict) and param in values:
            return section
    return None


def ray_cfg_to_nested(base_cfg: dict, ray_cfg: dict) -> dict:
    """
    Convert flat Ray config into nested overrides
    by inspecting base config structure.
    """
    nested = {}

    for k, v in ray_cfg.items():
        section = find_param_section(base_cfg, k)
        if section is None:
            continue  # skip params not in base config

        nested.setdefault(section, {})[k] = v

    return nested



def merge_base_with_ray(base_cfg_dict: dict, ray_cfg: dict) -> dict:
    base = OmegaConf.create(copy.deepcopy(base_cfg_dict))
    overrides = OmegaConf.create(ray_cfg_to_nested(base_cfg_dict, ray_cfg))
    merged = OmegaConf.merge(base, overrides)
    return OmegaConf.to_container(merged, resolve=True)