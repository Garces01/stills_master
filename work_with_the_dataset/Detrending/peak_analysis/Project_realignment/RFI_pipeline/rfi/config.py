"""
rfi.config
==========
Reads ``config.yaml`` (the single place for every parameter) into a ``Config``
object.

Every setting is available as a plain attribute, whatever its section, e.g.
``cfg.k_mean``, ``cfg.alpha``, ``cfg.row_start``.  The two baseline settings
keep a prefix: ``cfg.baseline_method`` and ``cfg.baseline_kwargs``.

    from rfi.config import load_config
    cfg = load_config()                       # RFI_pipeline/config.yaml
    cfg = load_config(k_mean=6, n_jobs=4)     # same, with overrides (e.g. to test a change)
"""

from __future__ import annotations

import copy
import os

import yaml

PIPELINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PIPELINE_DIR, 'config.yaml')

# section keys whose attribute name gets the section as prefix
_PREFIXED = {('baseline', 'method'): 'baseline_method', ('baseline', 'kwargs'): 'baseline_kwargs'}


class Config:
    """All parameters of the analysis as attributes (see config.yaml for their meaning)."""

    def __init__(self, raw: dict, base_dir: str = PIPELINE_DIR):
        self._raw = copy.deepcopy(raw)
        self._section_of = {}
        for section, values in self._raw.items():
            for key, value in (values or {}).items():
                name = _PREFIXED.get((section, key), key)
                if name in self._section_of:
                    raise ValueError(f"config: '{name}' is defined in both "
                                     f"'{self._section_of[name]}' and '{section}'")
                self._section_of[name] = (section, key)
                setattr(self, name, value)
        # paths relative to the pipeline folder
        self.base_dir = base_dir
        self.results_dir = os.path.normpath(os.path.join(base_dir, self.results_dir))
        self.data_dir = os.path.normpath(os.path.join(base_dir, self.data_dir))
        self.scans = tuple(str(s) for s in self.scans)
        self.narrow_filters = tuple(int(k) for k in self.narrow_filters)

    def set(self, **overrides) -> 'Config':
        """A copy of this configuration with some values changed."""
        raw = copy.deepcopy(self._raw)
        for name, value in overrides.items():
            if name not in self._section_of:
                raise KeyError(f"config: unknown parameter '{name}'")
            section, key = self._section_of[name]
            raw[section][key] = value
        return Config(raw, self.base_dir)

    def section(self, name: str) -> dict:
        """The settings of one section of config.yaml, as a dict."""
        return copy.deepcopy(self._raw[name])

    def save(self, path: str) -> None:
        """Write the settings actually used (written next to the results of every run)."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as fh:
            yaml.safe_dump(self._raw, fh, sort_keys=False)

    # kept for code that expects the old AnalysisConfig method
    def to_json(self, path: str) -> None:
        import json
        with open(path, 'w') as fh:
            json.dump(self._raw, fh, indent=2)

    def __repr__(self) -> str:
        return 'Config(' + ', '.join(f'{s}: {len(v or {})} settings' for s, v in self._raw.items()) + ')'


def load_config(path: str | None = None, **overrides) -> Config:
    """Read config.yaml (default: the one in the pipeline folder), optionally overriding values."""
    path = path or DEFAULT_CONFIG
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    cfg = Config(raw, os.path.dirname(os.path.abspath(path)))
    return cfg.set(**overrides) if overrides else cfg
