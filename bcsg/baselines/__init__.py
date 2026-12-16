"""Learned-codec baselines of Sec. 5.3 evaluated with their OFFICIAL code and released weights.
Nothing here re-implements or re-trains a baseline; if code or weights are missing the loader raises
BaselineUnavailable with the exact missing item (no substitute numbers are ever produced)."""


class BaselineUnavailable(RuntimeError):
    pass
