"""Raw image data and causal conditioning."""
from importlib import import_module

_MODULES = {
    "RawFrameDataset": "dataset",
    "RawWindowDataset": "dataset",
    "agent_input_to_model_inputs": "cameras",
    "ConditioningStatistics": "conditioning",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    return getattr(import_module(f".{_MODULES[name]}", __name__), name)
