"""Shared mapping from validated, normalized actions to motor signals."""

import numpy as np


ACTION_MAPPING = "hover_centered_symmetric_signal_residual"
ACTION_MAPPING_VERSION = 5
SIGNAL_SCALE = 0.05


def motor_signal_from_action(action: np.ndarray, hover_signal: float) -> np.ndarray:
    if not SIGNAL_SCALE <= hover_signal <= 1.0 - SIGNAL_SCALE:
        raise ValueError("Effective hover signal must be in [0.05, 0.95]")
    return hover_signal + SIGNAL_SCALE * action
