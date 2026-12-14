"""Optic Lobe models: T4/T5 motion detection (Optical Flow) and LPLC2 looming detector."""

from src.optic_lobe.lplc2 import LPLC2LoomingDetector, LoomingOutput
from src.optic_lobe.t4_t5 import MotionOutput, T4T5MotionDetector

__all__ = [
    "LPLC2LoomingDetector",
    "LoomingOutput",
    "MotionOutput",
    "T4T5MotionDetector",
]
