"""Unified MC-Dropout backend for the ADMET active-learning benchmark.

This package contains the importable implementation used by the canonical
MC-Dropout entrypoint.  Legacy endpoint scripts should delegate here rather
than carrying independent copies of the training, calibration, and acquisition
logic.
"""
