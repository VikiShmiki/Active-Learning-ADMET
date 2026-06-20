"""Backend-neutral ADMET active-learning utilities.

The modules in this package hold protocol constants, immutable split handling,
schema validation, joint backend validation, paired analysis, and reporting.
They are intentionally kept independent of MC-Dropout and Deep Ensemble
training code so both backends can share the same scientific contract.
"""
