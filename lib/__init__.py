"""
lib — Shared utilities for the standard mechanistic interpretability pipeline.

Heavy imports (torch, transformer_lens, sae_lens) are NOT loaded at package level.
Import individual modules as needed:

    from lib.stats import cohens_d, fdr_correct
    from lib.probe import probe_binary, probe_sweep
    from lib.extract import extract_residual
    from lib.sae import load_sae, encode, feature_contrast
"""
