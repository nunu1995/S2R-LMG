"""Backward-compatible wrapper.

Use `s2r_lmg_profile_pipeline.py` for leakage-safe prompt/profile/embedding generation.
This wrapper intentionally contains no hard-coded API key.
"""

from embedding.s2r_lmg_profile_pipeline import main

if __name__ == "__main__":
    main()
