# Pre-verbal adverb experiment

Generated with `PYTHONPATH=src uv run python src/augment_structure.py --output-dir data/structural_experiments/preverbal-v1` from the corresponding original structure splits. Each eligible present-tense, positive SVO sentence is copied with `carefully`, `quietly`, or `quickly` inserted between its subject and verb, and the corresponding adverb occurrence is added to its analysis. Train, validation, and test are derived separately from their existing splits; the original files remain unchanged.

These are synthetic, mechanically generated examples and have not been independently reviewed. The generator checks that no annotated content word or lemma from the current held-out set appears in the added training records. This guards the original vocabulary restriction; it does not undo the fact that the current held-out examples have already been inspected during development. A fresh human-reviewed test set is required for an unbiased final evaluation.
