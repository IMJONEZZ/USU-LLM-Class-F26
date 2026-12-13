# Contrastive English-gloss experiment

Generated with `PYTHONPATH=src uv run python src/augment_gloss.py --output-dir data/gloss_experiments/contrastive-v1`. The training file adds 80 synthetic sense-selection examples for two senses each of `bank`, `bat`, `mouse`, `file`, and `plant`, using exact glosses and sense identities from the local dictionary. Validation and test files are unchanged copies of the original split. English sentence targets use the neutral occurrence ID `target` because these are word-sense examples, not parsed-clause annotations.

These sentences and labels were assistant-authored and have not been independently reviewed. The generator checks each added full gloss prompt against the current held-out content words and their lemmas. This does not make the inspected held-out set an unbiased final test; use new, human-reviewed examples for a final evaluation.
