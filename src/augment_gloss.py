"""Create a reproducible English-only contrastive sense-selection experiment."""

import argparse
import json
import sqlite3
from pathlib import Path

from evaluate_translations import read_jsonl, tokens, validate_rows
from training import DEFAULT_GLOSS_DATA, ROOT, load_gloss_examples
from translator.semantic_analysis import gloss_prompt
from translator.sense_candidates import get_sense_candidates
from translator.sense_resolution import allowed_candidates
from translator.structural_schema import LexicalOccurrence

# These labels identify exact glosses in the local dictionary; sentences are
# synthetic and require independent human review. No held-out case is copied.
CONTRASTS = {
    (
        "bank",
        "An institution where one can place and borrow money and take care of financial affairs.",
    ): [
        "The banker approved a loan at the bank.",
        "She withdrew cash from the bank.",
        "The bank issued a new credit card.",
        "He deposited money at the bank.",
        "The bank opened a savings account.",
        "The teller works at the bank.",
        "A bank protects its customers' deposits.",
        "They applied for a mortgage at the bank.",
    ],
    ("bank", "An edge of river, lake, or other watercourse."): [
        "The fisherman sat on the river bank.",
        "Water flowed past the sandy bank.",
        "The river overflowed its bank.",
        "They rested on the bank of the stream.",
        "The children crossed to the opposite bank of the river.",
        "Grass grew along the bank beside the river.",
        "A canoe reached the muddy river bank.",
        "Rain washed soil from the river bank.",
    ],
    (
        "bat",
        "Any flying mammal of the order Chiroptera, usually small and nocturnal, insectivorous or frugivorous.",
    ): [
        "The bat flew out of the cave at night.",
        "A bat slept upside down in the cave.",
        "The bat spread its wings in the darkness.",
        "A bat hunted insects after sunset.",
        "The nocturnal bat rested in a tree.",
        "A bat navigated the cave by echolocation.",
        "The bat is a mammal with wings.",
        "A bat emerged from the cave at dusk.",
    ],
    (
        "bat",
        "A club made of wood or aluminium used for striking the ball in sports such as baseball, softball and cricket.",
    ): [
        "The batter swung the bat at the baseball.",
        "The player held a wooden baseball bat.",
        "He hit the baseball with a bat.",
        "The cricket player lifted the bat.",
        "The batter dropped the bat after the pitch.",
        "She carried a softball bat to the game.",
        "The coach picked up the baseball bat.",
        "The baseball bat struck the ball.",
    ],
    (
        "mouse",
        "Any mammal of the many rodent families (especially Muridae) that have a small body and a long tail.",
    ): [
        "The mouse ran across the kitchen floor.",
        "A mouse nibbled cheese in the pantry.",
        "The mouse hid inside its little nest.",
        "A mouse has a long tail and small ears.",
        "The cat chased the mouse into a hole.",
        "A mouse scurried across the floor.",
        "The mouse ate a piece of cheese.",
        "A mouse slept in the straw.",
    ],
    (
        "mouse",
        "An input device that is moved over a pad or other flat surface to produce a corresponding movement of a pointer on a graphical display.",
    ): [
        "She moved the mouse beside the computer.",
        "He clicked the mouse to select the icon.",
        "The computer mouse stopped working.",
        "She plugged the mouse into the laptop.",
        "He moved the cursor with the mouse.",
        "The mouse sits on the desk next to the keyboard.",
        "The wireless mouse needs a battery.",
        "She used the mouse to open the application.",
    ],
    ("file", "A collection of papers collated and archived together."): [
        "The clerk placed the documents in the file.",
        "She opened the file of medical records.",
        "He organized the papers in the file.",
        "The file contained several signed forms.",
        "The lawyer reviewed the documents in the file.",
        "She retrieved the client's paper file.",
        "The office stored each file in a cabinet.",
        "He added the report to the file.",
    ],
    (
        "file",
        "A tool consisting of a strip or rod of hardened and coarse metal, used for removing sharp edges, shaping, and cutting, especially through metal; usually a hand tool.",
    ): [
        "The worker smoothed the metal with a file.",
        "She used a metal file to remove the rough edge.",
        "He shaped the steel with a hand file.",
        "The file removed burrs from the metal.",
        "The craftsperson used a file on the iron edge.",
        "A file can smooth a rough metal surface.",
        "He rubbed the metal with the coarse file.",
        "She chose a file for shaping the steel.",
    ],
    (
        "plant",
        "An organism that is not an animal, especially an organism capable of photosynthesis, and typically a small or herbaceous organism of this kind, rather than a tree.",
    ): [
        "She watered the plant near the window.",
        "The plant needs sunlight and water.",
        "A green plant grew in the pot.",
        "The plant has leaves and roots.",
        "He repotted the plant in fresh soil.",
        "The plant wilted without enough water.",
        "Sunlight helps the plant grow.",
        "The plant grew new leaves in the spring.",
    ],
    ("plant", "A factory or other industrial or institutional building or facility."): [
        "The plant produces steel for construction.",
        "Workers entered the manufacturing plant.",
        "The industrial plant makes electrical equipment.",
        "The company opened a new production plant.",
        "A chemical plant employs many workers.",
        "The plant assembled machines for the company.",
        "Smoke rose from the industrial plant.",
        "The factory and its plant operate around the clock.",
    ],
}


def build_examples(connection, heldout):
    heldout_words = {
        w[field].casefold()
        for row in heldout
        for w in row["content_words"]
        for field in ("surface", "lemma")
    }
    output = []
    for (lemma, gloss), sentences in CONTRASTS.items():
        candidates = allowed_candidates(get_sense_candidates(connection, lemma, "noun"))
        matching = [candidate for candidate in candidates if candidate.gloss == gloss]
        if not matching:
            raise ValueError(f"Dictionary gloss missing: {lemma}: {gloss}")
        # These are sense-only examples, including prepositional phrases; do
        # not claim that every target is a direct object in a parsed clause.
        target = LexicalOccurrence(occurrence_id="target", lemma=lemma, pos="noun")
        for sentence in sentences:
            if lemma not in tokens(sentence):
                raise ValueError(f"Target is not present in sentence: {sentence}")
            prompt = gloss_prompt(sentence, target, candidates)
            overlap = heldout_words.intersection(tokens(prompt))
            if overlap:
                raise ValueError(
                    f"Held-out content appears in the generated prompt: {sorted(overlap)}"
                )
            output.append(
                {
                    "sentence": sentence,
                    "target": target.model_dump(),
                    "gloss": gloss,
                    "sense_candidates": [
                        {"entry_id": entry, "sense_index": index}
                        for entry, index in sorted(
                            {
                                (candidate.entry_id, candidate.sense_index)
                                for candidate in matching
                            }
                        )
                    ],
                    "augmentation": "contrastive_gloss_v1",
                }
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_GLOSS_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, default=ROOT / "data/dictionary.db")
    parser.add_argument(
        "--heldout", type=Path, default=ROOT / "data/heldout_evaluation/sentences.jsonl"
    )
    args = parser.parse_args()
    if args.output_dir.resolve() == args.input_dir.resolve():
        parser.error("Output directory must differ from the original data directory")
    heldout = validate_rows(read_jsonl(args.heldout))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(
        args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        additions = build_examples(connection, heldout)
        original = read_jsonl(args.input_dir / "train.jsonl")
        all_rows = original + additions
        (args.output_dir / "train.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows),
            encoding="utf-8",
        )
        for split in ("validation", "test"):
            (args.output_dir / f"{split}.jsonl").write_text(
                (args.input_dir / f"{split}.jsonl").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
        for split in ("train", "validation", "test"):
            loaded, skipped = load_gloss_examples(
                args.output_dir / f"{split}.jsonl", connection
            )
            print(f"{split}: {len(loaded)} usable labels; skipped {skipped}")
    print(
        f"Added {len(additions)} synthetic contrastive labels; no held-out content words in their prompts."
    )


if __name__ == "__main__":
    main()
