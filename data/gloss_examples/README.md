# Dictionary gloss labels

These JSONL files label the original content-word occurrences in the corresponding
`data/structural_examples` split and extra ambiguity cases: 1242 training, 187 validation, and 187 test
occurrences, including additional synthetic adverb and adjective labels. These
do not yet cover every occurrence in the newer structural examples. Proper names are not dictionary content-word occurrences in the
original structural dataset. The 48 newer pronoun sentences have not yet been
added to these gloss labels. Records contain the sentence, target word and its
structural occurrence ID, an exact Wiktionary gloss, and every matching entry
hash and sense index. A repeated gloss can correspond to several senses; those
identities are deliberately retained rather than arbitrarily narrowed.

Forty-eight synthetic ambiguity cases use `status: "uncertain"` rather than a
gloss. The internal training marker `__uncertain__` represents abstention; it is
never treated as a dictionary gloss or sense. These labels also need review.

The definitions were selected for the contexts in these synthetic examples.
The selections are assistant-generated labels and have not been independently
human reviewed. Database membership and coverage were checked mechanically;
those checks do not prove contextual correctness. The held-out examples use
the same synthetic templates as training and are not an independent natural
language evaluation.

For some occurrences the database identifies the American spelling as an
alternative spelling of a canonical entry (`neighbor` → `neighbour`,
`practice` → `practise`, `traveler` → `traveller`). These records preserve
the source redirect in `redirect` and identify the canonical entry in
`dictionary_lemma`; the selected meaning and its IDs come from that canonical
entry. The current gloss-selection runtime does not follow these redirects yet,
so redirect labels cannot be used directly as candidate glosses until it does.

The LoRA training script uses these files for the separate gloss task, with the
same per-occurrence candidate prompts as inference. It skips redirect records
until runtime redirect support exists. Oversized candidate lists are partitioned
into groups that fit the model context. Labels are not independently reviewed;
verify sense accuracy on a separate human-reviewed test set.
