"""Build the text prompts that the model scores."""

from src.schemas import Inputs

PAPERS_PROMPT = """
Given the following student question and answer history, predict whether the student will
answer the target question correctly or incorrectly. The target question is enclosed in <
target> tags and the options are enclosed in <options> tags. Respond with ‘‘Correct’’ if
you think they will answer correctly, or ‘‘Incorrect’’ if you think they will answer
incorrectly.
"""


def combine_options(q):
    """Return the question's wrong options followed by the correct key."""
    return [d for d in q.question.distractors] + [q.question.key]


def return_string(text):
    """Return ``"Yes"`` for a true value and ``"No"`` for a false one."""
    if text:
        return "Yes"
    else:
        return "No"


def prompt_to_user_message(inputs: Inputs) -> list[str]:
    """Build one prompt for each candidate question.

    Every prompt holds the user's answered history (skipped records are left
    out), with a Yes or No for whether each answer was correct and the
    confidence, followed by the candidate question and an open ``<cr>`` tag
    for the model to complete.

    Args:
        inputs: The candidate questions and the user's history.

    Returns:
        One prompt string per candidate, in the same order.
    """
    prompt = f"{PAPERS_PROMPT}<history>:"
    for q in inputs.history:
        if not q.skipped:
            options = combine_options(q)
            prompt += f"<Q><text>{q.question.stem}</text><options>{options}</options></Q><cr> {return_string(q.correct)}</cr><conf>{q.confidence}</conf>"
    prompt += "</history> What do you predict they will answer for the target question:"
    all_prompts = []
    for cq in inputs.candidate_questions:
        options = combine_options(cq)
        all_prompts.append(
            prompt
            + f"<Q><text>{cq.question.stem}</text><options>{options}</options></Q>"
            + "<cr>"
        )

    return all_prompts
