from src.schemas import Inputs

PAPERS_PROMPT = """
Given the following student question and answer history, predict whether the student will
answer the target question correctly or incorrectly. The target question is enclosed in <
target> tags and the options are enclosed in <options> tags. Respond with ‘‘Correct’’ if
you think they will answer correctly, or ‘‘Incorrect’’ if you think they will answer
incorrectly.
"""


def combine_options(q):
    return [d for d in q.question.distractors] + [q.question.key]


def return_string(text):
    if text:
        return "Yes"
    else:
        return "No"


def prompt_to_user_message(inputs: Inputs) -> list[str]:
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
