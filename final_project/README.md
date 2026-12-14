# Verbatim

**Code and full writeup: https://github.com/FroostySnoowman/DSAI6810-Verbatim**

**Demo: https://froostysnoowman--verbatim-demo-ui.us-east.modal.run**

The project lives in its own repository because it needed a different dependency
set and its own CI, and dropping it into this one would have broken the pipeline
for every other assignment on the branch. Everything is there: source, tests,
results, and the notes behind each number.

---

## What it is

Retrieval question answering where the citations are enforced by the sampler
instead of checked afterwards. The grammar the model decodes under is built
fresh for every request out of the passages retrieval just returned, so a
fabricated quote is not improbable, it is unreachable.

```
claim ::= c1 | c2
c1 ::= "<quote src=\"1\">" q1 "</quote>"
q1  ::= "Scott Derrickson is an American director."
      | "He lives in Los Angeles."
```

Source 1's quotes can only be source 1's sentences. Two things follow by
construction and neither gets checked: a quote is always a real sentence from a
real retrieved passage, and it is always attributed to the passage it came from.

Assignment 9 used the same technique with one grammar loaded at server startup.
This synthesizes a different grammar for every question.

## Why this task

Three assignments in a row ended the same way. Assignment 8's retrieval worked
and the model ignored it. Assignment 9's grammar guaranteed valid HTML and the
page said the Hutts are human. Assignment 10 got a fifth of that guarantee back
from an optimized prompt. Twice I wrote down that I had measured the shape of
the output and never measured whether it was true.

## What I found

**What the grammar prevents.** Same model, same 100 held out questions, the
format asked for in words instead of enforced.

| | grammar off | grammar on |
|---|---|---|
| quote fidelity | 0.911 | 1.000 |
| citation F1 | 0.257 | 0.555 |
| answer exact match | 0.000 | 0.360 |
| outputs with no `<answer>` element | 100% | 0% |
| quote tags with a non-numeric src | 678 | 0 |
| outputs over the claim cap | 89% | 0% |
| outputs repeating a quote | 48% | 37% |

About one citation in eleven is fabricated without it. Three of those failures
go to exactly zero because they are unreachable. The fourth only improves, and
that is a real limitation of what I built.

**What the fine tune added.** Llama 3.2 1B, rank 16 LoRA, 2000 rows.

| | untouched 1B | fine tuned 1B |
|---|---|---|
| answer exact match | 0.030 | 0.360 |
| citation F1 | 0.178 | 0.555 |
| quotes emitted | 5.99 | 4.33 |
| quote fidelity | 1.000 | 1.000 |

Both untrained models sit at the claim cap. The tuned one comes down to 4.33,
and a grammar can say "at most six" and never "the two that matter", so that had
to come from training.

**What it costs when the answer isn't there.** Gold passages deleted, 60
questions, with and without a quote free path in the grammar.

| | tuned, no exit | tuned, exit offered | base, exit offered |
|---|---|---|---|
| abstention rate | 0.000 | 0.000 | 0.000 |
| citation F1 | 0.000 | 0.000 | 0.000 |
| quote fidelity | 1.000 | 1.000 | 1.000 |

I predicted the grammar made declining unreachable. True, so I made it
reachable, and the model used it zero times out of sixty. I then blamed my own
training data, where all 2000 examples cite and none decline, and that was wrong
too: the untouched model also declined zero times. 0 out of 120 where declining
was actually possible.

## The honest parts

The untouched 1B had perfect quote fidelity and got 97 questions out of 100
wrong. A guarantee about form says nothing about whether the system works.

HotpotQA is from 2018 and is in Llama's pretraining. With the answer passages
deleted the tuned model still answers 16.7% correctly, so it is remembering
rather than reading and a chunk of the 0.360 headline is memory. The citation
numbers do not have this problem, because source ids are assigned per request.

The plan said Qdrant would do retrieval. It does not, and the reasoning is in
the project README: HotpotQA's distractor rows are already a retrieval setting
with a published answer key, and adding an embedding search would mix retrieval
error into citation error so neither could be measured separately. The cost is
that the numbers assume an oracle retriever.

8% of training rows are dropped because the answer contains characters the word
rule cannot emit, like the accents in `Camille Saint-Saëns`.

## Deployments

| | |
|---|---|
| `verbatim-serve` | the fine tuned 1B, llama.cpp on a T4 |
| `verbatim-serve-base` | the untouched 1B, the control arm |
| `verbatim-train` | LoRA training on an A10G, exports a merged GGUF |
| `verbatim-eval` | the evaluation runner and the cap sweep |
| `verbatim-demo` | the browser demo |

98 tests, 100% coverage, nothing in CI needs a GPU or a network.
