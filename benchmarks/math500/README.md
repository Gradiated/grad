# MATH500

Evaluate mathematical reasoning on 500 held-out competition problems. Score one greedy answer per problem and report the fraction correct.

## Protocol

Use the Grad MATH500 benchmark import with its default prompt and answer check. Pin the resulting dataset version. Generate at most 1,024 tokens per problem with temperature zero. Compare models on exactly the same questions.

## Inspect locally

[eval.py](eval.py) describes the evaluation request for a previously imported dataset. Calling the helper only constructs arguments. No tasks, answers or results are bundled.
