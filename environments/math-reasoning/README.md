# Math reasoning

Solve a math problem in one turn. The model sees the question and returns a boxed answer. A deterministic verifier compares the answer with a held-back reference.

## Contract

Supply tasks with a prompt and expected output. A correct answer earns one point. Incorrect or missing answers earn zero. The same task works with different sampling policies.

## Inspect locally

[environment.py](environment.py) builds a Python Grad environment. This task needs no shell or container. Use a Harbor bundle for tasks that need an isolated filesystem and executable tests.
