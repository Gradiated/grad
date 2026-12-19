# Math reasoning

Solve a math problem in one turn. The model sees the question and returns a boxed answer. A deterministic verifier compares the answer with a held-back reference.

## Contract

Supply tasks with a prompt and expected output. A correct answer earns one point. Incorrect or missing answers earn zero. The same task works with different sampling policies.

## Inspect locally

[environment.py](environment.py) builds a Python Grad environment. This task needs no shell or container. Use a Harbor bundle for tasks that need an isolated filesystem and executable tests.

## Train on your own questions

Edit [tasks.jsonl](tasks.jsonl). Each JSON line needs a string prompt and answer, with an optional teacher hint. The 16 included arithmetic tasks are synthetic fixtures. Replace them with a representative training split before comparing methods.

[train.py](train.py) runs one update with a $1 trainer cap. Use an API-key profile and run `uv run --no-project --with-requirements requirements.txt train.py`. For the local stack, start `grad local up -d` and set `GRADIATED_PROFILE=local`.
