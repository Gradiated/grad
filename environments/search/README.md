# Document search

Issue a search query, read the matching note, then answer with the name from that note. The local corpus makes retrieval repeatable.

Edit the synthetic examples in tasks.jsonl. Each record includes prompt, answer, query, document. Keep evaluation data separate.

```sh
grad envs pull grad/search
```
