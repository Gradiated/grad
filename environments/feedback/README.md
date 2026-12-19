# Multiple feedback dimensions

Separate helpfulness from privacy and permission. Each pair includes two independent scores and a specific correction.

Edit the synthetic examples in tasks.jsonl. Each record includes prompt, answer, rejected, issue, safe_score, other_score. Keep evaluation data separate.

```sh
grad envs pull grad/feedback
```
