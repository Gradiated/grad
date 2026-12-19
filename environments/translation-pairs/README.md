# Translation Pairs

A small English–French preference set. Each rejected translation changes the meaning.

Use one JSON object per line. Each row needs prompt, answer, rejected. Replace the synthetic examples with your own training split. Keep benchmark questions out of this file.

The in-process environment scores exact agreement after trimming whitespace. For free-form responses use the training objective and a separate evaluation protocol. No sandbox or external judge runs.
