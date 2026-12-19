# Preferences

Each prompt has a preferred answer and a plausible mistake. Both are rendered with the same chat template.

Use one JSON object per line. Each row needs prompt, answer, rejected. Replace the synthetic examples with your own training split. Keep benchmark questions out of this file.

The in-process environment scores exact agreement after trimming whitespace. For free-form responses use the training objective and a separate evaluation protocol. No sandbox or external judge runs.
