"""LLM judge for the evaluation of explanations and graphs (Chapter 5).

The judge is independent of the system: a different model, its own prompts and
schemas. It sees only the content to be judged, never a condition name, run id,
reasoning trace or reference answer.
"""
