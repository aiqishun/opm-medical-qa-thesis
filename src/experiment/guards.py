"""Safeguards of the held-out splits for the scripts of experiment 2.

The same conditions as in ``scripts/run_condition.py``: a script may work on an
evaluation split (``test``, ``test_ext``) only with ``--i-confirm-config-frozen``,
from a clean working tree and with HEAD exactly at a git tag. A script that
calls the API also needs ``--max-cost-usd``; the scripts check that themselves.
See docs/decisions/2026-12-21_experiment2.md.
"""

from __future__ import annotations

from typing import Any

from experiment.inputs import is_held_out

CONFIRM_FLAG = "--i-confirm-config-frozen"


def held_out_problem(split: str, git: dict[str, Any], confirmed: bool) -> str | None:
    """Why the script may not work on ``split`` now (None if it may)."""
    if not is_held_out(split):
        return None
    if not confirmed:
        return (f"--split {split} requires {CONFIRM_FLAG}. Use an evaluation split only after the configuration "
                "is frozen and a git tag has been created.")
    if git.get("dirty") is not False:
        return (f"the {split} split may not be used from a dirty working tree: "
                f"{(git.get('modified_tracked', []) + git.get('untracked_code_files', []))[:5]}")
    if not git.get("tag"):
        return (f"--split {split} requires HEAD to be exactly at a git tag "
                "(git describe --exact-match --tags HEAD). Tag the frozen configuration first.")
    return None
