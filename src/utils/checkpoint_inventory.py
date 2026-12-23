"""Find a recorded trained checkpoint on either storage tier, refusing ambiguous copies."""
import json
import os
from pathlib import Path

from src.utils.paths import (
    CAMPAIGN2_GROUPS,
    group_for_run,
    resolve_output_path,
    resolve_staging_path,
)


def resolve_checkpoint(recorded: str, track: str) -> tuple[Path | None, dict]:
    old = Path(recorded)
    group = group_for_run(old.name)
    relative = Path("checkpoints/trained") / group / track
    roots = {resolve_staging_path(relative), resolve_output_path(relative)}
    if not (os.environ.get("CREDITPFN_RELEASE_RUN") and group in CAMPAIGN2_GROUPS):
        roots.add(old.parent)
    else:
        physical = {root.resolve() for root in roots}
        if old.parent.resolve() not in physical:
            raise ValueError("Recorded checkpoint is outside the current campaign release")
        if any((root / old.name).is_symlink() for root in roots):
            raise ValueError("Refusing a redirected checkpoint in a campaign release")
    candidates = {root / old.name for root in roots if (root / old.name).is_file()}
    if not candidates:
        return None, {}
    if old in candidates:
        path = old
    elif len(candidates) == 1:
        path = candidates.pop()
    else:
        raise ValueError(f"Multiple copies of {old.name}; reconcile staging/fallback before evaluation")
    sidecar = Path(str(path) + ".provenance.json")
    prov = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    return path, prov
