"""Stage f04: lock constants, categories, matched controls, cohorts and the analysis plan before any age statistic.

Refuses to overwrite an existing lock (a changed design needs a new, dated lock file written deliberately).
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcommon as F  # noqa: E402


def main() -> int:
    F.BC.verify_lock()
    if F.LOCK_FILE.exists():
        raise SystemExit(f"lock exists ({F.LOCK_FILE}); refusing to overwrite")
    lock = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                note="written before any age-dependent statistic of this analysis was computed",
                constants_sha256=F.constants_hash(), constants=F.constants(),
                files_sha256={rel: F.sha256(F.ROOT / rel) for rel in F.LOCKED_FILES},
                scripts_sha256={p.name: F.sha256(p) for p in sorted(F.HERE.glob("f0[0-3]*.py")) + [F.HERE / "fcommon.py"]},
                base_lock_sha256=F.sha256(F.BC.LOCK_FILE),
                published_markers_lock_sha256=F.sha256(F.PUB / "reference/lock.json"))
    F.LOCK_FILE.write_text(json.dumps(lock, indent=2, default=str))
    print(json.dumps({k: v for k, v in lock.items() if k != "constants"}, indent=2))
    F.log_run("f04_lock", dict(constants_sha256=lock["constants_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
