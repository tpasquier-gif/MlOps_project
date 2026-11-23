"""Model Registry helpers: see versions, promote, and ROLL BACK the production model.

Usage:
    python -m src.registry list                 # show all versions, mark the production one
    python -m src.registry promote 3            # make version 3 the production model
    python -m src.registry rollback             # go back to the previous production version
    python -m src.registry rollback --to 2      # go back to a specific version

Production = the version that carries the alias "champion".
The API loads models:/taxi-demand@champion, so moving the alias + calling /reload
(or restarting the API) is the whole rollback.
"""
import argparse
import json
from datetime import datetime, timezone

from mlflow.tracking import MlflowClient

from src.config import CHAMPION, MODEL_NAME, REPORTS_DIR, setup_mlflow

HISTORY = REPORTS_DIR / "promotion_history.json"


def _history() -> list:
    """Read the list of past promotions and rollbacks."""
    return json.loads(HISTORY.read_text()) if HISTORY.exists() else []


def _record(version: str, action: str, reason: str) -> None:
    """Append one promotion or rollback to the history file."""
    REPORTS_DIR.mkdir(exist_ok=True)
    h = _history()
    h.append({"version": str(version), "action": action, "reason": reason,
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    HISTORY.write_text(json.dumps(h, indent=2))


def current_champion(client: MlflowClient):
    """Return the version number currently in production, or None."""
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, CHAMPION).version)
    except Exception:
        return None


def promote(version: str, reason: str = "manual", action: str = "promote") -> None:
    """Make a version the production model (move the 'champion' alias) and record why."""
    client = MlflowClient()
    old = current_champion(client)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
    client.set_model_version_tag(MODEL_NAME, str(version), "promoted_reason", reason)
    _record(version, action, reason)
    before = f"v{old}" if old else "(none)"
    print(f"{action}: production model {MODEL_NAME} {before} -> v{version} ({reason})")


def rollback(to: str | None = None, reason: str = "rollback") -> str:
    """Put the previous production version back in production (or a given version)."""
    client = MlflowClient()
    current = current_champion(client)
    if to is None:
        # Previous production version = last promoted version that is not the current one
        previous = [h["version"] for h in _history() if h["version"] != str(current)]
        if previous:
            to = previous[-1]
        else:  # no history: fall back to the version just below the current one
            versions = sorted(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
            older = [v for v in versions if current and v < int(current)]
            if not older:
                raise SystemExit("Nothing to roll back to.")
            to = str(older[-1])
    promote(to, reason=reason, action="rollback")
    return str(to)


def list_versions() -> None:
    """Print every model version with its validation MAE, marking the production one."""
    client = MlflowClient()
    champ = current_champion(client)
    for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda v: int(v.version)):
        mark = "  <-- production" if str(v.version) == champ else ""
        print(f"v{v.version}  valid_mae={v.tags.get('valid_mae', '?')}  run={v.run_id[:8]}{mark}")


if __name__ == "__main__":
    setup_mlflow("training")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    pp = sub.add_parser("promote"); pp.add_argument("version"); pp.add_argument("--reason", default="manual")
    rb = sub.add_parser("rollback"); rb.add_argument("--to"); rb.add_argument("--reason", default="manual rollback")
    a = p.parse_args()
    if a.cmd == "list":
        list_versions()
    elif a.cmd == "promote":
        promote(a.version, a.reason)
    else:
        rollback(a.to, a.reason)
