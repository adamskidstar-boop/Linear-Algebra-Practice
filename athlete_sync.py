from __future__ import annotations

import json

from athlete_recovery import load_sync_settings, run_daily_sync


def main() -> None:
    result = run_daily_sync(load_sync_settings())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
