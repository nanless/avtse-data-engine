#!/usr/bin/env python3
"""CLI wrapper: Run multi-corpus GPU pilot curation & emit Zstd Parquet + .done.json receipt."""
from avtse_curator.cli import main_pilot_audit

if __name__ == "__main__":
    main_pilot_audit()
