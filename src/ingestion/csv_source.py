"""CSV ingestion with row-level rejection and source-line provenance."""
from pathlib import Path
import pandas as pd
from src.ingestion.schema import REQUIRED_COLUMNS
from src.preprocessing.validation import validate_frame

class IngestionError(ValueError):
    """Raised when a source file cannot satisfy the ingestion contract."""

def load_observations_with_rejections(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    raw = pd.read_csv(path, dtype={"bond_id": "string"}, keep_default_na=True)
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise IngestionError(f"Missing required CSV columns: {missing}")

    accepted_rows, rejected_rows = [], []
    seen_keys = set()

    for zero_index, row in raw.iterrows():
        source_line = int(zero_index) + 2  # Header is line 1 in a conventional CSV.
        record = row.to_dict()
        reasons = []

        try:
            one = validate_frame(pd.DataFrame([record]))
            key = (str(one.iloc[0]["bond_id"]), one.iloc[0]["observation_date"])
            if key in seen_keys:
                reasons.append("duplicate bond_id and observation_date")
            else:
                seen_keys.add(key)
                accepted_rows.append(one.iloc[0].to_dict())
        except (ValueError, TypeError, OverflowError) as exc:
            reasons.append(str(exc))

        if reasons:
            rejected_rows.append({
                "source_line": source_line,
                "rejection_reason": "; ".join(reasons),
                **record
            })

    accepted = pd.DataFrame(accepted_rows)
    rejected = pd.DataFrame(rejected_rows)
    if not accepted.empty:
        accepted = accepted.sort_values(
            ["observation_date", "bond_id"], kind="stable"
        ).reset_index(drop=True)
    return accepted, rejected, {
        "source_file": path.name,
        "source_rows": int(len(raw)),
        "accepted_rows": int(len(accepted)),
        "rejected_rows": int(len(rejected))
    }

def load_observations(path: str | Path) -> pd.DataFrame:
    """Strict convenience loader: reject the file if any row is invalid."""
    accepted, rejected, _ = load_observations_with_rejections(path)
    if not rejected.empty:
        first = rejected.iloc[0]
        raise IngestionError(
            f"{len(rejected)} invalid rows; first rejection at CSV line "
            f"{first['source_line']}: {first['rejection_reason']}"
        )
    return accepted
