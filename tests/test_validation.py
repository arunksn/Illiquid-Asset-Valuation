import pytest
from src.ingestion.synthetic import generate_synthetic_data
from src.preprocessing.validation import validate_frame
from src.pipeline import chronological_split

def test_synthetic_data_validates_and_splits_chronologically():
    frame = validate_frame(generate_synthetic_data(500))
    train, cal, test = chronological_split(frame)
    assert train.observation_date.max() < cal.observation_date.min()
    assert cal.observation_date.max() < test.observation_date.min()

def test_missing_column_rejected():
    frame = generate_synthetic_data(300).drop(columns=["coupon_rate"])
    with pytest.raises(ValueError):
        validate_frame(frame)


def test_non_finite_numeric_value_rejected():
    frame = generate_synthetic_data(300)
    frame.loc[0, "market_volatility"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        validate_frame(frame)

def test_blank_bond_identifier_rejected():
    frame = generate_synthetic_data(300)
    frame.loc[0, "bond_id"] = " "
    with pytest.raises(ValueError, match="bond_id"):
        validate_frame(frame)
