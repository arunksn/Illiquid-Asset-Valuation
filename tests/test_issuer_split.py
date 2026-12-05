from src.ingestion.synthetic import generate_synthetic_data
from src.pipeline import issuer_group_split

def test_issuer_holdout_has_no_identity_overlap():
    frame = generate_synthetic_data(1000)
    train, cal, test = issuer_group_split(frame, seed=7)
    a, b, c = map(lambda x: set(x.issuer_id), (train, cal, test))
    assert not (a & b or a & c or b & c)
