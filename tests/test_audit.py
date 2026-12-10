import pandas as pd
import pytest

from nids.audit import audit_csv


def test_audit_reports_labels_missing_values_and_duplicates(tmp_path):
    dataset = tmp_path / "modbus.csv"
    pd.DataFrame(
        {
            "label": ["normal", "attack", "attack", None],
            "feature_a": [1.0, None, 3.0, 4.0],
            "feature_b": [10, 20, 30, 40],
        }
    ).to_csv(dataset, index=False)

    report = audit_csv(dataset, "label")

    assert report.rows == 4
    assert report.columns == ["label", "feature_a", "feature_b"]
    assert report.label_counts == [
        {"label": "attack", "count": 2},
        {"label": "normal", "count": 1},
    ]
    assert report.rows_with_missing_labels == 1
    assert report.feature_missing_values == {"feature_a": 1}
    assert report.duplicate_rows == 0


def test_audit_rejects_unknown_label_column(tmp_path):
    dataset = tmp_path / "modbus.csv"
    pd.DataFrame({"class": ["normal"], "feature": [1]}).to_csv(
        dataset, index=False
    )

    with pytest.raises(ValueError, match="Label column 'label' was not found"):
        audit_csv(dataset, "label")
