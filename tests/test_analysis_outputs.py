from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def test_outputs_exist():
    for name in ["sales_forecast.csv","customer_churn_risk.csv","model_metrics.json","sales_forecast.png"]:
        assert (ROOT/"reports"/name).exists(), name
    metrics=json.loads((ROOT/"reports"/"model_metrics.json").read_text())
    assert metrics["orders"]>0
    assert 0<=metrics["roc_auc"]<=1
