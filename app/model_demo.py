"""Optional standalone modeling demo by Muhammad Abubakar, CMS 526131."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import yaml

root = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((root / "configs/modeling.yaml").read_text())
st.title("Human activity recognition")
st.caption("Muhammad Abubakar · CMS 526131 · Group 16")
path = root / cfg["paths"]["bundle"]
if not path.exists():
    st.info("Run python -m har train first.")
    st.stop()
# Only open the local file produced by your own training run.
bundle = joblib.load(path)
result = bundle["results"]
winner = result["winner"]
st.subheader(f"Selected on validation data · {winner}")
idx = st.number_input("Test window", 0, len(bundle["y_test"]) - 1, 0)
row = bundle["X_test"].iloc[[idx]]
pred = bundle["model"].predict(row)[0]
labels = bundle["encoder"].classes_
a, b = st.columns(2)
a.metric("Predicted activity", labels[pred])
b.metric("Recorded activity", labels[bundle["y_test"][idx]])
st.subheader("Performance on unseen people")
st.dataframe(
    pd.DataFrame(
        {
            k: {
                "Validation F1": v["validation"]["macro_f1"],
                "Test F1": v["test"]["macro_f1"],
                "Test accuracy": v["test"]["accuracy"],
            }
            for k, v in result["models"].items()
        }
    ).T
)
st.image(str(root / cfg["paths"]["figures"] / "model_matrix.png"))
