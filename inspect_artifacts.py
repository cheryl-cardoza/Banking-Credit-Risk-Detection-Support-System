"""
inspect_artifacts.py  --  Step 1 of the Banking-CDSS project.

Run from the project root (Banking-CDSS/) with the virtual environment active:
    python inspect_artifacts.py

It only READS your files and prints a report. It does not retrain or modify anything.
Copy the full console output back into the chat.
"""
from pathlib import Path
import os
import subprocess
import sys
import warnings

BASE = Path(__file__).resolve().parent

# Auto re-execute with .venv if run with global Python
venv_py = BASE / ".venv" / "Scripts" / "python.exe"
if (
    venv_py.exists()
    and Path(sys.executable).resolve() != venv_py.resolve()
    and not os.environ.get("_INSIDE_VENV_REEXEC")
):
    os.environ["_INSIDE_VENV_REEXEC"] = "1"
    res = subprocess.run([str(venv_py), str(Path(__file__).resolve())] + sys.argv[1:])
    sys.exit(res.returncode)

# Backward-compatibility shim for ColumnTransformer unpickling across sklearn versions
try:
    from collections import UserList
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        class _RemainderColsList(UserList):
            def __init__(self, columns=None, *args, **kwargs):
                super().__init__(columns if columns is not None else [])
        _ct._RemainderColsList = _RemainderColsList
except Exception:
    pass

import joblib
import pandas as pd

PKL = BASE / "models" / "credit_risk_best_model.pkl"
H5 = BASE / "models" / "banking_dnn_model.h5"
CSV = BASE / "data" / "credit_risk_dataset.csv"

TARGET = "loan_status"


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def inspect_pickle():
    section("1. ML MODEL FILE (.pkl)")
    if not PKL.exists():
        print(f"MISSING: {PKL}")
        return None
    import sklearn
    print("Installed scikit-learn:", sklearn.__version__, "(file was saved with 1.6.1)")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = joblib.load(PKL)
        for w in caught:
            print("WARNING while loading:", w.message)
    except Exception as exc:
        print("FAILED to load .pkl:", type(exc).__name__, "-", exc)
        print("Tip: Ensure you are running inside the virtual environment (.venv).")
        return None

    print("Top-level type:", type(obj))
    if hasattr(obj, "named_steps"):
        print("Pipeline steps:")
        for name, step in obj.named_steps.items():
            print(f"  - {name}: {type(step).__name__}")
        last = obj.steps[-1][1]
        has_classifier = hasattr(last, "predict_proba") or hasattr(last, "predict")
        print("Final step looks like a classifier:", has_classifier)
    else:
        print("Not a Pipeline. Has predict:", hasattr(obj, "predict"),
              "| Has predict_proba:", hasattr(obj, "predict_proba"))

    if hasattr(obj, "classes_"):
        print("classes_ (label order used by predict_proba):", list(obj.classes_))
    if hasattr(obj, "feature_names_in_"):
        print("feature_names_in_ (%d):" % len(obj.feature_names_in_))
        print("  ", list(obj.feature_names_in_))

    pre = obj.named_steps.get("preprocessor") if hasattr(obj, "named_steps") else None
    if pre is not None:
        print("\nColumnTransformer groups:")
        for name, trans, cols in pre.transformers_:
            print(f"  [{name}] {len(cols) if hasattr(cols, '__len__') else cols} columns: {list(cols)}")
        try:
            out_names = pre.get_feature_names_out()
            print("\nPreprocessor OUTPUT width:", len(out_names))
            print("First 40 output names:", list(out_names[:40]))
        except Exception as e:
            print("Could not read output feature names:", e)
        try:
            enc = pre.named_transformers_["cat"].named_steps["encoder"]
            print("\nOneHotEncoder drop setting:", enc.drop, "| handle_unknown:", enc.handle_unknown)
            cat_cols = None
            for t_name, trans, cols in pre.transformers_:
                if t_name == "cat":
                    cat_cols = list(cols)
                    break
            col_names = getattr(enc, "feature_names_in_", cat_cols)
            if col_names is not None:
                for col, cats in zip(col_names, enc.categories_):
                    print(f"  {col}: {list(cats)}")
            else:
                for i, cats in enumerate(enc.categories_):
                    print(f"  cat_{i}: {list(cats)}")
        except Exception as e:
            print("Could not read encoder categories:", e)
    return obj


def inspect_dnn_preprocessor():
    section("2. DNN PREPROCESSOR FILE (.pkl)")
    dnn_pre_path = BASE / "models" / "dnn_preprocessor.pkl"
    if not dnn_pre_path.exists():
        print(f"MISSING: {dnn_pre_path}")
        return None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(dnn_pre_path)
    for w in caught:
        print("WARNING while loading:", w.message)

    print("Top-level type:", type(obj))
    if hasattr(obj, "transformers_"):
        print("ColumnTransformer groups:")
        for name, trans, cols in obj.transformers_:
            print(f"  [{name}] {len(cols) if hasattr(cols, '__len__') else cols} columns: {list(cols)}")
    try:
        out_names = obj.get_feature_names_out()
        print("Preprocessor OUTPUT width:", len(out_names))
        print("Output features (%d):" % len(out_names), list(out_names))
    except Exception as e:
        print("Could not read output feature names:", e)
    return obj


def inspect_dnn():
    section("3. DEEP LEARNING MODEL FILE (.h5)")
    if not H5.exists():
        print(f"MISSING: {H5}")
        return None
    try:
        import tensorflow as tf
        print("TensorFlow:", tf.__version__, "| Keras:", tf.keras.__version__)
        model = tf.keras.models.load_model(H5, compile=False)
        model.summary()
        print("Input shape :", model.input_shape)
        print("Output shape:", model.output_shape)
        return model
    except Exception as e:
        print("FAILED to load .h5:", type(e).__name__, "-", e)
        return None


def inspect_csv():
    section("4. DATASET (.csv)")
    if not CSV.exists():
        print(f"MISSING: {CSV}")
        return None
    df = pd.read_csv(CSV)
    print("Shape:", df.shape)
    missing = df.isna().sum()[lambda s: s > 0]
    print("\nMissing values per column:\n", missing if not missing.empty else "None (all missing values are 0)")
    if TARGET in df.columns:
        print(f"\nTarget '{TARGET}' distribution:\n", df[TARGET].value_counts(normalize=True).round(4))
    print("\nSuspicious ranges: age max =", df["person_age"].max(),
          "| emp_length max =", df["person_emp_length"].max(),
          "| income max =", df["person_income"].max())
    return df


def cross_check(pipe, dnn, df, dnn_pre=None):
    section("5. CROSS-CHECKS")
    if df is None:
        print("Skipped (data missing).")
        return

    raw_cols = [c for c in df.columns if c != TARGET]

    if pipe is not None:
        expected = list(getattr(pipe, "feature_names_in_", []))
        missing_from_csv = [c for c in expected if c not in raw_cols]
        print("Columns the ML pipeline (credit_risk_best_model.pkl) expects but raw CSV does NOT have:")
        print("  ", missing_from_csv or "none")
        if missing_from_csv:
            print("  (These are feature-engineered columns from Practical 5.)")

    if dnn is not None and dnn_pre is not None:
        try:
            width = len(dnn_pre.get_feature_names_out())
            dnn_in = dnn.input_shape[-1]
            print(f"\nDNN Preprocessor (dnn_preprocessor.pkl) output width = {width} | DNN input width = {dnn_in}")
            if width == dnn_in:
                print("MATCH -> dnn_preprocessor.pkl is fully compatible with the DNN.")
            else:
                print("MISMATCH -> Preprocessor output width does not match DNN input width.")
        except Exception as e:
            print("DNN preprocessor check failed:", e)

    if pipe is not None and dnn is not None:
        pre = pipe.named_steps.get("preprocessor") if hasattr(pipe, "named_steps") else None
        if pre is not None:
            try:
                width = len(pre.get_feature_names_out())
                dnn_in = dnn.input_shape[-1]
                print(f"\nNote: ML pipeline preprocessor output width = {width} | DNN input width = {dnn_in}")
                print("INFO -> credit_risk_best_model.pkl is a separate XGBoost pipeline (42 engineered features),")
                print("        while banking_dnn_model.h5 uses dnn_preprocessor.pkl (26 features from the 11 raw inputs).")
            except Exception as e:
                print("Width comparison failed:", e)


if __name__ == "__main__":
    print("Python:", sys.version)
    pipe = inspect_pickle()
    dnn_pre = inspect_dnn_preprocessor()
    dnn = inspect_dnn()
    data = inspect_csv()
    cross_check(pipe, dnn, data, dnn_pre)
