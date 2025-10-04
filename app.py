import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

st.set_page_config(page_title="Hyperparameter Tuning Dashboard", layout="wide")

# ===== Upload tuning result (rf_grid_results.csv) =====
st.title("🔧 Hyperparameter Tuning Dashboard")
st.markdown("Upload file hasil tuning Random Forest dan dataset asli untuk evaluasi.")

uploaded_file = st.file_uploader("Upload file hasil tuning (rf_grid_results.csv)", type="csv")

if uploaded_file:
    try:
        stringio = io.StringIO(uploaded_file.getvalue().decode("utf-8"))
        df_rf = pd.read_csv(stringio)

        st.subheader("🔍 Preview Tuning Result")
        st.dataframe(df_rf.head())

        param_x = st.selectbox("Pilih parameter sumbu X", ["n_estimators", "max_depth"])
        fig, ax = plt.subplots()
        plot_df = df_rf.sort_values(by=param_x)
        sns.lineplot(x=param_x, y="mean_test_score", data=plot_df, marker="o", ax=ax)
        ax.set_ylabel("F1 Score (CV)")
        ax.set_title(f"F1 Score vs {param_x}")
        st.pyplot(fig)

        best_row = df_rf.loc[df_rf["mean_test_score"].idxmax()]
        st.success(f"🔧 Best Params: n_estimators={int(best_row['n_estimators'])}, max_depth={int(best_row['max_depth'])}")
        st.success(f"🏆 Best F1 Score (CV): {best_row['mean_test_score']:.3f}")
    except Exception as e:
        st.error(f"Gagal membaca file tuning: {e}")
        st.stop()
else:
    st.info("Silakan upload file hasil tuning rf_grid_results.csv terlebih dahulu.")

# ===== Evaluasi model =====
st.markdown("---")
st.header("🧪 Evaluasi Best Model (Random Forest)")

col1, col2 = st.columns(2)
raw_file = col1.file_uploader("Upload churn.csv (dataset asli)", type="csv", key="raw")
test_size = col2.slider("Test size", 0.1, 0.4, 0.2, step=0.05)

if raw_file and uploaded_file:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import confusion_matrix, classification_report, f1_score
    import numpy as np

    try:
        # Read raw churn dataset
        stringio_raw = io.StringIO(raw_file.getvalue().decode("utf-8"))
        df = pd.read_csv(stringio_raw)
    except Exception as e:
        st.error(f"Gagal membaca file churn.csv: {e}")
        st.stop()

    st.subheader("🎯 Pilih Target Kolom")
    target_col = st.selectbox("Target", options=df.columns)

    if target_col:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        if y.dtype == "object":
            y = y.astype("category").cat.codes

        X = pd.get_dummies(X, drop_first=True)
        X = X.loc[:, X.notna().all()].fillna(0)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y if len(np.unique(y)) <= 20 else None)

        st.write(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        # Ambil best param
        best_n = int(best_row['n_estimators'])
        best_depth = int(best_row['max_depth'])

        if st.button("🚀 Train & Evaluate"):
            model = RandomForestClassifier(n_estimators=best_n, max_depth=best_depth, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            baseline = DummyClassifier(strategy="most_frequent")
            baseline.fit(X_train, y_train)
            y_base = baseline.predict(X_test)

            f1_best = f1_score(y_test, y_pred, average="binary" if len(np.unique(y)) == 2 else "macro")
            f1_dummy = f1_score(y_test, y_base, average="binary" if len(np.unique(y)) == 2 else "macro")

            st.success(f"🏆 F1 Score (Best RF): {f1_best:.3f} | 🎯 Baseline: {f1_dummy:.3f}")

            st.subheader("📊 Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            st.pyplot(fig)

            st.subheader("📋 Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            st.dataframe(pd.DataFrame(report).T.round(3))
else:
    st.info("Upload dua file: rf_grid_results.csv dan churn.csv untuk melanjutkan.")
