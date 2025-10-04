# 🔧 Streamlit Dashboard - Random Forest Hyperparameter Tuning

Proyek ini dibuat untuk **Assignment Bootcamp Data Science**:  
Mendeploy project machine learning ke dalam aplikasi **Streamlit** sebagai bagian dari portfolio building.

---

## 🎯 Project Overview
Dashboard ini menampilkan hasil **Hyperparameter Tuning** untuk model **Random Forest** menggunakan dataset `churn.csv`.  
Fitur utama:
- 📤 Upload hasil tuning (`rf_grid_results.csv`)
- 📈 Visualisasi F1 Score terhadap parameter (`n_estimators`, `max_depth`)
- 🏆 Menampilkan kombinasi parameter terbaik
- 📊 Evaluasi model terbaik dengan **Confusion Matrix** & **Classification Report**
- 📉 Perbandingan F1 Score **Baseline vs Best Model**

---

## 🛠️ Tech Stack
- Python 3.12
- Streamlit
- Pandas
- Matplotlib & Seaborn
- Scikit-learn

---

## 🚀 Cara Menjalankan (Local)
1. Clone repository ini:
   ```bash
   git clone https://github.com/adekurniawan/streamlit-rf-dashboard.git
   cd streamlit-rf-dashboard