import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ====================================
# CEK FILE YANG ADA DI FOLDER
# ====================================
print("Folder kerja saat ini:")
print(os.getcwd())

print("\nDaftar file dalam folder:")
print(os.listdir())

# ====================================
# BACA DATASET
# ====================================
nama_file = "Dataset_TPT_TPAK_2025_Rapi(1).csv"

df = pd.read_csv(nama_file)

print("\n5 Data Pertama:")
print(df.head())

print("\nNama Kolom:")
print(df.columns)

# ====================================
# MENENTUKAN FITUR DAN TARGET
# ====================================
X = df[["TPAK_Februari", "TPAK_Agustus"]]
y = df["TPT_Agustus"]

# ====================================
# MEMBAGI DATA LATIH DAN UJI
# ====================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ====================================
# REGRESI LINEAR
# ====================================
lr = LinearRegression()
lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

# ====================================
# RANDOM FOREST
# ====================================
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

# ====================================
# EVALUASI REGRESI LINEAR
# ====================================
print("\n===== REGRESI LINEAR =====")
print("MAE :", mean_absolute_error(y_test, pred_lr))
print("R²  :", r2_score(y_test, pred_lr))

# ====================================
# EVALUASI RANDOM FOREST
# ====================================
print("\n===== RANDOM FOREST =====")
print("MAE :", mean_absolute_error(y_test, pred_rf))
print("R²  :", r2_score(y_test, pred_rf))