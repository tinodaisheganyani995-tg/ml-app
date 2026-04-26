import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

print("📊 Generating dataset...")

np.random.seed(42)

df = pd.DataFrame({
    "GrLivArea": np.random.randint(500, 4000, 500),
    "BedroomAbvGr": np.random.randint(1, 6, 500),
    "FullBath": np.random.randint(1, 4, 500),
})

df["SalePrice"] = (
    df["GrLivArea"] * 160 +
    df["BedroomAbvGr"] * 12000 +
    df["FullBath"] * 18000 +
    np.random.randint(-25000, 25000, 500)
)

X = df[["GrLivArea", "BedroomAbvGr", "FullBath"]]
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("🤖 Training model...")

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)
score = r2_score(y_test, preds)

print(f"✅ Model Accuracy (R² Score): {score:.2f}")

pickle.dump(model, open("model.pkl", "wb"))

print("💾 model.pkl saved successfully!")