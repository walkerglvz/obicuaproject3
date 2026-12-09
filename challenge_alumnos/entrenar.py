from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "alumnos.csv"
MODEL_PATH = BASE_DIR / "modelo_alumnos.pkl"


def main() -> None:
    df = pd.read_csv(CSV_PATH).dropna()

    features = ["asistencia", "promedio", "horas_estudio"]
    X = df[features]
    y = df["riesgo"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    modelo = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)
    print(f"Exactitud en prueba: {accuracy_score(y_test, predicciones):.2f}")
    print("\nReporte de clasificación:")
    print(classification_report(y_test, predicciones, zero_division=0))

    joblib.dump(modelo, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()