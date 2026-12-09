from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_alumnos.pkl"
CSV_PATH = BASE_DIR / "alumnos.csv"
GROQ_MODEL = "openai/gpt-oss-20b"

st.set_page_config(
    page_title="Predicción de Riesgo Académico",
    page_icon="🎓",
    layout="centered",
)


@st.cache_resource
def cargar_modelo():
    return joblib.load(MODEL_PATH)


def obtener_api_key() -> str | None:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return None


def generar_plan_tutoria(
    api_key: str,
    asistencia: float,
    promedio: float,
    horas_estudio: float,
    prediccion: int,
    prob_riesgo: float,
) -> str:
    cliente = Groq(api_key=api_key)
    estado = "Alto Riesgo (1)" if prediccion == 1 else "Bajo Riesgo (0)"

    prompt = (
        "Eres un asesor académico universitario. Analiza el perfil de un alumno y "
        "redacta un diagnóstico breve y un plan de tutoría concreto en español.\n\n"
        f"- Asistencia: {asistencia:.1f}%\n"
        f"- Promedio: {promedio:.2f}\n"
        f"- Horas de estudio semanales: {horas_estudio:.1f} h\n"
        f"- Predicción del modelo Random Forest: {estado}\n"
        f"- Probabilidad estimada de Alto Riesgo: {prob_riesgo * 100:.1f}%\n\n"
        "Incluye:\n"
        "1. Lectura rápida del riesgo académico.\n"
        "2. 3 acciones prioritarias de estudio y asistencia para esta semana.\n"
        "3. Meta medible para la próxima evaluación."
    )

    respuesta = cliente.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    return respuesta.choices[0].message.content.strip()


st.title("🎓 Predicción de Riesgo Académico con ML y Groq")
st.write(
    "Evalúa el nivel de riesgo de un alumno a partir de su asistencia, promedio y "
    "horas de estudio, y genera un plan de tutoría con inteligencia artificial."
)

if not MODEL_PATH.exists():
    st.error(
        "No se encontró `modelo_alumnos.pkl`. Ejecuta primero `python3 entrenar.py`."
    )
    st.stop()

modelo = cargar_modelo()

st.sidebar.header("Datos del alumno")
asistencia = st.sidebar.slider(
    "Asistencia (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0,
    step=0.5,
)
promedio = st.sidebar.slider(
    "Promedio general",
    min_value=0.0,
    max_value=10.0,
    value=7.5,
    step=0.1,
)
horas_estudio = st.sidebar.slider(
    "Horas de estudio por semana",
    min_value=0.0,
    max_value=40.0,
    value=8.0,
    step=0.5,
)

entrada = pd.DataFrame(
    [
        {
            "asistencia": asistencia,
            "promedio": promedio,
            "horas_estudio": horas_estudio,
        }
    ]
)

prediccion = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
prob_bajo = float(probabilidades[0])
prob_alto = float(probabilidades[1]) if len(probabilidades) > 1 else 0.0

st.subheader("Resultado de la predicción")
col1, col2, col3 = st.columns(3)
col1.metric(
    "Nivel de riesgo",
    "Alto Riesgo (1)" if prediccion == 1 else "Bajo Riesgo (0)",
)
col2.metric("Prob. Bajo Riesgo (0)", f"{prob_bajo * 100:.1f}%")
col3.metric("Prob. Alto Riesgo (1)", f"{prob_alto * 100:.1f}%")

if prediccion == 1:
    st.warning(
        "El modelo clasifica al alumno en **Alto Riesgo (1)**. Se recomienda intervención temprana."
    )
else:
    st.success(
        "El modelo clasifica al alumno en **Bajo Riesgo (0)**. Mantener hábitos y seguimiento."
    )

with st.expander("Ver dataset de entrenamiento (`alumnos.csv`)"):
    if CSV_PATH.exists():
        st.dataframe(pd.read_csv(CSV_PATH), use_container_width=True)
    else:
        st.info("No se encontró `alumnos.csv` en la carpeta.")

st.subheader("Asesoría y plan de tutoría con Groq")
api_key = obtener_api_key()

if not api_key:
    api_key = st.text_input(
        "GROQ_API_KEY (o configúrala en `.streamlit/secrets.toml`)",
        type="password",
        placeholder="gsk_...",
    )

if st.button("Generar recomendación con Groq", type="primary"):
    if not api_key:
        st.error("Ingresa tu `GROQ_API_KEY` antes de generar el plan de tutoría.")
    else:
        with st.spinner("Consultando a Groq..."):
            try:
                plan = generar_plan_tutoria(
                    api_key=api_key,
                    asistencia=asistencia,
                    promedio=promedio,
                    horas_estudio=horas_estudio,
                    prediccion=prediccion,
                    prob_riesgo=prob_alto,
                )
                st.markdown(plan)
            except Exception as exc:
                st.error(f"Error al consultar Groq: {exc}")