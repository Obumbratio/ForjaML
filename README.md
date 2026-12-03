# ForjaML

Pipeline modular de Machine Learning para portafolio enfocado en la predicción de abandono de clientes (*churn*) en telecomunicaciones.

## Definición del problema

- **Tipo de problema:** Clasificación binaria supervisada.
- **Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`WA_Fn-UseC_-Telco-Customer-Churn.csv`), ubicado localmente en `data/raw/`.
- **Variable objetivo (Target):** `Churn` — indica si el cliente abandonó el servicio (`1` = `Yes`, `0` = `No`).
- **Métrica principal:** **ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*), elegida por ser robusta frente al desbalance de clases y evaluar la capacidad del modelo para rankear clientes según su probabilidad de abandono.

## Estructura del proyecto

```text
ForjaML/
├── data/
│   ├── raw/            # Dataset original (ignorado por Git)
│   └── processed/      # Datos procesados (ignorado por Git)
├── notebooks/          # Análisis exploratorio y experimentos
├── src/
│   ├── data/           # Carga y limpieza inicial de datos
│   ├── features/       # Ingeniería de variables
│   └── models/         # Entrenamiento y evaluación de modelos
├── tests/              # Pruebas unitarias
├── pyproject.toml      # Dependencias y configuración (uv)
└── README.md
```

## Configuración y pruebas

1. Coloca el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` dentro de `data/raw/`.
2. Sincroniza el entorno con `uv` (Python 3.11):

```bash
uv sync
```

3. Ejecuta las pruebas unitarias:

```bash
uv run pytest
```
