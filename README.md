# Trading Bot Pro

Framework local-first de inversión algorítmica en Python diseñado bajo separación estricta entre **análisis probabilístico** y **control determinístico de riesgo**.

## Arquitectura Esencial

El flujo de decisión opera en 5 etapas secuenciales (cualquier rechazo aborta la orden):

1. **Universo (`src/universe/`):** Selección de activos por liquidez, salud financiera y tendencia.
2. **Analista IA (`src/analyst/`):** Evaluación de noticias multi-fuente con salidas estructuradas (`Pydantic`).
3. **Guardián de Riesgo (`src/guardian/`):** Reglas matemáticas determinísticas con derecho de veto absoluto (volatilidad, correlación, calendario económico y *circuit breaker* diario).
4. **Asignación de Capital (`src/guardian/sizing.py`):** Dimensionamiento dinámico por volatilidad y topes de exposición.
5. **Ejecución y Salidas (`src/execution/`):** Órdenes `Limit` únicamente, gestión de stops dinámicos, salidas por tiempo y notificaciones.

## Stack Tecnológico

- **Lenguaje:** Python `>= 3.11` (`.venv`), zona horaria `America/New_York`.
- **Bróker y Datos:** Alpaca Markets (`alpaca-py`, Paper/Live), `yfinance`, FMP, Finnhub y fuentes públicas.
- **IA y Validación:** `google-genai` + `Pydantic`.
- **Persistencia y Despliegue:** `SQLite`, `Parquet` (`pyarrow`) y `Docker`.

## Inicio Rápido

```zsh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

cp .env.example .env
cp config/strategy.example.json config/strategy.local.json
```

### Pruebas y Ejecución
```zsh
# Ejecutar suite de pruebas
.venv/bin/pytest

# Simulación de un ciclo sin enviar órdenes
.venv/bin/python main.py --dry-run --sync-account --ignore-market-hours

# Operación continua en horario de mercado
.venv/bin/python -u main.py --loop --interval-seconds 300 --sync-account
```

## Seguridad
- Credenciales (`.env`), bases de datos (`data/`), configuración privada (`config/strategy.local.json`) y documentación interna (`docs/`) están excluidos del repositorio.

> **Aviso:** Proyecto de ingeniería e investigación algorítmica; no constituye asesoría financiera ni fiscal.
