# Trabajo de Fin de Grado — Grado en Ingeniería Matemática (UAX)

**Cooperación y coordinación en poblaciones heterogéneas: un enfoque desde juegos clásicos**
Autor: Jacobo Calviño García

Este repositorio contiene el **código** y los **resultados** del TFG. Implementa un
modelo multinivel de cooperación basado en teoría de juegos evolutiva: individuos
que juegan un dilema del prisionero débil dentro de comunidades (redes
*small-world*), y comunidades que interactúan entre sí como nodos de una meta-red.
El estudio se realiza mediante simulación de Monte Carlo. La descripción completa
del modelo y de los resultados está en la memoria (PDF).

---

## Requisitos

- **Python 3.10** o superior.
- Paquetes: `numpy`, `pandas`, `matplotlib`, `networkx`, `joblib`.

Instalación rápida:

```bash
pip install numpy pandas matplotlib networkx joblib
```

---

## Estructura del repositorio

```
TFG/
├── README.md                  ← este archivo
├── main.py                    ← barrido principal η_s × δ_π (datos de las Figuras 2, 3 y 4)
├── src/                       ← paquete con el modelo
│   ├── config.py              ← ModelConfig: todos los parámetros del modelo
│   ├── community.py           ← comunidad: red interna y dinámica intracomunitaria
│   ├── model.py               ← modelo multinivel (comunidades + meta-red)
│   └── ...                    ← módulos auxiliares del modelo
├── experiments/               ← scripts de experimentos (uno por barrido)
│   ├── run_convergence.py     ← convergencia temporal (datos de la Figura 1)
│   ├── run_real_montecarlo.py ← Monte Carlo del acoplamiento multinivel (Figuras 5 y 6)
│   └── make_figures.py        ← genera las 6 figuras a partir de los CSV
└── results/
    ├── data/                  ← CSV generados por los experimentos
    │   ├── convergencia/
    │   ├── demostracion_eta_delta/
    │   ├── real_density_rho/
    │   ├── real_hetero_spread_rho/
    │   └── real_social_eta_rho/
    └── figures/
        └── paper/             ← las 6 figuras del documento (PNG)
```

---

## Cómo reproducir los resultados

Todos los comandos se ejecutan **desde la raíz del repositorio**.

### 1. Generar los datos
Cada experimento escribe sus CSV dentro de `results/data/`:

```bash
python -u main.py                                   # Figuras 2, 3 y 4
python -u -m experiments.run_convergence            # Figura 1
python -u -m experiments.run_real_montecarlo        # Figuras 5 y 6 (modos: densidad, heterogeneidad y canal social)
```

Los experimentos emplean paralelismo (`--n_jobs`) y simulaciones de Monte Carlo
con **22 réplicas** independientes e **intervalos de confianza al 95 %**. Cada
script admite opciones por línea de comandos (ver su `--help` o su cabecera).

### 2. Generar las figuras
Leen los CSV y escriben los PNG en `results/figures/paper/`:

```bash
python -u -m experiments.make_figures
```

> Si ya están los CSV, este último paso es inmediato (no relanza ninguna
> simulación, solo dibuja).

---

## Correspondencia experimento → datos → figura

| Figura (en el PDF) | Archivo PNG                  | Datos (`results/data/`)                                          | Script                          |
|--------------------|------------------------------|-----------------------------------------------------------------|---------------------------------|
| **Figura 1**       | `F0_convergencia.png`        | `convergencia/`                                                 | `run_convergence.py`            |
| **Figura 2**       | `F1_heatmap_eta_delta.png`   | `demostracion_eta_delta/`                                       | `main.py`                       |
| **Figura 3**       | `F2_coop_vs_deltapi.png`     | `demostracion_eta_delta/`                                       | `main.py`                       |
| **Figura 4**       | `F3_coop_vs_etas.png`        | `demostracion_eta_delta/`                                       | `main.py`                       |
| **Figura 5**       | `F4_std_clima_vs_grado.png`  | `real_density_rho/`                                             | `run_real_montecarlo` (densidad)|
| **Figura 6**       | `F5_sintesis_corr_clima.png` | `real_density_rho/` + `real_hetero_spread_rho/` + `real_social_eta_rho/` | `run_real_montecarlo` (3 canales)|

> **Nota sobre los nombres:** los PNG conservan el nombre interno `F0…F5`, pero en
> la memoria se numeran como **Figura 1 … Figura 6** (el número lo añade el
> `\caption` de LaTeX). Esta tabla da la equivalencia.

---

## Notas

- **Reproducibilidad:** los experimentos fijan semillas espaciadas; con los mismos
  parámetros y semillas los CSV son reproducibles, salvo diferencias mínimas
  debidas al orden de la paralelización.
- **Entorno:** desarrollado y ejecutado en Windows con 12 núcleos. El número de
  procesos se controla con `--n_jobs` en los scripts que lo admiten.
- **Tiempos:** regenerar solo las figuras es inmediato; relanzar los Monte Carlo
  "reales" (Figuras 5 y 6) es lo más costoso.
- Este paquete **no** incluye los archivos de log (`.log`) de las ejecuciones, ni el .gitignore, ni los requisitos de instalación (`requirements.txt`). Contiene:
  solo el readme, el código y los resultados (CSV y figuras).