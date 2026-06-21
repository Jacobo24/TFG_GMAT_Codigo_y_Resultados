"""
DEMOSTRACIÓN PRINCIPAL DEL MODELO
=================================
Estudio de las dos variables internas más determinantes de la cooperación,
η_s (adaptación social) y δ_π (peso del payoff en la revisión), sobre el
modelo CANÓNICO (src/model.py · src/community.py) sin ningún mecanismo añadido.

A diferencia de los scripts de experiments/ (que introducían acoplamientos y
por eso usaban subclases), aquí NO se modifica el modelo: solo se varían dos
parámetros nativos de ModelConfig. Es una demostración del modelo tal cual.

Uso (desde la raíz del proyecto):
    python main.py                          # rejilla por defecto
    python main.py --n_jobs 11 --num_runs 22
"""

from pathlib import Path
import sys
import time
import argparse
import multiprocessing as mp

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import ModelConfig
from src.model import MultilevelCooperationModel   # MODELO CANÓNICO, sin subclases

SEED_STRIDE = 100_000


# ----------------------------------------------------------------------
# Una réplica del modelo canónico para un (eta_s, delta_pi) dado.
# ----------------------------------------------------------------------
def run_replica(task):
    run_id, eta_s, delta_pi, base_seed, base_kwargs = task
    seed = base_seed + run_id * SEED_STRIDE
    config = ModelConfig(**base_kwargs, social_adaptation_rate=eta_s,
                         delta_pi=delta_pi, seed=seed)
    model = MultilevelCooperationModel(config)      # modelo real
    model.run_internal_dynamics()
    summ = model.community_summaries()
    return {
        "eta_s": eta_s,
        "delta_pi": delta_pi,
        "run_id": run_id,
        "internal_cooperation": float(summ["cooperation_rate"].mean()),
        "std_between_communities": float(summ["cooperation_rate"].std()),
        "mean_payoff": float(summ["mean_payoff"].mean()),
    }


def heatmap(pivot, fname, title):
    nrow, ncol = pivot.shape
    fig, ax = plt.subplots(figsize=(1.05 * ncol + 3, 0.85 * nrow + 2))
    data = pivot.values
    vmax = max(0.6, np.nanmax(data))
    im = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis",
                   vmin=0, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel(r"$\delta_\pi$ (peso del payoff en la revisión)")
    ax.set_ylabel(r"$\eta_s$ (adaptación social)")
    ax.set_title(title)
    fs = 8 if max(nrow, ncol) > 6 else 9
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="white" if data[i, j] < 0.5 * vmax else "black", fontsize=fs)
    fig.colorbar(im, ax=ax, label="proporción de cooperadores")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_jobs", type=int, default=11)
    parser.add_argument("--num_runs", type=int, default=22)
    parser.add_argument("--Tin", type=int, default=300)
    parser.add_argument("--num_communities", type=int, default=100)
    parser.add_argument("--size_min", type=int, default=50)
    parser.add_argument("--size_max", type=int, default=300)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--eta_values", type=str, default=None,
                        help="lista coma-separada de η_s; por defecto, rejilla 0..1")
    parser.add_argument("--delta_values", type=str, default=None,
                        help="lista coma-separada de δ_π; por defecto, rejilla 0..1")
    args = parser.parse_args()

    base_kwargs = dict(
        num_communities=args.num_communities,
        min_community_size=args.size_min,
        max_community_size=args.size_max,
        small_world_k=6, small_world_p=0.1,
        b=2.0, b_community=1.5, xmin=0.4, xmax=0.5,
        memory_length=3, Tin=args.Tin,
        alpha_I=0.35, alpha_D=0.30, alpha_R=0.20, alpha_E=0.15,
        epsilon_perception=0.02, epsilon_execution=0.01,
        lambda_fermi=1.0, delta_D=0.05,
        beta_x=0.7, beta_pi=0.3, intercommunity_base_prob=0.15,
    )

    # Rejilla completa por defecto: ambos parámetros recorren [0,1], densa en la
    # zona media (donde el sistema "decide"), llegando a las dos esquinas
    # (cooperación máxima arriba-izquierda; tiende a 0 abajo-derecha).
    eta_values = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
    delta_pi_values = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.0]
    if args.eta_values:
        eta_values = [float(x) for x in args.eta_values.split(",")]
    if args.delta_values:
        delta_pi_values = [float(x) for x in args.delta_values.split(",")]
    if args.quick:
        base_kwargs.update(num_communities=5, min_community_size=40,
                           max_community_size=60, Tin=80)
        eta_values = [0.0, 0.5, 1.0]
        delta_pi_values = [0.0, 0.2, 1.0]
        args.num_runs = min(args.num_runs, 4)

    base_seed = 1000
    out_data = Path("results/data/demostracion_eta_delta")
    out_fig = Path("results/figures/demostracion_eta_delta")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    tasks = [(r, eta, dpi, base_seed, base_kwargs)
             for eta in eta_values for dpi in delta_pi_values
             for r in range(args.num_runs)]

    ncell = len(eta_values) * len(delta_pi_values)
    per_rep = 3.8e-5 * args.num_communities * (args.size_min + args.size_max) / 2 * args.Tin
    print("DEMOSTRACIÓN PRINCIPAL — modelo canónico, η_s × δ_π")
    print(f"  rejilla {len(eta_values)}×{len(delta_pi_values)} = {ncell} celdas, "
          f"{args.num_runs} réplicas, n_jobs={args.n_jobs}")
    print(f"  ~{per_rep*len(tasks)/args.n_jobs/3600:.1f} h estimadas\n")

    t0 = time.time()
    results = []
    if args.n_jobs == 1:
        for i, task in enumerate(tasks, 1):
            results.append(run_replica(task))
            if i % max(1, len(tasks)//10) == 0:
                print(f"  {i}/{len(tasks)}  ({(time.time()-t0)/60:.1f} min)")
    else:
        with mp.Pool(processes=args.n_jobs) as pool:
            for i, res in enumerate(pool.imap_unordered(run_replica, tasks), 1):
                results.append(res)
                if i % max(1, len(tasks)//10) == 0:
                    print(f"  {i}/{len(tasks)}  ({(time.time()-t0)/60:.1f} min)")

    raw = pd.DataFrame(results)
    raw.to_csv(out_data / "demostracion_raw.csv", index=False)

    summary = raw.groupby(["eta_s", "delta_pi"]).agg(
        internal_cooperation=("internal_cooperation", "mean"),
        std=("internal_cooperation", "std"),
        mean_payoff=("mean_payoff", "mean"),
        n=("internal_cooperation", "size"),
    ).reset_index()
    summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["n"])
    summary.to_csv(out_data / "demostracion_summary.csv", index=False)

    pivot = summary.pivot(index="eta_s", columns="delta_pi", values="internal_cooperation")
    print("\nCooperación interna media (filas=η_s, cols=δ_π):")
    print(pivot.round(3).to_string())
    heatmap(pivot, out_fig / "demostracion_eta_delta.png",
            "Cooperación interna media — modelo canónico")

    print(f"\nHecho en {(time.time()-t0)/60:.1f} min.")
    print(f"  datos:   {out_data}")
    print(f"  figura:  {out_fig / 'demostracion_eta_delta.png'}")


if __name__ == "__main__":
    main()