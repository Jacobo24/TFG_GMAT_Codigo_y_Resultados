"""
MINI-SIMULACIÓN DE CONVERGENCIA  (figura F0)
============================================
Produce la curva de convergencia temporal de la cooperación interna media
sobre el modelo CANÓNICO (src/), en unos pocos puntos representativos del
plano (eta_s, delta_pi): uno cooperativo, uno de transición y uno de colapso.
Para cada punto se promedia la cooperación por ronda sobre las comunidades y
sobre varias réplicas, con intervalo de confianza al 95%.

NO genera la figura: solo escribe los CSV en results/data/convergencia/.
La figura la dibuja experiments/make_figures.py.

Uso (desde la raíz del proyecto):
    python -u -m experiments.run_convergence --n_jobs 11 --num_runs 11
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

import numpy as np
import pandas as pd

from src.config import ModelConfig
from src.model import MultilevelCooperationModel   # modelo canónico, sin subclases

SEED_STRIDE = 100_000

# Puntos representativos del plano (eta_s, delta_pi)
POINTS = [
    ("cooperativo", 0.60, 0.02),
    ("transicion",  0.20, 0.10),   # línea base usada en los acoplamientos (~0.30)
    ("colapso",     0.10, 0.40),
]


def run_replica(task):
    point, eta_s, delta_pi, run_id, base_seed, base_kwargs = task
    seed = base_seed + run_id * SEED_STRIDE
    config = ModelConfig(**base_kwargs, social_adaptation_rate=eta_s,
                         delta_pi=delta_pi, seed=seed)
    model = MultilevelCooperationModel(config)
    model.run_internal_dynamics()
    # cooperación media por ronda, promediada sobre las comunidades
    mh = pd.DataFrame(model.get_metrics_history())
    per_round = mh.groupby("round")["cooperation_rate"].mean()
    return [{"point": point, "eta_s": eta_s, "delta_pi": delta_pi,
             "run_id": run_id, "round": int(r), "mean_cooperation": float(v)}
            for r, v in per_round.items()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_jobs", type=int, default=11)
    parser.add_argument("--num_runs", type=int, default=11)
    parser.add_argument("--Tin", type=int, default=200)
    parser.add_argument("--num_communities", type=int, default=100)
    parser.add_argument("--size_min", type=int, default=50)
    parser.add_argument("--size_max", type=int, default=300)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.num_communities, args.size_min, args.size_max = 8, 40, 80
        args.Tin = 60
        args.num_runs = min(args.num_runs, 4)

    base_kwargs = dict(
        num_communities=args.num_communities,
        min_community_size=args.size_min, max_community_size=args.size_max,
        small_world_k=6, small_world_p=0.1,
        b=2.0, b_community=1.5, xmin=0.4, xmax=0.5,
        memory_length=3, Tin=args.Tin,
        alpha_I=0.35, alpha_D=0.30, alpha_R=0.20, alpha_E=0.15,
        epsilon_perception=0.02, epsilon_execution=0.01,
        lambda_fermi=1.0, delta_D=0.05,
        beta_x=0.7, beta_pi=0.3, intercommunity_base_prob=0.15,
    )

    base_seed = 1000
    out_data = Path("results/data/convergencia")
    out_data.mkdir(parents=True, exist_ok=True)

    tasks = [(p, eta, dpi, r, base_seed, base_kwargs)
             for (p, eta, dpi) in POINTS for r in range(args.num_runs)]

    per_rep = 3.8e-5 * args.num_communities * (args.size_min + args.size_max) / 2 * args.Tin
    print("MINI-SIMULACIÓN DE CONVERGENCIA (F0)")
    print(f"  {len(POINTS)} puntos x {args.num_runs} réplicas | Tin={args.Tin} | n_jobs={args.n_jobs}")
    print(f"  ~{per_rep*len(tasks)/args.n_jobs/60:.1f} min estimados\n")

    t0 = time.time()
    rows = []
    if args.n_jobs == 1:
        for task in tasks:
            rows.extend(run_replica(task))
    else:
        with mp.Pool(processes=args.n_jobs) as pool:
            for i, res in enumerate(pool.imap_unordered(run_replica, tasks), 1):
                rows.extend(res)
                print(f"  {i}/{len(tasks)} réplicas  ({(time.time()-t0)/60:.1f} min)")

    raw = pd.DataFrame(rows)
    raw.to_csv(out_data / "convergencia_raw.csv", index=False)

    band = raw.groupby(["point", "eta_s", "delta_pi", "round"]).agg(
        mean_cooperation=("mean_cooperation", "mean"),
        std=("mean_cooperation", "std"),
        n=("mean_cooperation", "size"),
    ).reset_index()
    band["ci95"] = 1.96 * band["std"] / np.sqrt(band["n"])
    band.to_csv(out_data / "convergencia_band.csv", index=False)

    print(f"\nHecho en {(time.time()-t0)/60:.1f} min.")
    for p, eta, dpi in POINTS:
        final = band[(band.point == p)].sort_values("round")["mean_cooperation"].iloc[-1]
        print(f"  {p:12s} (eta_s={eta}, delta_pi={dpi}): cooperación final ≈ {final:.3f}")
    print(f"  datos: {out_data}")


if __name__ == "__main__":
    main()
