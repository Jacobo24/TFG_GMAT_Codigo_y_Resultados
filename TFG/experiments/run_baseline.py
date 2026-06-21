from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time

import pandas as pd

from src.config import ModelConfig
from src.model import MultilevelCooperationModel
from src.metrics import model_metrics_to_dataframe


def run_single_simulation(task: dict) -> dict:
    """
    Ejecuta una simulación individual del modelo.

    Esta función debe estar fuera de main() para poder paralelizar en Windows.
    """
    b = task["b"]
    Tin = task["Tin"]
    delta_pi = task["delta_pi"]
    run_id = task["run_id"]
    seed = task["seed"]

    config = ModelConfig(
        # Parámetros explorados
        b=b,
        Tin=Tin,
        delta_pi=delta_pi,

        # Parámetros fijos del experimento
        social_adaptation_rate=0.20,
        delta_D=0.05,
        lambda_fermi=1.0,

        # Estado inicial
        xmin=0.4,
        xmax=0.5,

        # Errores
        epsilon_perception=0.20,
        epsilon_execution=0.05,

        # Semilla Monte Carlo
        seed=seed,
    )

    model = MultilevelCooperationModel(config)
    model.run_internal_dynamics()

    community_summary = model.community_summaries()
    metrics_df = model_metrics_to_dataframe(model)

    temporal_df = (
        metrics_df
        .groupby("round")["cooperation_rate"]
        .mean()
        .reset_index()
    )

    return {
        "run_id": run_id,
        "seed": seed,
        "b": b,
        "Tin": Tin,
        "delta_pi": delta_pi,

        # Parámetros fijos registrados
        "social_adaptation_rate": config.social_adaptation_rate,
        "delta_D": config.delta_D,
        "lambda_fermi": config.lambda_fermi,
        "epsilon_perception": config.epsilon_perception,
        "epsilon_execution": config.epsilon_execution,

        # Métricas finales entre comunidades
        "final_mean_cooperation": community_summary["cooperation_rate"].mean(),
        "final_std_cooperation_between_communities": community_summary["cooperation_rate"].std(),
        "final_min_cooperation": community_summary["cooperation_rate"].min(),
        "final_max_cooperation": community_summary["cooperation_rate"].max(),

        "final_mean_payoff": community_summary["mean_payoff"].mean(),
        "final_std_payoff_between_communities": community_summary["mean_payoff"].std(),

        # Métricas temporales internas
        "mean_cooperation_over_time": temporal_df["cooperation_rate"].mean(),
        "std_cooperation_over_time": temporal_df["cooperation_rate"].std(),
        "min_cooperation_over_time": temporal_df["cooperation_rate"].min(),
        "max_cooperation_over_time": temporal_df["cooperation_rate"].max(),
        "final_temporal_cooperation": temporal_df["cooperation_rate"].iloc[-1],
    }


def build_tasks(
    b_values: list[float],
    delta_pi_values: list[float],
    Tin_values: list[int],
    num_runs: int,
    base_seed: int = 42,
) -> list[dict]:
    """
    Crea todas las tareas del experimento.
    """
    tasks = []

    for Tin in Tin_values:
        for b in b_values:
            for delta_pi in delta_pi_values:
                for run_id in range(num_runs):
                    tasks.append({
                        "Tin": Tin,
                        "b": b,
                        "delta_pi": delta_pi,
                        "run_id": run_id,
                        "seed": base_seed + run_id,
                    })

    return tasks


def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Resume los resultados por combinación de Tin, b y delta_pi.
    """
    summary_df = (
        raw_df
        .groupby(["Tin", "b", "delta_pi"])
        .agg(
            mean_final_cooperation=("final_mean_cooperation", "mean"),
            std_final_cooperation=("final_mean_cooperation", "std"),
            min_final_cooperation=("final_mean_cooperation", "min"),
            max_final_cooperation=("final_mean_cooperation", "max"),

            mean_final_payoff=("final_mean_payoff", "mean"),
            std_final_payoff=("final_mean_payoff", "std"),

            mean_cooperation_over_time=("mean_cooperation_over_time", "mean"),
            std_cooperation_over_time=("mean_cooperation_over_time", "std"),
            min_cooperation_over_time=("min_cooperation_over_time", "mean"),
            max_cooperation_over_time=("max_cooperation_over_time", "mean"),
            mean_final_temporal_cooperation=("final_temporal_cooperation", "mean"),
        )
        .reset_index()
    )

    return summary_df


def main():
    start_time = time.time()

    data_dir = Path("results/data/b_delta_pi_stress_test")
    data_dir.mkdir(parents=True, exist_ok=True)

    # Experimento pesado centrado en b y delta_pi
    b_values = [2.0, 3.0, 5.0, 7.5, 10.0]
    delta_pi_values = [0.02, 0.05, 0.10, 0.20, 0.40]
    Tin_values = [500, 1500]

    num_runs = 20

    tasks = build_tasks(
        b_values=b_values,
        delta_pi_values=delta_pi_values,
        Tin_values=Tin_values,
        num_runs=num_runs,
        base_seed=42,
    )

    total_tasks = len(tasks)

    max_workers = max(1, (os.cpu_count() or 2) - 1)

    print(f"Número total de simulaciones: {total_tasks}")
    print(f"Núcleos usados: {max_workers}")
    print("Iniciando experimento b / delta_pi...\n")

    results = []

    raw_path = data_dir / "b_delta_pi_stress_raw.csv"
    summary_path = data_dir / "b_delta_pi_stress_summary.csv"

    completed = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_simulation, task) for task in tasks]

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1

            if completed % 25 == 0 or completed == total_tasks:
                elapsed = time.time() - start_time
                print(
                    f"Progreso: {completed}/{total_tasks} "
                    f"| Tiempo: {elapsed / 60:.2f} min"
                )

                raw_df_partial = pd.DataFrame(results)
                raw_df_partial.to_csv(raw_path, index=False)

    raw_df = pd.DataFrame(results)
    summary_df = summarize_results(raw_df)

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    total_time = time.time() - start_time

    print("\nExperimento terminado.")
    print(f"Tiempo total: {total_time / 60:.2f} min")
    print(f"Resultados completos guardados en: {raw_path}")
    print(f"Resumen guardado en: {summary_path}")

    print("\nResumen:")
    print(summary_df)


if __name__ == "__main__":
    main()