from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt

from src.config import ModelConfig
from src.model import MultilevelCooperationModel
from src.metrics import model_metrics_to_dataframe
from src.plots import plot_intercommunity_network


def plot_mean_cooperation_with_band(temporal_summary_df, save_path: str | None = None):
    """
    Grafica la cooperación media con banda de desviación típica.
    """
    rounds = temporal_summary_df["round"]
    mean_coop = temporal_summary_df["mean_cooperation"]
    std_coop = temporal_summary_df["std_cooperation"]

    lower = mean_coop - std_coop
    upper = mean_coop + std_coop

    plt.figure(figsize=(10, 5))
    plt.plot(rounds, mean_coop, linewidth=2, label="Cooperación media")
    plt.fill_between(rounds, lower, upper, alpha=0.25, label="±1 desviación típica")

    plt.xlabel("Ronda")
    plt.ylabel("Proporción de cooperadores")
    plt.title("Evolución media de la cooperación - simulación de estrés")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_final_cooperation_distribution(final_summary_df, save_path: str | None = None):
    """
    Histograma de cooperación final por comunidad.
    """
    plt.figure(figsize=(8, 5))
    plt.hist(final_summary_df["cooperation_rate"], bins=10, edgecolor="black")

    plt.xlabel("Cooperación final por comunidad")
    plt.ylabel("Número de comunidades")
    plt.title("Distribución de la cooperación final - simulación de estrés")
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def main():
    start_time = time.time()

    data_dir = Path("results/data/stress_simulation")
    figures_dir = Path("results/figures/stress_simulation")

    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    config = ModelConfig(
        # Tamaño del sistema
        num_communities=30,
        min_community_size=150,
        max_community_size=300,

        # Dinámica interna más exigente
        Tin=1500,
        b=5.0,

        # Estado inicial
        xmin=0.4,
        xmax=0.5,

        # Red small-world interna
        small_world_k=6,
        small_world_p=0.1,

        # Adaptación social
        social_adaptation_rate=0.20,

        # Revisión evolutiva
        delta_D=0.05,
        delta_pi=0.02,
        lambda_fermi=1.0,

        # Errores más altos
        epsilon_execution=0.05,
        epsilon_perception=0.20,

        # Nivel intercomunitario
        beta_x=0.7,
        beta_pi=0.3,
        intercommunity_base_prob=0.15,
        b_community=2.0,

        # Semilla
        seed=42,
    )

    print("Iniciando simulación de estrés...")
    print(f"Número de comunidades: {config.num_communities}")
    print(f"Tamaño mínimo de comunidad: {config.min_community_size}")
    print(f"Tamaño máximo de comunidad: {config.max_community_size}")
    print(f"Rondas internas: {config.Tin}")
    print(f"b interno: {config.b}")
    print(f"Adaptación social: {config.social_adaptation_rate}")
    print(f"Error de percepción: {config.epsilon_perception}")
    print(f"Error de ejecución: {config.epsilon_execution}")

    model = MultilevelCooperationModel(config)

    initial_summary_df = model.community_summaries()
    initial_path = data_dir / "stress_initial_community_summary.csv"
    initial_summary_df.to_csv(initial_path, index=False)

    print("\nResumen inicial:")
    print(initial_summary_df.describe())

    print("\nEjecutando dinámica interna...")
    model.run_internal_dynamics()

    final_summary_df = model.community_summaries()
    final_path = data_dir / "stress_final_community_summary.csv"
    final_summary_df.to_csv(final_path, index=False)

    print("\nResumen final:")
    print(final_summary_df.describe())

    print("\nGuardando dinámica interna...")
    metrics_df = model_metrics_to_dataframe(model)

    internal_dynamics_path = data_dir / "stress_internal_dynamics.csv"
    metrics_df.to_csv(internal_dynamics_path, index=False)

    temporal_summary_df = (
        metrics_df
        .groupby("round")
        .agg(
            mean_cooperation=("cooperation_rate", "mean"),
            std_cooperation=("cooperation_rate", "std"),
            min_cooperation=("cooperation_rate", "min"),
            max_cooperation=("cooperation_rate", "max"),
            mean_payoff=("mean_payoff", "mean"),
            std_payoff=("mean_payoff", "std"),
        )
        .reset_index()
    )

    temporal_summary_path = data_dir / "stress_temporal_summary.csv"
    temporal_summary_df.to_csv(temporal_summary_path, index=False)

    print("\nGenerando figuras internas...")

    mean_band_path = figures_dir / "stress_mean_cooperation_band.png"
    plot_mean_cooperation_with_band(
        temporal_summary_df,
        save_path=str(mean_band_path),
    )

    distribution_path = figures_dir / "stress_final_cooperation_distribution.png"
    plot_final_cooperation_distribution(
        final_summary_df,
        save_path=str(distribution_path),
    )

    print("\nEjecutando nivel intercomunitario...")
    model.build_intercommunity_network()

    external_df, edge_df = model.run_intercommunity_interactions()

    external_path = data_dir / "stress_external_communities.csv"
    edges_path = data_dir / "stress_external_edges.csv"

    external_df.to_csv(external_path, index=False)
    edge_df.to_csv(edges_path, index=False)

    intercommunity_figure_path = figures_dir / "stress_intercommunity_network.png"

    plot_intercommunity_network(
        model.intercommunity_graph,
        external_df=external_df,
        save_path=str(intercommunity_figure_path),
    )

    expected_global = model.expected_global_cooperation()
    observed_global = model.observed_global_cooperation(external_df)

    global_summary_df = pd.DataFrame([{
        "num_communities": config.num_communities,
        "min_community_size": config.min_community_size,
        "max_community_size": config.max_community_size,
        "total_individuals": sum(c.size for c in model.communities),
        "Tin": config.Tin,
        "b": config.b,
        "social_adaptation_rate": config.social_adaptation_rate,
        "epsilon_perception": config.epsilon_perception,
        "epsilon_execution": config.epsilon_execution,
        "intercommunity_edges": model.intercommunity_graph.number_of_edges(),
        "expected_global_cooperation": expected_global,
        "observed_global_cooperation": observed_global,
        "initial_mean_cooperation": initial_summary_df["cooperation_rate"].mean(),
        "final_mean_cooperation": final_summary_df["cooperation_rate"].mean(),
        "initial_mean_payoff": initial_summary_df["mean_payoff"].mean(),
        "final_mean_payoff": final_summary_df["mean_payoff"].mean(),
        "final_min_cooperation": final_summary_df["cooperation_rate"].min(),
        "final_max_cooperation": final_summary_df["cooperation_rate"].max(),
        "mean_cooperation_over_time": temporal_summary_df["mean_cooperation"].mean(),
        "min_mean_cooperation_over_time": temporal_summary_df["mean_cooperation"].min(),
        "max_mean_cooperation_over_time": temporal_summary_df["mean_cooperation"].max(),
    }])

    global_summary_path = data_dir / "stress_global_summary.csv"
    global_summary_df.to_csv(global_summary_path, index=False)

    total_time = time.time() - start_time

    print("\nSimulación de estrés terminada.")
    print(f"Tiempo total: {total_time / 60:.2f} minutos")

    print("\nArchivos guardados:")
    print(f"- {initial_path}")
    print(f"- {final_path}")
    print(f"- {internal_dynamics_path}")
    print(f"- {temporal_summary_path}")
    print(f"- {external_path}")
    print(f"- {edges_path}")
    print(f"- {global_summary_path}")
    print(f"- {mean_band_path}")
    print(f"- {distribution_path}")
    print(f"- {intercommunity_figure_path}")

    print("\nResumen global:")
    print(global_summary_df)


if __name__ == "__main__":
    main()