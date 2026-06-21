from pathlib import Path
import time
import pandas as pd

from src.config import ModelConfig
from src.model import MultilevelCooperationModel
from src.metrics import model_metrics_to_dataframe
from src.plots import (
    plot_all_communities_cooperation,
    plot_intercommunity_network,
)


def main():
    start_time = time.time()

    # Carpetas de salida
    data_dir = Path("results/data/large_simulation")
    figures_dir = Path("results/figures/large_simulation")

    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Configuración grande, pero razonable
    config = ModelConfig(
        # Tamaño del sistema
        num_communities=30,
        min_community_size=150,
        max_community_size=300,

        # Dinámica interna
        Tin=500,
        b=2.0,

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

        # Errores
        epsilon_execution=0.01,
        epsilon_perception=0.02,

        # Nivel intercomunitario
        beta_x=0.7,
        beta_pi=0.3,
        intercommunity_base_prob=0.15,
        b_community=1.5,

        # Semilla
        seed=42,
    )

    print("Iniciando simulación grande...")
    print(f"Número de comunidades: {config.num_communities}")
    print(f"Tamaño mínimo de comunidad: {config.min_community_size}")
    print(f"Tamaño máximo de comunidad: {config.max_community_size}")
    print(f"Rondas internas: {config.Tin}")
    print(f"b interno: {config.b}")
    print(f"Adaptación social: {config.social_adaptation_rate}")
    print(f"Error de percepción: {config.epsilon_perception}")
    print(f"Error de ejecución: {config.epsilon_execution}")

    # Crear modelo
    model = MultilevelCooperationModel(config)

    initial_summary_df = model.community_summaries()
    initial_path = data_dir / "large_initial_community_summary.csv"
    initial_summary_df.to_csv(initial_path, index=False)

    print("\nResumen inicial:")
    print(initial_summary_df.describe())

    # Ejecutar dinámica interna
    print("\nEjecutando dinámica interna...")
    model.run_internal_dynamics()

    final_summary_df = model.community_summaries()
    final_path = data_dir / "large_final_community_summary.csv"
    final_summary_df.to_csv(final_path, index=False)

    print("\nResumen final:")
    print(final_summary_df.describe())

    # Guardar dinámica interna completa
    print("\nGuardando dinámica interna...")
    metrics_df = model_metrics_to_dataframe(model)

    internal_dynamics_path = data_dir / "large_internal_dynamics.csv"
    metrics_df.to_csv(internal_dynamics_path, index=False)

    # Crear resumen temporal agregado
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

    temporal_summary_path = data_dir / "large_temporal_summary.csv"
    temporal_summary_df.to_csv(temporal_summary_path, index=False)

    # Figura de cooperación interna por comunidad
    print("\nGenerando figura interna...")
    internal_figure_path = figures_dir / "large_internal_cooperation.png"

    plot_all_communities_cooperation(
        metrics_df,
        save_path=str(internal_figure_path),
    )

    # Nivel intercomunitario
    print("\nEjecutando nivel intercomunitario...")
    model.build_intercommunity_network()

    external_df, edge_df = model.run_intercommunity_interactions()

    external_path = data_dir / "large_external_communities.csv"
    edges_path = data_dir / "large_external_edges.csv"

    external_df.to_csv(external_path, index=False)
    edge_df.to_csv(edges_path, index=False)

    # Figura de red intercomunitaria
    intercommunity_figure_path = figures_dir / "large_intercommunity_network.png"

    plot_intercommunity_network(
        model.intercommunity_graph,
        external_df=external_df,
        save_path=str(intercommunity_figure_path),
    )

    # Resumen global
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
    }])

    global_summary_path = data_dir / "large_global_summary.csv"
    global_summary_df.to_csv(global_summary_path, index=False)

    total_time = time.time() - start_time

    print("\nSimulación grande terminada.")
    print(f"Tiempo total: {total_time / 60:.2f} minutos")

    print("\nArchivos guardados:")
    print(f"- {initial_path}")
    print(f"- {final_path}")
    print(f"- {internal_dynamics_path}")
    print(f"- {temporal_summary_path}")
    print(f"- {external_path}")
    print(f"- {edges_path}")
    print(f"- {global_summary_path}")
    print(f"- {internal_figure_path}")
    print(f"- {intercommunity_figure_path}")

    print("\nResumen global:")
    print(global_summary_df)


if __name__ == "__main__":
    main()