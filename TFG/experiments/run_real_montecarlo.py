"""
Simulación Monte Carlo "de producción" del modelo multinivel de cooperación.

Diseñada para dejarse corriendo horas. Hace dos cosas:

  MODE = "baseline"   -> Monte Carlo del régimen base. Muchas réplicas
                         independientes del sistema completo (nivel interno
                         + nivel intercomunitario). Produce trayectorias
                         medias con bandas, distribución final por comunidad
                         y resumen global. Es la corrida de REFERENCIA.

  MODE = "sweep"      -> Barrido (b x delta_pi) con réplicas por celda.
                         Responde directamente a la pregunta científica
                         central del TFG: cuánto importa b según el peso
                         del payoff en la revisión. Solo guarda finales.

Convenciones respetadas respecto a tu código:
  - No se toca nada de src/. Se usa ModelConfig / MultilevelCooperationModel tal cual.
  - Se ejecuta desde la raíz del proyecto TFG:  python -m experiments.run_real_montecarlo

Mejoras metodológicas frente al MC anterior:
  - Semillas con STRIDE: cada réplica reserva un bloque de semillas
    (base + run_id*STRIDE), de modo que las comunidades de réplicas
    distintas nunca comparten semilla. Réplicas verdaderamente independientes.
  - Paralelización entre réplicas (independientes): N_JOBS núcleos.
  - Reanudación: si el CSV crudo ya existe, salta lo ya calculado.
  - Guardado parcial periódico (seguro ante cortes en corridas largas).
"""

from pathlib import Path
import time
import os
import sys
import argparse
from dataclasses import asdict

# En Windows la consola suele ser cp1252 y revienta con caracteres no-latinos
# (p. ej. símbolos matemáticos). Forzamos UTF-8 en la salida para evitarlo.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")  # headless: no intenta abrir ventanas en corridas largas

import numpy as np
import pandas as pd

from src.config import ModelConfig
from src.community import Community
from src.model import MultilevelCooperationModel
from src.metrics import model_metrics_to_dataframe
from src.plots import plot_montecarlo_cooperation, plot_montecarlo_payoff


# Bloque de semillas reservado a cada réplica. M debe ser << STRIDE.
SEED_STRIDE = 100_000


# ----------------------------------------------------------------------
# Versión "lean": recorta self.history a las últimas L+1 rondas.
# El modelo solo lee history[-L:], así que el resultado es IDÉNTICO.
# A gran escala (N grande, Tin grande) esto evita un consumo de RAM
# enorme e innecesario (~6 MB/comunidad -> ~0.03 MB/comunidad).
# metrics_history (los agregados por ronda) se conserva intacto.
# ----------------------------------------------------------------------
class LeanCommunity(Community):
    def step(self):
        super().step()
        keep = self.config.memory_length + 1
        if len(self.history) > keep:
            self.history = self.history[-keep:]


class LeanMultilevelModel(MultilevelCooperationModel):
    def _create_communities(self):
        communities = []
        for m in range(self.config.num_communities):
            size = self.rng.integers(
                self.config.min_community_size,
                self.config.max_community_size + 1,
            )
            communities.append(
                LeanCommunity(community_id=m, size=int(size),
                              config=self.config, seed=self.config.seed + m)
            )
        return communities


# ======================================================================
# ACOPLAMIENTO MULTINIVEL (mecanismo C1 — realimentación ambiental)
# ----------------------------------------------------------------------
# CAMBIO RESPECTO AL MODELO DEL PDF (anotar en la memoria):
#   El modelo del PDF no tiene retroalimentación: el nivel intercomunitario
#   es un espejo pasivo del interno. Aquí el resultado colectivo SÍ vuelve
#   a las comunidades, pero NO como si la comunidad fuese un agente que
#   decide. El vecindario intercomunitario fija un ENTORNO que reajusta la
#   tentación efectiva del dilema interno de la época siguiente:
#
#       b_m(e+1) = b * [ 1 + rho * (1 - 2 * G_m) ]      (con suelo en 1.0)
#
#   donde G_m = fracción de comunidades vecinas que cooperaron externamente.
#   - Vecindario cooperador (G_m alto)  -> b_m baja  -> cooperar cuesta menos.
#   - Vecindario desertor   (G_m bajo)  -> b_m sube  -> dilema más duro.
#   - rho = 0 recupera EXACTAMENTE el modelo del PDF (control).
#
#   Los individuos siguen jugando su juego de siempre; solo cambia el
#   parámetro de su entorno. El tamaño entra porque decide la conectividad
#   en la meta-red y, por tanto, con qué vecindario te toca.
# ======================================================================
class FeedbackCommunity(LeanCommunity):
    def __init__(self, *args, **kwargs):
        # se fija ANTES de super().__init__ porque __init__ ya calcula payoffs
        cfg = kwargs.get("config") or args[2]
        seed = kwargs.get("seed") if kwargs.get("seed") is not None else args[3]
        # b_base = tentación interna PROPIA de esta comunidad.
        #   - homogéneo: todas comparten cfg.b
        #   - heterogéneo: si cfg tiene het_b_lo/het_b_hi, se sortea por comunidad
        lo = getattr(cfg, "het_b_lo", None)
        hi = getattr(cfg, "het_b_hi", None)
        if lo is not None and hi is not None and hi > lo:
            self.b_base = float(np.random.default_rng((seed or 0) + 7919).uniform(lo, hi))
        else:
            self.b_base = float(cfg.b)
        self.b_eff = self.b_base   # tentación efectiva (modulada por el entorno)
        super().__init__(*args, **kwargs)

    def _payoff_pair(self, s_i: int, s_j: int) -> float:
        # idéntico al original salvo que la tentación es b_eff (no config.b)
        if s_i == 1 and s_j == 1:
            return 1.0
        if s_i == 1 and s_j == 0:
            return 0.0
        if s_i == 0 and s_j == 1:
            return self.b_eff
        return 0.0


class EpochFeedbackModel(LeanMultilevelModel):
    def _create_communities(self):
        communities = []
        for m in range(self.config.num_communities):
            size = self.rng.integers(
                self.config.min_community_size,
                self.config.max_community_size + 1,
            )
            communities.append(
                FeedbackCommunity(community_id=m, size=int(size),
                                  config=self.config, seed=self.config.seed + m)
            )
        return communities

    def run_with_feedback(self, num_epochs, rounds_per_epoch, rho_coupling):
        """
        Ejecuta el modelo por épocas con realimentación ambiental C1.
        La meta-red se construye una vez. Tras cada época, el entorno
        intercomunitario reajusta b_eff de cada comunidad.
        """
        self.build_intercommunity_network()
        # rng dedicado al muestreo intermedio: NO toca model.rng, de modo que
        # con rho=0 la lectura final coincide bit a bit con el modelo base.
        fb_rng = np.random.default_rng(self.config.seed + 999983)

        for e in range(num_epochs):
            for c in self.communities:
                c.run(rounds_per_epoch)

            if rho_coupling != 0.0:
                probs = self.compute_external_cooperation_probabilities()
                ids = probs["community_id"].to_numpy().astype(int)
                p = probs["external_cooperation_probability"].to_numpy()
                actions = (fb_rng.random(len(p)) < p).astype(int)
                action_by_id = dict(zip(ids, actions))
                for c in self.communities:
                    nbrs = list(self.intercommunity_graph.neighbors(c.community_id))
                    g = float(np.mean([action_by_id[k] for k in nbrs])) if nbrs else 0.5
                    # modula sobre la tentación PROPIA de cada comunidad (b_base)
                    b_new = c.b_base * (1.0 + rho_coupling * (1.0 - 2.0 * g))
                    c.b_eff = max(1.0, float(b_new))   # suelo: sigue siendo dilema

        external_df, edge_df = self.run_intercommunity_interactions()
        return external_df, edge_df


# ======================================================================
# ACOPLAMIENTO POR CANAL SOCIAL (variante motivada por la eliminación)
# ----------------------------------------------------------------------
# CAMBIO RESPECTO A C1 (anotar en la memoria):
#   C1 metía el clima intercomunitario por la TENTACIÓN (b_eff). Demostramos
#   que ese canal es débil (la cooperación apenas responde a b a delta_pi bajo).
#   Aquí el clima G_m entra por el CANAL SOCIAL: sustituye parcialmente al
#   término de entorno E_i de la propensión social del individuo,
#
#       E_eff_i = (1 - rho_s) * E_i + rho_s * G_m,
#
#   y por tanto su influencia en la conducta escala con alpha_E * eta_s (eta_s
#   es la ganancia). rho_s = 0 recupera EXACTAMENTE el modelo base.
# ======================================================================
class SocialFeedbackCommunity(LeanCommunity):
    def __init__(self, *args, **kwargs):
        self.climate = 0.5        # clima intercomunitario percibido (neutro al inicio)
        self.rho_social = 0.0     # peso del clima en el término de entorno
        super().__init__(*args, **kwargs)

    def compute_social_propensity(self):
        I, D, R, E = self.compute_social_components()
        if self.rho_social > 0.0:
            E_eff = (1.0 - self.rho_social) * E + self.rho_social * self.climate
        else:
            E_eff = E
        p_social = (self.config.alpha_I * I + self.config.alpha_D * D
                    + self.config.alpha_R * R + self.config.alpha_E * E_eff)
        return np.clip(p_social, 0.0, 1.0), I, D, R, E


class SocialFeedbackModel(LeanMultilevelModel):
    def _create_communities(self):
        communities = []
        for m in range(self.config.num_communities):
            size = self.rng.integers(self.config.min_community_size,
                                     self.config.max_community_size + 1)
            communities.append(
                SocialFeedbackCommunity(community_id=m, size=int(size),
                                        config=self.config, seed=self.config.seed + m))
        return communities

    def run_with_social_feedback(self, num_epochs, rounds_per_epoch, rho_social):
        self.build_intercommunity_network()
        for c in self.communities:
            c.rho_social = rho_social
            c.climate = 0.5
        fb_rng = np.random.default_rng(self.config.seed + 999983)

        for e in range(num_epochs):
            for c in self.communities:
                c.run(rounds_per_epoch)
            if rho_social != 0.0:
                probs = self.compute_external_cooperation_probabilities()
                ids = probs["community_id"].to_numpy().astype(int)
                p = probs["external_cooperation_probability"].to_numpy()
                actions = (fb_rng.random(len(p)) < p).astype(int)
                action_by_id = dict(zip(ids, actions))
                for c in self.communities:
                    nbrs = list(self.intercommunity_graph.neighbors(c.community_id))
                    g = float(np.mean([action_by_id[k] for k in nbrs])) if nbrs else 0.5
                    c.climate = g   # el clima entra por el canal social (E_eff)

        external_df, edge_df = self.run_intercommunity_interactions()
        return external_df, edge_df
def run_single_replica(task):
    """
    task = (run_id, config_kwargs, base_seed, collect_temporal, lean,
            feedback, num_epochs, rounds_per_epoch, rho,
            het_b_lo, het_b_hi, channel)

    Devuelve un dict con "final", "temporal" (o None) y "per_community".
    """
    (run_id, config_kwargs, base_seed, collect_temporal, lean,
     feedback, num_epochs, rounds_per_epoch, rho,
     het_b_lo, het_b_hi, channel) = task

    seed = base_seed + run_id * SEED_STRIDE
    config = ModelConfig(**config_kwargs, seed=seed)
    # heterogeneidad entre comunidades: cada una sorteará su b_base de [lo, hi]
    if het_b_lo is not None and het_b_hi is not None:
        config.het_b_lo = het_b_lo
        config.het_b_hi = het_b_hi

    if feedback and channel == "social":
        model = SocialFeedbackModel(config)
        external_df, edge_df = model.run_with_social_feedback(num_epochs, rounds_per_epoch, rho)
    elif feedback:
        model = EpochFeedbackModel(config)
        external_df, edge_df = model.run_with_feedback(num_epochs, rounds_per_epoch, rho)
    else:
        ModelClass = LeanMultilevelModel if lean else MultilevelCooperationModel
        model = ModelClass(config)
        model.run_internal_dynamics()
        model.build_intercommunity_network()
        external_df, edge_df = model.run_intercommunity_interactions()

    # --- resumen final por comunidad ---
    final_summary = model.community_summaries()
    final_summary["run_id"] = run_id

    final_mean_coop = float(final_summary["cooperation_rate"].mean())
    final_std_coop_between = float(final_summary["cooperation_rate"].std())
    final_mean_payoff = float(final_summary["mean_payoff"].mean())

    expected_global = model.expected_global_cooperation()
    observed_global = model.observed_global_cooperation(external_df)

    final_row = {
        "run_id": run_id,
        "seed": seed,
        "final_mean_cooperation": final_mean_coop,
        "final_std_cooperation_between_communities": final_std_coop_between,
        "final_mean_payoff": final_mean_payoff,
        "expected_global_cooperation": expected_global,
        "observed_global_cooperation": observed_global,
        "num_intercommunity_edges": model.intercommunity_graph.number_of_edges(),
    }

    # --- métricas estructurales (con C1 dejan de ser triviales) ---
    G = model.intercommunity_graph
    deg = {n: d for n, d in G.degree()}
    final_summary["degree"] = final_summary["community_id"].map(deg).fillna(0)
    final_row["corr_size_cooperation"] = float(
        final_summary["size"].corr(final_summary["cooperation_rate"]))
    final_row["corr_degree_cooperation"] = float(
        final_summary["degree"].corr(final_summary["cooperation_rate"]))
    if edge_df is not None and len(edge_df) > 0:
        final_row["intercommunity_mutual_coop_rate"] = float(
            ((edge_df["action_i"] == 1) & (edge_df["action_j"] == 1)).mean())
        final_row["mean_external_payoff"] = float(external_df["external_payoff"].mean())
    if feedback:
        if hasattr(model.communities[0], "b_eff"):   # solo canal b
            b_eff_vals = np.array([c.b_eff for c in model.communities])
            final_row["mean_b_eff"] = float(b_eff_vals.mean())
            final_row["std_b_eff"] = float(b_eff_vals.std())
        # PRUEBA DIRECTA DEL ACOPLAMIENTO: ¿la cooperación de cada comunidad
        # sigue a la de sus vecinas? corr(G_m, x_m) sobre todas las comunidades.
        coop_by_id = dict(zip(final_summary["community_id"], final_summary["cooperation_rate"]))
        act_by_id = dict(zip(external_df["community_id"].astype(int),
                             external_df["external_action"].astype(int)))
        Gm, xm = [], []
        for cid in final_summary["community_id"]:
            nbrs = list(G.neighbors(cid))
            if nbrs:
                Gm.append(np.mean([act_by_id.get(k, 0) for k in nbrs]))
                xm.append(coop_by_id[cid])
        if len(Gm) > 2 and np.std(Gm) > 0:
            final_row["corr_climate_cooperation"] = float(np.corrcoef(Gm, xm)[0, 1])
        else:
            final_row["corr_climate_cooperation"] = np.nan
        final_row["std_climate"] = float(np.std(Gm)) if len(Gm) > 1 else np.nan
        final_row["avg_degree"] = float(
            2 * G.number_of_edges() / max(1, len(model.communities)))
        if hasattr(model.communities[0], "b_base"):
            b_base_vals = np.array([c.b_base for c in model.communities])
            final_row["std_b_base"] = float(b_base_vals.std())
        final_row["channel"] = channel

    # parámetros barridos a la fila
    for k, v in config_kwargs.items():
        if k in ("b", "delta_pi", "delta_D", "social_adaptation_rate", "Tin",
                 "epsilon_perception", "epsilon_execution"):
            final_row[k] = v
    if feedback:
        final_row["rho"] = rho
        final_row["num_epochs"] = num_epochs
        final_row["rounds_per_epoch"] = rounds_per_epoch
        if het_b_lo is not None:
            final_row["het_b_lo"] = het_b_lo
            final_row["het_b_hi"] = het_b_hi
            final_row["spread"] = round((het_b_hi - het_b_lo) / 2.0, 3)

    # --- trayectoria temporal media entre comunidades de esta réplica ---
    temporal = None
    if collect_temporal:
        metrics_df = model_metrics_to_dataframe(model)
        temporal = (
            metrics_df.groupby("round")
            .agg(mean_cooperation=("cooperation_rate", "mean"),
                 mean_payoff=("mean_payoff", "mean"))
            .reset_index()
        )
        temporal["run_id"] = run_id

    per_community = final_summary[
        ["run_id", "community_id", "size", "cooperation_rate", "mean_payoff"]
    ].copy()

    return {"final": final_row, "temporal": temporal, "per_community": per_community}


# ----------------------------------------------------------------------
# Orquestación de réplicas (con paralelismo, reanudación y guardado parcial)
# ----------------------------------------------------------------------
def run_replicas(config_kwargs, num_runs, base_seed, n_jobs,
                 collect_temporal, raw_path, key_cols, fixed_keys, lean,
                 feedback=False, num_epochs=None, rounds_per_epoch=None, rho=None,
                 shard=None, het_b_lo=None, het_b_hi=None, channel="b"):
    """
    Ejecuta num_runs réplicas. Reanuda desde raw_path si existe.
    key_cols: columnas que identifican una réplica ya hecha (p.ej. ["run_id"]
              en baseline; ["b","delta_pi","run_id"] en sweep).
    fixed_keys: dict con los valores de las claves de celda (sweep), {} en baseline.
    """
    existing_keys = set()
    if raw_path.exists():
        prev = pd.read_csv(raw_path)
        if not prev.empty and set(key_cols).issubset(prev.columns):
            existing_keys = set(map(tuple, prev[key_cols].values.tolist()))
        print(f"  reanudando: {len(existing_keys)} réplicas ya presentes")

    tasks = []
    for run_id in range(num_runs):
        if shard is not None and (run_id % shard[1]) != shard[0]:
            continue
        key = tuple(fixed_keys.get(c, run_id if c == "run_id" else config_kwargs.get(c))
                    for c in key_cols)
        if key in existing_keys:
            continue
        tasks.append((run_id, config_kwargs, base_seed, collect_temporal, lean,
                      feedback, num_epochs, rounds_per_epoch, rho,
                      het_b_lo, het_b_hi, channel))

    if not tasks:
        return [], [], []

    finals, temporals, per_comms = [], [], []
    done = 0
    t0 = time.time()

    def _consume(res):
        nonlocal done
        row = dict(res["final"], **fixed_keys)
        finals.append(row)
        if res["temporal"] is not None:
            t = res["temporal"].copy()
            for k, v in fixed_keys.items():
                t[k] = v
            temporals.append(t)
        pc = res["per_community"].copy()
        for k, v in fixed_keys.items():
            pc[k] = v
        per_comms.append(pc)
        done += 1
        if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (len(tasks) - done) / rate if rate > 0 else float("inf")
            print(f"    {done}/{len(tasks)} réplicas  |  "
                  f"{elapsed/60:5.1f} min transcurridos  |  ETA {eta/60:5.1f} min")

    if n_jobs == 1:
        for task in tasks:
            _consume(run_single_replica(task))
    else:
        import multiprocessing as mp
        with mp.Pool(processes=n_jobs) as pool:
            for res in pool.imap_unordered(run_single_replica, tasks):
                _consume(res)

    return finals, temporals, per_comms


# ----------------------------------------------------------------------
# MODO BASELINE: corrida de referencia
# ----------------------------------------------------------------------
def run_baseline_mc(config_kwargs, num_runs, base_seed, n_jobs, out_root, lean):
    data_dir = out_root / "data" / "real_baseline_mc"
    fig_dir = out_root / "figures" / "real_baseline_mc"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_path = data_dir / "baseline_mc_raw.csv"

    print(f"\n[BASELINE] {num_runs} réplicas | n_jobs={n_jobs}")
    finals, temporals, per_comms = run_replicas(
        config_kwargs, num_runs, base_seed, n_jobs,
        collect_temporal=True, raw_path=raw_path,
        key_cols=["run_id"], fixed_keys={}, lean=lean,
    )

    # combinar con lo previo (reanudación) y guardar crudo
    new_final = pd.DataFrame(finals)
    if raw_path.exists():
        new_final = pd.concat([pd.read_csv(raw_path), new_final], ignore_index=True)
        new_final = new_final.drop_duplicates(subset=["run_id"], keep="last")
    new_final.to_csv(raw_path, index=False)

    # resumen escalar entre réplicas
    summary = pd.DataFrame([{
        "num_runs": len(new_final),
        "mean_final_cooperation": new_final["final_mean_cooperation"].mean(),
        "std_final_cooperation": new_final["final_mean_cooperation"].std(),
        "ci95_halfwidth": 1.96 * new_final["final_mean_cooperation"].std()
                          / np.sqrt(max(1, len(new_final))),
        "mean_expected_global": new_final["expected_global_cooperation"].mean(),
        "mean_observed_global": new_final["observed_global_cooperation"].mean(),
        "mean_final_payoff": new_final["final_mean_payoff"].mean(),
    }])
    summary.to_csv(data_dir / "baseline_mc_summary.csv", index=False)

    # banda temporal entre réplicas (solo lo recién calculado en esta sesión)
    if temporals:
        temporal_all = pd.concat(temporals, ignore_index=True)
        temporal_all.to_csv(data_dir / "baseline_mc_temporal_raw.csv", index=False)
        band = (
            temporal_all.groupby("round")
            .agg(mean_cooperation=("mean_cooperation", "mean"),
                 std_cooperation=("mean_cooperation", "std"),
                 mean_payoff=("mean_payoff", "mean"),
                 std_payoff=("mean_payoff", "std"))
            .reset_index()
        )
        band.to_csv(data_dir / "baseline_mc_temporal_band.csv", index=False)
        plot_montecarlo_cooperation(band, save_path=str(fig_dir / "baseline_mc_cooperation_band.png"))
        plot_montecarlo_payoff(band, save_path=str(fig_dir / "baseline_mc_payoff_band.png"))

    if per_comms:
        pd.concat(per_comms, ignore_index=True).to_csv(
            data_dir / "baseline_mc_final_per_community.csv", index=False)

    print("\n[BASELINE] hecho.")
    print(summary.to_string(index=False))
    print(f"  datos:   {data_dir}")
    print(f"  figuras: {fig_dir}")


# ----------------------------------------------------------------------
# MODO SWEEP: barrido b x delta_pi
# ----------------------------------------------------------------------
def run_sweep_mc(base_kwargs, b_values, delta_pi_values, num_runs,
                 base_seed, n_jobs, out_root, lean):
    data_dir = out_root / "data" / "real_sweep_b_delta_pi"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "sweep_b_delta_pi_raw.csv"

    print(f"\n[SWEEP] {len(b_values)}x{len(delta_pi_values)} celdas x {num_runs} réplicas "
          f"| n_jobs={n_jobs}")

    all_finals = []
    for b in b_values:
        for dpi in delta_pi_values:
            print(f"\n  celda b={b}, delta_pi={dpi}")
            cell_kwargs = dict(base_kwargs, b=b, delta_pi=dpi)
            finals, _, _ = run_replicas(
                cell_kwargs, num_runs, base_seed, n_jobs,
                collect_temporal=False, raw_path=raw_path,
                key_cols=["b", "delta_pi", "run_id"],
                fixed_keys={"b": b, "delta_pi": dpi}, lean=lean,
            )
            all_finals.extend(finals)

            # guardado parcial tras cada celda (seguridad en corridas largas)
            partial = pd.DataFrame(all_finals)
            if raw_path.exists():
                partial = pd.concat([pd.read_csv(raw_path), partial], ignore_index=True)
                partial = partial.drop_duplicates(subset=["b", "delta_pi", "run_id"], keep="last")
            partial.to_csv(raw_path, index=False)

    raw = pd.read_csv(raw_path)
    summary = (
        raw.groupby(["b", "delta_pi"])
        .agg(mean_final_cooperation=("final_mean_cooperation", "mean"),
             std_final_cooperation=("final_mean_cooperation", "std"),
             n=("final_mean_cooperation", "size"))
        .reset_index()
    )
    summary["ci95_halfwidth"] = 1.96 * summary["std_final_cooperation"] / np.sqrt(summary["n"])
    summary.to_csv(data_dir / "sweep_b_delta_pi_summary.csv", index=False)

    print("\n[SWEEP] hecho. Resumen (cooperación final media por celda):")
    pivot = summary.pivot(index="delta_pi", columns="b", values="mean_final_cooperation")
    print(pivot.round(3).to_string())

    # heatmap listo para el TFG
    fig_dir = out_root / "figures" / "real_sweep_b_delta_pi"
    fig_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    data = pivot.values
    im = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis",
                   vmin=0, vmax=max(0.6, np.nanmax(data)))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel("b (tentación a desertar)")
    ax.set_ylabel(r"$\delta_\pi$ (peso del payoff en la revisión)")
    ax.set_title("Cooperación final media")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="white" if data[i, j] < 0.35 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="proporción de cooperadores")
    fig.tight_layout()
    fig.savefig(fig_dir / "sweep_b_delta_pi_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"  datos:   {data_dir}")
    print(f"  figura:  {fig_dir / 'sweep_b_delta_pi_heatmap.png'}")


# ----------------------------------------------------------------------
def _heatmap(pivot, xlabel, ylabel, title, path, vmax=0.6):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    data = pivot.values
    finite_max = np.nanmax(data) if np.isfinite(data).any() else vmax
    im = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis",
                   vmin=0, vmax=max(vmax, finite_max))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:g}" for r in pivot.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="white" if data[i, j] < 0.5 * (vmax) else "black", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# MODO FEEDBACK: barrido rho (acoplamiento multinivel C1) x b
# ----------------------------------------------------------------------
def _finalize_feedback(raw, data_dir, fig_dir):
    """Calcula resumen + heatmaps a partir del raw combinado."""
    agg = {
        "internal_cooperation": ("final_mean_cooperation", "mean"),
        "internal_cooperation_std": ("final_mean_cooperation", "std"),
        "expected_global": ("expected_global_cooperation", "mean"),
        "corr_degree_coop": ("corr_degree_cooperation", "mean"),
        "corr_size_coop": ("corr_size_cooperation", "mean"),
        "mean_b_eff": ("mean_b_eff", "mean"),
        "n": ("final_mean_cooperation", "size"),
    }
    summary = raw.groupby(["b", "rho"]).agg(**agg).reset_index()
    summary["ci95_halfwidth"] = 1.96 * summary["internal_cooperation_std"] / np.sqrt(summary["n"])
    summary.to_csv(data_dir / "feedback_rho_b_summary.csv", index=False)

    print("\nCooperación interna media por celda (filas=rho, cols=b):")
    piv_coop = summary.pivot(index="rho", columns="b", values="internal_cooperation")
    print(piv_coop.round(3).to_string())
    print(f"\nréplicas por celda: {summary['n'].min()}–{summary['n'].max()}")

    _heatmap(piv_coop, "b (tentación interna)", r"$\rho$ (acoplamiento multinivel)",
             "Cooperación interna media", fig_dir / "feedback_internal_cooperation.png")
    _heatmap(summary.pivot(index="rho", columns="b", values="expected_global"),
             "b (tentación interna)", r"$\rho$ (acoplamiento multinivel)",
             "Cooperación global esperada", fig_dir / "feedback_global_cooperation.png")
    _heatmap(summary.pivot(index="rho", columns="b", values="corr_degree_coop"),
             "b (tentación interna)", r"$\rho$ (acoplamiento multinivel)",
             "Correlación grado-cooperación", fig_dir / "feedback_corr_degree.png", vmax=0.5)
    print(f"  datos:   {data_dir}")
    print(f"  figuras: {fig_dir}")


def merge_feedback(out_root):
    """Combina todos los CSV de shards en el raw principal y finaliza."""
    data_dir = out_root / "data" / "real_feedback_rho_b"
    fig_dir = out_root / "figures" / "real_feedback_rho_b"
    fig_dir.mkdir(parents=True, exist_ok=True)
    parts = list(data_dir.glob("feedback_rho_b_raw*.csv"))
    if not parts:
        print("No hay CSVs de shards que combinar en", data_dir)
        return
    raw = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    raw = raw.drop_duplicates(subset=["b", "rho", "run_id"], keep="last")
    raw.to_csv(data_dir / "feedback_rho_b_raw.csv", index=False)
    print(f"[MERGE] combinados {len(parts)} ficheros -> {len(raw)} réplicas totales")
    _finalize_feedback(raw, data_dir, fig_dir)


# ----------------------------------------------------------------------
# MODO FEEDBACK: barrido rho (acoplamiento multinivel C1) x b
# ----------------------------------------------------------------------
def run_feedback_sweep(base_kwargs, b_values, rho_values, num_runs,
                       base_seed, n_jobs, out_root, num_epochs, rounds_per_epoch,
                       shard=None):
    data_dir = out_root / "data" / "real_feedback_rho_b"
    fig_dir = out_root / "figures" / "real_feedback_rho_b"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    # cada shard escribe su propio CSV para no pisar a los demás
    if shard is not None:
        raw_path = data_dir / f"feedback_rho_b_raw_shard{shard[0]}of{shard[1]}.csv"
    else:
        raw_path = data_dir / "feedback_rho_b_raw.csv"

    tag = f" [shard {shard[0]}/{shard[1]}]" if shard else ""
    print(f"\n[FEEDBACK]{tag} {len(b_values)}x{len(rho_values)} celdas x {num_runs} réplicas | "
          f"epocas={num_epochs} x {rounds_per_epoch} rondas | n_jobs={n_jobs}")

    all_finals = []
    for b in b_values:
        for rho in rho_values:
            print(f"\n  celda b={b}, rho={rho}{tag}")
            cell_kwargs = dict(base_kwargs, b=b)
            finals, _, _ = run_replicas(
                cell_kwargs, num_runs, base_seed, n_jobs,
                collect_temporal=False, raw_path=raw_path,
                key_cols=["b", "rho", "run_id"],
                fixed_keys={"b": b, "rho": rho}, lean=True,
                feedback=True, num_epochs=num_epochs,
                rounds_per_epoch=rounds_per_epoch, rho=rho, shard=shard,
            )
            all_finals.extend(finals)
            partial = pd.DataFrame(all_finals)
            if raw_path.exists():
                partial = pd.concat([pd.read_csv(raw_path), partial], ignore_index=True)
                partial = partial.drop_duplicates(subset=["b", "rho", "run_id"], keep="last")
            partial.to_csv(raw_path, index=False)

    if shard is not None:
        print(f"\n[FEEDBACK] shard {shard[0]}/{shard[1]} terminado -> {raw_path.name}")
        print("Cuando acaben todos los shards, ejecuta:  --mode merge")
        return

    raw = pd.read_csv(raw_path)
    print("\n[FEEDBACK] hecho.")
    _finalize_feedback(raw, data_dir, fig_dir)


# ----------------------------------------------------------------------
# MODO HETERO: barrido heterogeneidad (Δ, ancho de b por comunidad) x rho
# ----------------------------------------------------------------------
def run_hetero_sweep(base_kwargs, b_center, spread_values, rho_values, num_runs,
                     base_seed, n_jobs, out_root, num_epochs, rounds_per_epoch):
    data_dir = out_root / "data" / "real_hetero_spread_rho"
    fig_dir = out_root / "figures" / "real_hetero_spread_rho"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "hetero_spread_rho_raw.csv"

    print(f"\n[HETERO] b_center={b_center} | spreads={spread_values} x rho={rho_values} "
          f"| {num_runs} réplicas | epocas={num_epochs}x{rounds_per_epoch} | n_jobs={n_jobs}")

    all_finals = []
    for spread in spread_values:
        lo = max(1.05, b_center - spread)
        hi = b_center + spread
        for rho in rho_values:
            print(f"\n  celda spread={spread} (b_m en [{lo:.2f},{hi:.2f}]), rho={rho}")
            cell_kwargs = dict(base_kwargs, b=b_center)
            finals, _, _ = run_replicas(
                cell_kwargs, num_runs, base_seed, n_jobs,
                collect_temporal=False, raw_path=raw_path,
                key_cols=["spread", "rho", "run_id"],
                fixed_keys={"spread": spread, "rho": rho}, lean=True,
                feedback=True, num_epochs=num_epochs, rounds_per_epoch=rounds_per_epoch,
                rho=rho, het_b_lo=(lo if spread > 0 else None),
                het_b_hi=(hi if spread > 0 else None),
            )
            all_finals.extend(finals)
            partial = pd.DataFrame(all_finals)
            if raw_path.exists():
                partial = pd.concat([pd.read_csv(raw_path), partial], ignore_index=True)
                partial = partial.drop_duplicates(subset=["spread", "rho", "run_id"], keep="last")
            partial.to_csv(raw_path, index=False)

    raw = pd.read_csv(raw_path)
    agg = {
        "internal_cooperation": ("final_mean_cooperation", "mean"),
        "internal_cooperation_std": ("final_mean_cooperation", "std"),
        "expected_global": ("expected_global_cooperation", "mean"),
        "corr_degree_coop": ("corr_degree_cooperation", "mean"),
        "corr_climate_coop": ("corr_climate_cooperation", "mean"),
        "std_between_communities": ("final_std_cooperation_between_communities", "mean"),
        "n": ("final_mean_cooperation", "size"),
    }
    summary = raw.groupby(["spread", "rho"]).agg(**agg).reset_index()
    summary["ci95_halfwidth"] = 1.96 * summary["internal_cooperation_std"] / np.sqrt(summary["n"])
    summary.to_csv(data_dir / "hetero_spread_rho_summary.csv", index=False)

    print("\n[HETERO] hecho. Cooperación interna media (filas=spread, cols=rho):")
    print(summary.pivot(index="spread", columns="rho", values="internal_cooperation").round(3).to_string())
    print("\ncorr(clima, cooperación) — prueba del acoplamiento (filas=spread, cols=rho):")
    print(summary.pivot(index="spread", columns="rho", values="corr_climate_coop").round(3).to_string())

    xl, yl = r"$\rho$ (acoplamiento)", r"$\Delta$ (heterogeneidad de $b$)"
    _heatmap(summary.pivot(index="spread", columns="rho", values="internal_cooperation"),
             xl, yl, "Cooperación interna media", fig_dir / "hetero_internal_cooperation.png")
    _heatmap(summary.pivot(index="spread", columns="rho", values="corr_climate_coop"),
             xl, yl, "corr(clima vecinal, cooperación)", fig_dir / "hetero_corr_climate.png", vmax=0.6)
    _heatmap(summary.pivot(index="spread", columns="rho", values="corr_degree_coop"),
             xl, yl, "corr(grado, cooperación)", fig_dir / "hetero_corr_degree.png", vmax=0.4)
    print(f"  datos:   {data_dir}")
    print(f"  figuras: {fig_dir}")


# ----------------------------------------------------------------------
# MODO DENSITY: barrido densidad de meta-red (base_prob) x rho, Δ fijo.
# Test decisivo: ¿una meta-red sparse hace que el clima G_m varíe y el
# acoplamiento por fin muerda (corr(clima,cooperación) > 0)?
# ----------------------------------------------------------------------
def run_density_sweep(base_kwargs, b_center, spread_fixed, base_prob_values,
                      rho_values, num_runs, base_seed, n_jobs, out_root,
                      num_epochs, rounds_per_epoch):
    data_dir = out_root / "data" / "real_density_rho"
    fig_dir = out_root / "figures" / "real_density_rho"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "density_rho_raw.csv"

    lo = max(1.05, b_center - spread_fixed)
    hi = b_center + spread_fixed
    print(f"\n[DENSITY] Δ fijo={spread_fixed} (b_m en [{lo:.2f},{hi:.2f}]) | "
          f"base_prob={base_prob_values} x rho={rho_values} | {num_runs} réplicas | "
          f"epocas={num_epochs}x{rounds_per_epoch} | n_jobs={n_jobs}")

    all_finals = []
    for bp in base_prob_values:
        for rho in rho_values:
            print(f"\n  celda base_prob={bp}, rho={rho}")
            cell_kwargs = dict(base_kwargs, b=b_center, intercommunity_base_prob=bp)
            finals, _, _ = run_replicas(
                cell_kwargs, num_runs, base_seed, n_jobs,
                collect_temporal=False, raw_path=raw_path,
                key_cols=["base_prob", "rho", "run_id"],
                fixed_keys={"base_prob": bp, "rho": rho}, lean=True,
                feedback=True, num_epochs=num_epochs, rounds_per_epoch=rounds_per_epoch,
                rho=rho, het_b_lo=lo, het_b_hi=hi,
            )
            all_finals.extend(finals)
            partial = pd.DataFrame(all_finals)
            if raw_path.exists():
                partial = pd.concat([pd.read_csv(raw_path), partial], ignore_index=True)
                partial = partial.drop_duplicates(subset=["base_prob", "rho", "run_id"], keep="last")
            partial.to_csv(raw_path, index=False)

    raw = pd.read_csv(raw_path)
    summary = raw.groupby(["base_prob", "rho"]).agg(
        internal_cooperation=("final_mean_cooperation", "mean"),
        corr_climate_coop=("corr_climate_cooperation", "mean"),
        corr_climate_std=("corr_climate_cooperation", "std"),
        std_climate=("std_climate", "mean"),
        avg_degree=("avg_degree", "mean"),
        corr_degree_coop=("corr_degree_cooperation", "mean"),
        n=("final_mean_cooperation", "size"),
    ).reset_index()
    summary["ci95_corr_climate"] = 1.96 * summary["corr_climate_std"] / np.sqrt(summary["n"])
    summary.to_csv(data_dir / "density_rho_summary.csv", index=False)

    print("\n[DENSITY] hecho. grado medio por base_prob:")
    print(summary.groupby("base_prob")["avg_degree"].mean().round(1).to_string())
    print("\ncorr(clima, cooperación) — LA PRUEBA (filas=base_prob, cols=rho):")
    print(summary.pivot(index="base_prob", columns="rho", values="corr_climate_coop").round(3).to_string())
    print("\nstd(clima) entre comunidades (filas=base_prob, cols=rho):")
    print(summary.pivot(index="base_prob", columns="rho", values="std_climate").round(3).to_string())

    xl, yl = r"$\rho$ (acoplamiento)", "prob. base meta-red (densidad)"
    _heatmap(summary.pivot(index="base_prob", columns="rho", values="corr_climate_coop"),
             xl, yl, "corr(clima vecinal, cooperación)", fig_dir / "density_corr_climate.png", vmax=0.6)
    _heatmap(summary.pivot(index="base_prob", columns="rho", values="std_climate"),
             xl, yl, "std(clima) entre comunidades", fig_dir / "density_std_climate.png", vmax=0.3)
    _heatmap(summary.pivot(index="base_prob", columns="rho", values="internal_cooperation"),
             xl, yl, "Cooperación interna media", fig_dir / "density_internal_cooperation.png")
    print(f"  datos:   {data_dir}")
    print(f"  figuras: {fig_dir}")


# ----------------------------------------------------------------------
# MODO SOCIAL: acoplamiento por canal social. Barrido eta_s (ganancia) x rho_s
# (peso del clima en E_i). Red sparse + heterogeneidad fijas (mejores
# condiciones estructurales). Test: ¿el clima por el canal social SÍ muerde?
# ----------------------------------------------------------------------
def run_social_sweep(base_kwargs, b_center, spread_fixed, base_prob_fixed,
                     eta_values, rho_s_values, num_runs, base_seed, n_jobs,
                     out_root, num_epochs, rounds_per_epoch):
    data_dir = out_root / "data" / "real_social_eta_rho"
    fig_dir = out_root / "figures" / "real_social_eta_rho"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "social_eta_rho_raw.csv"

    lo = max(1.05, b_center - spread_fixed)
    hi = b_center + spread_fixed
    print(f"\n[SOCIAL] canal social | base_prob={base_prob_fixed} (sparse), "
          f"Δ={spread_fixed} | eta_s={eta_values} x rho_s={rho_s_values} | "
          f"{num_runs} réplicas | epocas={num_epochs}x{rounds_per_epoch} | n_jobs={n_jobs}")

    all_finals = []
    for eta in eta_values:
        for rho_s in rho_s_values:
            print(f"\n  celda eta_s={eta}, rho_s={rho_s}")
            cell_kwargs = dict(base_kwargs, b=b_center,
                               social_adaptation_rate=eta,
                               intercommunity_base_prob=base_prob_fixed)
            finals, _, _ = run_replicas(
                cell_kwargs, num_runs, base_seed, n_jobs,
                collect_temporal=False, raw_path=raw_path,
                key_cols=["eta_s", "rho_s", "run_id"],
                fixed_keys={"eta_s": eta, "rho_s": rho_s}, lean=True,
                feedback=True, num_epochs=num_epochs, rounds_per_epoch=rounds_per_epoch,
                rho=rho_s, het_b_lo=lo, het_b_hi=hi, channel="social",
            )
            all_finals.extend(finals)
            partial = pd.DataFrame(all_finals)
            if raw_path.exists():
                partial = pd.concat([pd.read_csv(raw_path), partial], ignore_index=True)
                partial = partial.drop_duplicates(subset=["eta_s", "rho_s", "run_id"], keep="last")
            partial.to_csv(raw_path, index=False)

    raw = pd.read_csv(raw_path)
    summary = raw.groupby(["eta_s", "rho_s"]).agg(
        internal_cooperation=("final_mean_cooperation", "mean"),
        internal_cooperation_std=("final_mean_cooperation", "std"),
        corr_climate_coop=("corr_climate_cooperation", "mean"),
        corr_climate_std=("corr_climate_cooperation", "std"),
        expected_global=("expected_global_cooperation", "mean"),
        n=("final_mean_cooperation", "size"),
    ).reset_index()
    summary["ci95_corr_climate"] = 1.96 * summary["corr_climate_std"] / np.sqrt(summary["n"])
    summary.to_csv(data_dir / "social_eta_rho_summary.csv", index=False)

    print("\n[SOCIAL] hecho. corr(clima, cooperación) — LA PRUEBA (filas=eta_s, cols=rho_s):")
    print(summary.pivot(index="eta_s", columns="rho_s", values="corr_climate_coop").round(3).to_string())
    print("\nCooperación interna media (filas=eta_s, cols=rho_s):")
    print(summary.pivot(index="eta_s", columns="rho_s", values="internal_cooperation").round(3).to_string())

    xl, yl = r"$\rho_s$ (peso del clima en el canal social)", r"$\eta_s$ (ganancia social)"
    _heatmap(summary.pivot(index="eta_s", columns="rho_s", values="corr_climate_coop"),
             xl, yl, "corr(clima vecinal, cooperación)", fig_dir / "social_corr_climate.png", vmax=0.6)
    _heatmap(summary.pivot(index="eta_s", columns="rho_s", values="internal_cooperation"),
             xl, yl, "Cooperación interna media", fig_dir / "social_internal_cooperation.png")
    print(f"  datos:   {data_dir}")
    print(f"  figuras: {fig_dir}")


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "sweep", "feedback", "hetero", "density", "social", "merge"], default="baseline")
    parser.add_argument("--n_jobs", type=int, default=10,
                        help="procesos en paralelo (deja 1-2 núcleos libres)")
    parser.add_argument("--num_runs", type=int, default=None,
                        help="réplicas (baseline) o réplicas por celda (sweep)")
    # --- escala ajustable sin editar el código ---
    parser.add_argument("--num_communities", type=int, default=500)
    parser.add_argument("--size_min", type=int, default=300)
    parser.add_argument("--size_max", type=int, default=700)
    parser.add_argument("--Tin", type=int, default=800)
    parser.add_argument("--delta_pi", type=float, default=0.10)
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="(modo feedback) número de épocas con realimentación")
    parser.add_argument("--rounds_per_epoch", type=int, default=120,
                        help="(modo feedback) rondas internas por época")
    parser.add_argument("--shard", type=str, default=None,
                        help="(modo feedback) 'k/N': este proceso hace las réplicas run_id%%N==k")
    parser.add_argument("--b_center", type=float, default=2.5,
                        help="(modo hetero) centro de la distribución de b_m por comunidad")
    parser.add_argument("--spread_fixed", type=float, default=1.0,
                        help="(modo density) heterogeneidad Δ fija mientras se barre la densidad")
    parser.add_argument("--no-lean", dest="lean", action="store_false",
                        help="desactiva el recorte de history (NO recomendado a gran escala)")
    parser.set_defaults(lean=True)
    parser.add_argument("--quick", action="store_true",
                        help="config diminuta para validar el pipeline en ~1 min")
    args = parser.parse_args()

    out_root = Path("results")
    base_seed = 1000

    if args.mode == "merge":
        merge_feedback(out_root)
        return

    base_kwargs = dict(
        num_communities=args.num_communities,
        min_community_size=args.size_min,
        max_community_size=args.size_max,
        small_world_k=6,
        small_world_p=0.1,
        b=2.0,
        b_community=1.5,
        xmin=0.4,
        xmax=0.5,
        memory_length=3,
        Tin=args.Tin,
        alpha_I=0.35, alpha_D=0.30, alpha_R=0.20, alpha_E=0.15,
        social_adaptation_rate=0.20,
        epsilon_perception=0.02,
        epsilon_execution=0.01,
        lambda_fermi=1.0,
        delta_D=0.05,
        delta_pi=args.delta_pi,
        beta_x=0.7, beta_pi=0.3,
        intercommunity_base_prob=0.15,
    )

    if args.quick:
        base_kwargs.update(num_communities=5, min_community_size=40,
                           max_community_size=60, Tin=100)
        num_runs = args.num_runs or 6
    else:
        num_runs = args.num_runs or (30 if args.mode == "baseline" else 40)

    est_indiv = base_kwargs["num_communities"] * \
        (base_kwargs["min_community_size"] + base_kwargs["max_community_size"]) / 2
    # rondas internas totales por réplica: Tin (baseline/sweep) o epocas*rondas (feedback/hetero)
    rounds_per_replica = (args.num_epochs * args.rounds_per_epoch
                          if args.mode in ("feedback", "hetero", "density", "social") else base_kwargs["Tin"])
    sec_per_replica = 3.8e-5 * est_indiv * rounds_per_replica

    print("Configuración base:")
    for k, v in base_kwargs.items():
        print(f"  {k} = {v}")
    print(f"  lean = {args.lean}  |  n_jobs = {args.n_jobs}  |  num_runs = {num_runs}")
    if args.mode in ("feedback", "hetero", "density", "social"):
        print(f"  num_epochs = {args.num_epochs}  |  rounds_per_epoch = {args.rounds_per_epoch}")
    print(f"\nEstimación (constante medida 3.8e-5 s/indiv/ronda):")
    print(f"  ~{est_indiv:,.0f} individuos/réplica")
    print(f"  ~{sec_per_replica/60:.1f} min/réplica (1 núcleo)")
    if args.mode == "baseline":
        print(f"  ~{sec_per_replica*num_runs/args.n_jobs/3600:.1f} h totales con {args.n_jobs} núcleos\n")
        run_baseline_mc(base_kwargs, num_runs, base_seed, args.n_jobs, out_root, args.lean)
    elif args.mode == "sweep":
        sweep_kwargs = dict(base_kwargs)
        if args.quick:
            b_values = [1.05, 2.0]
            delta_pi_values = [0.02, 0.20]
        else:
            b_values = [1.05, 1.5, 2.0, 3.0, 5.0]
            delta_pi_values = [0.02, 0.05, 0.10, 0.20, 0.40]
        ncell = len(b_values) * len(delta_pi_values)
        print(f"  ~{sec_per_replica*num_runs*ncell/args.n_jobs/3600:.1f} h totales "
              f"({ncell} celdas) con {args.n_jobs} núcleos\n")
        run_sweep_mc(sweep_kwargs, b_values, delta_pi_values,
                     num_runs, base_seed, args.n_jobs, out_root, args.lean)
    elif args.mode == "feedback":
        fb_kwargs = dict(base_kwargs)
        if args.quick:
            b_values = [1.5, 3.0]
            rho_values = [0.0, 0.4]
        else:
            b_values = [1.5, 2.0, 3.0, 5.0]
            rho_values = [0.0, 0.05, 0.10, 0.20, 0.40]
        ncell = len(b_values) * len(rho_values)
        shard = None
        if args.shard:
            k, n = args.shard.split("/")
            shard = (int(k), int(n))
        if shard is not None:
            per_shard = sec_per_replica * (num_runs / shard[1]) * ncell
            print(f"  ~{per_shard/3600:.1f} h este shard ({shard[0]}/{shard[1]}) en 1 núcleo\n")
        else:
            print(f"  ~{sec_per_replica*num_runs*ncell/args.n_jobs/3600:.1f} h totales "
                  f"({ncell} celdas) con {args.n_jobs} núcleos\n")
        run_feedback_sweep(fb_kwargs, b_values, rho_values, num_runs,
                           base_seed, args.n_jobs, out_root,
                           args.num_epochs, args.rounds_per_epoch, shard=shard)
    elif args.mode == "hetero":
        het_kwargs = dict(base_kwargs)
        if args.quick:
            spread_values = [0.0, 1.0]
            rho_values = [0.0, 0.4]
        else:
            spread_values = [0.0, 0.5, 1.0, 1.5]
            rho_values = [0.0, 0.05, 0.10, 0.20, 0.40]
        ncell = len(spread_values) * len(rho_values)
        print(f"  b_center = {args.b_center}")
        print(f"  ~{sec_per_replica*num_runs*ncell/args.n_jobs/3600:.1f} h totales "
              f"({ncell} celdas) con {args.n_jobs} núcleos\n")
        run_hetero_sweep(het_kwargs, args.b_center, spread_values, rho_values, num_runs,
                         base_seed, args.n_jobs, out_root,
                         args.num_epochs, args.rounds_per_epoch)
    elif args.mode == "density":
        den_kwargs = dict(base_kwargs)
        if args.quick:
            base_prob_values = [0.02, 0.20]
            rho_values = [0.0, 0.4]
        else:
            base_prob_values = [0.02, 0.05, 0.10, 0.20]
            rho_values = [0.0, 0.20, 0.40]
        ncell = len(base_prob_values) * len(rho_values)
        print(f"  b_center = {args.b_center}  |  Δ fijo = {args.spread_fixed}")
        print(f"  ~{sec_per_replica*num_runs*ncell/args.n_jobs/3600:.1f} h totales "
              f"({ncell} celdas) con {args.n_jobs} núcleos\n")
        run_density_sweep(den_kwargs, args.b_center, args.spread_fixed,
                          base_prob_values, rho_values, num_runs, base_seed,
                          args.n_jobs, out_root, args.num_epochs, args.rounds_per_epoch)
    else:  # social
        soc_kwargs = dict(base_kwargs)
        if args.quick:
            eta_values = [0.2, 0.6]
            rho_s_values = [0.0, 0.5]
        else:
            eta_values = [0.1, 0.3, 0.6]
            rho_s_values = [0.0, 0.25, 0.50, 0.75]
        ncell = len(eta_values) * len(rho_s_values)
        # condiciones estructurales favorables fijas: red sparse + heterogeneidad
        base_prob_fixed = 0.02
        print(f"  b_center = {args.b_center}  |  Δ fijo = {args.spread_fixed}  |  "
              f"base_prob fijo = {base_prob_fixed} (sparse)")
        print(f"  ~{sec_per_replica*num_runs*ncell/args.n_jobs/3600:.1f} h totales "
              f"({ncell} celdas) con {args.n_jobs} núcleos\n")
        run_social_sweep(soc_kwargs, args.b_center, args.spread_fixed, base_prob_fixed,
                         eta_values, rho_s_values, num_runs, base_seed, args.n_jobs,
                         out_root, args.num_epochs, args.rounds_per_epoch)


if __name__ == "__main__":
    main()
