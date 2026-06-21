import numpy as np
import networkx as nx

from src.config import ModelConfig
from src.networks import create_small_world_network


class Community:
    def __init__(self, community_id: int, size: int, config: ModelConfig, seed: int | None = None):
        self.community_id = community_id
        self.size = size
        self.config = config
        self.rng = np.random.default_rng(seed)

        self.graph = create_small_world_network(
            num_nodes=size,
            k=config.small_world_k,
            p=config.small_world_p,
            seed=seed
        )

        self.strategies = self._initialize_strategies()
        self.history = [self.strategies.copy()]
        self.payoffs = np.zeros(self.size)

        self.metrics_history = []
        self._save_metrics(round_number=0)

    def _initialize_strategies(self) -> np.ndarray:
        """
        Inicializa una proporción aleatoria de cooperadores entre xmin y xmax.
        """
        x0 = self.rng.uniform(self.config.xmin, self.config.xmax)
        num_cooperators = int(round(x0 * self.size))

        strategies = np.zeros(self.size, dtype=int)
        cooperators = self.rng.choice(self.size, size=num_cooperators, replace=False)
        strategies[cooperators] = 1

        return strategies
    

    def _payoff_pair(self, s_i: int, s_j: int) -> float:
        """
        Pago de i al interactuar con j.
        """
        if s_i == 1 and s_j == 1:
            return 1.0
        if s_i == 1 and s_j == 0:
            return 0.0
        if s_i == 0 and s_j == 1:
            return self.config.b
        return 0.0

    def compute_payoffs(self) -> np.ndarray:
        """
        Calcula el payoff acumulado de cada individuo como suma
        de sus interacciones con vecinos.
        """
        payoffs = np.zeros(self.size)

        for i in range(self.size):
            for j in self.graph.neighbors(i):
                payoffs[i] += self._payoff_pair(self.strategies[i], self.strategies[j])

        self.payoffs = payoffs
        return payoffs
    
    def _get_recent_history(self) -> np.ndarray:
        """
        Devuelve las últimas L estrategias disponibles.
        Si todavía no hay L rondas, usa las disponibles.
        """
        L = self.config.memory_length
        recent = self.history[-L:]
        return np.array(recent)
        
    def _apply_perception_error(self, observed_history: np.ndarray) -> np.ndarray:
        """
        Aplica error de percepción sobre las estrategias observadas.

        Con probabilidad epsilon_perception, una estrategia observada se invierte:
        1 -> 0
        0 -> 1

        Este error solo afecta a lo que el individuo percibe de sus vecinos,
        no modifica las estrategias reales.
        """
        epsilon = self.config.epsilon_perception

        if epsilon <= 0:
            return observed_history

        perceived_history = observed_history.copy()

        errors = self.rng.random(perceived_history.shape) < epsilon
        perceived_history = np.where(errors, 1 - perceived_history, perceived_history)

        return perceived_history
    
    def compute_social_components(self):
        """
        Calcula I, D, R y E para todos los individuos.

        I:
            Estado interno reciente del individuo.

        D:
            Reciprocidad directa con doble cara:
            - para cooperadores: cooperación mutua reciente;
            - para defectores: cooperación recibida del vecindario.

        R:
            Reputación/posición relativa con doble lectura:
            - para cooperadores: posición relativa positiva frente al entorno;
            - para defectores: presión relativa por estar por debajo del entorno.

        E:
            Cooperación media del vecindario.
        """
        recent_history = self._get_recent_history()

        # Estado interno: historial propio de cooperación
        I = np.mean(recent_history, axis=0)

        D = np.zeros(self.size)
        R = np.zeros(self.size)
        E = np.zeros(self.size)

        # Estrategia actual o última estrategia disponible
        current_strategies = self.strategies

        for i in range(self.size):
            neighbors = list(self.graph.neighbors(i))

            if len(neighbors) == 0:
                D[i] = 0.0
                R[i] = 0.0
                E[i] = 0.0
                continue

            # Historial real de los vecinos
            neighbor_history_real = recent_history[:, neighbors]

            # Historial percibido de los vecinos con posible error de percepción
            neighbor_history = self._apply_perception_error(neighbor_history_real)

            # Entorno local percibido: cooperación media reciente de los vecinos
            E_i = float(np.mean(neighbor_history))
            E[i] = E_i

            # Reciprocidad mutua: cooperación correspondida
            mutual_cooperation = []

            # Cooperación recibida: cooperación de los vecinos,
            # independientemente de lo que haya hecho i
            received_cooperation = []

            for tau_idx, past_strategies in enumerate(recent_history):
                for local_j_idx, j in enumerate(neighbors):
                    perceived_neighbor_strategy = neighbor_history[tau_idx, local_j_idx]

                    mutual_cooperation.append(
                        past_strategies[i] * perceived_neighbor_strategy
                    )

                    received_cooperation.append(
                        perceived_neighbor_strategy
                    )

            D_mutual = float(np.mean(mutual_cooperation))
            D_received = float(np.mean(received_cooperation))

            # Doble cara de D:
            # - cooperador: mira cooperación correspondida
            # - defector: mira cooperación recibida
            if current_strategies[i] == 1:
                D[i] = D_mutual
            else:
                D[i] = D_received

            # Reputación relativa:
            # R_raw está en [-1, 1]
            R_raw = I[i] - E_i

            # Normalización a [0, 1]
            R_norm = (R_raw + 1.0) / 2.0
            R_norm = float(np.clip(R_norm, 0.0, 1.0))

            # Opción B:
            # - cooperador: usa R_norm
            # - defector: usa presión relativa 1 - R_norm
            if current_strategies[i] == 1:
                R[i] = R_norm
            else:
                R[i] = 1.0 - R_norm

        return I, D, R, E

    def compute_social_propensity(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula la propensión social-relacional a cooperar.

        Se usan los mismos pesos para todos los individuos, pero las variables
        D y R ya incorporan una interpretación distinta según el estado actual
        del individuo.
        """
        I, D, R, E = self.compute_social_components()

        p_social = (
            self.config.alpha_I * I
            + self.config.alpha_D * D
            + self.config.alpha_R * R
            + self.config.alpha_E * E
        )

        return np.clip(p_social, 0.0, 1.0), I, D, R, E

    def normalize_payoffs(self) -> np.ndarray:
        """
        Normaliza los payoffs al intervalo [0, 1].

        Si todos los individuos tienen el mismo payoff, se devuelve un vector de unos
        para evitar que todos revisen su estrategia por un problema artificial
        de normalización.
        """
        min_payoff = np.min(self.payoffs)
        max_payoff = np.max(self.payoffs)

        if max_payoff == min_payoff:
            return np.ones(self.size)

        return (self.payoffs - min_payoff) / (max_payoff - min_payoff)

    def compute_revision_probability(self, D: np.ndarray) -> np.ndarray:
        """
        Calcula la probabilidad de que cada individuo revise su estrategia.
        """
        normalized_payoffs = self.normalize_payoffs()

        rho = (
            self.config.delta_D * (1.0 - D)
            + self.config.delta_pi * (1.0 - normalized_payoffs)
        )

        return np.clip(rho, 0.0, 1.0)
    
    def fermi_probability(self, i: int, j: int) -> float:
        """
        Probabilidad de que i adopte la estrategia de j según Fermi.
        """
        diff = self.payoffs[j] - self.payoffs[i]
        exponent = -self.config.lambda_fermi * diff

        return 1.0 / (1.0 + np.exp(exponent))
    
    def step(self):
        """
        Ejecuta una ronda completa de actualización síncrona.
        """
        self.compute_payoffs()

        p_social, I, D, R, E = self.compute_social_propensity()
        rho = self.compute_revision_probability(D)

        new_strategies = self.strategies.copy()

        for i in range(self.size):
            reviews_strategy = self.rng.random() < rho[i]

            if reviews_strategy:
                neighbors = list(self.graph.neighbors(i))

                if len(neighbors) > 0:
                    j = self.rng.choice(neighbors)
                    q = self.fermi_probability(i, j)

                    if self.rng.random() < q:
                        new_strategies[i] = self.strategies[j]
                    else:
                        new_strategies[i] = self.strategies[i]

                else:
                    new_strategies[i] = self.strategies[i]

            else:
                current_strategy = self.strategies[i]

                p_effective = (
                    (1.0 - self.config.social_adaptation_rate) * current_strategy
                    + self.config.social_adaptation_rate * p_social[i]
                )

                new_strategies[i] = int(self.rng.random() < p_effective)

            # Error de ejecución
            if self.rng.random() < self.config.epsilon_execution:
                new_strategies[i] = 1 - new_strategies[i]

        self.strategies = new_strategies
        self.history.append(self.strategies.copy())

    def _save_metrics(self, round_number: int):
        """
        Guarda métricas agregadas de la comunidad en una ronda concreta.
        """
        self.compute_payoffs()

        self.metrics_history.append({
            "community_id": self.community_id,
            "round": round_number,
            "cooperation_rate": self.cooperation_rate(),
            "mean_payoff": float(np.mean(self.payoffs))
        })

    def run(self, num_rounds: int | None = None):
        """
        Evoluciona la comunidad durante num_rounds rondas.
        """
        if num_rounds is None:
            num_rounds = self.config.Tin

        for round_number in range(1, num_rounds + 1):
            self.step()
            self._save_metrics(round_number=round_number)

    def cooperation_rate(self) -> float:
        """
        Proporción actual de cooperadores.
        """
        return float(np.mean(self.strategies))

    def mean_payoff(self) -> float:
        """
        Payoff medio actual.
        """
        self.compute_payoffs()
        return float(np.mean(self.payoffs))

    def summary(self) -> dict:
        """
        Resumen agregado de la comunidad.
        """
        return {
            "community_id": self.community_id,
            "size": self.size,
            "cooperation_rate": self.cooperation_rate(),
            "mean_payoff": self.mean_payoff()
        }
    
    def get_metrics_history(self):
        """
        Devuelve el historial de métricas de la comunidad.
        """
        return self.metrics_history