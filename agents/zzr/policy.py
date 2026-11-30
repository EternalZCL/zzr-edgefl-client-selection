"""Balanced cycles with optional speed batching; no tuned parameters or label access.

Every 30-client cycle selects everyone once, in five disjoint six-client rounds.
Shuffle identities and speed-tier order each cycle, then optionally stable-sort by
tier. The no-batching control consumes the same RNG draws and has the same charge.
The existing Oort charge is a *conservative billing envelope*, not an Oort algorithm:
run_study requires committed microbenchmark evidence below this unchanged charge.
"""

from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key = "oort"

    def __init__(self, seed=0, group_by_speed=True):
        super().__init__(seed)
        if type(group_by_speed) is not bool:
            raise ValueError("group_by_speed must be boolean")
        self.group_by_speed = group_by_speed
        self.queue = []
        self.population = None
        self.quota = None

    def select(self, available_clients, budget_state, history, num_clients=6):
        clients = sorted(available_clients, key=lambda c: c.client_id)
        ids = [c.client_id for c in clients]
        if (type(num_clients) is not int or not 0 <= num_clients <= len(ids)
                or len(ids) != len(set(ids))):
            raise ValueError("Invalid population/quota")
        if num_clients == 0:
            return []
        if len(ids) % num_clients:
            raise ValueError("Balanced complete cycles require population divisible by quota")
        population = [(c.client_id, c.compute_time_multiplier) for c in clients]
        if self.population is not None and (self.population != population or self.quota != num_clients):
            raise ValueError("Population, speed metadata or quota changed during cycle")
        self.population, self.quota = population, num_clients
        if not self.queue:
            self._rng.shuffle(clients)
            tiers = sorted({c.compute_time_multiplier for c in clients})
            self._rng.shuffle(tiers)
            ranks = {tier: index for index, tier in enumerate(tiers)}
            if self.group_by_speed:
                clients.sort(key=lambda c: ranks[c.compute_time_multiplier])
            self.queue = [c.client_id for c in clients]
        selected = self.queue[:num_clients]
        self.queue = self.queue[num_clients:]
        return selected

    def state_dict(self):
        return {**super().state_dict(), "group_by_speed": self.group_by_speed,
                "queue": list(self.queue), "population": self.population, "quota": self.quota}

    def load_state_dict(self, state):
        if state["group_by_speed"] != self.group_by_speed:
            raise ValueError("Changed batching configuration")
        super().load_state_dict(state)
        self.queue = list(state["queue"])
        self.population = None if state["population"] is None else [tuple(p) for p in state["population"]]
        self.quota = state["quota"]
