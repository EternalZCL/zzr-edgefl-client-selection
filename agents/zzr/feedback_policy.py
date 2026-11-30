"""Historical Power-of-Choice adaptation; use only already-paid training losses.

Source idea: Cho, Wang, Joshi, AISTATS 2022, PMLR 151.
This is an equal-client, stale-feedback adaptation, not an exact reproduction.
No client evaluates its current loss merely to become a selection candidate.
"""
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key = "oort"  # Audited conservative existing envelope, not Oort's algorithm.

    def __init__(self, seed=0, feedback="rms"):
        super().__init__(seed)
        if feedback not in {"mean", "rms", "none"}:
            raise ValueError("Unknown feedback")
        self.feedback = feedback

    def select(self, available_clients, budget_state, history, num_clients=6):
        ids = sorted(c.client_id for c in available_clients)
        if type(num_clients) is not int or not 0 <= num_clients <= len(ids) or len(ids) != len(set(ids)):
            raise ValueError("Invalid clients/quota")
        candidates = self._rng.sample(ids, min(len(ids), 2 * num_clients))
        if self.feedback != "none":
            field = "last_observed_train_loss_rms" if self.feedback == "rms" else "last_observed_train_loss"
            def score(client):
                previous = history.get(client)
                value = getattr(previous, field) if previous is not None else None
                return float("inf") if value is None else value
            candidates.sort(key=score, reverse=True)
        return candidates[:num_clients]

    def state_dict(self):
        return {**super().state_dict(), "feedback": self.feedback}

    def load_state_dict(self, state):
        if state["feedback"] != self.feedback:
            raise ValueError("Changed feedback mode")
        super().load_state_dict(state)
