"""One random anchor plus size-ranked clients in a uniform 2k pool.

Uses only allowed static train_examples metadata. The anchor guarantees each
available client selection probability at least 1/N; no class labels/feedback.
All modes consume the same RNG draws and use the same accounting envelope.
"""
from baselines.uniform import UniformPolicy


class Policy(UniformPolicy):
    cost_key = 'oort'
    selector_cost_during_warmup = True

    def __init__(self, seed=0, direction='low', cost_units=1):
        super().__init__(seed)
        if direction not in {'low', 'high', 'random'}:
            raise ValueError('Unknown size direction')
        if type(cost_units) is not int or cost_units < 1:
            raise ValueError('Cost must be a positive integer')
        self.direction = direction
        self.selector_cost_units = cost_units

    def select(self, available_clients, budget_state, history, num_clients=6):
        sizes = {c.client_id: c.train_examples for c in available_clients}
        ids = sorted(sizes)
        if (len(ids) != len(available_clients) or type(num_clients) is not int
                or not 0 <= num_clients <= len(ids)):
            raise ValueError('Invalid population/quota')
        if any(type(n) is not int or n < 1 for n in sizes.values()):
            raise ValueError('Training sizes must be positive integers')
        if num_clients == 0:
            return []
        pool = self._rng.sample(ids, min(len(ids), 2 * num_clients))
        anchor, rest = pool[0], pool[1:]
        if self.direction != 'random':
            rest.sort(key=sizes.__getitem__, reverse=self.direction == 'high')
        return [anchor, *rest[:num_clients - 1]]

    def state_dict(self):
        return {**super().state_dict(), 'direction': self.direction,
                'cost_units': self.selector_cost_units}

    def load_state_dict(self, state):
        if (state['direction'], state['cost_units']) != (self.direction, self.selector_cost_units):
            raise ValueError('Changed size policy identity')
        super().load_state_dict(state)
