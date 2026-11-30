"""Public, training-only information exposed to candidate selection policies."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class ClientInfo:
    client_id: int
    train_examples: int
    compute_time_multiplier: float


@dataclass(frozen=True)
class BudgetState:
    sim_seconds_used: float
    budget_sim_seconds: float


@dataclass(frozen=True)
class RoundWorkRequest:
    """Optional round-level paid forecast request, before selection/training.

    Changes only auxiliary work and its measured cost. The actual local SGD,
    model, aggregation and fixed training budget remain protocol-owned.
    """
    head_forecast: bool
    selector_cost_units: int
    head_forecast_local_cost_units: int


@dataclass(frozen=True)
class ClientHistory:
    participations: int = 0
    last_participation_sim_seconds: float | None = None
    last_observed_train_loss: float | None = None
    last_observed_train_loss_rms: float | None = None


@dataclass(frozen=True)
class RoundFeedback:
    selected_clients: tuple[int, ...]
    sim_seconds_used: float
    observed_train_losses: Mapping[int, float]
    observed_train_loss_rms: Mapping[int, float] = field(default_factory=dict)
    # Optional server-resident SCAFFOLD output-bias controls, only for clients
    # whose already-billed update completed this round. No new client message.
    observed_class_gradient: Mapping[int, Sequence[float]] = field(default_factory=dict)
    # Optional 390-dimensional output-head model deltas, extracted at the server
    # only from this round's already-billed completed uploads (FedAvg or SCAFFOLD).
    observed_head_update: Mapping[int, Sequence[float]] = field(default_factory=dict)
    # Optional two scalars from paid local SGD: corrected-gradient mean squared
    # norm and sample dispersion across the already executed local steps.
    observed_gradient_moments: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    # Optional, paid prediction made at the last selected visit. It forecasts
    # next fixed minibatches at the received old model, not an unselected query.
    # Values are contiguous CPU float32 tensors of shape (390,), serialized as
    # tensor storage rather than hundreds of individual Python float opcodes.
    observed_head_forecast: Mapping[int, Any] = field(default_factory=dict)
    # Optional paid scalar: updated SCAFFOLD control versus the complete local
    # training head gradient at the last received global model. Selected only.
    observed_control_residual: Mapping[int, float] = field(default_factory=dict)


class SelectionPolicy(Protocol):
    def select(
        self,
        available_clients: Sequence[ClientInfo],
        budget_state: BudgetState,
        history: Mapping[int, ClientHistory],
        num_clients: int = 6,
    ) -> list[int]: ...

    def observe(self, round_feedback: RoundFeedback) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...
