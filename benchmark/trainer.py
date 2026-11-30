"""Fixed-step local SGD and equal-client aggregation for FedAvg-U / FedProx-U."""


def train_local(model, dataset, generator, config, *, proximal_mu=0.0,
                server_control=None, client_control=None, collect_gradient_moments=False,
                collect_head_forecast=False, collect_control_residual=False):
    import time
    import torch

    settings = config["training"]
    if settings["optimizer"] != "sgd" or proximal_mu < 0:
        raise ValueError("Only non-negative-mu plain SGD is implemented.")
    if collect_head_forecast and (server_control is None or client_control is None or proximal_mu):
        raise ValueError("Head forecasts require the existing SCAFFOLD training state.")
    if type(collect_control_residual) is not bool:
        raise ValueError("Control residual collection must be boolean.")
    if collect_control_residual and (server_control is None or client_control is None or proximal_mu
                                     or collect_head_forecast or collect_gradient_moments):
        raise ValueError("Control residuals require a separate paid SCAFFOLD telemetry path.")
    x, y = dataset
    reference = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["initial_learning_rate"])
    losses, squared_losses, step_seconds = [], [], []
    moments = GradientMoments() if collect_gradient_moments else None
    model.train()
    for _ in range(settings["local_steps"]):
        ids = torch.randint(len(y), (settings["batch_size"],), generator=generator)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        per_example = torch.nn.functional.cross_entropy(model(x[ids]), y[ids], reduction="none")
        objective = per_example.mean()
        if proximal_mu:
            objective = objective + proximal_mu / 2 * sum(
                (parameter - initial).square().sum()
                for parameter, initial in zip(model.parameters(), reference))
        if not torch.isfinite(objective):
            raise ValueError("Non-finite local objective.")
        objective.backward()
        if server_control is not None:
            if client_control is None or proximal_mu:
                raise ValueError("SCAFFOLD requires client controls and no proximal term.")
            for name, parameter in model.named_parameters():
                parameter.grad.add_(server_control[name] - client_control[name])
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
            raise ValueError("Invalid local gradients.")
        if moments is not None:
            moments.observe(parameter.grad for parameter in model.parameters())
        optimizer.step()
        step_seconds.append(time.perf_counter() - started)
        losses.append(float(per_example.detach().mean()))
        squared_losses.append(float(per_example.detach().square().mean()))
    result = {"loss": sum(losses) / len(losses), "steps": settings["local_steps"],
            "loss_rms": (sum(squared_losses) / len(squared_losses)) ** 0.5,
            "step_seconds": step_seconds}
    if moments is not None:
        result.update(moments.finish())
    if collect_head_forecast:
        reference_state = {name: value for (name, _), value in zip(model.named_parameters(), reference)}
        result["head_forecast"] = next_head_forecast(reference_state, model.state_dict(), dataset,
            generator, config, server_control, client_control)
    if collect_control_residual:
        reference_state = {name: value for (name, _), value in zip(model.named_parameters(), reference)}
        result["control_residual"] = full_training_control_residual(reference_state, model.state_dict(),
            dataset, config, server_control, client_control)
    return result


def full_training_control_residual(reference, current, dataset, config, server_control, client_control):
    """Paid read-only full-training forward and analytic output-head gradient.

    Compare the new option-II control against the gradient at the received old
    global model. Return one scalar; no extra SGD, model changes or RNG draws.
    """
    import numpy as np
    x,y=dataset;settings=config["training"];divisor=settings["local_steps"]*settings["initial_learning_rate"]
    ref={k:v.detach().numpy() for k,v in reference.items()}
    hidden=np.maximum(x.detach().numpy()@ref["0.weight"].T+ref["0.bias"],0)
    logits=hidden@ref["2.weight"].T+ref["2.bias"]
    residual=np.exp(logits-logits.max(1,keepdims=True));residual/=residual.sum(1,keepdims=True)
    residual[np.arange(len(y)),y.detach().numpy()]-=1.
    gradient={"2.weight":residual.T@hidden/len(y),"2.bias":residual.mean(0)}
    squared=0.
    for key in gradient:
        updated=(client_control[key].detach().numpy()-server_control[key].detach().numpy()
                 +(ref[key]-current[key].detach().numpy())/divisor)
        error=updated.astype(np.float64)-gradient[key].astype(np.float64)
        squared+=float(np.square(error).sum())
    if not np.isfinite(squared) or squared<0:raise ValueError("Invalid full-training control residual")
    return squared


def next_head_forecast(reference, current, dataset, generator, config, server_control, client_control):
    """Read-only four-step head forecast from the last received global model.

    Clone the post-training client RNG; never advance the real training stream.
    Hidden features stay fixed. Auxiliary head updates never modify the model.
    Return predicted next control innovation, using the newly updated c_i and
    the old received server control. All of this is additional paid local work.
    """
    import numpy as np
    import torch
    settings=config["training"];steps=settings["local_steps"];lr=settings["initial_learning_rate"]
    x,y=dataset;clone=torch.Generator();clone.set_state(generator.get_state())
    batches=[torch.randint(len(y),(settings["batch_size"],),generator=clone).numpy() for _ in range(steps)]
    # NumPy views are read-only inputs here; all auxiliary parameters are copies.
    ref={k:v.detach().numpy() for k,v in reference.items()}
    server={k:server_control[k].detach().numpy() for k in ("2.weight","2.bias")}
    updated={k:client_control[k].detach().numpy()-server[k]+(ref[k]-current[k].detach().numpy())/(steps*lr)
             for k in server}
    weight=ref["2.weight"].copy();bias=ref["2.bias"].copy()
    correction_w=server["2.weight"]-updated["2.weight"];correction_b=server["2.bias"]-updated["2.bias"]
    ids=np.concatenate(batches);hidden=np.maximum(x.detach().numpy()[ids]@ref["0.weight"].T+ref["0.bias"],0)
    labels=y.numpy()[ids];batch_size=settings["batch_size"]
    for start in range(0,len(ids),batch_size):
        h=hidden[start:start+batch_size];logits=h@weight.T+bias
        probabilities=np.exp(logits-logits.max(1,keepdims=True));probabilities/=probabilities.sum(1,keepdims=True)
        probabilities[np.arange(batch_size),labels[start:start+batch_size]]-=1.
        weight-=lr*(probabilities.T@h/batch_size+correction_w)
        bias-=lr*(probabilities.mean(0)+correction_b)
    result=np.concatenate([((ref["2.weight"]-weight)/(steps*lr)-server["2.weight"]).reshape(-1),
                           (ref["2.bias"]-bias)/(steps*lr)-server["2.bias"]]).astype(np.float32,copy=False)
    if result.shape!=(390,) or not np.isfinite(result).all():raise ValueError("Invalid head forecast")
    return torch.from_numpy(result)


class GradientMoments:
    """Read-only Welford moments of gradients at successive local iterates.

    Internal float64 storage never aliases or changes model gradients. The
    dispersion includes local model drift; it is not pure fixed-model noise.
    """
    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def observe(self, gradients):
        import torch
        vector = torch.cat([g.detach().reshape(-1) for g in gradients]).to(torch.float64)
        self.count += 1
        if self.mean is None:
            self.mean = vector
            self.m2 = torch.zeros((), dtype=torch.float64)
        else:
            delta = vector - self.mean
            self.mean.add_(delta / self.count)
            self.m2.add_(torch.dot(delta, vector - self.mean))

    def finish(self):
        import math
        import torch
        if self.count < 2:
            raise ValueError("Gradient dispersion requires at least two existing local steps.")
        result = {"gradient_dispersion": max(0.0, float(self.m2) / (self.count - 1)),
                  "gradient_signal_squared": float(torch.dot(self.mean, self.mean))}
        if not all(math.isfinite(v) for v in result.values()):
            raise ValueError("Non-finite gradient moments.")
        return result


def aggregate_equal(states, weights=None):
    import torch

    if not states:
        raise ValueError("Cannot aggregate an empty client set.")
    if weights is not None:
        import math
        if (len(weights) != len(states) or any(not math.isfinite(w) or w <= 0 for w in weights)):
            raise ValueError("Aggregation weights must be finite positive values for each client.")
        weights = torch.tensor(weights, dtype=torch.float64)
        weights = weights / weights.sum()
    keys = list(states[0])
    if any(list(state) != keys for state in states):
        raise ValueError("Mismatching model state keys.")
    result = {}
    for key in keys:
        values = [state[key] for state in states]
        if any(value.shape != values[0].shape or value.dtype != values[0].dtype for value in values):
            raise ValueError("Mismatching model parameter shapes/dtypes.")
        if not values[0].is_floating_point():
            raise ValueError("This MLP aggregator only supports floating-point parameters.")
        if weights is None:
            result[key] = torch.stack(values).mean(0)
        else:
            result[key] = sum(value * float(weight) for value, weight in zip(values, weights))
        if not torch.isfinite(result[key]).all():
            raise ValueError("Non-finite aggregated parameters.")
    return result
