"""Budgeted synchronous FL, including SCAFFOLD and resumable complete state."""

import copy
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from benchmark.accounting import decode_message, encode_message, measure_round_cost
from benchmark.data import canonical_hash
from benchmark.evaluator import evaluate
from benchmark.interfaces import BudgetState, ClientHistory, ClientInfo, RoundFeedback, RoundWorkRequest
from benchmark.model import build_model
from benchmark.trainer import aggregate_equal, train_local
from flbench.environment import configure_cpu_runtime
from flbench.repository import protocol_hash


def client_metadata(config, dataset, seed):
    ids = sorted(dataset.train)
    if dataset.scenario.endswith("heterogeneous"):
        shuffled = ids.copy()
        random.Random(seed + 10000).shuffle(shuffled)
        tiers = config["system"]["heterogeneous_time_multipliers"]
        multipliers = {c: tiers[i * len(tiers) // len(ids)] for i, c in enumerate(shuffled)}
    else:
        multipliers = {c: config["system"]["homogeneous_time_multiplier"] for c in ids}
    return [ClientInfo(c, len(dataset.train[c][1]), multipliers[c]) for c in ids]


def profile_diagnostic_costs(config, dataset, seed):
    """Short engineering snapshot; research profiling uses the campaign profiler."""
    model = build_model(config)
    generator = torch.Generator().manual_seed(seed + 99999)
    first = dataset.train[min(dataset.train)]
    train_local(model, first, generator, config)
    measurements = train_local(model, first, generator, config)["step_seconds"]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        payload = encode_message(state, {"client_id": 1, "round": 1, "role": "download"})
        decode_message(payload)
        aggregate_equal([state] * config["training"]["clients_per_round"])
        samples.append(time.perf_counter() - started)
    return {"reference_train_step_seconds": float(np.median(measurements)),
            "server_round_seconds": float(np.median(samples)),
            "step_measurements_seconds": measurements, "server_measurements_seconds": samples}


def _numpy_state():
    algorithm, keys, position, gaussian, cached = np.random.get_state()
    return {"algorithm": algorithm, "keys": keys.tolist(), "position": position,
            "has_gaussian": gaussian, "cached_gaussian": cached}


def scaffold_controls(old_state, new_state, server_control, client_control, steps, learning_rate):
    """SCAFFOLD option II; global control is the population mean of client controls."""
    updated = {k: client_control[k] - server_control[k]
               + (old_state[k] - new_state[k]) / (steps * learning_rate) for k in old_state}
    delta = {k: updated[k] - client_control[k] for k in updated}
    return updated, delta


def extract_head_updates(old_state, ordered_clients, completed_updates):
    """Server-only readout of already received output-head changes; no probes."""
    if len(ordered_clients) != len(completed_updates) or len(set(ordered_clients)) != len(ordered_clients):
        raise ValueError("Completed update/client mapping must be exact.")
    return {c: torch.cat([(old_state[k] - update[k]).reshape(-1)
                          for k in ("2.weight", "2.bias")]).detach().tolist()
            for c, update in zip(ordered_clients, completed_updates)}


def prepare_round_work(policy, clients, budget, history, count, *, scaffold):
    """Validate an opted-in request using only already-public policy inputs."""
    request = policy.prepare_round(clients, budget, history, count)
    if (not isinstance(request, RoundWorkRequest) or type(request.head_forecast) is not bool
            or type(request.selector_cost_units) is not int or request.selector_cost_units < 1
            or type(request.head_forecast_local_cost_units) is not int):
        raise ValueError("Dynamic round work requires a boolean request and positive measured server units.")
    if request.head_forecast:
        if not scaffold or request.head_forecast_local_cost_units < 1:
            raise ValueError("Dynamic head forecasts require SCAFFOLD and positive local units.")
    elif request.head_forecast_local_cost_units != 0:
        raise ValueError("Inactive auxiliary forecasts must have zero local forecast work.")
    return request


def run_experiment(root: Path, config, dataset, policy, cost_model, *, seed=11,
                   max_rounds=8, budget_seconds=10.0, proximal_mu=0.0, scaffold=False,
                   server_learning_rate=1.0, sample_weighted=False, capture_curve=False,
                   checkpoint_path: Path | None = None, resume_from: Path | None = None):
    if ((max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0))
            or not np.isfinite(budget_seconds) or budget_seconds <= 0):
        raise ValueError("Invalid round cap or simulated time budget.")
    if scaffold and (proximal_mu or sample_weighted):
        raise ValueError("SCAFFOLD uses equal client aggregation and no proximal term.")
    paid_class_feedback = getattr(policy, "needs_class_gradient", False)
    paid_head_feedback = getattr(policy, "needs_head_update", False)
    paid_gradient_moments = getattr(policy, "needs_gradient_moments", False)
    paid_head_forecast = getattr(policy, "needs_head_forecast", False)
    paid_control_residual = getattr(policy, "needs_control_residual", False)
    residual_units = getattr(policy, "control_residual_local_cost_units", 0)
    if type(paid_control_residual) is not bool:
        raise ValueError("Control residual opt-in must be boolean.")
    if paid_control_residual and (not scaffold or type(residual_units) is not int or residual_units < 1
                                  or paid_class_feedback or paid_head_feedback or paid_gradient_moments or paid_head_forecast):
        raise ValueError("Control residuals require separate SCAFFOLD telemetry and positive local fees.")
    dynamic_work = getattr(policy, "dynamic_round_work", False)
    if type(dynamic_work) is not bool:
        raise ValueError("Dynamic work opt-in must be boolean.")
    if dynamic_work and (not callable(getattr(policy, "prepare_round", None)) or not scaffold
                         or paid_class_feedback or paid_head_feedback or paid_gradient_moments or paid_head_forecast or paid_control_residual):
        raise ValueError("Dynamic work is a separate SCAFFOLD forecast path, without static telemetry flags.")
    forecast_units = getattr(policy, "head_forecast_local_cost_units", 0)
    if paid_head_forecast and (not scaffold or type(forecast_units) is not int or forecast_units < 1):
        raise ValueError("Head forecasts require SCAFFOLD and explicitly paid local computation.")
    local_units = getattr(policy, "gradient_local_cost_units", 0)
    if paid_gradient_moments and (type(local_units) is not int or local_units < 1):
        raise ValueError("Gradient moments require explicitly paid local computation.")
    if paid_gradient_moments and config["training"]["local_steps"] < 2:
        raise ValueError("Gradient moments require at least two existing local steps.")
    if paid_class_feedback and not scaffold:
        raise ValueError("Class-gradient history requires already-paid SCAFFOLD controls.")
    paid_warmup = getattr(policy, "selector_cost_during_warmup", False)
    if type(paid_warmup) is not bool:
        raise ValueError("Warmup billing opt-in must be boolean.")
    selector_units = getattr(policy, "selector_cost_units", 1)
    if type(selector_units) is not int or selector_units < 1:
        raise ValueError("Selector cost units must be a positive integer.")
    if config["training"]["aggregation"] != "equal_client_weight":
        raise ValueError("Shared training must use equal-client aggregation.")
    configure_cpu_runtime(root, seed)
    infos = client_metadata(config, dataset, seed)
    by_id = {c.client_id: c for c in infos}
    count = config["training"]["clients_per_round"]
    if count > len(infos) or not count:
        raise ValueError("Invalid clients-per-round setting.")
    identity = {"protocol_hash": protocol_hash(root), "data_hash": dataset.manifest["content_sha256"],
                "training_config_hash": canonical_hash(config), "scenario": dataset.scenario,
                "evaluation_stage": getattr(dataset, "evaluation_stage", "development"),
                "seed": seed, "budget_seconds": budget_seconds, "proximal_mu": proximal_mu,
                "scaffold": scaffold, "server_learning_rate": server_learning_rate,
                "sample_weighted": sample_weighted, "capture_curve": capture_curve,
                "cost_model": cost_model, "initial_policy_state": policy.state_dict(),
                "policy_class": f"{type(policy).__module__}.{type(policy).__qualname__}"}
    identity_hash = canonical_hash(identity)
    model = build_model(config)
    histories = {c.client_id: ClientHistory() for c in infos}
    generators = {c.client_id: torch.Generator().manual_seed(seed * 1000 + c.client_id) for c in infos}
    zeros = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    server_control = copy.deepcopy(zeros)
    client_controls = {c.client_id: copy.deepcopy(zeros) for c in infos} if scaffold else {}
    warmup = sorted(by_id)
    random.Random(seed + 20000).shuffle(warmup)
    completed, sim_seconds, up_bytes, down_bytes, training_steps = 0, 0.0, 0, 0, 0
    logs, curve = [], []
    initial_metrics = None
    cumulative_wall, cumulative_cpu = 0.0, 0.0
    longest_wait = {c.client_id: 0.0 for c in infos}
    if resume_from is not None:
        saved = torch.load(resume_from, map_location="cpu", weights_only=True)
        if saved["format_version"] != 2 or saved["identity_hash"] != identity_hash:
            raise ValueError("Checkpoint protocol/data/config/policy/cost identity does not match.")
        model.load_state_dict(saved["model"])
        policy.load_state_dict(saved["policy"])
        for client in generators:
            generators[client].set_state(saved["client_rng"][client])
        histories = {c: ClientHistory(**v) for c, v in saved["histories"].items()}
        completed, sim_seconds = saved["completed_rounds"], saved["sim_seconds_used"]
        up_bytes, down_bytes, training_steps = saved["up_bytes"], saved["down_bytes"], saved["training_steps"]
        logs, curve, initial_metrics = saved["logs"], saved["curve"], saved["initial_metrics"]
        server_control, client_controls = saved["server_control"], saved["client_controls"]
        longest_wait = saved["longest_wait"]
        cumulative_wall, cumulative_cpu = saved["wall_seconds"], saved["cpu_seconds"]
        random.setstate(saved["python_rng"])
        n = saved["numpy_rng"]
        np.random.set_state((n["algorithm"], np.asarray(n["keys"], dtype=np.uint32),
                             n["position"], n["has_gaussian"], n["cached_gaussian"]))
        torch.set_rng_state(saved["torch_rng"])
    if initial_metrics is None:
        initial_metrics = evaluate(model, dataset)
    wall_started, cpu_started = time.perf_counter(), time.process_time()

    def snapshot():
        return {"format_version": 2, "identity": identity, "identity_hash": identity_hash,
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "policy": copy.deepcopy(policy.state_dict()),
                "client_rng": {c: gen.get_state() for c, gen in generators.items()},
                "histories": {c: asdict(h) for c, h in histories.items()},
                "completed_rounds": completed, "sim_seconds_used": sim_seconds,
                "up_bytes": up_bytes, "down_bytes": down_bytes, "training_steps": training_steps,
                "logs": copy.deepcopy(logs), "curve": copy.deepcopy(curve), "initial_metrics": initial_metrics,
                "server_control": copy.deepcopy(server_control), "client_controls": copy.deepcopy(client_controls),
                "longest_wait": dict(longest_wait), "wall_seconds": cumulative_wall + time.perf_counter() - wall_started,
                "cpu_seconds": cumulative_cpu + time.process_time() - cpu_started,
                "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(), "numpy_rng": _numpy_state()}

    def save():
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(snapshot(), temporary)
            temporary.replace(checkpoint_path)

    stop_reason = "round_cap"
    while max_rounds is None or completed < max_rounds:
        policy_before = copy.deepcopy(policy.state_dict())
        if dynamic_work:
            try:
                request = prepare_round_work(policy, infos, BudgetState(sim_seconds, budget_seconds),
                                             histories, count, scaffold=scaffold)
            except Exception:
                policy.load_state_dict(policy_before)
                raise
            paid_head_forecast = request.head_forecast
            selector_units = request.selector_cost_units
            forecast_units = request.head_forecast_local_cost_units
        if completed < config["training"]["warmup_rounds"]:
            offset = completed * count % len(warmup)
            selected = [warmup[(offset + i) % len(warmup)] for i in range(count)]
        else:
            selected = policy.select(infos, BudgetState(sim_seconds, budget_seconds), histories, count)
        if (len(selected) != count or len(set(selected)) != count
                or any(type(c) is not int or c not in by_id for c in selected)):
            raise ValueError("Selector returned invalid, duplicate or unavailable clients.")
        ordered = sorted(selected)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        download_state = dict(state)
        if scaffold:
            download_state.update({"control::" + k: v for k, v in server_control.items()})
        downloads, message_sizes = {}, {}
        for client in ordered:
            metadata = {"client_id": client, "round": completed + 1, "role": "download"}
            downloads[client] = encode_message(download_state, metadata)
            metadata.update(role="upload", loss=0.0, loss_rms=0.0, steps=config["training"]["local_steps"])
            if paid_gradient_moments:
                metadata.update(gradient_dispersion=0.0, gradient_signal_squared=0.0)
            if paid_head_forecast:
                metadata["head_forecast"] = torch.zeros(390,dtype=torch.float32)
            if paid_control_residual:
                metadata["control_residual"] = 0.0
            preview = encode_message(download_state, metadata)
            message_sizes[client] = (len(downloads[client]), len(preview))
        effective_cost = dict(cost_model)
        selector_key = getattr(policy, "cost_key", "uniform")
        extra = cost_model.get("selector_seconds", {}).get(selector_key, 0.0) * selector_units
        if completed < config["training"]["warmup_rounds"] and not (paid_class_feedback or paid_head_feedback or paid_warmup or paid_gradient_moments or paid_head_forecast or dynamic_work or paid_control_residual):
            extra = cost_model.get("selector_seconds", {}).get("uniform", 0.0)
        effective_cost["server_round_seconds"] += extra
        if scaffold:
            effective_cost["server_round_seconds"] += cost_model.get("scaffold_server_extra_seconds", 0.0)
            effective_cost["reference_train_step_seconds"] = cost_model.get(
                "scaffold_train_step_seconds", cost_model["reference_train_step_seconds"])
        elif proximal_mu:
            effective_cost["reference_train_step_seconds"] = cost_model.get(
                "fedprox_train_step_seconds", {}).get(str(float(proximal_mu)),
                                                     cost_model["reference_train_step_seconds"])
        if paid_gradient_moments:
            # An additional per-step coefficient: multiplied by local steps and
            # the selected device's speed multiplier in measure_round_cost.
            effective_cost["reference_train_step_seconds"] += local_units * cost_model["selector_seconds"]["oort"]
        if paid_head_forecast:
            effective_cost["reference_local_extra_seconds"] = forecast_units * cost_model["selector_seconds"]["oort"]
        if paid_control_residual:
            effective_cost["reference_local_extra_seconds"] = residual_units * cost_model["selector_seconds"]["oort"]
        cost = measure_round_cost(config, [by_id[c] for c in ordered], message_sizes, effective_cost)
        # Record last completed model at each preregistered time point; no score enters policy.
        if capture_curve:
            while len(curve) < 4 and (len(curve) + 1) * budget_seconds / 4 < sim_seconds + cost["sim_seconds"]:
                point = (len(curve) + 1) * budget_seconds / 4
                curve.append({"budget_fraction": (len(curve) + 1) / 4, "time_point": point,
                              "completed_rounds": completed, "sim_seconds_used": sim_seconds,
                              "metrics": evaluate(model, dataset)})
        if sim_seconds + cost["sim_seconds"] > budget_seconds:
            policy.load_state_dict(policy_before)
            stop_reason = "simulated_budget"
            break
        updates, deltas, losses, rms, gradient_moments, head_forecasts = [], [], {}, {}, {}, {}
        control_residuals = {}
        for client in ordered:
            local_model = copy.deepcopy(model)
            received = decode_message(downloads[client])["state_dict"]
            local_model.load_state_dict({k: received[k] for k in state})
            optional_local = {"collect_gradient_moments": True} if paid_gradient_moments else {}
            if paid_head_forecast:
                optional_local["collect_head_forecast"] = True
            if paid_control_residual:
                optional_local["collect_control_residual"] = True
            feedback = train_local(local_model, dataset.train[client], generators[client], config,
                                   proximal_mu=proximal_mu,
                                   server_control=server_control if scaffold else None,
                                   client_control=client_controls.get(client), **optional_local)
            local_state = dict(local_model.state_dict())
            upload_state = dict(local_state)
            if scaffold:
                updated, delta = scaffold_controls(state, local_state, server_control, client_controls[client],
                                                   config["training"]["local_steps"],
                                                   config["training"]["initial_learning_rate"])
                client_controls[client] = updated
                upload_state.update({"control::" + k: v for k, v in delta.items()})
            upload_metadata = {"client_id": client, "round": completed + 1,
                                    "role": "upload", "loss": feedback["loss"], "loss_rms": feedback["loss_rms"],
                                    "steps": feedback["steps"]}
            if paid_gradient_moments:
                upload_metadata.update({k: feedback[k] for k in ("gradient_dispersion", "gradient_signal_squared")})
            if paid_head_forecast:
                upload_metadata["head_forecast"] = feedback["head_forecast"]
            if paid_control_residual:
                upload_metadata["control_residual"] = feedback["control_residual"]
            update = encode_message(upload_state, upload_metadata)
            if len(update) != message_sizes[client][1]:
                raise ValueError("Actual upload size differs from budget preflight.")
            packet = decode_message(update)
            decoded = packet["state_dict"]
            if paid_gradient_moments:
                gradient_moments[client] = {k: packet["metadata"][k] for k in ("gradient_dispersion", "gradient_signal_squared")}
            if paid_head_forecast:
                head_forecasts[client] = packet["metadata"]["head_forecast"]
            if paid_control_residual:
                value = packet["metadata"]["control_residual"]
                if type(value) is not float or not np.isfinite(value) or value < 0:
                    raise ValueError("Uploaded control residual must be a finite nonnegative float.")
                control_residuals[client] = value
            updates.append({k: decoded[k] for k in state})
            if scaffold:
                deltas.append({k: decoded["control::" + k] for k in state})
            losses[client], rms[client] = feedback["loss"], feedback["loss_rms"]
        weights = [by_id[c].train_examples for c in ordered] if sample_weighted else None
        aggregate = aggregate_equal(updates, weights)
        if scaffold:
            aggregate = {k: state[k] + server_learning_rate * (v - state[k]) for k, v in aggregate.items()}
            mean_delta = aggregate_equal(deltas)
            server_control = {k: server_control[k] + count / len(infos) * mean_delta[k] for k in state}
        model.load_state_dict(aggregate)
        sim_seconds += cost["sim_seconds"]
        completed += 1
        up_bytes, down_bytes = up_bytes + cost["up_bytes"], down_bytes + cost["down_bytes"]
        training_steps += cost["training_steps"]
        for client in ordered:
            h = histories[client]
            longest_wait[client] = max(longest_wait[client], sim_seconds - (h.last_participation_sim_seconds or 0.0))
            histories[client] = replace(h, participations=h.participations + 1,
                last_participation_sim_seconds=sim_seconds, last_observed_train_loss=losses[client],
                last_observed_train_loss_rms=rms[client])
        # Extract only the six output-bias components already resident at server.
        # The opted-in selector charge includes extraction/observe even in warmup.
        class_gradient = ({c: client_controls[c]["2.bias"].detach().tolist() for c in ordered}
                          if paid_class_feedback else {})
        head_updates = extract_head_updates(state, ordered, updates) if paid_head_feedback else {}
        policy.observe(RoundFeedback(tuple(selected), sim_seconds, losses, rms, class_gradient, head_updates, gradient_moments, head_forecasts, control_residuals))
        logs.append({"round": completed, "selected_clients": selected, "sim_seconds_used": sim_seconds,
                     "up_bytes": up_bytes, "down_bytes": down_bytes, "training_steps": training_steps,
                     "mean_local_loss": sum(losses.values()) / len(losses), "selector_seconds": extra,
                     "synchronization_wait_seconds": cost["synchronization_wait_seconds"]})
        if paid_head_forecast:
            logs[-1].update(forecast_auxiliary_head_steps=count*config["training"]["local_steps"],
                           forecast_local_reference_seconds=effective_cost["reference_local_extra_seconds"])
        if paid_control_residual:
            logs[-1].update(control_residual_local_reference_seconds=effective_cost["reference_local_extra_seconds"],
                           control_residual_full_training_examples=sum(by_id[c].train_examples for c in ordered),
                           control_residual_full_gradient_passes=count,
                           control_residual_mean=sum(control_residuals.values())/count)
        if dynamic_work:
            logs[-1].update(requested_head_forecast=paid_head_forecast,
                           dynamic_selector_cost_units=selector_units)
        if completed % 50 == 0:
            save()
    metrics = evaluate(model, dataset)
    if capture_curve and stop_reason == "simulated_budget" and len(curve) < 4:
        curve.append({"budget_fraction": 1.0, "time_point": budget_seconds,
                      "completed_rounds": completed, "sim_seconds_used": sim_seconds, "metrics": metrics})
    for c, h in histories.items():
        longest_wait[c] = max(longest_wait[c], sim_seconds - (h.last_participation_sim_seconds or 0.0))
    saved = snapshot()
    save()
    return {"state": saved, "summary": {"purpose": "fixed_budget_research" if max_rounds is None else "short_federated_pipeline_validation",
        "method": "scaffold" if scaffold else ("fedprox_u" if proximal_mu else "fedavg_u"),
        "scenario": dataset.scenario, "completed_rounds": completed, "stop_reason": stop_reason,
        "sim_seconds_used": sim_seconds, "budget_sim_seconds": budget_seconds,
        "up_bytes": up_bytes, "down_bytes": down_bytes, "training_steps": training_steps,
        "wall_seconds": saved["wall_seconds"], "cpu_seconds": saved["cpu_seconds"],
        "initial_mean_client_macro_f1": initial_metrics["mean_client_macro_f1"],
        "mean_client_macro_f1": metrics["mean_client_macro_f1"], "evaluation_scope": metrics["scope"],
        "validation_clients": metrics["num_clients"], "per_client_metrics": metrics["clients"],
        "tail_20_percent_macro_f1": metrics["tail_20_percent_macro_f1"],
        "pooled_macro_f1": metrics["pooled_macro_f1"], "curve": curve,
        "participations": {c: h.participations for c, h in histories.items()}, "longest_wait_seconds": longest_wait,
        "speed_multipliers": {c.client_id: c.compute_time_multiplier for c in infos},
        "synchronization_wait_seconds": sum(row["synchronization_wait_seconds"] for row in logs)}}
