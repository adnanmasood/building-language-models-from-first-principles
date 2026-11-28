"""Measured pretraining, guarded scaling forecasts, and modern-model experiments.

Large runs are explicit configurations. A small smoke run never authorizes or
silently launches the flagship. Interrupted runs retain interrupted status and
do not replace completed episode evidence.
"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from ..data.split import document_hash, ordered_documents_hash
from ..eval.bpb import evaluate_bpb
from ..eval.scaling import bootstrap_scaling, write_prediction, record_flagship_start, _committed_prediction
from ..experiment import load_corpus, load_tokenizer, read_documents, save_episode_result, seed_all
from ..infer.decode_bench import benchmark_decode
from ..infer.quantize import quantize_int8, nvfp4_capability
from ..models.gpt import GPT, GPTConfig
from ..models.gpt3_configs import get_config, parameter_counts, LADDER_SPECS, FLAGSHIP_NAME
from ..models.modern import staircase_configs
from ..provenance import RunRecord, write_json
from ..train.checkpoint import load_checkpoint
from ..train.loop import train_model, train_shards
from ..train.precision import precision_report
from ..viz.theme import apply_drm_theme, COLORS
from .early import _training, _figure, _row


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""): digest.update(chunk)
    return digest.hexdigest()


def _inputs(config, root, record):
    data = config.get("data", {})
    manifest_path = data.get("shards_manifest")
    if not manifest_path:
        train, validation, tokenizer, metadata = load_corpus(config, root)
        manifest = None
        metadata["training_fingerprint"] = metadata["train_document_hashes_sha256"]
    else:
        if not data.get("validation_jsonl") or not data.get("tokenizer"):
            raise ValueError("shard training requires validation_jsonl and tokenizer")
        manifest_path = root / manifest_path
        manifest = json.loads(manifest_path.read_text())
        if manifest["split"] != "train":
            raise ValueError("training requires a train-split shard manifest")
        tokenizer_source = root / data["tokenizer"]
        declared_tokenizer_hash = manifest.get("tokenizer_sha256")
        actual_tokenizer_hash = _sha(tokenizer_source)
        if declared_tokenizer_hash is None and config["tier"] != "smoke":
            raise ValueError("non-smoke shards require a tokenizer_sha256 identity in the manifest")
        if declared_tokenizer_hash is not None and declared_tokenizer_hash != actual_tokenizer_hash:
            raise ValueError("shard tokenizer_sha256 differs from the supplied tokenizer mapping")
        tokenizer = load_tokenizer(tokenizer_source)
        if tokenizer.vocab_size != manifest["vocab_size"] or tokenizer.eot_id != manifest["eot_id"]:
            raise ValueError("tokenizer and shard vocabulary/boundaries differ")
        validation = read_documents(root / data["validation_jsonl"])
        if not validation: raise ValueError("validation corpus is empty")
        if manifest["document_hash_kind"] == "raw_utf8":
            val_hashes = {document_hash(text) for text in validation}
        elif manifest["document_hash_kind"] == "token_ids_uint32_le":
            val_hashes = {hashlib.sha256(np.asarray(tokenizer.encode(text), dtype="<u4").tobytes()).hexdigest()
                          for text in validation}
        else:
            raise ValueError("unknown document hash domain; cannot audit exact overlap")
        overlap = {row["sha256"] for row in manifest["documents"]} & val_hashes
        if overlap: raise ValueError(f"{len(overlap)} validation documents occur in training shards")
        train = None
        metadata = {"kind": data.get("dataset", "prepared token shards"),
                    "publication_eligible": config["tier"] != "smoke",
                    "train_manifest": str(manifest_path), "training_fingerprint": _sha(manifest_path),
                    "train_documents": len(manifest["documents"]), "train_tokens_available": manifest["tokens"] - 1,
                    "validation_documents": len(validation),
                    "validation_bytes": sum(len(text.encode("utf-8")) for text in validation),
                    "validation_sha256": hashlib.sha256("".join(validation).encode("utf-8")).hexdigest(),
                    "validation_documents_sha256": ordered_documents_hash(validation),
                    "vocab_size": tokenizer.vocab_size, "exact_document_overlap": 0,
                    "near_duplicate_audit": "not inferred from exact hashes; separate analysis required",
                    "shard_tokenizer_identity_verified": declared_tokenizer_hash is not None,
                    "shard_tokenizer_identity_note": ("exact serialized tokenizer SHA256 verified" if declared_tokenizer_hash is not None
                        else "SMOKE ONLY: fixture manifest omitted tokenizer identity; not publication eligible"),
                    "source": manifest.get("source", {})}
    tokenizer_path = record.directory / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    metadata["tokenizer_sha256"] = _sha(tokenizer_path)
    metadata["implementation_sha256"] = json.loads((record.directory / "env.json").read_text())["source_sha256"]
    write_json(record.directory / "corpus.json", metadata)
    return {"train": train, "validation": validation, "tokenizer": tokenizer,
            "metadata": metadata, "manifest": manifest,
            "manifest_path": root / manifest_path if manifest_path else None}


def _resolve_model(spec, tokenizer, config):
    context = config.get("training", {}).get("context_length", 32 if config["tier"] == "smoke" else 2048)
    if spec is None:
        spec = ({"context_length": context, "d_model": 16, "n_layers": 1, "n_heads": 4, "use_sdpa": True}
                if config["tier"] == "smoke" else "drm-gpt-125m")
    if isinstance(spec, str):
        name = spec
        model_config = get_config(spec, vocab_size=tokenizer.vocab_size, context_length=context)
    elif isinstance(spec, dict):
        options = dict(spec.get("config", spec))
        name = options.pop("name", spec.get("name"))
        options.setdefault("vocab_size", tokenizer.vocab_size)
        options.setdefault("context_length", context)
        options.setdefault("d_model", 16)
        options.setdefault("n_layers", 1)
        options.setdefault("n_heads", 4)
        model_config = GPTConfig(**options)
        name = name or f"drm-gpt-{parameter_counts(model_config)['params_total']}p"
    else:
        raise TypeError("model must be a named size or GPTConfig mapping")
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model vocabulary differs from tokenizer")
    return name, model_config


def _protocol(inputs, model_config, config):
    cfg = _training(config, context_length=model_config.context_length,
                    eot_id=inputs["tokenizer"].eot_id)
    recipe = {key: getattr(model_config, key) for key in
              ("context_length", "vocab_size", "position", "norm", "norm_eps", "prenorm", "activation",
               "dropout", "bias", "tie_embeddings", "qk_norm", "use_mlp", "residual", "use_sdpa")}
    recipe["kv_heads_per_query_head"] = (model_config.n_kv_heads or model_config.n_heads) / model_config.n_heads
    recipe["ffn_width_rule"] = (f"explicit_ratio_{model_config.d_ff / model_config.d_model:.17g}"
                                if model_config.d_ff is not None else
                                "ceil_8d_over_3_to_multiple_64" if model_config.activation == "swiglu" else "4d")
    recipe["rope_base"] = model_config.rope_base
    payload = {"parameter_definition": "total_trainable", "attention_pattern": "dense_causal_document_isolated",
               "tokenizer_sha256": inputs["metadata"]["tokenizer_sha256"],
               "training_fingerprint": inputs["metadata"]["training_fingerprint"],
               "validation_sha256": inputs["metadata"]["validation_sha256"],
               "validation_documents_sha256": inputs["metadata"]["validation_documents_sha256"],
               "implementation_sha256": inputs["metadata"]["implementation_sha256"],
               "model_recipe": recipe, "precision": cfg.precision,
               "learning_rate": cfg.learning_rate, "weight_decay": cfg.weight_decay,
               "warmup_steps": cfg.warmup_steps, "min_lr_ratio": cfg.min_lr_ratio,
               "batch_tokens": cfg.batch_size * cfg.context_length * cfg.gradient_accumulation,
               "grad_clip": cfg.grad_clip, "optimizer": "AdamW", "schedule": "warmup_cosine",
               "tokens_per_parameter": config.get("tokens_per_parameter", 20.0),
               "seed": cfg.seed, "budget_rule": "20N_actual_total" if config["tier"] == "spark" else "configured_lesson_steps"}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def _training_plan(model_config, config, inputs, target_tokens=None):
    """Validate budgets before model allocation or recording a flagship start."""
    cfg = _training(config, context_length=model_config.context_length, eot_id=inputs["tokenizer"].eot_id)
    counts = parameter_counts(model_config)
    if target_tokens is None:
        target_tokens = config.get("target_tokens")
    if target_tokens is None and config["tier"] == "spark":
        target_tokens = round(float(config.get("tokens_per_parameter", 20.0)) * counts["params_total"])
    if target_tokens is not None:
        if target_tokens < 1: raise ValueError("target_tokens must be positive")
        cfg = replace(cfg, steps=math.ceil(target_tokens / (cfg.batch_size * cfg.context_length * cfg.gradient_accumulation)))
    cfg.validate()
    if inputs["manifest"] is not None:
        budget = cfg.steps * cfg.batch_size * cfg.context_length * cfg.gradient_accumulation
        available = inputs["manifest"]["tokens"] - 1
        if budget > available and not config.get("allow_repeat_dataset", False):
            raise ValueError(f"requested {budget} tokens but shards contain {available}; prepare more data or explicitly allow_repeat_dataset")
    if config["tier"] == "spark" and inputs["manifest"] is None:
        raise ValueError("production Spark training requires prepared shards")
    return cfg, target_tokens


def _train_variant(name, model_config, config, inputs, record, *, resume=None,
                   stop_after=None, target_tokens=None, on_train_start=None, checkpoint_metadata=None):
    cfg, target_tokens = _training_plan(model_config, config, inputs, target_tokens)
    counts = parameter_counts(model_config)
    if resume:
        checkpoint = load_checkpoint(resume)
        if checkpoint.get("model_config") != model_config.to_dict():
            raise ValueError("resume checkpoint architecture differs from configured model")
        if checkpoint_metadata is not None and checkpoint.get("experiment") != checkpoint_metadata:
            raise ValueError("resume checkpoint experiment lineage differs from this campaign")
        del checkpoint
    seed_all(config.get("seed", 42))
    model = GPT(model_config)
    folder = record.directory / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    provenance = {"run_id": record.run_id,
               "implementation_sha256": inputs["metadata"]["implementation_sha256"],
               "tokenizer_sha256": inputs["metadata"]["tokenizer_sha256"],
               "training_fingerprint": inputs["metadata"]["training_fingerprint"],
               "validation_sha256": inputs["metadata"]["validation_sha256"],
               "validation_documents_sha256": inputs["metadata"]["validation_documents_sha256"],
               "model_config": model_config.to_dict(), "experiment": checkpoint_metadata}
    write_json(folder / "provenance.json", provenance)
    training = (train_shards(model, inputs["manifest_path"], cfg, folder, resume=resume, stop_after=stop_after,
                            on_train_start=on_train_start, checkpoint_metadata=checkpoint_metadata)
                if inputs["manifest"] is not None else
                train_model(model, [inputs["tokenizer"].encode(text) for text in inputs["train"]], cfg,
                            folder, resume=resume, stop_after=stop_after,
                            on_train_start=on_train_start, checkpoint_metadata=checkpoint_metadata))
    write_json(folder / "provenance.json", provenance)
    inputs["tokenizer"].save(folder / "tokenizer.json")
    row = _row(name, model, inputs["tokenizer"], inputs["validation"], folder, {"config": model_config.to_dict()},
               tokens_seen=training["tokens_seen"], training_seconds=sum(r["time_s"] for r in training["history"]),
               checkpoint=training["checkpoint"], evaluation_window=model_config.context_length)
    row.update(completed=training["completed"], target_tokens=target_tokens,
               target_steps=cfg.steps, actual_steps=training["step"],
               loss_nats_per_token=row["evaluation"]["nll_nats"] / row["evaluation"]["targets_scored"],
               model_config=model_config.to_dict(), training_config=vars(cfg),
               tokens_per_parameter_actual=training["tokens_seen"] / counts["params_total"],
               experiment=checkpoint_metadata,
               allowed_dataset_repetition=bool(config.get("allow_repeat_dataset", False)))
    write_json(folder / "result.json", row)
    return model, row, training


def _loss_figure(record, training, metadata, name, number="01"):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    history = training["history"]
    if history:
        ax.plot([row["tokens_seen"] for row in history], [row["loss"] for row in history])
    ax.set_xlabel("observed prediction targets processed")
    ax.set_ylabel("training cross-entropy (nats)")
    ax.set_title(f"Measured training trajectory: {name}")
    return _figure(record, number, fig, metadata)


def _part8(config, root, record, inputs):
    name, model_config = _resolve_model(config.get("model"), inputs["tokenizer"], config)
    name = config.get("model_name", name)
    model, row, training = _train_variant(name, model_config, config, inputs, record,
                        resume=root / config["resume"] if config.get("resume") else None,
                        stop_after=config.get("stop_after"))
    figure = _loss_figure(record, training, inputs["metadata"], name, "03")
    return {"models": [row], "training_history": training["history"], "figures": [figure],
            "protocol": _protocol(inputs, model_config, config), "experiment_complete": training["completed"],
            "capabilities": precision_report(config.get("training", {}).get("device", "cpu")),
            "pending_analyses": ["matched systems waterfall", "cross-hardware roofline study",
                                 "pinned HellaSwag reference comparison", "external power measurement"]}


def _validate_production_recipe(config, inputs):
    if config["tier"] == "spark":
        tokenizer = inputs["tokenizer"]
        if tokenizer.vocab_size != 50257 or getattr(tokenizer, "name", None) != "gpt2":
            raise ValueError("production scaling uses the verified GPT-2 tokenizer")
        if float(config.get("tokens_per_parameter", 20.0)) != 20.0:
            raise ValueError("the production ladder protocol requires 20 tokens per actual total parameter")
        if config.get("target_tokens") is not None:
            raise ValueError("production ladder and flagship budgets derive from 20N, not a fixed target_tokens override")


def _part9(config, root, record, inputs):
    if config.get("launch_flagship", False):
        return _launch_flagship(config, root, record, inputs)
    _validate_production_recipe(config, inputs)
    smoke = config["tier"] == "smoke"
    defaults = [{"d_model": width, "n_layers": 1, "n_heads": 4, "use_sdpa": True}
                for width in [8, 12, 16, 24, 32, 48]] if smoke else list(LADDER_SPECS)
    specs = config.get("ladder", defaults)
    if len(specs) < 4: raise ValueError("scaling requires at least four distinct model sizes")
    if config.get("resume"):
        raise ValueError("ladder resume requires per-rung ladder_resumes mapping, not one ambiguous checkpoint")
    rows, histories, protocol = [], {}, None
    resolved = [_resolve_model(spec, inputs["tokenizer"], config) for spec in specs]
    if len({name for name, _ in resolved}) != len(resolved):
        raise ValueError("ladder model names must be unique")
    for name, model_config in resolved:
        if config["tier"] == "spark" and model_config.context_length != 2048:
            raise ValueError("production ladder context must be 2048")
        actual_protocol = _protocol(inputs, model_config, config)
        if protocol is None: protocol = actual_protocol
        if actual_protocol != protocol:
            raise ValueError("ladder model/data/training protocols differ")
        _training_plan(model_config, config, inputs)
    default_target = (dict(resolved[0][1].to_dict(), d_model=64, n_layers=2, n_heads=4,
                           n_kv_heads=None, d_ff=None) if smoke else FLAGSHIP_NAME)
    target_name, target_config = _resolve_model(config.get("forecast_target", default_target), inputs["tokenizer"], config)
    if _protocol(inputs, target_config, config) != protocol:
        raise ValueError("forecast target protocol differs from fitted ladder")
    if config["tier"] == "spark" and (target_name != FLAGSHIP_NAME or target_config != get_config(FLAGSHIP_NAME)):
        raise ValueError("production forecast target must be the canonical flagship configuration")
    for name, model_config in resolved:
        resume = config.get("ladder_resumes", {}).get(name)
        model, row, training = _train_variant(name, model_config, config, inputs, record,
                    resume=root / resume if resume else None, stop_after=config.get("stop_after"))
        rows.append(row); histories[name] = training["history"]
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        if not training["completed"]:
            return {"models": rows, "training_history": histories, "protocol": protocol,
                    "experiment_complete": False, "forecast": {"status": "pending_unfinished_rung"}, "figures": []}
    forecast = bootstrap_scaling([r["params_total"] for r in rows], [r["loss_nats_per_token"] for r in rows],
                                 parameter_counts(target_config)["params_total"],
                                 n_boot=int(config.get("bootstrap_samples", 20 if smoke else 200)), seed=config.get("seed", 42))
    rate = rows[0]["evaluation"]["targets_scored"] / (math.log(2) * rows[0]["evaluation"]["bytes_scored"])
    forecast.update(metric="heldout_cross_entropy_nats_per_token", predicted_bpb=forecast["predicted_loss"] * rate,
                    bpb_interval=[value*rate for value in forecast["interval"]],
                    protocol=protocol, target_model=target_name, target_model_config=target_config.to_dict(),
                    run_id=record.run_id, tier=config["tier"], publication_eligible=config["tier"] == "spark")
    default_prediction = root / "results" / "part09" / "prediction.json" if config["tier"] == "spark" else record.directory / "prediction.json"
    prediction_path = root / config["prediction_path"] if config.get("prediction_path") else default_prediction
    start_path = root / config.get("flagship_start_record", "results/part09/flagship-start.json")
    if config["tier"] != "spark": start_path = record.directory / "demonstration-target-start.json"
    sealed = write_prediction(prediction_path, forecast, start_path)
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = np.array([r["params_total"] for r in rows])
    losses = np.array([r["loss_nats_per_token"] for r in rows])
    ax.scatter(sizes, losses, color=COLORS["teal"], label="measured ladder")
    xs = np.geomspace(sizes.min(), forecast["target_params_total"], 100)
    fit = forecast["fit"]
    ax.plot(xs, fit["E"] + fit["A"] / xs**fit["alpha"], color=COLORS["history"])
    predicted, interval = forecast["predicted_loss"], forecast["interval"]
    ax.plot([forecast["target_params_total"]]*2, interval, color=COLORS["warning"], linewidth=3)
    ax.scatter([forecast["target_params_total"]], [predicted], marker="D", color=COLORS["warning"])
    ax.annotate("forecast (untrained target)", (forecast["target_params_total"], predicted),
                xytext=(-10, 10), textcoords="offset points", ha="right", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("actual total parameters"); ax.set_ylabel("held-out cross-entropy (nats/token)")
    ax.set_title("Measured ladder and pre-start conditional forecast")
    figure = _figure(record, "01", fig, inputs["metadata"])
    return {"models": rows, "training_history": histories, "protocol": protocol, "forecast": sealed,
            "prediction_path": str(prediction_path), "figures": [figure], "experiment_complete": True,
            "flagship_launched": False, "next_action": "commit exact eligible prediction before separate guarded flagship launch",
            "pending_analyses": ["induction-head training study", "contiguous-document ICL panel", "few-shot evaluation"]}


def _launch_flagship(config, root, record, inputs):
    if config["tier"] != "spark":
        raise ValueError("flagship launch requires explicit spark tier and a production forecast")
    _validate_production_recipe(config, inputs)
    prediction_path = root / config.get("prediction_path", "results/part09/prediction.json")
    if not prediction_path.is_file():
        raise RuntimeError("precommitted prediction is required before flagship allocation or training")
    prediction = json.loads(prediction_path.read_text())
    if not prediction.get("publication_eligible") or prediction.get("tier") != "spark":
        raise RuntimeError("a smoke/lesson forecast cannot authorize the production flagship")
    name, model_config = _resolve_model(config.get("model", FLAGSHIP_NAME), inputs["tokenizer"], config)
    if name != FLAGSHIP_NAME or model_config != get_config(FLAGSHIP_NAME):
        raise ValueError("flagship must use its canonical named configuration and 2048 context")
    if prediction["target_model_config"] != model_config.to_dict() or prediction["protocol"] != _protocol(inputs, model_config, config):
        raise RuntimeError("flagship architecture or corpus/training protocol differs from committed forecast")
    _training_plan(model_config, config, inputs)
    if config.get("stop_after") is not None and config["stop_after"] < 1:
        raise ValueError("flagship stop_after must allow at least its first update")
    _committed_prediction(prediction_path)
    start_path = root / config.get("flagship_start_record", "results/part09/flagship-start.json")
    started = None
    if config.get("resume"):
        if not start_path.is_file(): raise RuntimeError("resume requires the original flagship start record")
        started = json.loads(start_path.read_text())
        if started["prediction_sha256"] != _sha(prediction_path) or not started.get("commit_verified"):
            raise RuntimeError("forecast provenance changed since flagship start")
    elif start_path.exists():
        raise RuntimeError("flagship already has a start record; resume its lineage-bound checkpoint")
    experiment = {"campaign_id": started["run_id"] if started else record.run_id,
                  "prediction_sha256": _sha(prediction_path),
                  "prediction_commit": started["prediction_commit"] if started else None,
                  "protocol_sha256": prediction["protocol"]["sha256"],
                  "implementation_sha256": prediction["protocol"]["implementation_sha256"]}
    def seal_start():
        nonlocal started
        started = record_flagship_start(start_path, prediction_path, record.run_id)
        experiment["prediction_commit"] = started["prediction_commit"]
    model, row, training = _train_variant(name, model_config, config, inputs, record,
                    resume=root / config["resume"] if config.get("resume") else None,
                    stop_after=config.get("stop_after"), on_train_start=None if started else seal_start,
                    checkpoint_metadata=experiment)
    figure = _loss_figure(record, training, inputs["metadata"], name, "flagship")
    return {"models": [row], "training_history": training["history"], "flagship_start": started,
            "protocol": prediction["protocol"], "experiment_complete": training["completed"],
            "figures": [figure], "flagship_launched": True}


def _forecast_check(config, root, inputs):
    checkpoint_path = config.get("flagship_checkpoint")
    prediction_path = root / config.get("prediction_path", "results/part09/prediction.json")
    if not checkpoint_path or not prediction_path.is_file():
        return {"status": "pending", "reason": "requires actual flagship_checkpoint and sealed prediction"}
    prediction = json.loads(prediction_path.read_text())
    start_path = root / config.get("flagship_start_record", "results/part09/flagship-start.json")
    if not prediction.get("publication_eligible") or prediction.get("tier") != "spark" or not start_path.is_file():
        raise ValueError("flagship comparison requires a production forecast and its verified pre-start record")
    started = json.loads(start_path.read_text())
    if started.get("prediction_sha256") != _sha(prediction_path) or not started.get("commit_verified"):
        raise ValueError("forecast provenance does not match the verified pre-start record")
    if prediction.get("protocol", {}).get("validation_sha256") != inputs["metadata"]["validation_sha256"]:
        raise ValueError("flagship evaluation corpus differs from the forecast")
    if prediction["protocol"].get("validation_documents_sha256") != inputs["metadata"]["validation_documents_sha256"]:
        raise ValueError("flagship evaluation document boundaries or order differ from the forecast")
    if prediction["protocol"].get("tokenizer_sha256") != inputs["metadata"]["tokenizer_sha256"]:
        raise ValueError("flagship evaluation tokenizer differs from the forecast")
    checkpoint_path = root / checkpoint_path
    provenance_path = checkpoint_path.parent / "provenance.json"
    if not provenance_path.is_file():
        raise ValueError("flagship checkpoint requires its original model provenance sidecar")
    provenance = json.loads(provenance_path.read_text())
    for key in ("implementation_sha256", "tokenizer_sha256", "training_fingerprint", "validation_sha256", "validation_documents_sha256"):
        if provenance.get(key) != prediction["protocol"].get(key):
            raise ValueError(f"flagship checkpoint {key} differs from the forecast")
    state = load_checkpoint(checkpoint_path)
    expected_experiment = {"campaign_id": started["run_id"], "prediction_sha256": _sha(prediction_path),
                           "prediction_commit": started["prediction_commit"],
                           "protocol_sha256": prediction["protocol"]["sha256"],
                           "implementation_sha256": prediction["protocol"]["implementation_sha256"]}
    if state.get("experiment") != expected_experiment:
        raise ValueError("flagship checkpoint experiment lineage differs from the verified pre-start campaign")
    if state.get("model_config") != prediction["target_model_config"]:
        raise ValueError("flagship checkpoint architecture differs from forecast target")
    if state["step"] != state["config"]["steps"]:
        raise ValueError("flagship checkpoint has not reached its planned final step")
    if state.get("data_state", {}).get("manifest_sha256") != prediction["protocol"]["training_fingerprint"]:
        raise ValueError("flagship checkpoint was trained on a different corpus manifest")
    expected = prediction["protocol"]
    checkpoint_config = state["config"]
    for key in ("precision", "learning_rate", "weight_decay", "warmup_steps", "min_lr_ratio", "grad_clip", "seed"):
        if checkpoint_config[key] != expected[key]:
            raise ValueError(f"flagship checkpoint training {key} differs from the forecast")
    batch_tokens = checkpoint_config["batch_size"] * checkpoint_config["context_length"] * checkpoint_config["gradient_accumulation"]
    if batch_tokens != expected["batch_tokens"]:
        raise ValueError("flagship checkpoint batch protocol differs from the forecast")
    if state["tokens_seen"] < 20 * parameter_counts(GPTConfig(**state["model_config"]))["params_total"]:
        raise ValueError("flagship checkpoint has not reached the prescribed 20N token budget")
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    model.to(config.get("training", {}).get("device", "cpu"))
    evaluation = evaluate_bpb(model, inputs["tokenizer"], inputs["validation"])
    actual_loss = evaluation["nll_nats"] / evaluation["targets_scored"]
    return {"status": "measured", "checkpoint": str(root / checkpoint_path), "evaluation": evaluation,
            "actual_loss": actual_loss, "predicted_loss": prediction["predicted_loss"],
            "interval": prediction["interval"], "inside_conditional_interval": prediction["interval"][0] <= actual_loss <= prediction["interval"][1],
            "prediction_sha256": _sha(prediction_path), "metric": prediction["metric"]}


def _part10(config, root, record, inputs):
    name, base_config = _resolve_model(config.get("model"), inputs["tokenizer"], config)
    variants = staircase_configs(base_config, n_kv_heads=config.get("n_kv_heads"))
    if config.get("resume"):
        raise ValueError("staircase resume requires a per-stage staircase_resumes mapping")
    rows, histories, decode, quantization = [], {}, {}, {}
    target_tokens = config.get("staircase_tokens", 1_000_000_000 if config["tier"] == "spark" else None)
    for step, variant in variants:
        variant_name = f"{name}-{step}"
        resume = config.get("staircase_resumes", {}).get(step)
        model, row, training = _train_variant(variant_name, variant, config, inputs, record,
                    resume=root / resume if resume else None, stop_after=config.get("stop_after"), target_tokens=target_tokens)
        rows.append(row); histories[step] = training["history"]
        if not training["completed"]:
            return {"models": rows, "training_history": histories, "experiment_complete": False,
                    "figures": [], "pending_analyses": ["remaining staircase variants"]}
        prompt = [inputs["tokenizer"].eot_id] + inputs["tokenizer"].encode(inputs["validation"][0])[:3]
        new_tokens = min(int(config.get("decode_tokens", 4 if config["tier"] == "smoke" else 32)),
                         variant.context_length - len(prompt) + 1)
        if new_tokens < 2: raise ValueError("decode experiment requires room for at least two generated tokens")
        decode[step] = benchmark_decode(model, prompt, new_tokens=new_tokens, warmup=1,
                                       repeats=int(config.get("decode_repeats", 1 if config["tier"] == "smoke" else 3)),
                                       bandwidth_gb_s=config.get("bandwidth_gb_s"))
        if step == "qknorm":
            quantized, report = quantize_int8(model)
            qeval = evaluate_bpb(quantized, inputs["tokenizer"], inputs["validation"])
            quantization = {"int8": {"conversion": report, "evaluation": qeval,
                            "bpb_delta_from_float": qeval["bpb"] - row["bpb"],
                            "decode": benchmark_decode(quantized, prompt, new_tokens=new_tokens, warmup=1,
                                      repeats=int(config.get("decode_repeats", 1 if config["tier"] == "smoke" else 3)))},
                            "nvfp4": nvfp4_capability(), "float_baseline_dtype": str(next(model.parameters()).dtype)}
            del quantized
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    comparison = _forecast_check(config, root, inputs)
    from matplotlib import pyplot as plt
    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    stages = [stage for stage, _ in variants]
    axes[0].plot(stages, [r["bpb"] for r in rows], marker="o")
    axes[0].set_ylabel("held-out bits per byte")
    axes[1].plot(stages, [r["params_total"] for r in rows], marker="o")
    axes[1].set_ylabel("actual total parameters")
    for ax in axes: ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Measured cumulative architecture changes; WSD excluded", y=.92)
    figures.append(_figure(record, "03", fig, inputs["metadata"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].bar(stages, [decode[stage]["median_decode_tokens_per_second"] for stage in stages], color=COLORS["teal"])
    axes[0].set_ylabel("measured cached decode tokens/second")
    axes[1].bar(["float", "INT8\nstorage"], [decode["qknorm"]["median_decode_tokens_per_second"],
                 quantization["int8"]["decode"]["median_decode_tokens_per_second"]], color=[COLORS["teal"], COLORS["flow"]])
    axes[1].set_ylabel("measured decode tokens/second")
    for ax in axes: ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Observed inference speed; INT8 uses floating-point dequantization", y=.92)
    figures.append(_figure(record, "04", fig, inputs["metadata"]))
    if comparison["status"] == "measured":
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter([0, 1], [comparison["predicted_loss"], comparison["actual_loss"]], color=[COLORS["history"], COLORS["teal"]])
        ax.plot([0, 0], comparison["interval"], color=COLORS["history"], linewidth=3)
        ax.set_xticks([0, 1], ["pre-start forecast", "observed flagship"])
        ax.set_ylabel("held-out cross-entropy (nats/token)")
        figures.append(_figure(record, "01", fig, inputs["metadata"]))
    return {"models": rows, "training_history": histories, "decode": decode,
            "quantization": quantization, "forecast_comparison": comparison, "figures": figures,
            "experiment_complete": True, "staircase_protocol": "same seed, corpus, schedule horizon and token budget; cumulative architecture changes; actual counts reported",
            "pending_analyses": ["matched WSD versus cosine schedule ablation", "five-task pinned benchmark comparison", "memorization and contamination audit",
                                 "frontier state-dict inspection", "clean release installation and publication"]}


def run_pretraining(part: int, config: dict, root: Path):
    if part not in {8, 9, 10}: raise ValueError("run_pretraining handles Parts 8–10")
    if config.get("experiment") == "schedule_ablation":
        raise ValueError("schedule_ablation configurations require python -m drm.episodes.schedules, not the architecture-staircase entry point")
    if config.get("training", {}).get("schedule", "cosine") != "cosine":
        raise ValueError("pretraining/scaling/staircase protocols require cosine; use python -m drm.episodes.schedules for independent WSD comparisons")
    root = Path(root)
    config = dict(config, part=part, tier=config.get("tier", "smoke"))
    seed_all(config.get("seed", 42)); apply_drm_theme()
    record = RunRecord(root, part, config["tier"], config)
    try:
        inputs = _inputs(config, root, record)
        result = {8: _part8, 9: _part9, 10: _part10}[part](config, root, record, inputs)
        result.update(corpus=inputs["metadata"], data=inputs["metadata"], experiment_version=1)
        if not result["experiment_complete"]:
            result.update(run_id=record.run_id, tier=config["tier"], part=part)
            write_json(record.directory / "metrics.json", result)
            write_json(record.directory / "status.json", {"status": "interrupted", "run_id": record.run_id,
                       "reason": "configured stop_after reached before the full schedule completed"})
            return result
        result["publication_ready"] = False  # core chapter analyses and external checks are explicit above
        return save_episode_result(record, result, f"Part {part}: measured pretraining experiments")
    except Exception as exc:
        write_json(record.directory / "status.json", {"status": "failed", "run_id": record.run_id,
                   "error_type": type(exc).__name__, "error": str(exc)})
        raise
