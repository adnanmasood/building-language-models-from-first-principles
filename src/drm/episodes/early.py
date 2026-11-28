"""Actual count, gradient, representation, and recurrence experiments (Parts 1–4).

Smoke runs use original tiny fixtures and carry an explicit nonpublication stamp.
Lesson runs require prepared corpora. Plot values always come from this run;
expected pedagogical outcomes are never synthesized.
"""
import copy
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from ..autograd import TensorValue
from ..data import fixtures
from ..data.memory_task import memory_gap
from ..eval.bpb import evaluate_bpb
from ..experiment import load_corpus, save_episode_result, seed_all
from ..models.base import Sampler
from ..models.ngram import Unigram, Bigram, AddKBigram, KneserNey, OpenVocabKneserNey
from ..models.mlp import BigramNN, MLPLM
from ..models.rnn import RecurrentLM
from ..provenance import RunRecord, write_json
from ..tokenizers.chars import CharTokenizer
from ..train.loop import TrainConfig, train_model
from ..train.throughput import synchronize
from ..viz.theme import apply_drm_theme, stamp_figure, save_figure, COLORS


def _training(config, **overrides):
    allowed = {field.name for field in fields(TrainConfig)}
    supplied = config.get("training", {})
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError(f"unknown training fields: {sorted(unknown)}")
    values = dict(seed=config.get("seed", 42), steps=12 if config.get("tier", "smoke") == "smoke" else 300,
                  batch_size=4, context_length=32, learning_rate=.02, log_every=100,
                  checkpoint_every=0)
    values.update(supplied)
    values.update(overrides)
    return TrainConfig(**values)


def _figure(record, number, fig, metadata, *, tier=None):
    environment = json.loads((record.directory / "env.json").read_text())
    stamp_figure(fig, part=record.config["part"], figure=number, run_id=record.run_id,
                 commit=environment.get("git_commit") or "uncommitted",
                 heldout_sha256=metadata.get("validation_sha256", "not-applicable"),
                 tier=tier or record.config["tier"])
    path = record.directory / "figures" / f"Figure_{number}.png"
    save_figure(fig, path)
    return str(path)


def _count_artifact(model, folder, constructor, tokenizer):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "checkpoint.pt"
    torch.save({"schema_version": 1, "model": model.state_dict(),
                "model_class": f"{type(model).__module__}.{type(model).__name__}",
                "constructor": constructor, "trained_by": "count estimation"}, path)
    tokenizer.save(folder / "tokenizer.json")
    return str(path)


def _row(name, model, tokenizer, validation, folder, constructor, *, tokens_seen,
         training_seconds, checkpoint, evaluation_window=1024):
    evaluation = evaluate_bpb(model, tokenizer, validation, context_length=evaluation_window)
    return {"model": name, "params_total": model.num_params(),
            "params_nonembed": model.num_params(include_embeddings=False),
            "tokens_seen": int(tokens_seen), "bpb": evaluation["bpb"], "evaluation": evaluation,
            "context_tokens": getattr(model, "context_length", None), "vocab_size": tokenizer.vocab_size,
            "training_seconds": training_seconds, "checkpoint": str(checkpoint),
            "tokenizer": str(folder / "tokenizer.json"), "constructor": constructor}


def _bpb_bars(ax, rows, title):
    values = [row["bpb"] for row in rows]
    finite = [float(v) for v in values if isinstance(v, (float, int)) and math.isfinite(v)]
    ceiling = max(finite, default=1) * 1.2
    for index, (row, value) in enumerate(zip(rows, values)):
        finite_value = isinstance(value, (float, int)) and math.isfinite(value)
        ax.bar(index, value if finite_value else ceiling, color=COLORS["teal"] if finite_value else COLORS["warning"],
               hatch=None if finite_value else "//", alpha=.9)
        ax.text(index, (value if finite_value else ceiling) + ceiling * .02,
                f"{value:.3f}" if finite_value else "∞", ha="center", va="bottom", fontsize=9)
    labels = [row["model"].removeprefix("drm-").replace("-", "\n", 1) for row in rows]
    ax.set_xticks(range(len(rows)), labels, fontsize=8)
    ax.set_ylabel("bits per UTF-8 byte")
    ax.set_title(title)
    ax.set_ylim(0, ceiling * 1.2)


def _scoreboard(record, rows, metadata):
    from matplotlib import pyplot as plt
    previous = []
    for part in range(1, record.config["part"]):
        path = record.root / "results" / f"part{part:02d}" / f"latest-{record.config['tier']}.json"
        if path.exists():
            prior = json.loads(path.read_text())
            prior_data = prior.get("corpus", prior.get("data", {}))
            if prior_data.get("validation_sha256") == metadata.get("validation_sha256"):
                previous.extend(prior.get("models", []))
    current_names = {row["model"] for row in rows}
    all_rows = [r for r in previous if r.get("model") not in current_names] + rows
    fig, ax = plt.subplots(figsize=(max(8, .8 * len(all_rows)), 5))
    _bpb_bars(ax, all_rows, "Observed causal language-model scoreboard")
    for bar, row in zip(ax.patches, all_rows):
        if row["model"] not in current_names and not bar.get_hatch():
            bar.set_color(COLORS["history"])
    return _figure(record, "SB", fig, metadata)


def _decode_for_display(tokenizer, ids):
    try:
        return tokenizer.decode(ids), False
    except UnicodeDecodeError:
        raw = b"".join(tokenizer.id_to_bytes[int(i)] for i in ids if int(i) != tokenizer.eot_id)
        return raw.decode("utf-8", errors="replace"), True


PROMPTS = [
    "Once upon a time, there was a little red", "Lily wanted to build a rocket out of",
    "A small dog found a box beside", "The rain stopped, and Mia decided to",
    "Tom opened his book and saw", "The bird could not find its way",
    "In the garden, a seed began to", "Sam and his friend carried the",
    "A wooden boat floated toward", "When the sun came up, the cat",
    "Water freezes into ice when the temperature", "The capital city of France is",
    "A plant needs water and", "People use an umbrella when", "The moon appears in the",
    'She whispered, "Is anyone', "A B C D E F G", "cat -> cats, dog -> dogs, bird ->",
    "1 2 3 4 5", "red blue red blue red"
]


def _prompt_panel(root):
    path = root / "heldout" / "prompt_panel.json"
    proposed = {"schema_version": 1, "prompts": [{"id": f"p{i+1:02d}", "category":
                "story" if i < 10 else "factual" if i < 15 else "pattern", "text": text}
                for i, text in enumerate(PROMPTS)],
                "sampling": {"greedy_temperature": 0.0, "sample_temperature": .8,
                             "top_p": .95, "seed": 42}}
    if path.exists():
        data = json.loads(path.read_text())
        prompts = data["prompts"] if isinstance(data, dict) else data
        if len(prompts) != 20:
            raise ValueError("the fixed prompt panel must contain exactly 20 prompts")
        return prompts, path
    write_json(path, proposed)
    return proposed["prompts"], path


def _archive_samples(record, model, name, tokenizer, config):
    prompts, panel_path = _prompt_panel(record.root)
    n = int(config.get("sample_tokens", 20 if record.config["tier"] == "smoke" else 100))
    output = {"model": name, "run_id": record.run_id, "tier": record.config["tier"],
              "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
              "max_new_tokens": n, "seed": 42, "samples": []}
    for item in prompts:
        prompt = item if isinstance(item, str) else item["text"]
        ids = [tokenizer.eot_id] + tokenizer.encode(prompt)
        row = {"prompt": prompt}
        for label, temperature in [("greedy", 0.), ("sampled", .8)]:
            generated = model.generate(ids, n, Sampler(temperature=temperature, top_p=.95, seed=42))
            text, replaced = _decode_for_display(tokenizer, generated[len(ids):])
            row[label] = {"continuation": text, "invalid_utf8_replaced_for_display": replaced,
                          "token_ids": generated[len(ids):]}
        output["samples"].append(row)
    directory = record.directory / "samples"
    path = directory / f"{name}.json"
    write_json(path, output)
    md = f"# {name} prompt samples\n\nRun: `{record.run_id}`; tier: **{record.config['tier']}**.\n\n"
    for i, row in enumerate(output["samples"], 1):
        md += f"## {i}. {row['prompt']}\n\nGreedy:\n\n```text\n{row['greedy']['continuation']}\n```\n\nSampled:\n\n```text\n{row['sampled']['continuation']}\n```\n\n"
    (directory / f"{name}.md").write_text(md)
    return str(path)


def _names(config, root):
    path = config.get("data", {}).get("names_txt")
    names = [line.strip().lower() for line in (root / path).read_text().splitlines() if line.strip()] if path else fixtures.NAMES
    if any(any(c not in "abcdefghijklmnopqrstuvwxyz" for c in name) for name in names):
        raise ValueError("the 27-symbol names illustration requires lowercase ASCII names")
    tokenizer = CharTokenizer("abcdefghijklmnopqrstuvwxyz")
    return names, tokenizer, {"kind": "supplied names file" if path else "original smoke names fixture",
                              "path": path, "names": len(names), "publication_eligible": bool(path),
                              "source_sha256": hashlib.sha256((root / path).read_bytes()).hexdigest() if path else None}


def _part1(config, root, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    encoded = [tokenizer.encode(text) for text in train]
    rows, models = [], {}
    definitions = [("drm-unigram", Unigram, {}), ("drm-bigram", Bigram, {}),
                   ("drm-bigram-addk", AddKBigram, {"k": float(config.get("add_k", .1))}),
                   ("drm-kn5", KneserNey, {"order": 5, "discount": .75}),
                   ("drm-kn5-openvocab", OpenVocabKneserNey,
                    {"order": 5, "discount": .75, "continuation_alpha": float(config.get("kn_continuation_alpha", .1))})]
    for name, cls, kwargs in definitions:
        constructor = {"vocab_size": tokenizer.vocab_size, "eot_id": tokenizer.eot_id, **kwargs}
        start = time.perf_counter()
        model = cls(**constructor).fit(encoded)
        elapsed = time.perf_counter() - start
        folder = record.directory / "models" / name
        checkpoint = _count_artifact(model, folder, constructor, tokenizer)
        rows.append(_row(name, model, tokenizer, validation, folder, constructor,
                         tokens_seen=sum(len(d) + 1 for d in encoded), training_seconds=elapsed,
                         checkpoint=checkpoint))
        rows[-1]["checkpoint_storage_bytes"] = Path(checkpoint).stat().st_size
        rows[-1]["checkpoint_sha256"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        models[name] = model
    rng = np.random.default_rng(config.get("seed", 42))
    max_error = 0.
    for model in models.values():
        for _ in range(100):
            history = rng.integers(0, tokenizer.vocab_size, size=4).tolist()
            max_error = max(max_error, abs(float(model.probabilities(history).sum()) - 1))
    names, name_tokenizer, names_source = _names(config, root)
    name_model = AddKBigram(name_tokenizer.vocab_size, k=.1).fit([name_tokenizer.encode(n) for n in names])
    name_generator = torch.Generator().manual_seed(config.get("seed", 42))
    name_samples, sample_audit = [], []
    training_names = set(names)
    for _ in range(int(config.get("name_samples", 100))):
        ids = [0]
        sampled_ids = []
        for _ in range(30):
            token = int(torch.multinomial(name_model.probabilities(ids), 1, generator=name_generator))
            sampled_ids.append(token)
            if token == 0: break
            ids.append(token)
        name = name_tokenizer.decode(ids)
        name_samples.append(name)
        sample_audit.append({"index": len(name_samples), "text": name, "sampled_token_ids": sampled_ids,
                             "terminated_eot": sampled_ids[-1] == 0,
                             "truncated_at_limit": sampled_ids[-1] != 0,
                             "exact_training_match": name in training_names})
    sample_path = record.directory / "names_samples.json"
    write_json(sample_path, {"run_id": record.run_id, "seed": config.get("seed", 42),
               "max_sampled_tokens": 30, "eot_id": 0, "source": names_source, "samples": sample_audit})
    memorization = {"samples": len(name_samples), "exact_training_name_fraction":
                   sum(name in training_names for name in name_samples) / max(1, len(name_samples)),
                   "unique_generated_names": len(set(name_samples)), "examples": name_samples,
                   "source": names_source, "sample_archive": str(sample_path)}
    alphabet = ["EOT"] + name_tokenizer.characters
    previous = name_tokenizer.char_to_id["a"]
    next_ids = name_model.counts[previous].argsort(descending=True)[:5].tolist()
    normalization = {"previous": "a", "previous_id": previous,
                     "row_total": int(name_model.counts[previous].sum()), "k": .1, "vocab_size": 27,
                     "denominator": float(name_model.counts[previous].sum()) + 27 * .1,
                     "next_ids": next_ids, "counts": name_model.counts[previous, next_ids].tolist(),
                     "probabilities": name_model.probs[previous, next_ids].tolist()}
    counts_path = record.directory / "names_counts.json"
    write_json(counts_path, {"run_id": record.run_id, "source": names_source, "alphabet": alphabet,
               "counts": name_model.counts.tolist(), "probabilities": name_model.probs.tolist(),
               "add_k": .1, "normalization_example": normalization})
    shannon = []
    for name, model in models.items():
        correct1, correct5, total = 0, 0, 0
        for text in validation:
            history = [tokenizer.eot_id]
            for token in tokenizer.encode(text):
                top = model.probabilities(history).topk(min(5, tokenizer.vocab_size)).indices.tolist()
                correct1 += token == top[0]
                correct5 += token in top
                total += 1
                history.append(token)
                if total >= int(config.get("shannon_positions", 1000)): break
            if total >= int(config.get("shannon_positions", 1000)): break
        shannon.append({"model": name, "positions": total, "top1_accuracy": correct1 / total,
                        "top5_accuracy": correct5 / total, "human_trials": 0})
    figures = []
    fig, (ax, inset) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.4, 1]})
    image = ax.imshow(name_model.probs.numpy(), cmap="Blues", vmin=0)
    ax.set_xticks(range(27), alphabet, rotation=90, fontsize=7)
    ax.set_yticks(range(27), alphabet, fontsize=7)
    ax.set_xlabel("next character"); ax.set_ylabel("previous character")
    ax.set_title(f"Observed smoothed transition probabilities: {len(names)} names")
    ax.grid(False); fig.colorbar(image, ax=ax, fraction=.03, label="conditional probability")
    inset.axis("off")
    inset.set_title("Checked row normalization: previous 'a'")
    inset.text(.05, .87, "P(next | a) = (count(a,next) + 0.1) / (row total + 27 × 0.1)", fontsize=9, wrap=True)
    table = inset.table(cellText=[[alphabet[i], int(c), f"{p:.6f}"] for i, c, p in
                         zip(next_ids, normalization["counts"], normalization["probabilities"])],
                        colLabels=["next", "raw count", "smoothed P"], bbox=[.05, .25, .9, .5])
    table.auto_set_font_size(False); table.set_fontsize(9)
    inset.text(.05, .15, f"Row total = {normalization['row_total']:,}; denominator = {normalization['denominator']:,.1f}\nTop five outcomes shown; normalization uses all 27 symbols.", fontsize=9)
    figures.append(_figure(record, "01", fig, metadata, tier="smoke" if not names_source["publication_eligible"] else None))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5)); _bpb_bars(axes[0], rows, "Counting models on held-out documents")
    axes[1].bar(range(len(rows)), [r["checkpoint_storage_bytes"] for r in rows], color=COLORS["flow"])
    axes[1].set_xticks(range(len(rows)), [r["model"].removeprefix("drm-").replace("-", "\n", 1) for r in rows], fontsize=8)
    axes[1].set_ylabel("serialized checkpoint disk bytes"); axes[1].set_title("Measured files, including serialization overhead")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    figures.append(_figure(record, "02", fig, metadata))
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(shannon))
    ax.bar(x-.17, [s["top1_accuracy"] for s in shannon], width=.34, color=COLORS["teal"], label="top-1")
    ax.bar(x+.17, [s["top5_accuracy"] for s in shannon], width=.34, color=COLORS["flow"], label="top-5")
    ax.set_xticks(x, [s["model"].removeprefix("drm-").replace("-", "\n", 1) for s in shannon], fontsize=8)
    ax.set_ylabel("next-token accuracy"); ax.set_ylim(0, 1); ax.set_title("Shannon-style model guesses (no human trials)")
    ax.legend(frameon=False)
    figures.append(_figure(record, "03", fig, metadata))
    figures.append(_scoreboard(record, rows, metadata))
    return {"models": rows, "normalization_max_error": max_error, "shannon": shannon,
            "open_vocabulary_protocol": {"model": "drm-kn5-openvocab",
                "continuation_alpha": float(config.get("kn_continuation_alpha", .1)),
                "selection": "fixed configuration; never selected using held-out results",
                "extension": "symmetric prior on KN continuation base; classic KN is reported separately"},
            "name_memorization": memorization, "names_count_artifact": str(counts_path),
            "storage_measurement": "actual serialized checkpoint file bytes, including metadata/format overhead; not RAM usage",
            "figures": figures}


def _gradient_proof(seed):
    rng = np.random.default_rng(seed)
    x_array, w_array = rng.normal(size=(3, 4)), rng.normal(size=(4, 3))
    x, w = TensorValue(x_array), TensorValue(w_array)
    targets = np.array([0, 1, 2])
    loss = (x @ w).cross_entropy(targets)
    loss.backward()
    tx, tw = torch.tensor(x_array, requires_grad=True), torch.tensor(w_array, requires_grad=True)
    reference = F.cross_entropy(tx @ tw, torch.tensor(targets)); reference.backward()
    finite = np.zeros_like(w_array)
    h = 1e-6
    for index in np.ndindex(w.shape):
        original = w.data[index]
        w.data[index] = original + h; plus = float((x @ w).cross_entropy(targets).data)
        w.data[index] = original - h; minus = float((x @ w).cross_entropy(targets).data)
        w.data[index] = original; finite[index] = (plus-minus)/(2*h)
    return {"inputs": x_array.tolist(), "weights": w_array.tolist(), "targets": targets.tolist(),
            "loss_nats": float(loss.data), "autograd_gradient": w.grad.tolist(),
            "torch_max_abs_error": float(np.max(np.abs(w.grad - tw.grad.numpy()))),
            "finite_difference_max_abs_error": float(np.max(np.abs(w.grad - finite))),
            "shapes": {"input": [3,4], "weights": [4,3], "logits": [3,3]}}


def _part2(config, root, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    encoded = [tokenizer.encode(text) for text in train]
    counts = Bigram(tokenizer.vocab_size).fit(encoded).counts
    add_k = float(config.get("add_k", .1))
    expected = Bigram(tokenizer.vocab_size, add_k=add_k).fit(encoded).probs
    model = BigramNN(tokenizer.vocab_size)
    cfg = _training(config)
    cfg.validate()
    model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    history = []
    start = time.perf_counter()
    for step in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.count_objective(counts.to(cfg.device), add_k=add_k)
        loss.backward(); optimizer.step()
        history.append({"step": step + 1, "loss": float(loss.detach())})
    synchronize(cfg.device); elapsed = time.perf_counter() - start
    actual = model.table.weight.detach().softmax(-1).cpu().double()
    error = float((actual-expected).abs().max())
    folder = record.directory / "models" / "drm-bigram-nn"
    folder.mkdir(parents=True)
    tokenizer.save(folder / "tokenizer.json")
    checkpoint = folder / "checkpoint.pt"
    torch.save({"schema_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "model_class": "drm.models.mlp.BigramNN", "constructor": {"vocab_size": tokenizer.vocab_size},
                "objective": {"type": "full_count_weighted_cross_entropy", "add_k": add_k},
                "history": history}, checkpoint)
    write_json(folder / "training.json", history)
    row = _row("drm-bigram-nn", model, tokenizer, validation, folder, {"vocab_size": tokenizer.vocab_size},
               tokens_seen=int(counts.sum()) * cfg.steps, training_seconds=elapsed, checkpoint=checkpoint)
    proof = _gradient_proof(config.get("seed", 42))
    # Exercise the homemade engine as an optimizer, not only as a derivative calculator.
    toy_counts = np.array([[0., 4., 1.], [2., 0., 3.], [4., 2., 0.]]) + .5
    weights = TensorValue(np.zeros((3, 3)))
    toy_losses = []
    for _ in range(int(config.get("tensor_steps", 40 if record.config["tier"] == "smoke" else 300))):
        logits = weights.embedding(np.arange(3))
        probabilities = logits.softmax(-1)
        loss = -(probabilities.log() * toy_counts).sum() / toy_counts.sum()
        loss.backward(); weights.data -= .5 * weights.grad
        toy_losses.append(float(loss.data))
    learned_toy = weights.softmax(-1).data
    toy_target = toy_counts / toy_counts.sum(-1, keepdims=True)
    toy = {"loss": toy_losses, "learned_probabilities": learned_toy.tolist(),
           "target_probabilities": toy_target.tolist(), "max_abs_probability_error": float(np.abs(learned_toy-toy_target).max())}
    figures = []
    fig, ax = plt.subplots(figsize=(8, 5))
    gradient = np.asarray(proof["autograd_gradient"])
    image = ax.imshow(gradient, cmap="RdBu_r"); ax.grid(False)
    ax.set_title("Computed dLoss/dWeights for the 3-token, 4-dimensional example")
    ax.set_xlabel("output class"); ax.set_ylabel("input dimension"); fig.colorbar(image, ax=ax)
    figures.append(_figure(record, "01", fig, metadata))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(expected.flatten().numpy(), actual.flatten().numpy(), s=8, alpha=.4, color=COLORS["teal"])
    limit = max(float(expected.max()), float(actual.max()))
    ax.plot([0, limit], [0, limit], color=COLORS["history"], linestyle="--")
    ax.set_xlabel("count-derived probability (matching pseudocounts)"); ax.set_ylabel("learned softmax probability")
    ax.set_title(f"Probability agreement after {cfg.steps} optimization steps")
    figures.append(_figure(record, "02", fig, metadata))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].plot([h["step"] for h in history], [h["loss"] for h in history]); axes[0].set_title("PyTorch count objective")
    axes[1].plot(range(1, len(toy_losses)+1), toy_losses); axes[1].set_title("Homemade tensor engine: toy objective")
    for ax in axes: ax.set_xlabel("optimization step"); ax.set_ylabel("cross-entropy (nats)")
    figures.append(_figure(record, "03", fig, metadata)); figures.append(_scoreboard(record, [row], metadata))
    return {"models": [row], "gradient_proof": proof, "tensor_learning": toy,
            "probability_max_abs_error": error, "add_k": add_k, "training_history": history,
            "comparison": "softmax probabilities, not raw logits or unnormalized exp(weights)", "figures": figures}


def _part3(config, root, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    encoded = [tokenizer.encode(text) for text in train]
    contexts = config.get("contexts", [1, 3] if record.config["tier"] == "smoke" else list(range(1, 9)))
    d_emb = int(config.get("d_emb", 8 if record.config["tier"] == "smoke" else 32))
    d_hidden = int(config.get("d_hidden", 32 if record.config["tier"] == "smoke" else 128))
    rows, histories, embeddings, sample_paths = [], {}, {}, []
    for k in contexts:
        seed_all(config.get("seed", 42))
        name = f"drm-mlp-k{k}"
        constructor = dict(vocab_size=tokenizer.vocab_size, context_k=int(k), d_emb=d_emb,
                           d_hidden=d_hidden, activation=config.get("activation", "tanh"), eot_id=tokenizer.eot_id)
        model = MLPLM(**constructor)
        initial = model.embedding.weight.detach().cpu().numpy().copy()
        folder = record.directory / "models" / name
        trained = train_model(model, encoded, _training(config, eot_id=tokenizer.eot_id), folder)
        tokenizer.save(folder / "tokenizer.json")
        final = model.embedding.weight.detach().cpu().numpy()
        # Fit one PCA basis to the concatenated initial/final table for comparable axes.
        both = np.concatenate((initial, final), axis=0)
        mean = both.mean(0); _, _, right = np.linalg.svd(both-mean, full_matrices=False)
        coords = (both-mean) @ right[:2].T
        embeddings[name] = {"initial": coords[:len(initial)].tolist(), "final": coords[len(initial):].tolist(),
                            "method": "PCA on concatenated initial and final embedding tables", "dimensions": d_emb}
        histories[name] = trained["history"]
        rows.append(_row(name, model, tokenizer, validation, folder, constructor,
                         tokens_seen=trained["tokens_seen"], training_seconds=sum(h["time_s"] for h in trained["history"]),
                         checkpoint=trained["checkpoint"]))
        sample_paths.append(_archive_samples(record, model, name, tokenizer, config))
    write_json(record.directory / "embedding_coordinates.json", embeddings)
    figures = []
    fig, ax = plt.subplots(figsize=(8, 6))
    last_name = rows[-1]["model"]
    coords = np.asarray(embeddings[last_name]["final"])
    for char, token in tokenizer.char_to_id.items():
        color = COLORS["teal"] if char.lower() in "aeiou" else COLORS["history"]
        ax.scatter(*coords[token], color=color, s=20)
        ax.annotate(repr(char)[1:-1], coords[token], fontsize=8)
    ax.set_title(f"Observed character embedding projection: {last_name}")
    ax.set_xlabel("principal component 1"); ax.set_ylabel("principal component 2")
    figures.append(_figure(record, "01", fig, metadata))
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, history in histories.items():
        ax.plot([h["step"] for h in history], [h["loss"] for h in history])
        ax.annotate(name.removeprefix("drm-"), (history[-1]["step"], history[-1]["loss"]), fontsize=8)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("training loss (nats)"); ax.set_title("Observed MLP training curves")
    figures.append(_figure(record, "02", fig, metadata))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].plot(contexts, [r["bpb"] for r in rows], marker="o"); axes[0].set_ylabel("held-out bits per byte")
    axes[1].plot(contexts, [r["params_total"] for r in rows], marker="o"); axes[1].set_ylabel("total parameters")
    for ax in axes: ax.set_xlabel("context characters"); ax.set_xticks(contexts)
    figures.append(_figure(record, "03", fig, metadata)); figures.append(_scoreboard(record, rows, metadata))
    return {"models": rows, "context_sweep": contexts, "embedding_coordinates": str(record.directory / "embedding_coordinates.json"),
            "training_history": histories, "samples": sample_paths, "figures": figures}


def _recurrent_params(vocab, embedding, hidden, cell):
    gates = 4 if cell == "lstm" else 1
    return vocab*embedding + gates*(embedding*hidden + hidden*hidden + hidden) + hidden*vocab + vocab


def _memory_experiment(config, record):
    seed = config.get("seed", 42)
    smoke = record.config["tier"] == "smoke"
    vocab, emb, lstm_hidden = 12, 8, int(config.get("memory_hidden", 12 if smoke else 32))
    target_count = _recurrent_params(vocab, emb, lstm_hidden, "lstm")
    rnn_hidden = min(range(1, 4*lstm_hidden+1), key=lambda h: abs(_recurrent_params(vocab, emb, h, "rnn") - target_count))
    gaps = config.get("memory_gaps", [3, 8] if smoke else [5, 15, 30, 60, 120])
    steps = int(config.get("memory_steps", 20 if smoke else 200))
    if steps < 1:
        raise ValueError("the controlled memory experiment requires actual training steps")
    batch_size = int(config.get("memory_batch_size", 16 if smoke else 32))
    device = config.get("training", {}).get("device", "cpu")
    results = []
    for gap in gaps:
        for cell, hidden in [("rnn", rnn_hidden), ("lstm", lstm_hidden)]:
            seed_all(seed)
            model = RecurrentLM(vocab, emb, hidden, cell).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("memory_lr", .02)))
            history = []
            for step in range(steps):
                x, y = memory_gap(batch_size, int(gap), vocab, seed=seed+step, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(x, y); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step(); history.append(float(loss.detach()))
            x, y = memory_gap(256 if not smoke else 64, int(gap), vocab, seed=seed+100000, device=device)
            model.eval()
            with torch.no_grad(): accuracy = float((model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean())
            entry = {"cell": cell, "gap": gap, "hidden_size": hidden, "params_total": model.num_params(),
                     "training_steps": steps, "accuracy": accuracy, "training_loss": history,
                     "evaluation_seed": seed+100000, "evaluation_examples": x.shape[0]}
            results.append(entry)
            folder = record.directory / "memory" / f"{cell}-gap{gap}"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "constructor": {"vocab_size": vocab, "d_emb": emb,
                        "hidden_size": hidden, "cell_type": cell}}, folder / "checkpoint.pt")
    return {"results": results, "matched_parameter_relative_difference":
            abs(_recurrent_params(vocab, emb, rnn_hidden, "rnn")-target_count)/target_count,
            "target_vocabulary_size": (vocab-2)//2, "training_seed": seed,
            "protocol": "separate models trained per gap; equal steps and synthetic examples; held-out generator seeds"}


def _gradient_profile(model, token_ids, max_length=50):
    device = next(model.parameters()).device
    inputs = torch.tensor([token_ids[:max_length]], dtype=torch.long, device=device)
    states = []
    def keep_state(module, args, output):
        state = output[0] if isinstance(output, tuple) else output
        state.retain_grad(); states.append(state)
    handle = model.cell.register_forward_hook(keep_state)
    model.zero_grad(set_to_none=True)
    try:
        logits = model(inputs)
        target = torch.tensor([token_ids[min(max_length, len(token_ids)-1)]], device=device)
        F.cross_entropy(logits[:, -1], target).backward()
        values = [float(state.grad.norm()) if state.grad is not None else 0. for state in states]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    return {"distance": list(range(len(values)-1, -1, -1)), "gradient_norm": values,
            "loss": "cross entropy at final position only"}


def _throughput(model, tokens, config):
    smoke = config.get("tier", "smoke") == "smoke"
    lengths = config.get("throughput_lengths", [8, 16, 32] if smoke else [32, 64, 128, 256])
    batch_size = int(config.get("throughput_batch_size", 2 if smoke else 8))
    repetitions = int(config.get("throughput_repetitions", 2 if smoke else 5))
    device = next(model.parameters()).device
    rows = []
    for length in lengths:
        measured = copy.deepcopy(model).train()
        optimizer = torch.optim.AdamW(measured.parameters(), lr=.001)
        ids = (tokens * math.ceil((length+1)/len(tokens)))[:length+1]
        array = torch.tensor([ids], device=device).repeat(batch_size, 1)
        for _ in range(1):
            optimizer.zero_grad(set_to_none=True); measured.loss(array[:, :-1], array[:, 1:]).backward(); optimizer.step()
        synchronize(device); start = time.perf_counter()
        for _ in range(repetitions):
            optimizer.zero_grad(set_to_none=True); measured.loss(array[:, :-1], array[:, 1:]).backward(); optimizer.step()
        synchronize(device); elapsed = time.perf_counter()-start
        rows.append({"sequence_length": length, "batch_size": batch_size, "iterations": repetitions,
                     "seconds": elapsed, "tokens_per_second": batch_size*length*repetitions/elapsed,
                     "scope": "forward+backward+optimizer; excludes data preparation"})
    return rows


def _closing_rate(sample_file):
    data = json.loads(Path(sample_file).read_text())
    quotes, closed_quotes, brackets, closed_brackets = 0, 0, 0, 0
    for row in data["samples"]:
        text = (row["prompt"] + row["sampled"]["continuation"])[-200:]
        count = text.count('"')
        quotes += math.ceil(count/2); closed_quotes += count//2
        opened = 0
        for char in text:
            if char == "(": opened += 1; brackets += 1
            elif char == ")" and opened: opened -= 1; closed_brackets += 1
    return {"quote_openings": quotes, "quote_closed_pairs": closed_quotes,
            "quote_closing_rate": closed_quotes/quotes if quotes else None,
            "bracket_openings": brackets, "matched_brackets": closed_brackets,
            "bracket_closing_rate": closed_brackets/brackets if brackets else None,
            "limitation": "heuristic over final 200 characters of prompt+sample; no events means undefined, not perfect"}


def _part4(config, root, record, train, validation, tokenizer, metadata):
    from matplotlib import pyplot as plt
    encoded = [tokenizer.encode(text) for text in train]
    hidden = int(config.get("hidden_size", 16 if record.config["tier"] == "smoke" else 128))
    emb = int(config.get("d_emb", 8 if record.config["tier"] == "smoke" else 32))
    rows, profiles, throughputs, closings, samples = [], {}, {}, {}, []
    for cell in ("rnn", "lstm"):
        seed_all(config.get("seed", 42))
        constructor = dict(vocab_size=tokenizer.vocab_size, d_emb=emb, hidden_size=hidden,
                           cell_type=cell, eot_id=tokenizer.eot_id)
        model = RecurrentLM(**constructor)
        # Report actual sizes, rather than naming a small run '2m' or '5m'.
        name = f"drm-{cell}-{model.num_params()}p"
        folder = record.directory / "models" / name
        trained = train_model(model, encoded, _training(config, eot_id=tokenizer.eot_id), folder)
        tokenizer.save(folder / "tokenizer.json")
        rows.append(_row(name, model, tokenizer, validation, folder, constructor,
                         tokens_seen=trained["tokens_seen"], training_seconds=sum(h["time_s"] for h in trained["history"]),
                         checkpoint=trained["checkpoint"]))
        sample_path = _archive_samples(record, model, name, tokenizer, config)
        samples.append(sample_path); closings[name] = _closing_rate(sample_path)
        profiles[name] = _gradient_profile(model, [tokenizer.eot_id] + encoded[0], max_length=min(50, len(encoded[0])))
        throughputs[name] = _throughput(model, [tokenizer.eot_id]+encoded[0], config)
    memory = _memory_experiment(config, record)
    figures = []
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, profile in profiles.items():
        ax.semilogy(profile["distance"], np.maximum(profile["gradient_norm"], 1e-30))
        ax.annotate(name, (profile["distance"][0], max(profile["gradient_norm"][0], 1e-30)), fontsize=8)
    ax.set_xlabel("steps before final loss"); ax.set_ylabel("hidden-state gradient norm (floor displayed: 1e-30)")
    ax.set_title("Measured backward signal through trained recurrent models")
    figures.append(_figure(record, "01", fig, metadata))
    fig, ax = plt.subplots(figsize=(8, 5))
    for cell in ("rnn", "lstm"):
        entries = [r for r in memory["results"] if r["cell"] == cell]
        ax.plot([r["gap"] for r in entries], [r["accuracy"] for r in entries], marker="o")
        ax.annotate(cell, (entries[-1]["gap"], entries[-1]["accuracy"]), fontsize=9)
    ax.axhline(1/memory["target_vocabulary_size"], linestyle="--", color=COLORS["history"])
    ax.set_xlabel("distractors before recall query"); ax.set_ylabel("held-out recall accuracy"); ax.set_ylim(0, 1)
    ax.set_title("Trained memory-gap models at matched parameter budgets")
    figures.append(_figure(record, "02", fig, metadata))
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(closings)
    for i, name in enumerate(names):
        value = closings[name]["quote_closing_rate"]
        if value is None:
            ax.text(i, .05, "no quote events", ha="center", rotation=90)
        else: ax.bar(i, value, color=COLORS["teal"])
    ax.set_xticks(range(len(names)), names, rotation=15); ax.set_ylim(0, 1)
    ax.set_ylabel("closed quote pairs / inferred openings"); ax.set_title("Observed delimiter diagnostic; absent events remain undefined")
    figures.append(_figure(record, "03", fig, metadata))
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, measurements in throughputs.items():
        ax.plot([r["sequence_length"] for r in measurements], [r["tokens_per_second"] for r in measurements], marker="o")
        ax.annotate(name, (measurements[-1]["sequence_length"], measurements[-1]["tokens_per_second"]), fontsize=8)
    ax.set_xlabel("sequence length"); ax.set_ylabel("measured training tokens/second"); ax.set_title("Forward, backward, and optimizer throughput")
    figures.append(_figure(record, "04", fig, metadata)); figures.append(_scoreboard(record, rows, metadata))
    return {"models": rows, "memory_gap": memory, "gradient_profiles": profiles,
            "throughput": throughputs, "delimiter_closing": closings, "samples": samples, "figures": figures}


def run_early(part: int, config: dict, root: Path) -> dict:
    if part not in {1, 2, 3, 4}:
        raise ValueError("run_early handles Parts 1 through 4")
    root = Path(root)
    config = dict(config, part=part, tier=config.get("tier", "smoke"))
    seed_all(config.get("seed", 42))
    apply_drm_theme()
    train, validation, tokenizer, metadata = load_corpus(config, root)
    if not isinstance(tokenizer, CharTokenizer):
        raise ValueError("Parts 1–4 require the character tokenizer")
    record = RunRecord(root, part, config["tier"], config)
    write_json(record.directory / "corpus.json", metadata)
    try:
        result = {1: _part1, 2: _part2, 3: _part3, 4: _part4}[part](
            config, root, record, train, validation, tokenizer, metadata)
        result.update(corpus=metadata, experiment_version=1)
        return save_episode_result(record, result, f"Part {part}: measured early-model experiment")
    except Exception as exc:
        write_json(record.directory / "status.json", {"status": "failed", "run_id": record.run_id,
                   "error_type": type(exc).__name__, "error": str(exc)})
        raise
