"""Lazy lm-evaluation-harness integration through its public LM interface.

No Hugging Face architecture is claimed for our custom models. The core scorer
is independently testable offline; external tasks load only in evaluate().
"""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import torch
from drm.infer import decode_generated

CORE_TASKS = ("lambada_openai", "hellaswag", "arc_easy", "piqa", "winogrande")


def tokenizer_fingerprint(tokenizer) -> str:
    digest = hashlib.sha256()
    properties = {"class": type(tokenizer).__qualname__, "vocab_size": tokenizer.vocab_size,
                  "eot_id": tokenizer.eot_id, "pattern": getattr(tokenizer, "pattern", None),
                  "characters": getattr(tokenizer, "characters", None),
                  "byte_fallback": getattr(tokenizer, "byte_fallback", None)}
    digest.update(json.dumps(properties, sort_keys=True, ensure_ascii=False).encode())
    vocabulary = getattr(tokenizer, "vocab", None)
    if isinstance(vocabulary, dict):
        for token, data in sorted(vocabulary.items()):
            digest.update(f"{token}:{len(data)}:".encode())
            digest.update(data)
    return digest.hexdigest()


@contextmanager
def _evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.train(was_training)


class CausalEvaluator:
    """Batch-one reference adapter; throughput is measured, not optimized away."""
    def __init__(self, model, tokenizer, *, max_length: int | None = None):
        self.model, self.tokenizer = model, tokenizer
        declared = getattr(model, "context_length", None)
        self.max_length = max_length or declared or 2048
        if self.max_length < 1 or (declared is not None and self.max_length > declared):
            raise ValueError("evaluation context must be positive and within model context")
        self.device = next(model.parameters(), next(model.buffers(), torch.empty(0))).device

    def _encode_pair(self, context: str, continuation: str):
        # Put boundary whitespace into the continuation, matching the documented
        # harness convention and avoiding separately encoded space fragments.
        stripped = context.rstrip()
        continuation = context[len(stripped):] + continuation
        context = stripped
        if not context:
            return [self.tokenizer.eot_id], self.tokenizer.encode(continuation)
        context_ids = self.tokenizer.encode(context)
        combined = self.tokenizer.encode(context + continuation)
        if combined[:len(context_ids)] != context_ids:
            raise ValueError("context/continuation is not a stable tokenizer boundary; do not silently mis-score a merged token")
        return context_ids, combined[len(context_ids):]

    def _score_tokens(self, context_ids: list[int], continuation_ids: list[int]) -> tuple[float, bool]:
        if not continuation_ids:
            return 0.0, True
        context_ids = context_ids or [self.tokenizer.eot_id]
        sequence = context_ids + continuation_ids
        start, total, greedy = len(context_ids), 0.0, True
        with _evaluation_mode(self.model):
            while start < len(sequence):
                end = min(len(sequence), start + self.max_length)
                window_start = max(0, end - 1 - self.max_length)
                inputs = torch.tensor([sequence[window_start:end - 1]], dtype=torch.long, device=self.device)
                logits = self.model(inputs)[0, start - window_start - 1:]
                targets = torch.tensor(sequence[start:end], dtype=torch.long, device=self.device)
                if logits.shape[0] != targets.shape[0]:
                    raise RuntimeError("scoring window failed to cover each continuation target exactly once")
                log_probs = logits.log_softmax(-1)
                total += float(log_probs.gather(-1, targets[:, None]).double().sum().item())
                greedy = greedy and bool(torch.equal(logits.argmax(-1), targets))
                start = end
        return total, greedy

    def loglikelihood(self, pairs: list[tuple[str, str]]) -> list[tuple[float, bool]]:
        return [self._score_tokens(*self._encode_pair(context, continuation)) for context, continuation in pairs]

    def loglikelihood_rolling(self, texts: list[str]) -> list[float]:
        # The harness protocol predicts every content token once. No EOT target
        # is appended here; the series' BPB evaluator has a different contract.
        return [self._score_tokens([self.tokenizer.eot_id], self.tokenizer.encode(text))[0] for text in texts]

    def generate_until(self, requests: list[tuple[str, dict]]) -> list[str]:
        outputs = []
        with _evaluation_mode(self.model):
            for context, options in requests:
                if options.get("do_sample", False) or options.get("temperature", 0) not in (0, 0.0, None):
                    raise ValueError("this reference adapter supports deterministic greedy generation only")
                budget = int(options.get("max_gen_toks", options.get("max_new_tokens", 256)))
                if budget < 0:
                    raise ValueError("generation budget must be nonnegative")
                stops = options.get("until", [])
                stops = [stops] if isinstance(stops, str) else list(stops)
                if any(not isinstance(stop, str) or not stop for stop in stops):
                    raise ValueError("stop sequences must be nonempty strings")
                ids = self.tokenizer.encode(context) or [self.tokenizer.eot_id]
                generated, text = [], ""
                for _ in range(budget):
                    inputs = torch.tensor([ids[-self.max_length:]], dtype=torch.long, device=self.device)
                    token = int(self.model(inputs)[0, -1].argmax().item())
                    if token == self.tokenizer.eot_id:
                        break
                    ids.append(token); generated.append(token)
                    text = decode_generated(self.tokenizer, generated)
                    ends = [text.find(stop) for stop in stops if stop in text]
                    if ends:
                        text = text[:min(ends)]
                        break
                outputs.append(text)
        return outputs


def make_lm_eval_adapter(model, tokenizer, *, max_length: int | None = None):
    """Import optional harness only when requested; no network action on import."""
    from lm_eval.api.model import LM
    core = CausalEvaluator(model, tokenizer, max_length=max_length)
    class DRMAdapter(LM):
        def __init__(self):
            super().__init__()
            self._device = core.device
        @property
        def tokenizer_name(self):
            return f"drm-{type(tokenizer).__name__}-{tokenizer_fingerprint(tokenizer)}"
        def loglikelihood(self, requests, **kwargs):
            return core.loglikelihood([request.args for request in requests])
        def loglikelihood_rolling(self, requests, **kwargs):
            return core.loglikelihood_rolling([request.args[0] for request in requests])
        def generate_until(self, requests, **kwargs):
            return core.generate_until([request.args for request in requests])
    return DRMAdapter()


def _task_sources_fingerprint(package_directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((package_directory / "tasks").rglob("*")):
        if path.is_file() and path.suffix in {".yaml", ".yml", ".py", ".json"}:
            digest.update(path.relative_to(package_directory).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluate(model, tokenizer, tasks=CORE_TASKS, *, num_fewshot: int = 0,
             limit: int | float | None = None, seed: int = 42,
             max_length: int | None = None, output_path=None,
             expected_harness_version: str | None = None, bootstrap_iters: int = 1000) -> dict:
    """Run actual external tasks, preserving task configs/versions and samples.

    Set expected_harness_version to the version pinned by the execution lockfile.
    Dataset downloads may occur in this explicit call. A limit marks results as
    a subset check, never a full published benchmark score.
    """
    import lm_eval
    from lm_eval import evaluator
    tasks = list(tasks)
    if not tasks or num_fewshot < 0 or bootstrap_iters < 0:
        raise ValueError("tasks required; few-shot and bootstrap counts must be nonnegative")
    installed = importlib.metadata.version("lm-eval")
    if expected_harness_version is not None and installed != expected_harness_version:
        raise RuntimeError(f"lm-eval version mismatch: expected {expected_harness_version}, installed {installed}")
    adapter = make_lm_eval_adapter(model, tokenizer, max_length=max_length)
    results = evaluator.simple_evaluate(model=adapter, tasks=list(tasks), num_fewshot=num_fewshot,
        batch_size=1, limit=limit, random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed,
        fewshot_random_seed=seed, log_samples=True, bootstrap_iters=bootstrap_iters,
        apply_chat_template=False, confirm_run_unsafe_code=False)
    if results is None:
        raise RuntimeError("single-process harness returned no results")
    task_names = [task if isinstance(task, str) else (getattr(getattr(task, "config", None), "task", None)
                  or getattr(task, "EVAL_HARNESS_NAME", type(task).__name__)) for task in tasks]
    sample_hash = hashlib.sha256()
    for task_name, samples in sorted(results.get("samples", {}).items()):
        sample_hash.update(task_name.encode())
        for sample in samples:
            source = {key: sample[key] for key in ("doc", "doc_id", "target", "arguments") if key in sample}
            sample_hash.update(json.dumps(source, sort_keys=True, ensure_ascii=False, default=str).encode())
    results["drm_protocol"] = {"harness_version": installed,
        "task_sources_sha256": _task_sources_fingerprint(Path(lm_eval.__file__).parent),
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "evaluated_samples_sha256": sample_hash.hexdigest(),
        "tasks": task_names, "num_fewshot": num_fewshot, "seed": seed,
        "limit": limit, "scope": "full_selected_tasks" if limit is None else "subset_check",
        "is_full_core_benchmark": limit is None and set(task_names) == set(CORE_TASKS),
        "adapter": "DRM direct causal scorer v1", "batch_size": 1,
        "context_length": max_length or getattr(model, "context_length", None) or 2048,
        "likelihood": "continuation token log-probability sum; whitespace moved to continuation; stable tokenizer boundary required",
        "rolling": "content tokens once per document; EOT prefix but no EOT target; distinct from series BPB",
        "generation": "greedy; context cropped from left when full; stops at EOT or configured strings",
        "reference_comparison": "rerun reference checkpoints with this same task/version/scoring protocol"}
    if output_path is not None:
        from drm.provenance import write_json
        write_json(output_path, results)
    return results
