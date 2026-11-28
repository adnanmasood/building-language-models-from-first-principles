"""Small empirical scaling fits and an immutable pretraining forecast protocol.

The fit is descriptive for this fixed model/data recipe. Residual bootstrap
bands condition on the measured ladder and are not guarantees or a proof of
compute optimality. Record seeds and repeated runs separately when available.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.optimize import least_squares


def _validate(counts, losses, minimum: int = 4):
    n, y = np.asarray(counts, dtype=float), np.asarray(losses, dtype=float)
    if n.ndim != 1 or n.shape != y.shape or len(n) < minimum:
        raise ValueError(f"need at least {minimum} paired one-dimensional observations")
    if not np.isfinite(n).all() or not np.isfinite(y).all() or (n <= 0).any() or (y < 0).any():
        raise ValueError("counts must be positive and losses nonnegative, all finite")
    if len(np.unique(n)) < minimum or n.max() / n.min() < 2:
        raise ValueError(f"need {minimum} distinct model sizes spanning at least a factor of two")
    if np.ptp(y) <= np.finfo(float).eps * max(1.0, y.max()):
        raise ValueError("constant losses do not identify a three-parameter power law")
    return n, y


@dataclass(frozen=True)
class ScalingFit:
    E: float
    A: float
    alpha: float
    rmse: float
    n_points: int
    parameter_definition: str = "total_trainable"

    def predict(self, counts):
        counts = np.asarray(counts, dtype=float)
        if not np.isfinite(counts).all() or (counts <= 0).any():
            raise ValueError("prediction counts must be finite and positive")
        return self.E + self.A / counts ** self.alpha

    def to_dict(self):
        return asdict(self)


def fit_scaling(counts, losses) -> ScalingFit:
    n, y = _validate(counts, losses)
    n_ref = float(np.exp(np.mean(np.log(n))))
    ratio = n / n_ref
    # Solve in normalized size coordinates to avoid ill-conditioned A magnitudes.
    def residual(theta):
        floor, amplitude, alpha = theta
        return floor + amplitude * ratio ** (-alpha) - y
    candidates = []
    for alpha in (0.1, 0.3, 0.7, 1.2):
        floor = max(0, float(y.min()) * 0.8)
        amplitude = max(1e-6, float(np.median(y)) - floor)
        solution = least_squares(residual, [floor, amplitude, alpha],
                                bounds=([0, 0, 1e-6], [np.inf, np.inf, 5.0]),
                                xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=3000)
        if solution.success and np.isfinite(solution.x).all():
            candidates.append(solution)
    if not candidates:
        raise RuntimeError("power-law fitting failed to converge")
    best = min(candidates, key=lambda result: np.dot(result.fun, result.fun))
    floor, amplitude, alpha = map(float, best.x)
    return ScalingFit(floor, amplitude * n_ref ** alpha, alpha,
                      float(np.sqrt(np.mean(best.fun ** 2))), len(n))


def leave_one_out(counts, losses) -> list[dict]:
    n, y = _validate(counts, losses, minimum=5)
    records = []
    for index in range(len(n)):
        keep = np.arange(len(n)) != index
        fit = fit_scaling(n[keep], y[keep])
        prediction = float(fit.predict(n[index]))
        records.append({"params_total": int(n[index]), "observed_loss": float(y[index]),
                        "predicted_loss": prediction, "error": prediction - float(y[index])})
    return records


def bootstrap_scaling(counts, losses, target_count: int, *, n_boot: int = 200,
                      seed: int = 42, confidence: float = 0.95) -> dict:
    n, y = _validate(counts, losses)
    if n_boot < 20 or not 0 < confidence < 1 or target_count <= 0:
        raise ValueError("require >=20 bootstrap fits, confidence in (0,1), and positive target")
    fit = fit_scaling(n, y)
    fitted = fit.predict(n)
    residuals = y - fitted
    residuals -= residuals.mean()
    rng = np.random.default_rng(seed)
    forecasts = []
    for _ in range(n_boot):
        sampled = fitted + rng.choice(residuals, size=len(n), replace=True)
        try:
            forecasts.append(float(fit_scaling(n, sampled).predict(target_count)))
        except (ValueError, RuntimeError):
            continue
    if len(forecasts) < max(20, int(n_boot * 0.8)):
        raise RuntimeError("too many bootstrap fits failed; inspect ladder coverage and loss measurements")
    tail = (1 - confidence) / 2
    low, high = np.quantile(forecasts, [tail, 1 - tail]).tolist()
    return {"fit": fit.to_dict(), "target_params_total": int(target_count),
            "predicted_loss": float(fit.predict(target_count)), "interval": [low, high],
            "confidence": confidence, "bootstrap_seed": seed,
            "bootstrap_successes": len(forecasts), "bootstrap_requested": n_boot,
            "bootstrap_method": "fixed-design centered-residual resampling",
            "interpretation": "conditional empirical forecast; uncertainty excludes unmeasured protocol and model misspecification",
            "observations": [{"params_total": int(a), "loss": float(b)} for a, b in zip(n, y)]}


@contextmanager
def _forecast_lock(start_record: Path):
    start_record.parent.mkdir(parents=True, exist_ok=True)
    lock = start_record.with_name(start_record.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"forecast/start lock already exists: {lock}; inspect the other process") from None
    try:
        os.write(descriptor, str(os.getpid()).encode())
        yield
    finally:
        os.close(descriptor)
        lock.unlink()


def _write_exclusive(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())


def write_prediction(path, prediction: dict, flagship_start_record) -> dict:
    """Create once; refuse overwrites or any already-recorded flagship start."""
    path, start_record = Path(path), Path(flagship_start_record)
    if path.resolve() == start_record.resolve():
        raise ValueError("prediction and start record must be different files")
    with _forecast_lock(start_record):
        if start_record.exists():
            raise RuntimeError("flagship has already started; prediction cannot be precommitted")
        payload = dict(prediction)
        payload["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["forecast_protocol"] = "DRM pre-start immutable forecast v1"
        _write_exclusive(path, payload)
    return payload


def _committed_prediction(path: Path) -> str:
    try:
        root = Path(subprocess.check_output(["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
                                           text=True, stderr=subprocess.DEVNULL).strip())
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        committed = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{relative}"],
                                            stderr=subprocess.DEVNULL)
        if committed != path.read_bytes():
            raise RuntimeError("prediction differs from its committed version")
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, ValueError):
        raise RuntimeError("commit the exact forecast file before launching flagship training") from None


def record_flagship_start(path, prediction_path, run_id: str, *, require_git_commit: bool = True) -> dict:
    """Call immediately before training step 1; verifies and fingerprints forecast.

    require_git_commit=False exists for isolated tests only. Production launchers
    must keep the default True and use the same start record passed to the writer.
    """
    path, prediction_path = Path(path), Path(prediction_path)
    if not run_id:
        raise ValueError("run_id is required")
    with _forecast_lock(path):
        if not prediction_path.is_file():
            raise RuntimeError("a precommitted prediction is required before the flagship starts")
        prediction = json.loads(prediction_path.read_text())
        if prediction.get("forecast_protocol") != "DRM pre-start immutable forecast v1":
            raise RuntimeError("prediction was not written by the guarded forecast protocol")
        commit = _committed_prediction(prediction_path) if require_git_commit else None
        payload = {"run_id": run_id, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                   "prediction_path": str(prediction_path.resolve()),
                   "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                   "prediction_commit": commit, "commit_verified": require_git_commit}
        _write_exclusive(path, payload)
    return payload
