"""Weight-orthogonality monitor for the Megatron backend.

Opt-in (``internal_medicine_monitors: [weight_orth]``), reported every
``monitor_interval`` steps:

    orth/global_offdiag_rms   RMS of the off-diagonal of G = XᵀX - I over all managed matrices
    orth/global_diag_err      RMS of the diagonal of G (column-norm deviation from 1)
    orth/global_fro_err       RMS Frobenius error ‖G‖_F / sqrt(p), aggregated over matrices
    orth/max_abs_offdiag      largest |G_ij|, i != j, over all managed matrices

For each whole fp32 main param ``X`` oriented rows >= cols, ``G = XᵀX - I_p``.
Under ``dist_skewon`` (retraction onto the Stiefel manifold) these sit near zero;
under ``dist_muon`` they show how far the weights drift from orthonormal.

Reuses ``OptimUpdateMonitor``'s hook point:
``Float16OptimizerWithFloat16Params._copy_main_params_to_model_params`` runs after
``optimizer.step()`` with the fp32 mains already updated (and, for skewon, already
retracted). Only inner optimizers whose wrapped torch optimizer exposes
``orthogonalize`` (muon / skewon) are measured; the Adam-managed inner optimizer is
skipped (embeddings / bias / LN are not orthogonalized). TP>1 shards are skipped —
a whole-matrix XᵀX needs the undivided matrix, and skewon only supports TP=1.

LayerWise shards whole mains across the world (layer-wise / expert / pipeline), so
each managed matrix is owned by exactly one rank. Per-matrix sums are reduced with a
single world SUM (and the max with a world MAX); there is no cross-rank duplication.
"""

import logging
from typing import Any

import torch
import torch.distributed as dist

from ...core.training_logs import training_logs

logger = logging.getLogger(__name__)

METRIC_PREFIX = "orth"


def _managed_fp32_mains(opt):
    """Yield this rank's whole fp32 2D main params for an orthogonalizing inner optimizer.

    Returns nothing unless ``opt`` wraps a muon/skewon torch optimizer (``orthogonalize``)
    and exposes the non-distributed ``fp32_from_float16_groups`` (whole, unsharded mains).
    """
    if getattr(opt, "is_stub_optimizer", False):
        return
    inner = getattr(opt, "optimizer", None)
    if inner is None or not hasattr(inner, "orthogonalize"):
        return
    groups = getattr(opt, "fp32_from_float16_groups", None)
    if not groups:
        return
    for group in groups:
        for main in group:
            if main is not None and main.dim() == 2:
                yield main


@torch.no_grad()
def _matrix_orth_terms(main: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-matrix orthogonality sums for ``G = XᵀX - I`` (X oriented rows >= cols).

    Returns ``(stats, max_off)`` where ``stats`` is the float32 vector
    ``[ss_off, n_off, ss_diag, n_diag, ss_fro, n_fro]`` and ``max_off`` is the largest
    ``|G_ij|`` with ``i != j``. All terms are 0-dim GPU tensors — no D2H sync here.
    """
    W = main if main.size(0) >= main.size(1) else main.mT
    p = W.size(1)
    gram = W.mT @ W  # p x p, fp32
    diag = torch.diagonal(gram)
    d = diag - 1.0
    all_sq = torch.linalg.vector_norm(gram, dtype=torch.float32).square()
    diag_sq_raw = torch.linalg.vector_norm(diag, dtype=torch.float32).square()
    ss_diag = torch.linalg.vector_norm(d, dtype=torch.float32).square()
    ss_off = (all_sq - diag_sq_raw).clamp(min=0.0)
    ss_fro = ss_off + ss_diag
    absg = gram.abs()
    absg.diagonal().zero_()
    max_off = absg.max() if p > 1 else torch.zeros((), dtype=gram.dtype, device=gram.device)
    device = gram.device
    stats = torch.stack(
        [
            ss_off.to(torch.float32),
            torch.tensor(float(p * (p - 1)), dtype=torch.float32, device=device),
            ss_diag.to(torch.float32),
            torch.tensor(float(p), dtype=torch.float32, device=device),
            ss_fro.to(torch.float32),
            torch.tensor(float(p), dtype=torch.float32, device=device),
        ]
    )
    return stats, max_off.to(torch.float32)


class WeightOrthogonalityMonitor:
    """Measure ‖XᵀX - I‖ of every orthogonalized weight matrix, once per step.

    Like ``OptimUpdateMonitor`` this is not a ``TorchProbe``: no forward hooks and no
    per-layer buffers. It wraps one optimizer method, accumulates 0-dim GPU tensors
    there (no D2H sync in the hot path), and reduces + logs in ``step()`` — which runs
    outside any forward, so the collectives are free to happen.
    """

    def __init__(self, monitor_interval: int = 1, verbose: bool = False):
        self.monitor_interval = monitor_interval
        self.step_count = 0
        self.verbose = verbose
        self._patched: list[tuple[Any, str, Any]] = []
        self._pending: list[torch.Tensor] = []  # per-matrix [ss_off, n_off, ss_diag, n_diag, ss_fro, n_fro]
        self._pending_max: list[torch.Tensor] = []
        self._tp_resolved = False
        self._tp_size = 1
        self._warned_tp = False
        self.latest: dict[str, float] = {}

    def _should_monitor(self) -> bool:
        if not self.monitor_interval:
            return False
        return self.step_count % self.monitor_interval == 0

    def attach_optimizer_classes(self) -> bool:
        """Wrap ``_copy_main_params_to_model_params`` on the non-distributed optimizer CLASS.

        Patching the class (not an instance) lets this install from the model-side setup
        path, before the optimizer exists. Only ``Float16OptimizerWithFloat16Params`` is
        wrapped: under LayerWise its inner instances hold the whole fp32 mains, which is
        what a whole-matrix XᵀX needs. ``self`` is read from the call, so one wrapper
        serves every instance built afterwards.
        """
        try:
            from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        except ImportError:
            logger.warning("[WeightOrthMonitor] megatron.core optimizer unavailable; orth/* disabled")
            return False
        cls = Float16OptimizerWithFloat16Params
        method = "_copy_main_params_to_model_params"
        original = cls.__dict__.get(method)
        if original is None or getattr(original, "_im_orth_patched", False):
            return bool(self._patched)
        monitor = self

        def patched(self, *args, **kwargs):
            monitor._measure_safe(self)
            return original(self, *args, **kwargs)

        patched._im_orth_patched = True
        setattr(cls, method, patched)
        self._patched.append((cls, method, original))
        return True

    def _resolve_tp(self) -> None:
        if self._tp_resolved:
            return
        self._tp_resolved = True
        try:
            from megatron.core import parallel_state as ps

            if ps.model_parallel_is_initialized():
                self._tp_size = ps.get_tensor_model_parallel_world_size()
        except Exception:
            pass

    def _measure_safe(self, opt) -> None:
        if not self._should_monitor():
            return
        try:
            self._measure(opt)
        except Exception as e:
            if self.verbose:
                logger.error(f"[WeightOrthMonitor] measure error: {e}")

    @torch.no_grad()
    def _measure(self, opt) -> None:
        self._resolve_tp()
        for main in _managed_fp32_mains(opt):
            if self._tp_size > 1 and getattr(main, "tensor_model_parallel", False):
                if not self._warned_tp:
                    self._warned_tp = True
                    logger.warning("[WeightOrthMonitor] TP>1 shard skipped; orth metrics need the whole matrix")
                continue
            if main.size(0) < 1 or main.size(1) < 1:
                continue
            stats, max_off = _matrix_orth_terms(main)
            self._pending.append(stats)
            self._pending_max.append(max_off)

    def _all_reduce(self, vec: torch.Tensor, op) -> torch.Tensor:
        if not dist.is_available() or not dist.is_initialized():
            return vec
        dist.all_reduce(vec, op=op)
        return vec

    def _collective_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @torch.no_grad()
    def step(self, global_step: int | None = None) -> dict[str, float]:
        """Reduce the step's per-matrix sums over the world, publish, and return the scalars.

        The monitor-step decision is read from ``step_count`` (which advances in lockstep
        across ranks) BEFORE incrementing — identical to the gate the wrapper used when it
        measured. On a monitor step every rank issues the collectives, contributing zeros
        if it happens to own no orthogonalized matrices this step; a rank must NOT skip on
        empty local pending or it would deadlock peers that do have matrices. The 7th acc
        element is the world matrix count, so "nothing measured anywhere" is decided after
        the reduce, consistently on all ranks.
        """
        if global_step is not None:
            self.step_count = global_step
        was_monitor_step = self._should_monitor()
        self.step_count += 1
        pending, self._pending = self._pending, []
        pending_max, self._pending_max = self._pending_max, []
        self.latest = {}
        if not was_monitor_step:
            return self.latest

        if pending:
            sums = torch.stack(pending).sum(dim=0)
            acc = torch.cat([sums, sums.new_tensor([float(len(pending))])]).to(torch.float64)
            max_off = torch.stack(pending_max).max().to(torch.float32)
        else:
            dev = self._collective_device()
            acc = torch.zeros(7, dtype=torch.float64, device=dev)
            max_off = torch.zeros((), dtype=torch.float32, device=dev)
        self._all_reduce(acc, dist.ReduceOp.SUM)
        self._all_reduce(max_off, dist.ReduceOp.MAX)
        if acc[6] <= 0:
            return self.latest

        n_off = acc[1].clamp(min=1.0)
        n_diag = acc[3].clamp(min=1.0)
        n_fro = acc[5].clamp(min=1.0)
        self.latest = {
            f"{METRIC_PREFIX}/global_offdiag_rms": float((acc[0] / n_off).sqrt()),
            f"{METRIC_PREFIX}/global_diag_err": float((acc[2] / n_diag).sqrt()),
            f"{METRIC_PREFIX}/global_fro_err": float((acc[4] / n_fro).sqrt()),
            f"{METRIC_PREFIX}/max_abs_offdiag": float(max_off),
        }
        training_logs.update(**self.latest)
        return self.latest

    def remove_hooks(self) -> None:
        for target, method, original in self._patched:
            current = target.__dict__.get(method)
            if getattr(current, "_im_orth_patched", False):
                setattr(target, method, original)
        self._patched = []
        self._pending = []
        self._pending_max = []


def setup_weight_orth_monitor(
    model=None,
    optimizer=None,
    monitor_dict: dict | None = None,
    monitor_interval: int = 1,
    verbose: bool = False,
    **_ignored,
):
    """Enable ``orth/*`` weight-orthogonality metrics. Opt-in via ``weight_orth``.

    ``model`` is accepted and ignored so this sits in the same registry as the model-side
    monitors and is driven by the same ``setup_internal_medicine`` call. The optimizer does
    not exist at model-setup time, so the mcore optimizer CLASS is patched instead, covering
    whatever is built later. Registered under the ``orth`` key, matching ``METRIC_PREFIX``.
    """
    monitor = WeightOrthogonalityMonitor(monitor_interval=monitor_interval, verbose=verbose)
    monitor.attach_optimizer_classes()
    if monitor_dict is not None:
        monitor_dict[METRIC_PREFIX] = monitor
    return model
