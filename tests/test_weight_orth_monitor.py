"""Unit tests for the Megatron weight-orthogonality monitor (pure torch, CPU).

Covers the per-matrix metric math (``_matrix_orth_terms``) and the monitor's
measure/reduce/report cycle driven by fake optimizers, mirroring the fake-optimizer
style of the OptimUpdateMonitor tests. No megatron.core / distributed needed: the
monitor imports megatron lazily and ``step`` is a no-op reduce when dist is uninit.
"""

import importlib
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SRC))

importlib.import_module("_backend_env").skip_unless_backend("megatron")

try:
    torch = importlib.import_module("torch")
except Exception as exc:  # pragma: no cover - optional backend
    raise unittest.SkipTest(f"torch backend unavailable: {exc}") from exc

# Load weight_orth_monitor by file path under a STUBBED backends.megatron package, so
# the test runs without megatron-core: the real package __init__ eagerly imports sibling
# monitors (moe_monitor, ...) that need megatron, but this monitor itself only needs torch.
importlib.import_module("internal_medicine")
importlib.import_module("internal_medicine.backends")
_PKG = "internal_medicine.backends.megatron"
if _PKG not in sys.modules:
    _stub = types.ModuleType(_PKG)
    _stub.__path__ = [str(SRC / "internal_medicine" / "backends" / "megatron")]
    sys.modules[_PKG] = _stub
_spec = importlib.util.spec_from_file_location(
    _PKG + ".weight_orth_monitor",
    SRC / "internal_medicine" / "backends" / "megatron" / "weight_orth_monitor.py",
)
wom = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wom
_spec.loader.exec_module(wom)
training_logs = importlib.import_module("internal_medicine.core.training_logs").training_logs
WeightOrthogonalityMonitor = wom.WeightOrthogonalityMonitor


def _orthonormal(n, p):
    q, _ = torch.linalg.qr(torch.randn(n, p, dtype=torch.float32))
    return q  # n x p, columns orthonormal


def _fake_inner(mains, orthogonalizing=True):
    """A fake Float16 inner optimizer: whole fp32 mains + optional ``orthogonalize``."""
    inner = SimpleNamespace()
    if orthogonalizing:
        inner.orthogonalize = lambda *a, **k: None
    return SimpleNamespace(
        is_stub_optimizer=False,
        optimizer=inner,
        fp32_from_float16_groups=[list(mains)],
    )


class MatrixOrthTermsTest(unittest.TestCase):
    def test_orthonormal_is_near_zero(self):
        X = _orthonormal(128, 48)
        stats, max_off = wom._matrix_orth_terms(X)
        ss_off, n_off, ss_diag, n_diag, ss_fro, n_fro = stats.tolist()
        self.assertAlmostEqual(n_off, 48 * 47, places=3)
        self.assertAlmostEqual(n_diag, 48, places=3)
        self.assertAlmostEqual(n_fro, 48, places=3)
        self.assertLess(math.sqrt(ss_off / n_off), 1e-5)
        self.assertLess(math.sqrt(ss_diag / n_diag), 1e-5)
        self.assertLess(float(max_off), 1e-5)

    def test_fro_equals_offdiag_plus_diag(self):
        X = torch.randn(64, 20, dtype=torch.float32)  # not orthonormal
        stats, _ = wom._matrix_orth_terms(X)
        ss_off, _, ss_diag, _, ss_fro, _ = stats.tolist()
        self.assertAlmostEqual(ss_fro, ss_off + ss_diag, places=3)
        self.assertGreater(ss_off, 1e-3)

    def test_orientation_rows_lt_cols(self):
        # p (= min dim) must be the SMALL dim regardless of input orientation.
        X = _orthonormal(96, 32).mT  # 32 x 96, rows < cols
        stats, _ = wom._matrix_orth_terms(X)
        _, n_off, _, n_diag, _, _ = stats.tolist()
        self.assertAlmostEqual(n_diag, 32, places=3)
        self.assertAlmostEqual(n_off, 32 * 31, places=3)

    def test_scaled_identity_has_known_diag_err(self):
        X = 1.1 * torch.eye(16, dtype=torch.float32)  # col norms = 1.1
        stats, max_off = wom._matrix_orth_terms(X)
        ss_off, _, ss_diag, n_diag, _, _ = stats.tolist()
        self.assertLess(float(max_off), 1e-5)  # still diagonal
        self.assertAlmostEqual(math.sqrt(ss_diag / n_diag), 1.1**2 - 1.0, places=4)


class MonitorCycleTest(unittest.TestCase):
    def setUp(self):
        if hasattr(training_logs, "clear"):
            training_logs.clear()

    def _run_once(self, monitor, opt):
        monitor._measure_safe(opt)  # the interval gate lives here, as in the real wrapper
        return monitor.step()

    def test_orthonormal_mains_report_near_zero(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=1)
        opt = _fake_inner([_orthonormal(100, 40), _orthonormal(64, 64)])
        out = self._run_once(monitor, opt)
        self.assertIn("orth/global_offdiag_rms", out)
        self.assertLess(out["orth/global_offdiag_rms"], 1e-4)
        self.assertLess(out["orth/global_diag_err"], 1e-4)
        self.assertLess(out["orth/max_abs_offdiag"], 1e-4)

    def test_non_orthonormal_mains_report_large(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=1)
        opt = _fake_inner([torch.randn(80, 32, dtype=torch.float32)])
        out = self._run_once(monitor, opt)
        self.assertGreater(out["orth/global_offdiag_rms"], 1e-2)
        self.assertGreater(out["orth/max_abs_offdiag"], 1e-2)

    def test_non_orthogonalizing_optimizer_skipped(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=1)
        opt = _fake_inner([torch.randn(80, 32, dtype=torch.float32)], orthogonalizing=False)
        out = self._run_once(monitor, opt)
        self.assertEqual(out, {})

    def test_stub_optimizer_skipped(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=1)
        opt = _fake_inner([torch.randn(80, 32, dtype=torch.float32)])
        opt.is_stub_optimizer = True
        out = self._run_once(monitor, opt)
        self.assertEqual(out, {})

    def test_interval_gating_skips_measurement(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=4)
        opt = _fake_inner([torch.randn(80, 32, dtype=torch.float32)])
        results = [self._run_once(monitor, opt) for _ in range(4)]
        # step_count starts at 0 -> only the first (0 % 4 == 0) measures.
        self.assertNotEqual(results[0], {})
        self.assertEqual(results[1], {})
        self.assertEqual(results[2], {})
        self.assertEqual(results[3], {})

    def test_1d_params_ignored(self):
        monitor = WeightOrthogonalityMonitor(monitor_interval=1)
        opt = _fake_inner([torch.randn(50, dtype=torch.float32), _orthonormal(100, 40)])
        out = self._run_once(monitor, opt)
        self.assertLess(out["orth/global_offdiag_rms"], 1e-4)


if __name__ == "__main__":
    unittest.main()
