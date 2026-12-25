"""DW-014 pilot tests on the SYNTHETIC fixture (code checks only; no test asserts a positive scientific result).

Run from the package root:  OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from dw014.contract import ContractError, load_npz, validate_arrays  # noqa: E402
from dw014.fixture import make_fixture  # noqa: E402
from dw014.models import Corrector, n_params  # noqa: E402
from dw014.pipeline import CORR_ARMS, Config, ShuffleError, evaluate, run, shuffle_donors  # noqa: E402

FAST = Config(seed=0, threads=1, a_steps=60, corr_steps=60, a_hidden=16, corr_width=16, corr_bottleneck=4,
              n_boot=200)
TMP = os.environ.get("DW014_TMP", os.path.join(ROOT, "_tmp"))


def fx(**kw):
    return make_fixture(seed=0, **kw)


def silent(*a, **k):
    pass


class TestContract(unittest.TestCase):
    def test_unknown_phase_train_only(self):
        arr = fx()
        arr["phase"] = arr["phase"].astype("U7")
        arr["phase"][arr["split"] == "train"] = "unknown"
        validate_arrays(arr)
        arr["phase"][arr["split"] == "test"] = "unknown"
        with self.assertRaises(ContractError):
            validate_arrays(arr)

    def test_fixture_valid_and_roundtrip_without_pickle(self):
        arr = fx()
        os.makedirs(TMP, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            p = os.path.join(d, "f.npz")
            np.savez(p, **arr)
            cache = load_npz(p)
        self.assertEqual((cache.T, cache.D, cache.K, cache.H), (4, 12, 3, 16))
        self.assertEqual(len(cache.sha256), 64)

    def test_object_array_rejected(self):
        arr = fx()
        arr["view"] = arr["view"].astype(object)
        os.makedirs(TMP, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            p = os.path.join(d, "f.npz")
            np.savez(p, **arr)
            with self.assertRaises(ContractError):
                load_npz(p)

    def _bad(self, mutate, msg):
        arr = fx()
        mutate(arr)
        with self.assertRaisesRegex(ContractError, msg):
            validate_arrays(arr)

    def test_missing_key(self):
        self._bad(lambda a: a.pop("b_motion"), "missing")

    def test_extra_key(self):
        self._bad(lambda a: a.__setitem__("label", a["category"].copy()), "unexpected")

    def test_nonfinite(self):
        def m(a):
            a["c"][3, 1, 2] = np.nan
        self._bad(m, "non-finite")

        def m2(a):
            a["b_phys"][0, 0] = np.inf
        self._bad(m2, "non-finite")

    def test_wrong_dtype(self):
        self._bad(lambda a: a.__setitem__("a", a["a"].astype(np.float64)), "float32")
        self._bad(lambda a: a.__setitem__("id", a["id"].astype(bytes)), "Unicode")

    def test_T_too_short(self):
        self._bad(lambda a: a.__setitem__("a", a["a"][:, -1:].copy()), "T >= 2")

    def test_shape_mismatch(self):
        self._bad(lambda a: a.__setitem__("c", a["c"][:, :, :5].copy()), "c must be")
        self._bad(lambda a: a.__setitem__("b_desc", a["b_desc"][:, :7].copy()), "common H")

    def test_duplicate_id(self):
        def m(a):
            a["id"][5] = a["id"][4]
        self._bad(m, "duplicate ids")

    def test_bad_phase_split(self):
        def m(a):
            a["phase"][0] = "during"
        self._bad(m, "phase")

        def m2(a):
            a["split"][0] = "val"
        self._bad(m2, "split")

    def test_event_leak_rejected(self):
        def m(a):
            te = np.where(a["split"] == "test")[0][0]
            tr = np.where(a["split"] == "train")[0][0]
            a["event"][te] = a["event"][tr]
        self._bad(m, "event")

    def test_rig_leak_rejected(self):
        def m(a):
            te = np.where(a["split"] == "test")[0][0]
            tr = np.where(a["split"] == "train")[0][0]
            a["rig"][te] = a["rig"][tr]
        self._bad(m, "rig")

    def test_no_test_rows(self):
        def m(a):
            a["split"][:] = "train"
        self._bad(m, "no test rows")


class TestShuffle(unittest.TestCase):
    def test_donor_rules(self):
        cache = validate_arrays(fx())
        donor, valid, modes = shuffle_donors(cache.meta, 0, "error")
        m = cache.meta
        self.assertTrue(valid.all())
        for i, j in enumerate(donor):
            self.assertEqual(m["split"][i], m["split"][j])
            self.assertEqual(m["category"][i], m["category"][j])
            self.assertNotEqual(m["event"][i], m["event"][j])

    def test_unmatched_raises_or_marks(self):
        arr = fx()
        lone = np.where(arr["split"] == "test")[0]
        ev0 = arr["event"][lone[0]]
        rows = np.where(arr["event"] == ev0)[0]
        arr["category"][rows] = "only_here"
        cache = validate_arrays(arr)
        with self.assertRaises(ShuffleError):
            shuffle_donors(cache.meta, 0, "error")
        donor, valid, _ = shuffle_donors(cache.meta, 0, "mark")
        self.assertFalse(valid[rows].any())
        self.assertTrue((donor[rows] == -1).all())
        self.assertTrue(valid[np.setdiff1d(np.arange(len(valid)), rows)].all())


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arr = fx()
        cls.cache = validate_arrays(cls.arr)
        cls.res = run(cls.cache, FAST, log=silent)

    def test_parameters_really_update(self):
        for info in self.res["a_info"]:
            self.assertTrue(info["all_params_changed"], info["fold"])
        for arm, info in self.res["c_info"].items():
            self.assertTrue(info["all_params_changed"], arm)

    def test_oof_folds_disjoint_by_event(self):
        fold, m = self.res["fold"], self.cache.meta
        tr = m["split"] == "train"
        self.assertTrue((fold[~tr] == -1).all())
        self.assertEqual(set(fold[tr].tolist()), {0, 1, 2})
        for e in set(m["event"][tr].tolist()):
            self.assertEqual(len(set(fold[m["event"] == e].tolist())), 1, e)
        for info in self.res["a_info"]:
            self.assertFalse(set(info["train_events"]) & set(info["oof_events"]))
        A = self.res["preds"]["A"]
        self.assertTrue(np.isfinite(A).all())

    def test_arms_same_init_and_size(self):
        infos = self.res["c_info"]
        self.assertEqual(set(infos), set(CORR_ARMS))
        self.assertEqual(len({v["init_sha256"] for v in infos.values()}), 1)
        self.assertEqual(len({v["n_params"] for v in infos.values()}), 1)
        self.assertEqual(len({v["steps"] for v in infos.values()}), 1)
        c = self.cache
        self.assertEqual(n_params(Corrector(c.T, c.D, c.K, c.H, FAST.corr_width, FAST.corr_bottleneck)),
                         infos["phys"]["n_params"])

    def test_corrector_preds_only_on_test(self):
        tr = self.cache.mask("train")
        for arm in CORR_ARMS:
            p = self.res["preds"][arm]
            self.assertTrue(np.isnan(p[tr]).all(), arm)
            self.assertTrue(np.isfinite(p[~tr]).all(), arm)

    def test_replacing_test_c_leaves_all_predictions_unchanged(self):
        arr2 = {k: v.copy() for k, v in self.arr.items()}
        te = arr2["split"] == "test"
        rng = np.random.default_rng(123)
        arr2["c"][te] = rng.standard_normal(arr2["c"][te].shape).astype(np.float32) * 10 + 3
        res2 = run(validate_arrays(arr2), FAST, log=silent)
        for arm, p in self.res["preds"].items():
            self.assertTrue(np.array_equal(p, res2["preds"][arm], equal_nan=True), arm)
        self.assertTrue(np.array_equal(self.res["donor"], res2["donor"]))
        # but test errors do change, i.e. the test really used the replaced c
        e1, *_ = evaluate(self.cache, self.res, 50, 0)
        e2, *_ = evaluate(validate_arrays(arr2), res2, 50, 0)
        self.assertFalse(np.allclose(e1["A"][te], e2["A"][te]))

    def test_no_fitting_on_test_rows(self):
        """Replace every numeric input of the test rows: all fitted scalers and trained weights stay byte-identical,
        and training-row predictions do not move (preprocessing and training never read test data)."""
        arr2 = {k: v.copy() for k, v in self.arr.items()}
        te = arr2["split"] == "test"
        rng = np.random.default_rng(321)
        for k in ("a", "b_desc", "b_motion", "b_phys", "c"):
            arr2[k][te] = (rng.standard_normal(arr2[k][te].shape) * 5 - 2).astype(np.float32)
        res2 = run(validate_arrays(arr2), FAST, log=silent)
        for i1, i2 in zip(self.res["a_info"], res2["a_info"]):
            self.assertEqual(i1["scaler_sha256"], i2["scaler_sha256"])
            self.assertEqual(i1["final_sha256"], i2["final_sha256"])
        for arm in CORR_ARMS:
            self.assertEqual(self.res["c_info"][arm]["scaler_sha256"], res2["c_info"][arm]["scaler_sha256"], arm)
            self.assertEqual(self.res["c_info"][arm]["final_sha256"], res2["c_info"][arm]["final_sha256"], arm)
        for arm in ("last", "cv", "A"):
            self.assertTrue(np.array_equal(self.res["preds"][arm][~te], res2["preds"][arm][~te]), arm)

    def test_metadata_is_not_a_model_input(self):
        arr2 = {k: v.copy() for k, v in self.arr.items()}
        arr2["view"] = np.array([f"V_{s[::-1]}" for s in arr2["view"]], dtype=str)
        arr2["phase"] = np.roll(arr2["phase"], 7)
        arr2["rig"] = np.array([f"R{s}" for s in arr2["rig"]], dtype=str)
        res2 = run(validate_arrays(arr2), FAST, log=silent)
        for arm, p in self.res["preds"].items():
            self.assertTrue(np.array_equal(p, res2["preds"][arm], equal_nan=True), arm)

    def test_evaluation_tables(self):
        err, arm_rows, cmp_rows, oof_rows = evaluate(self.cache, self.res, 200, 0)
        phases = {r["phase"] for r in cmp_rows}
        self.assertEqual(phases, {"pre", "near", "post", "all"})
        allrow = [r for r in cmp_rows if r["phase"] == "all" and r["segment"] == "all"]
        self.assertEqual({r["control"] for r in allrow}, {"A", "vis", "desc", "motion", "phys_shuf"})
        n_test_events = len(set(self.cache.meta["event"][self.cache.mask("test")].tolist()))
        for r in allrow:
            self.assertEqual(r["n_events"], n_test_events)
            self.assertLessEqual(r["ci_lo"], r["mean"])
            self.assertLessEqual(r["mean"], r["ci_hi"])
        # paired difference = event-equal arm difference (same rows)
        s = {(r["arm"]): r["mse_event_equal"] for r in arm_rows if r["phase"] == "all" and r["segment"] == "all"}
        a_row = [r for r in allrow if r["control"] == "A"][0]
        self.assertAlmostEqual(a_row["mean"], s["A"] - s["phys"], places=6)

    def test_mark_policy_runs_and_excludes(self):
        arr = {k: v.copy() for k, v in self.arr.items()}
        te_ev = arr["event"][arr["split"] == "test"][0]
        rows = arr["event"] == te_ev
        arr["category"][rows] = "lonely"
        cache = validate_arrays(arr)
        with self.assertRaises(ShuffleError):
            run(cache, FAST, log=silent)
        cfg = Config(**{**FAST.__dict__, "shuffle_policy": "mark"})
        res = run(cache, cfg, log=silent)
        self.assertTrue(np.isnan(res["preds"]["phys_shuf"][rows]).all())
        _, _, cmp_rows, _ = evaluate(cache, res, 50, 0)
        r = [x for x in cmp_rows if x["phase"] == "all" and x["segment"] == "all" and x["control"] == "phys_shuf"][0]
        n_ev = len(set(cache.meta["event"][cache.mask("test")].tolist()))
        self.assertEqual(r["n_events"], n_ev - 1)

    def test_threads_limited(self):
        with self.assertRaises(ValueError):
            run(self.cache, Config(**{**FAST.__dict__, "threads": 8}), log=silent)


if __name__ == "__main__":
    unittest.main()
