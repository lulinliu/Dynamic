"""Read the saved state of every member and replay held-out predictions without any held-out targets."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
import torch
from dw014.models import Predictor, Corrector, Scaler


def check(cache_path, out):
    report = out / "prediction"
    cfg = json.loads((report / "config.json").read_text())
    hyper = cfg["config"]
    assert cfg["cache"]["sha256"] == hashlib.sha256(cache_path.read_bytes()).hexdigest()
    with np.load(cache_path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    with np.load(report / "predictions.npz", allow_pickle=False) as npz:
        pred = dict(npz)
    with np.load(out / "last.npz", allow_pickle=False) as npz:
        state = dict(npz)
    with (out / "updates.csv").open() as f:
        logs = list(csv.DictReader(f))
    assert hashlib.sha256((out / "last.npz").read_bytes()).hexdigest() == logs[-1]["checkpoint_sha256"]
    assert all(row["job"] == cfg["job"] and row["code"] == cfg["program"] for row in logs)
    assert all(row["manifest_sha256"] == cfg["cache"]["sha256"] for row in logs)
    with (report / "per_row_errors.csv").open() as f:
        donors = [list(data["id"]).index(r["shuffle_donor_id"]) for r in csv.DictReader(f)]
    assert np.array_equal(pred["id"], data["id"])
    tr = data["split"] == "train"
    te = ~tr
    a = data["a"]
    N, T, D = a.shape
    K, H = data["c"].shape[1], data["b_phys"].shape[1]
    # Test targets are intentionally absent from the following computation.
    c_train = data.pop("c")[tr]
    def load(name, model, info):
        digest = hashlib.sha256()
        params = {}
        for param in model.state_dict():
            x = state.pop(name + "/" + param)
            assert np.isfinite(x).all() and x.dtype == np.float32
            digest.update(param.encode())
            digest.update(x.tobytes())
            params[param] = torch.from_numpy(x)
        assert digest.hexdigest() == info["final_sha256"]
        assert info["init_sha256"] != digest.hexdigest()
        seq = [int(row["member_step"]) for row in logs if row["member"] == name]
        assert seq == list(range(1, info["steps"] + 1))
        model.load_state_dict(params, strict=True)
        model.eval()
        print(name, "SHA", digest.hexdigest(), "updates", len(seq))
        return model
    def match(name, actual):
        expected = pred["pred_" + name][te]
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        print(name, "held-out max |diff|", float(np.max(np.abs(actual-expected))))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=3e-5)
    torch.set_num_threads(2)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32)
    def scale(x, y):
        return Scaler(np.vstack([x.reshape(-1, D), y.reshape(-1, D)]))
    with torch.no_grad():
        fold_pred = []
        for info in cfg["A_folds"]:
            fold = info["fold"]
            train = pred["fold"][tr] != fold
            s = scale(a[tr][train], c_train[train])
            m = load("A" + str(fold), Predictor(T, D, K, hyper["a_hidden"]), info)
            fold_pred.append(s.inv(m(tensor(s.fwd(a))).numpy())[te])
        base = np.mean(fold_pred, axis=0)
        match("A", base)
        last_sd = scale(a[tr], c_train).sd
        aa = a.reshape(N,-1)
        aa = Scaler(aa[tr]).fwd(aa)
        projection = np.random.default_rng(hyper["seed"]+31337).standard_normal((T*D,H)).astype(np.float32)/np.sqrt(T*D)
        for arm, info in cfg["correctors"].items():
            if arm == "vis":
                aux = np.einsum("ij,jk->ik",aa,projection,optimize=False)
            elif arm == "phys_shuf":
                aux = data["b_phys"][donors]
            else:
                aux = data["b_"+arm]
            model = Corrector(T,D,K,H,hyper["corr_width"],hyper["corr_bottleneck"])
            model = load(arm, model, info)
            delta = model(tensor(aa), tensor(Scaler(aux[tr]).fwd(aux))).numpy()[te]
            match(arm, base + delta*last_sd)
    assert not state
    print("PASS held-out predictions reproduced with training targets only")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    check(args.cache, args.run_dir)
