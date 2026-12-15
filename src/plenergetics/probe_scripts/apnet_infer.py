"""Probe: load AP-Net's pretrained models and predict one dimer's SAPT0 components.

Run inside the TensorFlow environment. AP-Net's own ``infer_sapt.py`` wants a dataset
directory and writes caches into it; this probe instead exercises the two things the gate
actually needs to know - can the 2020-era Keras ``.h5`` files be loaded by a current
TensorFlow, and does a forward pass produce finite numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="unpacked AP-Net source tree")
    ap.add_argument("--dataset", default="s66x8")
    ap.add_argument("--n-dimers", type=int, default=1)
    args = ap.parse_args()

    repo = Path(args.repo)
    out: dict = {"repo": str(repo), "dataset": args.dataset}
    try:
        import numpy as np
        import tensorflow as tf
        out["tensorflow"] = tf.__version__
        try:
            import keras
            out["keras"] = keras.__version__
        except Exception:
            out["keras"] = None
        tf.keras.backend.set_floatx("float64")

        models = sorted(p for p in (repo / "models").glob("*/model.h5"))
        out["n_model_files"] = len(models)
        if not models:
            raise FileNotFoundError("no models/*/model.h5 in the AP-Net tree")

        started = time.time()
        model = tf.keras.models.load_model(str(models[0]), compile=False)
        out["load_seconds"] = round(time.time() - started, 2)
        out["loaded_model"] = models[0].parent.name
        out["n_parameters"] = int(model.count_params())
        out["input_shapes"] = [list(i.shape) for i in model.inputs]

        # A forward pass on zero-filled inputs of the model's own declared shapes. This tests
        # the graph, not the chemistry: real features come from AP-Net's featuriser, which is
        # M2's job. A model that loads but cannot be called is not a usable model.
        batch = [np.zeros([1] + [d if d is not None else 1 for d in i.shape[1:]],
                          dtype="float64") for i in model.inputs]
        started = time.time()
        pred = model.predict(batch, verbose=0)
        out["predict_seconds"] = round(time.time() - started, 2)
        out["prediction_shape"] = list(np.asarray(pred).shape)
        out["prediction_finite"] = bool(np.all(np.isfinite(np.asarray(pred))))
        out["ok"] = True
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(out))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
