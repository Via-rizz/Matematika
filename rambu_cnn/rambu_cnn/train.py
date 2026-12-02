"""Latih & evaluasi CNN kecil.  Contoh:
    python train.py --data-dir data/GTSRB --epochs 25
"""
import argparse, json, time
from datetime import datetime
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import config, dataset, preprocess, model_utils


def to_tensor(X_raw):
    return np.stack([preprocess.normalize(preprocess.enhance(r)) for r in X_raw])


def perturb(X_raw, kind):
    rng = np.random.default_rng(0)
    out = []
    for r in X_raw:
        if kind == "gelap":
            r = (r * 0.5).astype(np.uint8)
        elif kind == "blur":
            r = cv2.GaussianBlur(r, (5, 5), 0)
        elif kind == "noise":
            r = np.clip(r + rng.normal(0, 15, r.shape), 0, 255).astype(np.uint8)
        out.append(r)
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.BASE_DIR / "data"),
                    help="folder dataset, atau file GTSRB_Final_Training_Images.zip")
    ap.add_argument("--download", action="store_true", help="unduh dataset otomatis jika belum ada")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(config.SEED)

    # 1) verifikasi label/kelas
    root = dataset.prepare(a.data_dir, a.download)
    if root is None:
        raise SystemExit(f"Dataset tidak ditemukan di {a.data_dir}. Gunakan --download atau lihat README.")
    check, errors = dataset.verify_dataset(root, config.SUBSET)
    for r in check:
        print(r)
    if errors:
        raise SystemExit("Verifikasi gagal:\n" + "\n".join(errors))

    # 2) muat + split per track
    X_raw, y, groups = dataset.load_subset(root, config.SUBSET)
    tr, va, te = dataset.split_by_track(y, groups)
    print(f"Total={len(y)} train={len(tr)} val={len(va)} test={len(te)}")
    X = to_tensor(X_raw)
    K = len(config.SUBSET)

    # 3) model + augmentasi (hanya pada data latih)
    aug = model_utils.make_augmenter()
    train_ds = (tf.data.Dataset.from_tensor_slices((X[tr], y[tr])).shuffle(4096, seed=config.SEED)
                .batch(a.batch).map(lambda im, lb: (tf.clip_by_value(aug(im, training=True), 0, 1), lb),
                                    num_parallel_calls=tf.data.AUTOTUNE).prefetch(2))
    val_ds = tf.data.Dataset.from_tensor_slices((X[va], y[va])).batch(a.batch)
    model = model_utils.build_model(K)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(K), y=y[tr])))
    hist = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, class_weight=cw, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)])

    # 4) evaluasi pada test (track tidak pernah dilihat)
    pred = model.predict(X[te], verbose=0).argmax(1)
    names = [f"{c}: {config.ALL_CLASSES[c]}" for c in config.SUBSET]
    acc = float((pred == y[te]).mean())
    report = classification_report(y[te], pred, target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y[te], pred, labels=np.arange(K))

    # 5) latensi inferensi per gambar (CPU/GPU lokal; setelah warm-up)
    xs = X[te][:200]
    model(xs[:1], training=False)
    lat = []
    for i in range(len(xs)):
        t = time.perf_counter(); model(xs[i:i + 1], training=False); lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)

    # 6) uji ketahanan sederhana
    rob = {"asli": acc}
    for kind in ["gelap", "blur", "noise"]:
        p = model.predict(to_tensor(perturb(X_raw[te], kind)), verbose=0).argmax(1)
        rob[kind] = float((p == y[te]).mean())

    config.MODEL_DIR.mkdir(exist_ok=True)
    model.save(config.MODEL_PATH)
    json.dump({"ids": config.SUBSET, "names": [config.ALL_CLASSES[c] for c in config.SUBSET]},
              open(config.CLASSES_PATH, "w"), indent=2)
    json.dump({
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "subset": config.SUBSET, "class_names": names, "img_size": config.IMG_SIZE,
        "n_params": int(model.count_params()), "epochs_run": len(hist.history["loss"]),
        "split": "per track 70/15/15",
        "counts": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "test_accuracy": acc, "macro_f1": float(f1_score(y[te], pred, average="macro")),
        "report": report, "confusion_matrix": cm.tolist(),
        "latency_ms": {"mean": float(lat.mean()), "median": float(np.median(lat)),
                       "p95": float(np.percentile(lat, 95)), "n": int(len(lat))},
        "robustness": rob, "dataset_check": check,
        "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
    }, open(config.METRICS_PATH, "w"), indent=2)
    print(f"\nTest accuracy={acc:.4f}  median latency={np.median(lat):.2f} ms  -> tersimpan di {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
