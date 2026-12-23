"""Micro-SAM2 automatic segmentation training, always in its isolated runtime."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading

MODEL_FILE = "cellmatchr_microsam2.pt"


def train_microsam2(train_pairs, val_pairs, output, epochs, base_model, advanced):
    """Host side. No Micro-SAM2 imports or training fallback in CellMatchR."""
    import torch
    from .microsam2 import training_command

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[TRAINING] Checking the isolated Micro-SAM2 environment ({device})…", flush=True)
    command, env = training_command(device)
    # Keep temporary torch-em working folders outside the model library.
    with tempfile.TemporaryDirectory(prefix="cmr-sam2-") as scratch:
        request = [train_pairs, val_pairs, output, epochs, base_model, advanced, device, scratch]
        with subprocess.Popen(command, stdin=subprocess.PIPE, env=env) as child:
            child.stdin.write((json.dumps(request, default=str) + "\n").encode())
            child.stdin.flush()
            # Closing this pipe also stops training if the host is killed.
            code = child.wait()
    if code:
        raise RuntimeError(f"Micro-SAM2 training exited with code {code}. Check the log above.")
    path = output / MODEL_FILE
    if not path.is_file():
        raise RuntimeError("Micro-SAM2 finished without exporting its best checkpoint.")
    return str(path)


def _check_runtime():
    root = os.environ.get("CELLMATCHR_MICROSAM2_RUNTIME")
    if (not root or sys.prefix == sys.base_prefix or not sys.flags.isolated
            or not Path(sys.prefix).samefile(root)):
        raise RuntimeError("Micro-SAM2 training requires the isolated CellMatchR Micro-SAM2 environment.")


@contextmanager
def _checked_weights(path):
    """Pass only tensor dictionaries to upstream's general-purpose pickle reader."""
    import torch
    from micro_sam.v2.util import detect_sam2_backbone

    data = torch.load(path, map_location="cpu", weights_only=True)
    model = data.get("model_state") if isinstance(data, dict) else None
    decoder = data.get("decoder_state") if isinstance(data, dict) else None
    if (not isinstance(model, dict) or not isinstance(decoder, dict)
            or "image_encoder.trunk.patch_embed.proj.weight" not in model
            or any(type(k) is not str or not torch.is_tensor(v)
                   for state in (model, decoder) for k, v in state.items())
            or "out_conv.weight" not in decoder or decoder["out_conv.weight"].ndim != 5
            or decoder["out_conv.weight"].shape[0] != 5):
        raise ValueError("Choose a Micro-SAM2 .pt with a full model and automatic cell decoder.")
    arch = detect_sam2_backbone(model) + "_cells"
    with tempfile.TemporaryDirectory(prefix="cmr-sam2-weights-") as folder:
        cleaned = Path(folder) / MODEL_FILE
        torch.save({"model_state": dict(model), "decoder_state": dict(decoder)}, cleaned)
        del data, model, decoder
        yield arch, str(cleaned)


def load_trained_segmenter(path, device):
    """Use the exported encoder AND automatic decoder, with no AMG fallback."""
    from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter
    with _checked_weights(path) as (model_type, checkpoint):
        return get_predictor_and_segmenter(model_type=model_type, checkpoint=checkpoint,
                                           device=device, segmentation_mode="ais")


def _normalize(raw):
    # ImageCollectionDataset passes channels first. Match the predictor's
    # independent percentile normalization of the original brightfield channels.
    from micro_sam.v2.normalization import normalize_raw
    return normalize_raw(raw, axis=(-2, -1))


def _identity_pair(raw, labels):
    return raw, labels


def _collate(samples):
    from torch.nn.functional import pad
    from torch.utils.data import default_collate
    h = max(x.shape[-2] for x, _ in samples)
    w = max(x.shape[-1] for x, _ in samples)
    batch = []
    for x, y in samples:
        padding = (0, w - x.shape[-1], 0, h - x.shape[-2])
        batch.append((pad(x, padding), pad(y, padding)) if any(padding) else (x, y))
    return default_collate(batch)


def _loader(pairs, settings, training):
    from micro_sam.v2.training import default_sam2_loader
    from torch_em.data.sampler import MinInstanceSampler

    loader = default_sam2_loader(
        raw_paths=[p[0] for p in pairs], raw_key=None,
        label_paths=[p[1] for p in pairs], label_key=None,
        mode="automatic", patch_shape=tuple(settings["tile_shape"]),
        is_train=training, shuffle=training, batch_size=settings.get("batch_size", 1),
        n_samples=len(pairs), num_workers=0, with_padding=False,
        sampler=MinInstanceSampler(1, min_size=5, exclude_ids=[0]),
        transform=None if training else _identity_pair,
    )
    # Explicit n_samples bypasses upstream's 100-sample floor. Disable its
    # with-replacement image sampling so every staged tile is used once.
    dataset = loader.dataset.ds
    dataset.sample_random_index = False
    dataset.raw_transform = _normalize
    loader.collate_fn = _collate
    loader.pin_memory = False
    return loader


class _LossLog:
    """Log one entry per epoch without retaining any input images or tensors."""

    def __init__(self, trainer, save_root):
        self.history = {"train_loss": [], "val_loss": [], "learning_rate": []}
        self.total = self.steps = 0

    def log_train(self, step, loss, lr, *args, **kwargs):
        self.total += float(loss.detach().item())
        self.steps += 1
        self.lr = float(lr)

    def log_validation(self, step, metric, *args, **kwargs):
        mean = self.total / self.steps
        if not math.isfinite(mean) or not math.isfinite(metric):
            raise RuntimeError("Non-finite Micro-SAM2 loss. Check the inputs and learning rate.")
        self.history["train_loss"].append(mean)
        self.history["val_loss"].append(float(metric))
        self.history["learning_rate"].append(self.lr)
        self.steps = self.total = 0


def _fit(arch, checkpoint, train, val, epochs, lr, device, scratch, *, freeze_encoder=False):
    """Use micro-sam 2.0.1's train_automatic recipe with torch-em's logger and save hooks."""
    import torch
    import torch_em
    from micro_sam.util import training_autocast_dtype
    from micro_sam.v2.loss.directed_distance_based import DirectedDistanceLoss
    from micro_sam.v2.training import UniSAM2Trainer
    from micro_sam.v2.training.training import _build_unisam2_model

    class CellTrainer(UniSAM2Trainer):
        # Keep only the winning tensors. A full torch-em checkpoint would
        # also persist optimizer state, pickled loaders and source paths.
        def save_checkpoint(self, name, current_metric, best_metric, **kwargs):
            if name == "best":
                self.selected = self.epoch + 1
                self.weights = {k: v.detach().to("cpu", copy=True)
                                for k, v in self.model.state_dict().items()}

    device = torch.device(device)
    model = _build_unisam2_model(arch, device, output_channels=5, checkpoint_path=checkpoint)
    if freeze_encoder:
        model.encoder.requires_grad_(False)
        print("[TRAINING] Image encoder frozen. Training the automatic decoder only.", flush=True)
    loss = DirectedDistanceLoss(mask_distances_in_bg=True, with_boundaries=True, boundary_dice_weight=1.0)
    trainer = torch_em.default_segmentation_trainer(
        name="cells", model=model, train_loader=train, val_loader=val, device=device,
        learning_rate=lr, loss=loss, metric=loss, logger=_LossLog, log_image_interval=50,
        save_root=str(scratch), compile_model=False, trainer_class=CellTrainer,
        scheduler_kwargs={"mode": "min", "factor": 0.9, "patience": 10},
        optimizer_kwargs={"weight_decay": 0.1},
        mixed_precision=training_autocast_dtype(device) is not None, mixed_precision_dtype="bfloat16",
    )
    trainer.fit(epochs=epochs, overwrite_training=True)
    if not hasattr(trainer, "weights"):
        raise RuntimeError("No Micro-SAM2 checkpoint passed validation.")
    return trainer.weights, trainer.logger.history, trainer.selected


def _export(output, original, weights, history, selected):
    import torch
    # Combine the winning UniSAM2 encoder and decoder with unchanged SAM2
    # prompt and memory tensors so the resulting .pt also works offline.
    prefix = "encoder.inner."
    encoder = {"image_encoder." + k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    if encoder.keys() != {k for k in original if k.startswith("image_encoder.")}:
        raise RuntimeError("Micro-SAM2 checkpoint has an incomplete image encoder.")
    original.update(encoder)
    decoder = {k: v for k, v in weights.items() if not k.startswith(prefix)}
    counts = dict(completed_epochs=len(history["val_loss"]), selected_epoch=selected)
    (output / "learning_history.json").write_text(json.dumps(history, allow_nan=False), encoding="utf8")
    (output / "training_epochs.json").write_text(json.dumps(counts), encoding="utf8")
    torch.save({"model_state": original, "decoder_state": decoder}, output / MODEL_FILE)


def _train(train_pairs, val_pairs, output, epochs, base, settings, device, scratch):
    _check_runtime()
    import numpy as np
    import torch
    from contextlib import nullcontext
    from micro_sam.v2 import util
    import microsam2 as runtime

    output, scratch = Path(output), Path(scratch)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The isolated Micro-SAM2 runtime cannot access CUDA. Run setup again.")
    if seed := os.getenv("CELLMATCHR_TRAINING_SEED"):
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
    if base in runtime.TRAINABLE_MODELS:
        runtime._prepare_model_weights(base)
        source = nullcontext((base, None))
    else:
        source = _checked_weights(base)
    with source as (arch, checkpoint):
        print(f"[TRAINING] Micro-SAM2 {arch} on {device}, epoch limit {epochs}", flush=True)
        train = _loader(train_pairs, settings, True)
        val = _loader(val_pairs, settings, False)
        weights, history, selected = _fit(
            arch, checkpoint, train, val, epochs, settings.get("learning_rate", 1e-5), device, scratch,
            freeze_encoder=settings.get("freeze_encoder", False))
        path = checkpoint or util.get_model_cache_directory() / arch
        _, original, _ = util._read_sam2_checkpoint(str(path))
        _export(output, original, weights, history, selected)


if __name__ == "__main__":
    _check_runtime()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from training_worker import watch_parent
    sys.stdout.reconfigure(line_buffering=True)
    request = json.loads(sys.stdin.buffer.readline())
    threading.Thread(target=watch_parent, daemon=True).start()
    _train(*request)
