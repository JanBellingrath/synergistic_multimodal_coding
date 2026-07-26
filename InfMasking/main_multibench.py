from omegaconf import DictConfig
import hydra
from hydra.utils import instantiate
import json
import numpy as np
import os
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import Callback,ModelCheckpoint,EarlyStopping
import pytorch_lightning as pl

# pass the current epoch and total epochs to the model
class EpochInfoCallback(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        current_epoch = trainer.current_epoch
        pl_module.set_current_epoch(current_epoch)

class TotalEpochsCallback(Callback):
    def on_train_start(self, trainer, pl_module):
        total_epochs = trainer.max_epochs
        pl_module.set_total_epochs(total_epochs)


class SmokeAcc1Callback(Callback):
    """Log a dummy ``acc1`` so ModelCheckpoint can save during smoke runs.

    Full MultiBench linear probing on UR-FUNNY dominates smoke wall-time; skip it
    when ``smoke_skip_probe=true``. Production / paper-faithful runs keep the
    real LinearProbingCallback.
    """

    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.log("acc1", 0.0, on_epoch=True, prog_bar=True, logger=True)


@hydra.main(version_base=None, config_name="train_multibench", config_path="./configs")
def main(cfg: DictConfig):
    """Training/test of Multi-Modal models on MultiBench dataset.
    Models currently implemented are:
        - CLIP
        - CrossSelf
        - CoMM
        - InfMasking
        - SynFoNCE
    """

    # fix the seed for repro
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed) 

    # create model + save hyper-parameters
    dataset = cfg.data.data_module.dataset # Which MultiBench dataset to load
    kwargs = dict()
    if cfg.model.name in {"CoMM", "InfMasking", "SynFoNCE"}:
        encoders = instantiate(cfg[dataset]["encoders"]) # encoders specific to each dataset
        adapters = instantiate(cfg[dataset]["adapters"]) # adapters also specific
        kwargs["encoder"] = {
            "encoders": encoders,
            "input_adapters": adapters}
    elif cfg.model.name == "CLIP":
        encoders = instantiate(cfg[dataset]["encoders"]) # encoders specific to each dataset
        kwargs["visual"], kwargs["language"] = encoders[0], encoders[1]
        kwargs["image_projection"] = instantiate(cfg[dataset].clip_projection1)
        kwargs["text_projection"] = instantiate(cfg[dataset].clip_projection2)
    elif cfg.model.name == "CrossSelf":
        encoders = instantiate(cfg[dataset]["encoders"])
        kwargs["enc1"] = encoders[0]
        kwargs["enc2"] = encoders[1]
        kwargs["head1"] = instantiate(cfg[dataset].projection_head1)
        kwargs["head2"] = instantiate(cfg[dataset].projection_head2)

    model = instantiate(cfg.model.model, optim_kwargs=cfg.optim, **kwargs)

    model.save_hyperparameters(cfg)

    # Data loading code
    data_kwargs = dict(model=cfg.model.name,
                       modalities=cfg[dataset]["modalities"],
                       task=cfg[dataset]["task"])
    if cfg.model.name == "SynFoNCE":
        data_kwargs["synfonce_seed"] = cfg.seed
    data_module = instantiate(cfg.data.data_module,
                              **data_kwargs,
                              **cfg[dataset]["kwargs"])

    downstream_data_module = instantiate(cfg.data.data_module,
                                         model="Sup",
                                         modalities=cfg[dataset]["modalities"],
                                         task=cfg[dataset]["task"])

    logger = TensorBoardLogger(build_root_dir(cfg), name="logs")

    # Checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"), 
        filename='{epoch:02d}-{acc1:.4f}', 
        save_top_k=1,
        monitor='acc1',
        mode='max' 
    )

    # Early stopping is opt-in. Legacy MultiBench scripts leave it disabled
    # (historically commented out). Paper-faithful Affect stage-one training
    # enables it via early_stopping=true (patience 20 on validation acc1).
    early_stopping_enabled = bool(cfg.get("early_stopping", False))
    early_stopping_patience = int(cfg.get("early_stopping_patience", 20))
    smoke_skip_probe = bool(cfg.get("smoke_skip_probe", False))
    if smoke_skip_probe:
        probe_callback = SmokeAcc1Callback()
    else:
        probe_callback = instantiate(
            cfg.linear_probing,
            downstream_data_modules=[downstream_data_module],
            names=[dataset],
        )
    callbacks = [
        EpochInfoCallback(),
        TotalEpochsCallback(),
        checkpoint_callback,
        probe_callback,
    ]
    if early_stopping_enabled:
        callbacks.insert(
            2,
            EarlyStopping(
                monitor="acc1",
                patience=early_stopping_patience,
                verbose=True,
                mode="max",
            ),
        )

    # Persist run metadata next to TensorBoard logs for provenance.
    meta = {
        "dataset": dataset,
        "model": cfg.model.name,
        "seed": int(cfg.seed),
        "exp_name": getattr(cfg, "exp_name", None),
        "early_stopping": early_stopping_enabled,
        "early_stopping_patience": (
            early_stopping_patience if early_stopping_enabled else None
        ),
        "smoke_skip_probe": smoke_skip_probe,
        "max_epochs": int(cfg.trainer.max_epochs),
        "batch_size": int(cfg.data.data_module.batch_size),
        "optim": {
            "lr": float(cfg.optim.lr),
            "weight_decay": float(cfg.optim.weight_decay),
        },
    }
    root_dir = build_root_dir(cfg)
    os.makedirs(root_dir, exist_ok=True)
    with open(os.path.join(root_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")

    # Trainer + fit
    trainer = instantiate(
        cfg.trainer,
        default_root_dir=root_dir,
        logger=[logger],
        callbacks=callbacks,
    )
        
    if cfg.mode == "train":
        trainer.fit(model, datamodule=data_module, ckpt_path=getattr(cfg, "ckpt_path", None))
    else:
        trainer.test(model, datamodule=data_module, ckpt_path=getattr(cfg, "ckpt_path", None))

def build_root_dir(cfg: DictConfig):
    # set directory for logs and checkpoints
    root_dir = os.path.join(cfg.trainer.default_root_dir, cfg.model.name, cfg.data.data_module.dataset)
    # modify `root_dir` if in test mode to match pre-trained model's path
    if cfg.mode == "test":
        if cfg.ckpt_path is None:
            print(UserWarning("`ckpt_path` is not set during testing."))
        else:
            root_dir = os.path.join(os.path.dirname(cfg.ckpt_path), "test")

    if getattr(cfg, "exp_name", None) is not None:
        root_dir = os.path.join(root_dir, cfg.exp_name)
    return root_dir


if __name__ == '__main__':

    main()