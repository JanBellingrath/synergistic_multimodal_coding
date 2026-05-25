from omegaconf import DictConfig
import hydra
from hydra.utils import instantiate
import numpy as np
import os
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, EarlyStopping
from evaluation.linear_probe import LinearProbingCallback

# pass the current epoch and total epochs to the model
class EpochInfoCallback(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        current_epoch = trainer.current_epoch
        pl_module.set_current_epoch(current_epoch)

class TotalEpochsCallback(Callback):
    def on_train_start(self, trainer, pl_module):
        total_epochs = trainer.max_epochs
        pl_module.set_total_epochs(total_epochs)

# Force per-epoch flush to W&B so offline runs populate during training,
# not only at run.finish(). Lightning's WandbLogger does not pass commit=True,
# which keeps every metric on step=0 until the run ends.
class WandbCommitCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"_epoch_commit": float(trainer.current_epoch)},
                          step=int(trainer.current_epoch),
                          commit=True)
        except Exception:
            pass

@hydra.main(version_base=None, config_name="train_trifeatures", config_path="./configs")
def main(cfg: DictConfig):
    """Training/test of Multi-Modal models on synthetic toy data (bimodal trifeatures) with
    controllable attributes (shape, color, texture).

    Models currently implemented are:
        - CLIP
        - CrossSelf
        - CoMM
        - InfMasking
    """

    # fix the seed for repro
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # create model + save hyper-parameters
    kwargs = dict()

    if cfg.model.name== "CoMM" or cfg.model.name == "InfMasking":
        kwargs["encoder"] = {
            "encoders": instantiate(cfg.model.encoders),
            "input_adapters": instantiate(cfg.model.adapters)}

    if cfg.model.name == "CLIP":
        encoders = instantiate(cfg.model.encoders)
        kwargs["visual"], kwargs["language"] = encoders[0], encoders[1]
        kwargs["image_projection"] = instantiate(cfg.model.clip_image_projection)
        kwargs["text_projection"] = instantiate(cfg.model.clip_text_projection)

    if cfg.model.name == "CrossSelf":
        encoders = instantiate(cfg.model.encoders)
        kwargs["enc1"] = encoders[0]
        kwargs["enc2"] = encoders[1]
        kwargs["head1"] = instantiate(cfg.model.visual_projection)
        kwargs["head2"] = instantiate(cfg.model.visual_projection)


    model = instantiate(cfg.model.model, optim_kwargs=cfg.optim, **kwargs)

    model.save_hyperparameters(cfg)

    # Data loading code
    data_module = instantiate(cfg.data.data_module, model=cfg.model.name)

    # Linear probing on each tasks from BimodalTrifeatures
    downstream_names = ["share", "unique1", "unique2", "synergy"]
    downstream_data_modules = [instantiate(cfg.data.data_module, model="Sup", biased=False, task=t)
                               for t in downstream_names]
    logger = TensorBoardLogger(build_root_dir(cfg), name="logs")

    # Checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        # dirpath=build_root_dir(cfg),  
        dirpath=os.path.join(logger.log_dir, "checkpoints"), 
        filename='{epoch:02d}-{acc1:.4f}', 
        save_top_k=1,  
        monitor='acc1',
        mode='max',  
    )       

    # Early stopping callback
    es_monitor = os.environ.get("REPRO_ES_MONITOR", "acc1_synergy")
    early_stopping_callback = EarlyStopping(
        monitor=es_monitor,
        patience=10,
        verbose=True,
        mode='max'
    )
    # Build loggers; add a Wandb logger when WANDB_PROJECT is set in the env.
    loggers = [TensorBoardLogger(build_root_dir(cfg), name="logs")]
    if os.environ.get("WANDB_PROJECT"):
        try:
            from pytorch_lightning.loggers import WandbLogger
            wandb_run_name = getattr(cfg, "exp_name", None) or f"{cfg.model.name}-seed_{cfg.seed}"
            wandb_logger = WandbLogger(
                project=os.environ["WANDB_PROJECT"],
                entity=os.environ.get("WANDB_ENTITY") or None,
                name=wandb_run_name,
                save_dir=os.environ.get("WANDB_DIR") or build_root_dir(cfg),
                tags=[
                    str(cfg.model.name),
                    f"seed_{cfg.seed}",
                    "trifeatures",
                    "synergy" if bool(cfg.data.data_module.get("biased", False)) else "redundancy",
                    cfg.mode,
                ],
                config={
                    "model": str(cfg.model.name),
                    "seed": int(cfg.seed),
                    "biased": bool(cfg.data.data_module.get("biased", False)),
                    "max_epochs": int(cfg.trainer.max_epochs),
                    "batch_size": int(cfg.data.data_module.batch_size),
                    "lr": float(cfg.optim.lr),
                    "weight_decay": float(cfg.optim.weight_decay),
                    "embed_dim": int(cfg.model.model.encoder.embed_dim),
                    "temperature": float(cfg.model.model.loss_kwargs.temperature),
                    "es_monitor": es_monitor,
                },
            )
            loggers.append(wandb_logger)
        except Exception as _wandb_exc:
            print(f"[wandb disabled] {_wandb_exc!r}")
    # Trainer + fit
    trainer = instantiate(
        cfg.trainer,
        default_root_dir=build_root_dir(cfg),
        logger=loggers,
        callbacks=[
            EpochInfoCallback(),
            TotalEpochsCallback(),
            LinearProbingCallback(downstream_data_modules,
                                         names=downstream_names,
                                         val_loaders=False), # if False, split the val from the train set
                                         early_stopping_callback,
                                         checkpoint_callback,
                                         WandbCommitCallback()],
    )

    if cfg.mode == "train":
        trainer.fit(model, datamodule=data_module)
    else:
        trainer.test(model, datamodule=data_module, ckpt_path=getattr(cfg, "ckpt_path", None))


def build_root_dir(cfg: DictConfig):
    # set directory for logs and checkpoints
    root_dir = os.path.join(cfg.trainer.default_root_dir, cfg.model.name, "bimodal_trifeatures")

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