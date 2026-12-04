"""Train and select the best checkpoint for each requested objective."""

from shutil import copyfile

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from graph_energy.data.loaders import loader
from graph_energy.models.edit_model import EditModel


def train(args, manager):
    pl.seed_everything(args.seed)
    analytical = args.objective == "analytical"
    for name in ("analytical",) if analytical else ("delta", "direct"):
        path = args.output / f"{name}.ckpt"
        best = ModelCheckpoint(
            dirpath=args.output / "selection" / name,
            monitor="validation_loss",
            mode="min",
            save_top_k=1,
        )
        callbacks = [best]
        if args.patience:
            callbacks.append(
                EarlyStopping(monitor="validation_loss", mode="min", patience=args.patience)
            )
        trainer = pl.Trainer(
            accelerator=manager.accelerator,
            devices=1,
            max_epochs=args.epochs,
            logger=False,
            callbacks=callbacks,
            default_root_dir=args.output,
        )
        trainer.fit(
            EditModel(direct=name == "direct", analytical=analytical),
            loader(args, "train"),
            loader(args, "val"),
        )
        copyfile(best.best_model_path, path)
        print(f"{name}: best validation loss {best.best_model_score.item():.6f} → {path}")
