"""Train graph encoder with self-supervised / hybrid objective."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data.augmentation import augment_graphs_with_ldm
from src.data.dataset import get_graph_label, make_dataloader
from src.data.good_d_benchmark import OODSplit
from src.losses.consistency_loss import cross_view_consistency_loss
from src.models.classifier import GraphClassifier
from src.models.gvae import GVAE
from src.models.latent_diffusion import LatentDiffusionModel
from src.utils.ema import ModelEMA
from src.utils.optimizer import build_adamw, build_cosine_warmup_scheduler, clip_gradients
from src.utils import save_checkpoint


def _nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    batch_size = z1.size(0)
    reps = torch.cat([z1, z2], dim=0)
    sim = reps @ reps.t() / temperature
    mask = torch.eye(2 * batch_size, device=z1.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    targets = torch.arange(batch_size, device=z1.device)
    targets = torch.cat([targets + batch_size, targets], dim=0)
    return F.cross_entropy(sim, targets)


def _labels_from_batch(batch) -> torch.Tensor:
    labels = []
    for i in range(batch.num_graphs):
        label = get_graph_label(batch.get_example(i))
        labels.append(label if label is not None else 0)
    return torch.tensor(labels, device=batch.x.device, dtype=torch.long)


def _feature_dropout_view(data, drop_rate: float = 0.1):
    """Light graph feature dropout augmentation."""
    data = data.clone()
    if data.x is not None and drop_rate > 0:
        mask = torch.rand(data.x.size(0), device=data.x.device) > drop_rate
        data.x = data.x.clone()
        data.x[~mask] = 0.0
    return data


def train_classifier(
    split: OODSplit,
    cfg: dict,
    device: torch.device,
    output_dir: Path,
    gvae: GVAE | None = None,
    ldm: LatentDiffusionModel | None = None,
    seed: int | None = None,
) -> GraphClassifier:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    cls_cfg = cfg["classifier"]
    pretrain_cfg = cfg.get("pretrain", {})
    opt_cfg = cfg.get("optimizer", {})
    mode = cls_cfg.get("mode", "self_supervised")

    train_graphs = split.id_train
    if gvae is not None and ldm is not None and pretrain_cfg.get("augment_ratio", 0) > 0:
        train_graphs = augment_graphs_with_ldm(
            split.id_train, gvae, ldm, device,
            noise_scale=pretrain_cfg["augment_ratio"],
        )

    train_loader = make_dataloader(
        train_graphs,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
    )

    in_dim = split.id_train[0].x.size(-1)
    num_classes = max(split.num_classes, 2)
    model = GraphClassifier(
        in_dim=in_dim,
        hidden_dim=model_cfg["hidden_dim"],
        num_classes=num_classes,
        num_layers=model_cfg["num_gnn_layers"],
        dropout=model_cfg["dropout"],
        proj_dim=cls_cfg.get("proj_dim", model_cfg["hidden_dim"]),
        use_projection=cls_cfg.get("use_projection", True),
    ).to(device)

    if gvae is not None and cls_cfg.get("init_from_gvae", True):
        model.load_encoder_from_gvae(gvae)

    optimizer = build_adamw(
        model.parameters(),
        lr=cls_cfg["lr"],
        weight_decay=cls_cfg.get("weight_decay", opt_cfg.get("weight_decay", 1e-4)),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        total_epochs=cls_cfg["epochs"],
        warmup_epochs=opt_cfg.get("warmup_epochs", 10),
        min_lr_ratio=opt_cfg.get("min_lr_ratio", 0.01),
    )

    ema = ModelEMA(model, decay=cls_cfg.get("ema_decay", 0.999)) if cls_cfg.get("use_ema", True) else None
    temperature = cls_cfg.get("temperature", 0.2)
    view_drop = cls_cfg.get("view_dropout", 0.1)
    hybrid_weight = cls_cfg.get("supervised_weight", 0.2)
    eval_every = cls_cfg.get("eval_every", 10)
    epoch_metrics: list[dict] = []

    for epoch in range(cls_cfg["epochs"]):
        model.train()
        for batch in tqdm(train_loader, desc=f"Classifier {epoch+1}/{cls_cfg['epochs']}", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()

            if mode in ("self_supervised", "hybrid"):
                view1 = _feature_dropout_view(batch, view_drop)
                view2 = _feature_dropout_view(batch, view_drop)
                _, emb1, proj1 = model(view1, return_emb=True, return_proj=True)
                _, emb2, proj2 = model(view2, return_emb=True, return_proj=True)
                loss = _nt_xent_loss(proj1, proj2, temperature)
                loss = loss + cls_cfg.get("emb_consistency_weight", 0.3) * cross_view_consistency_loss(emb1, emb2)

                if mode == "hybrid":
                    labels = _labels_from_batch(batch)
                    logits = model.classifier(model.encode_graph(batch.x, batch.edge_index, batch.batch))
                    loss = loss + hybrid_weight * F.cross_entropy(logits, labels)
            else:
                labels = _labels_from_batch(batch)
                logits = model(batch)
                loss = F.cross_entropy(logits, labels)

            loss.backward()
            clip_gradients(model.parameters(), opt_cfg.get("grad_clip", 1.0))
            optimizer.step()
            if ema is not None:
                ema.update(model)

        scheduler.step()

        if (
            eval_every > 0
            and gvae is not None
            and ldm is not None
            and (epoch + 1) % eval_every == 0
        ):
            from src.eval.ood_eval import evaluate_ood_detector

            gvae.eval()
            ldm.eval()
            clf_eval = ema.shadow if ema is not None else model
            clf_eval.eval()
            metrics = evaluate_ood_detector(
                gvae, ldm, clf_eval, split, cfg, device, auto_select=False,
            )
            metrics["classifier_epoch"] = epoch + 1
            if seed is not None:
                metrics["seed"] = seed
            epoch_metrics.append(metrics)
            seed_str = f" seed={seed}" if seed is not None else ""
            line = (
                f"[Classifier OOD eval] epoch={epoch + 1}/{cls_cfg['epochs']}{seed_str} "
                f"pair={split.pair_name} AUC={metrics['auc']:.4f} "
                f"score={metrics['score_type']} "
                f"S1={metrics['s1_auc']:.3f} S2={metrics['s2_auc']:.3f} "
                f"S3={metrics['s3_auc']:.3f} fused={metrics['fused_auc']:.3f}"
            )
            if metrics.get("s2_emb_auc") is not None:
                line += f" S2_emb={metrics['s2_emb_auc']:.3f}"
            print(line, flush=True)

    save_dict = {
        "classifier": model.state_dict(),
        "in_dim": in_dim,
        "num_classes": num_classes,
        "mode": mode,
    }
    if ema is not None:
        save_dict["ema"] = ema.state_dict()
        save_dict["use_ema"] = True
    if epoch_metrics:
        save_dict["epoch_ood_eval"] = epoch_metrics
        import json
        with open(output_dir / "classifier_epoch_eval.json", "w", encoding="utf-8") as f:
            json.dump(epoch_metrics, f, indent=2)

    save_checkpoint(output_dir / "classifier.pt", **save_dict)
    return model
