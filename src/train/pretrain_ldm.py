"""Pre-train GVAE + neighborhood-conditioned Latent Diffusion."""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from src.data.dataset import get_graph_label, make_dataloader
from src.data.good_d_benchmark import OODSplit
from src.losses.consistency_loss import (
    latent_augment_consistency_loss,
    neighborhood_latent_consistency_loss,
    same_label_augment_consistency_loss,
    same_label_contrastive_loss,
    unsupervised_cluster_consistency_loss,
)
from src.losses.mss_loss import latent_mss_loss, mss_loss
from src.models.gvae import GVAE
from src.models.latent_diffusion import LatentDiffusionModel
from src.utils.ema import ModelEMA
from src.utils.optimizer import build_adamw, build_cosine_warmup_scheduler, clip_gradients
from src.utils import save_checkpoint


def _get_labels(batch) -> torch.Tensor | None:
    labels = []
    for i in range(batch.num_graphs):
        label = get_graph_label(batch.get_example(i))
        if label is None:
            return None
        labels.append(label)
    return torch.tensor(labels, device=batch.x.device)


def pretrain_ldm(
    split: OODSplit,
    cfg: dict,
    device: torch.device,
    output_dir: Path,
) -> tuple[GVAE, LatentDiffusionModel]:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    pretrain_cfg = cfg["pretrain"]
    diff_cfg = cfg["diffusion"]
    gvae_cfg = cfg["gvae"]
    opt_cfg = cfg.get("optimizer", {})

    train_loader = make_dataloader(
        split.id_train,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
    )

    in_dim = split.id_train[0].x.size(-1)
    gvae = GVAE(
        in_dim=in_dim,
        hidden_dim=model_cfg["hidden_dim"],
        latent_dim=model_cfg["latent_dim"],
        num_layers=model_cfg["num_gnn_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)

    ldm = LatentDiffusionModel(
        latent_dim=model_cfg["latent_dim"],
        hidden_dim=model_cfg["hidden_dim"] * 2,
        cond_dim=model_cfg["latent_dim"],
        timesteps=diff_cfg["timesteps"],
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
    ).to(device)

    params = list(gvae.parameters()) + list(ldm.parameters())
    optimizer = build_adamw(
        params,
        lr=pretrain_cfg["lr"],
        weight_decay=pretrain_cfg.get("weight_decay", 1e-5),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer, pretrain_cfg["epochs"], opt_cfg.get("warmup_epochs", 10),
    )
    use_ema = pretrain_cfg.get("use_ema", True)
    ema_decay = pretrain_cfg.get("ema_decay", 0.999)
    gvae_ema = ModelEMA(gvae, ema_decay) if use_ema else None
    ldm_ema = ModelEMA(ldm, ema_decay) if use_ema else None

    mss_scales = loss_cfg["mss_scales"]
    scale_weights = loss_cfg.get("mss_scale_weights")
    aug_ratio = pretrain_cfg.get("augment_ratio", 0.15)

    for epoch in range(pretrain_cfg["epochs"]):
        gvae.train()
        ldm.train()
        for batch in tqdm(train_loader, desc=f"Pretrain {epoch+1}/{pretrain_cfg['epochs']}", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()

            out = gvae(batch)
            cond = gvae.neighborhood_cond(batch)
            z = out["z"]
            mu = out["mu"]

            kl = GVAE.kl_loss(mu, out["logvar"]) * gvae_cfg["kl_weight"]
            recon = GVAE.recon_loss(batch, out["x_recon"], out["edge_logits"]) * gvae_cfg["recon_weight"]
            mss = mss_loss(
                batch.x, out["x_recon"], batch.edge_index, batch.batch,
                scales=mss_scales, scale_weights=scale_weights,
            ) * loss_cfg["mss_weight"]
            z_mss = latent_mss_loss(
                z, mu, neighbor_summary=cond, z_aug=None,
                scale_weights=loss_cfg.get("latent_mss_weights"),
            ) * loss_cfg.get("latent_mss_weight", 0.5)

            diff_out = ldm(mu, cond=cond)
            diff_loss = diff_out["loss"] * loss_cfg.get("diff_weight", 0.8)

            # Neighborhood consistency: z ↔ neighborhood summary
            n_cons = neighborhood_latent_consistency_loss(z, cond) * loss_cfg.get("neighborhood_weight", 0.5)

            # Diffusion augmentation consistency: z ↔ z_aug (batch-level denoise)
            t_val = int(torch.randint(ldm.timesteps // 4, ldm.timesteps, (1,)).item())
            t = torch.full((z.size(0),), t_val, device=device, dtype=torch.long)
            zt, _ = ldm.q_sample(mu, t)
            zi = zt
            for step in range(t_val, -1, -1):
                zi = ldm.p_sample(zi, step, cond=cond)
            z_aug = (1 - aug_ratio) * mu + aug_ratio * zi
            aug_cons = latent_augment_consistency_loss(mu, z_aug.detach()) * loss_cfg.get("aug_consistency_weight", 0.4)
            z_mss = z_mss + latent_mss_loss(
                z, mu, neighbor_summary=cond, z_aug=z_aug.detach(),
                scale_weights=loss_cfg.get("latent_mss_aug_weights", [0.3, 0.3, 0.4]),
            ) * loss_cfg.get("latent_mss_aug_weight", 0.0)

            labels = _get_labels(batch)
            temp = loss_cfg["consistency_temperature"]
            label_cons = z.new_tensor(0.0)
            if labels is not None and loss_cfg.get("consistency_weight", 0) > 0:
                label_cons = label_cons + same_label_contrastive_loss(z, labels, temperature=temp) * loss_cfg["consistency_weight"]
                if loss_cfg.get("aug_label_consistency_weight", 0) > 0:
                    label_cons = label_cons + same_label_augment_consistency_loss(
                        mu, z_aug.detach(), labels, temperature=temp,
                    ) * loss_cfg["aug_label_consistency_weight"]
            if loss_cfg.get("unsupervised_consistency_weight", 0) > 0:
                label_cons = label_cons + unsupervised_cluster_consistency_loss(
                    z, num_clusters=loss_cfg.get("cluster_num", 8), temperature=temp,
                ) * loss_cfg["unsupervised_consistency_weight"]

            loss = kl + recon + mss + z_mss + diff_loss + n_cons + aug_cons + label_cons
            loss.backward()
            clip_gradients(params, opt_cfg.get("grad_clip", 1.0))
            optimizer.step()
            if gvae_ema is not None:
                gvae_ema.update(gvae)
                ldm_ema.update(ldm)

        scheduler.step()

    ckpt = {
        "gvae": gvae.state_dict(),
        "ldm": ldm.state_dict(),
        "in_dim": in_dim,
        "num_classes": split.num_classes,
    }
    if gvae_ema is not None:
        ckpt["gvae_ema"] = gvae_ema.state_dict()
        ckpt["ldm_ema"] = ldm_ema.state_dict()
        ckpt["use_ema"] = True
    save_checkpoint(output_dir / "pretrain.pt", **ckpt)
    return gvae, ldm
