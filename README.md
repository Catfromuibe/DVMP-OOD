# DVMP

Graph-level **Out-of-Distribution (OOD) detection** with a dual-branch framework:

1. **Semantic branch** — multi-hop neighborhood-conditioned latent diffusion refines node latents; pooled embeddings form class-wise semantic prototypes for prototype-based semantic scoring.
2. **Perturbation branch** — graph encoder frozen; learnable / stochastic variational weight perturbations on the prediction head produce multiple predictions; probability / logit / representation / flip responses yield a perturbation score.
3. **Fusion** — standardized semantic and response scores are combined for the final OOD decision.

---

## Method

### Overview

Given ID training graphs $\mathcal{D}_{\mathrm{tr}}=\{(\mathcal{G}_i,y_i)\}$, a shared encoder $f_\theta$ produces node latents $\bm{H}_i$. The semantic branch augments $\bm{H}_i$ with a multi-hop neighborhood-conditioned LDM, builds semantic banks $\mathcal{Z}_c^{\mathrm{sem}}$, and clusters them into prototypes $\bm{\mu}_{c,q}^{\mathrm{sem}}$. The perturbation branch freezes the encoder and applies head-only VMP; four response statistics are standardized and scored with a class-conditional Mahalanobis distance. The fused score is

$$
S_{\mathrm{ood}}(\mathcal{G}_*)=\lambda_{\mathrm{ood}}\,\widetilde{s}_{\mathrm{sem}}+(1-\lambda_{\mathrm{ood}})\,\widetilde{s}_{\mathrm{rsp}}.
$$

Higher $S_{\mathrm{ood}}$ indicates OOD.

### (a) Latent Diffusion & Semantic Prototypes

Normalized propagation $\bm{S}_i=\widetilde{\bm{D}}_i^{-1/2}\widetilde{\bm{A}}_i\widetilde{\bm{D}}_i^{-1/2}$ yields multi-hop conditions $\bm{C}_i^{(k)}=\Gamma_\chi(\bm{S}_i^k\bm{H}_i)$, $k\in\{0,1,2\}$. Forward diffusion and conditional denoising train $\mathcal{L}_{\mathrm{diff}}$ with multi-scale structural consistency $\mathcal{L}_{\mathrm{mss}}$. Latent augmentation + supervised contrastive learning form the semantic space; class-wise clusters give

$$
\bm{\mu}_{c,q}^{\mathrm{sem}}=\frac{\sum_{\bm{v}\in\mathcal{C}_{c,q}}\bm{v}}{\|\sum_{\bm{v}\in\mathcal{C}_{c,q}}\bm{v}\|_2}.
$$

Semantic score:

$$
s_{\mathrm{sem}}(\mathcal{G}_*)=\min_{c,q}\bigl[1-(\overline{\bm{z}}_*^{(0)})^\top\bm{\mu}_{c,q}^{\mathrm{sem}}\bigr].
$$

### (b) Variational Model Perturbation

With the encoder frozen, head weights are sampled as

$$
\bm{W}_l^{(m)}=\bm{W}_l+\bm{E}_l^{(m)}\odot\bigl[\exp(\tfrac12\bm{\rho}_l)\,\bm{1}^\top\bigr].
$$

Response vector $\bm{r}_i^{\mathrm{raw}}=[r_{\mathrm{prob}},r_{\mathrm{logit}},r_{\mathrm{repr}},r_{\mathrm{flip}}]^\top$ (JS on probabilities, logit dispersion, representation deviation, prediction flip) is standardized on ID train. Conditioned on the base prediction $\widehat{c}_*$:

$$
s_{\mathrm{rsp}}(\mathcal{G}_*)=\Biggl[\sum_{u=1}^{4}\frac{(r_{*,u}-\mu_{\widehat{c}_*,u}^{\mathrm{rsp}})^2}{\nu_{\widehat{c}_*,u}^{\mathrm{rsp}}+\delta_{\mathrm{rsp}}}\Biggr]^{1/2}.
$$

### Dual-Branch Decision

Branch scores are z-scored on a held-out / ID calibration set and fused with $\lambda_{\mathrm{ood}}$. Threshold $\gamma$ is the $(1-\alpha)$-quantile of fused ID scores.

---

## Skip Training with Checkpoints

```bash
conda activate goodd
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

PAIR=BZR+COX2
OUT=outputs_ldm_v4_bzr
CKPT=checkpoints/BZR+COX2_v3plus_trial_run0

for i in 0 1 2; do
  mkdir -p $OUT/$PAIR/run_$i
  cp $CKPT/pretrain.pt $CKPT/classifier.pt $OUT/$PAIR/run_$i/
done

python main.py --pair $PAIR --config configs/ldm_v4_bzr_cox2.yaml \
  --num-runs 3 --output-dir $OUT --skip-pretrain
```
