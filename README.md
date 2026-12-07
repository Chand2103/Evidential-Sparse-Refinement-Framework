# ESRF · Evidential Sparse Refinement Framework

**Evidence-guided pixel selection for efficient high-resolution semantic segmentation.**

![Status: research in progress](https://img.shields.io/badge/status-research_in_progress-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Framework: PyTorch](https://img.shields.io/badge/framework-PyTorch-EE4C2C)

ESRF investigates how feature-conditioned evidential models can identify segmentation
errors and guide selective refinement in high-resolution satellite imagery. The
framework targets **object boundaries, small objects and thin structures**, where
reducing image resolution can weaken important visual information.

The approach combines low-resolution dense segmentation with an evidential selector
and, in a later stage, sparse refinement using the original-resolution image.

> **Research status:** The current work focuses on evidential selection and
> resolution-related failure analysis. A general feature adapter and the integrated
> sparse refiner are planned extensions. End-to-end refinement gains and transfer
> to unseen backbones have not yet been established.

## Motivation

Running segmentation at lower resolution reduces the amount of image data processed
by the dense model. However, it can also blur boundaries, weaken small objects and
obscure narrow connections. These failures may not always produce high predictive
entropy.

ESRF explores whether internal model features and a learned evidential representation
can provide useful signals for deciding **where additional computation should be
spent**.

## Proposed architecture

```mermaid
flowchart TD
    I[Original high-resolution RGB] --> D[Downsample image: half height and width]
    D --> B[Frozen segmentation backbone and decoder]
    B --> Z[Class logits]
    B --> H[Final decoder features]
    H --> G[Lightweight Gamma parameter heads]
    G --> A[Positive scaling factors]
    Z --> T[Evidential transformation]
    A --> T
    T --> E[Dirichlet representation]
    E --> S[Evidence-based selection scores]
    S --> M[Map scores to original image coordinates]
    M --> K[Select pixels or regions within a budget]
    K -.-> R[Sparse refiner: planned]
    I -.-> R
    Z --> C[Coarse segmentation]
    C -.-> F[Prediction fusion: planned]
    R -.-> F
    F -.-> O[Final high-resolution segmentation]
```

The initial selector directly consumes features from one backbone. A future adapter
will explore mapping CNN and ViT features into a common representation without
requiring multiple backbones to run together.

### Feature-conditioned evidence

At each coarse location $p$, lightweight heads use the decoder feature $h_p$ to
predict the shape and rate of a Gamma distribution:

$$
A_p \sim \operatorname{Gamma}\bigl(k(h_p),r(h_p)\bigr).
$$

Positive sampled scales transform the original class logits $z_{p,c}$ into
Dirichlet parameters:

$$
\alpha_{p,c}=\operatorname{softplus}(A_p z_{p,c})+b,
\qquad b>0.
$$

The resulting distribution describes uncertainty over class-probability vectors.
The transformation heads and shared positive term are learned while the segmentation
model remains frozen. Features are reused from the existing segmentation pass.

### Selection and refinement

Predicted-class confidence, Dirichlet concentration and mutual information are
investigated as ranking signals. Locations are selected under a fixed computational
budget. The future refiner will use original-resolution information at selected
locations and combine its output with the coarse segmentation.

Fine-structure awareness is a research objective; it is not guaranteed by using a
Dirichlet distribution alone. Likewise, identifying an error does not guarantee
that a particular refiner can correct it.

## Research priorities

- **Resolution effects:** understand how downsampling changes boundaries, small
  objects and thin-structure continuity.
- **Useful evidence:** assess whether internal features improve error selection
  beyond entropy and probability-only baselines.
- **Efficient selection:** account for feature handling, evidential computation,
  sampling and selection overhead.
- **Backbone compatibility:** investigate lightweight feature adapters after
  establishing the core selector. Compatibility does not imply zero-shot transfer.
- **Selective refinement:** evaluate segmentation quality and total runtime once
  refinement and fusion are integrated.

## Repository guide

This repository retains earlier selector components and experiments alongside the
current evidential direction. Their presence does not mean every component is
used in the initial ESRF architecture.

```text
src/selector/
├── score_components/       # Uncertainty and local boundary disagreement
├── candidate_generators/   # Candidate selection components
├── region_groupers/        # Spatial region grouping
├── region_allocators/      # Budget allocation
├── models/                 # Learned selector models
└── training/               # Reusable training utilities

notebooks/                  # Data preparation, training and analysis
docs/                       # Architecture and research documentation
tests/                      # Implementation and notebook checks
pyproject.toml              # Package configuration
```

Read the [overall architecture plan](docs/ESRF_consolidated_research_plan.md) for
the component roles and development sequence.

## Getting started

Use **Python 3.10 or newer**. From the repository root:

```bash
python -m pip install -e .
```

For the package's optional training dependencies:

```bash
python -m pip install -e ".[training]"
```

The distribution is named `class-aware-sparse-refiner`; the Python import package
is `selector`. Individual research notebooks document their additional dependencies,
dataset inputs and checkpoint requirements. Some notebooks are standalone and do
not require the package.

### Main entry points

| Notebook | Purpose |
|---|---|
| [Downsampling comparison](notebooks/compare_loveda_downsampling.ipynb) | Inspect image changes across resize methods without loading a model. |
| [Half-resolution SegFormer](notebooks/finetune_segformer_b2_loveda_downsampled.ipynb) | Prepare the low-resolution segmentation backbone on LoveDA. |
| [Feature-conditioned scalar ETN](notebooks/train_loveda_downsampled_segformer_scalar_etn.ipynb) | Train and evaluate the evidential selector using frozen features and logits. |

Follow each notebook's input checklist. Where provided, start with
`RUN_FULL_DATASET = 0` to check the pipeline before switching to a full run.

## Evaluation principles

Compare selectors on the **same coarse predictions, source-image splits and
per-image selection budgets**. Assess error-ranking quality, class-wise behaviour
and fine-structure failures alongside runtime and memory.

Keep crops and outputs from the same source image in the same split. Record the
backbone checkpoint, resize policy, feature source and scoring configuration.
RGB reconstruction differences are image diagnostics, not segmentation error maps.
End-to-end claims require measuring the complete coarse-to-refined pipeline.

## Research foundations

- [Evidential Transformation Network — CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Chun_Evidential_Transformation_Network_Turning_Pretrained_Models_into_Evidential_Models_for_CVPR_2026_paper.pdf)
- [Sparse Refinement for Efficient High-Resolution Semantic Segmentation](https://arxiv.org/abs/2407.19014)

ESRF is an ongoing research project building on these ideas. This repository is
not the official implementation of either paper.
