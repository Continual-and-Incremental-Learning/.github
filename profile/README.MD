# Continual & Incremental Learning — Organization Overview

Welcome to my Anthology of Experiments on Continual Learning (CL). The objective is to analyse existing architectures in **Class-Incremental Learning (CIL)**, which is one of the most challenging CL setting, where no task identity is given at inference and the model must classify across the union of all classes seen so far, without an exemplar/replay buffer or any kind of knowledge-distillation support.

Every experiment in this organization shares the same skeleton, so that results are comparable across repositories rather than being three unrelated one-offs:

- **Backbone:** `vit_base_patch16_224` (`timm`, ImageNet-pretrained), **fully frozen** in every repo.
- **Dataset:** Caltech-101, class-incrementally split into **Task-1 (50 classes)** and **Task-2 (52 classes)**, 80/20 train/test split per class, no overlap, no rehearsal buffer.
- **Adaptation mechanism:** per-task **LoRA adapters** (`rank=8`, `alpha=16`, `dropout=0.1`) injected into `attn.qkv` / `attn.proj`.
- **Evaluation protocol:** wherever a Task-2 ablation is run, it is deliberately **branched independently from the same frozen Task-1 checkpoint**, never chained — so hyperparameter comparisons are clean, single-variable ablations rather than confounded sequential runs.

My contribution here is two-fold, and I want to be upfront about the honesty of scope:

- I propose architectural variants whose *genesis* lies in the existing CIL literature (parameter isolation, Neural Collapse / ETF classifiers, orthogonality regularization, basis-vector allocation). From a theoretical standpoint none of these is a wholesale novel algorithm, but are **engineering syntheses** i.e. existing ideas combined, instrumented, and stress-tested on a common backbone/dataset/protocol so their *actual* failure modes become visible rather than assumed.
- I report the drawbacks candidly. Each repository below contains at least one negative or partial result reported alongside the positive ones. It is a deliberate design choice of this organization, not an oversight.

---

## Repositories

### 1. [`ViT_LoRA_based_ClassifierRegularisation`](https://github.com/Continual-and-Incremental-Learning/ViT_LoRA_based_ClassifierRegularisation)
**EVT: classifier weight-anchoring + dual orthogonality constraints**

The starting point of the anthology. A frozen ViT-B/16 is paired with per-task LoRA adapters (all of which **remain summed and active at inference regardless of task**, an extremely important detail which matters a lot) and an `IncrementalClassifier` that expands per task. Three losses are jointly optimized with cross-entropy: `ClassifierAnchorLoss` (MSE-pins old classifier rows to their frozen values), `OrthogonalClassifierLoss` (pushes old/new classifier weight rows apart), and `OrthogonalLoRALoss` (pushes old/new adapter subspaces apart).

**Headline result:** across a 3-run sweep (`v1`→`v3`, loss weights scaled 1e2 → 1e3–1e4), Task-1 retention rose from **12.5% → 33.0%** (v1) up to **~47.5%** (v2), with diminishing returns thereafter (v3 barely improved on v2 despite a 10× weight increase), while Task-2 accuracy stayed consistently high (96.7–97.7%).

**A key observation:** classifier-weight geometry has been *excellent* the entire time, cosine similarity between old and new class weight vectors stayed at **0.0005–0.0018** across all three runs, yet Task-1 retention still topped out around 47%, less than half of the 97.6% standalone ceiling. In other words: **near-perfect weight-space orthogonality at the head does not imply retained accuracy.** The working hypothesis (flagged honestly as unverified) is that because every task's LoRA adapter fires on every input regardless of task, the backbone itself is corrupting features before they ever reach the well-regularized head. This single observation that the weight geometry can look perfect while accuracy does not is the reason, the next two repositories were built to chase down.

---

### 2. [`ViT_LoRA_based_MoE`](https://github.com/Continual-and-Incremental-Learning/ViT_LoRA_based_MoE)
**Task-routed LoRA experts + a fixed ETF classifier, addressing both halves of Repo 1's diagnosis**

This repository responds directly to Repo 1's open question by attacking *both* suspected failure surfaces at once:

- **Backbone leakage** (Repo 1's "every adapter fires on every input") is addressed with a **zero-parameter, task-ID-free router**: at inference, every learned adapter is evaluated in parallel and soft-combined via a softmax over cosine similarity between each adapter's CLS-token delta and the frozen backbone's own CLS output. No adapter is unconditionally summed and the ones irrelevant to the current input are down-weighted by construction.
- **Classifier drift** (Repo 1's `IncrementalClassifier`, which is still a *learned*, if regularized, linear head) is replaced entirely by a **fixed Simplex Equiangular Tight Frame (ETF)** classifier, which is a Neural-Collapse-theory construction with **zero trainable parameters**, so there is structurally no way for it to develop recency bias.
- An **orthogonality-regularized LoRA loss** (`λ_orth`) is swept across two ablations (`λ=100` vs. `λ=1000`), branched independently from the same Task-1 checkpoint.

**Headline result:** the `λ_orth` weight behaves as a genuine, controllable stability–plasticity dial. At the shared epoch-20 checkpoint, `λ=100` reached 86.8% Task-2 accuracy at the cost of Task-1 retention falling to 65.8%; `λ=1000` was almost the mirror image: 83.3% Task-1 retention with only 22.8% Task-2 accuracy. A single 10× change in one scalar traded **~20 points of old-task retention for ~65 points of new-task accuracy** at matched training time and this trade-off is decided almost entirely in the *first 5–10 epochs*, since the orthogonality loss itself collapses to ~0 well before either curve plateaus.

**Reported limitation:** The retention is strong in aggregate but not uniform per class i.e. one Task-1 class dropped from ~90% to ~27% mid-Task-2-training, which is a genuine forgetting event, while another sat at a flat, unsolved ~33% from epoch 1 onward (never learned, not forgotten). This distinction the aggregate accuracy curve alone cannot surface. The fixed ETF geometry is also flagged as a known simplification: it enforces identical pairwise separation between *every* class pair, which doesn't reflect the fact that visually similar classes (e.g. say two dog breeds) preferably warrant a tighter angular separation than dissimilar ones (e.g. say a dog and a car).

---

### 3. [`ViT_Task_LoRA_Basis_Allocation`](https://github.com/Continual-and-Incremental-Learning/ViT_Task_LoRA_Basis_Allocation)
**Hard basis-vector reservation inside the adapter itself, plus a direct re-audit of Repo 1's head-vs-backbone question**

Here, Basis Vectors are explicitly allocated and reserved per task inside each LoRA matrix, replacing the *soft* orthogonality penalty used in Repos 1 and 2 with a *hard*, structural guarantee. LoRA is injected only into the last 4 of 12 transformer blocks. An energy score (`‖A_i‖ × ‖B_i‖`) ranks each adapter's 8 rank-1 components; four auxiliary losses (`Budget`, `Entropy`, `Margin`, plus `OrthogonalClassifier` at the head) sculpt that energy distribution so exactly `max_rank=4` of 8 rows dominate. Once Task-1 finishes, its top-4 rows per adapted layer are frozen and **masked to zero** in every subsequent task's adapter and new tasks are architecturally barred from touching them, not merely discouraged from doing so.

**Headline results:**
- The reservation mechanism is **stable, not a fragile snapshot**: those rows that matter converges within the first 1–3 epochs and then never changes again for the rest of the 20-epoch Task-1 run, while the energy ratio held by the top-4 rows climbs steadily (e.g. Block 11's `qkv` adapter: 53% → 98% energy concentration).
- Two consistent, reproducible secondary findings emerged: layers closer to the classifier concentrate energy more sharply than earlier layers, and `qkv` adapters specialize faster than `proj` adapters at every block, every epoch. Both these observations are proposed as concrete evidence for future non-uniform, depth-aware rank budgets.
- **The decisive result directly re-tests Repo 1's hypothesis.** With backbone-level interference now architecturally ruled out (Task-2's adapter cannot touch Task-1's reserved rows by construction), Task-2 was still branched twice at different `classifier_orth_weight` values (5e2 vs. 1e3). Doubling that weight alone recovered **+12.4 points of Task-1 retention (61.16% → 73.53%)** for a **cost of only −0.46 points** of Task-2 accuracy. Since the backbone was already fully protected in both runs, **this retention swing had to come from the classifier head** , thus confirming Repo 1's flagged but unverified hypothesis was only half the story: the head is *also* a major, independent source of forgetting, not merely a passive victim of backbone leakage.

**Reported limitation, stated candidly in-repo:** during Task-2, the logged "energy ratio = 1.0000" is explicitly flagged as a **masking artifact, not a learned outcome** : with 4 of 8 rows already zeroed by inheritance, 100% concentration is true by construction regardless of what training does. The repo calls this out rather than reporting it as a clean result, and notes that the entropy dynamics genuinely observed in Task-1 are specific to a task's *first*, unconstrained pass through rank space. It further notes: even with structural row exclusivity fully working, Task-1 accuracy after Task-2 still fell from 96.7% to 61–74% depending on head regularization. This observation reflects that solving backbone interference does not solve forgetting on its own.

---

## How the three repositories connect

Read in order, these are not three independent experiments but a single, incrementally-narrowing investigation:

1. **Repo 1** establishes that classifier-level regularization alone can achieve excellent weight-space geometry (cosine similarity < 0.002) while accuracy retention still collapses to under half its ceiling. It further hypothesizes, without proof, that backbone-level adapter leakage is the cause.
2. **Repo 2** tests that hypothesis indirectly by removing unconditional backbone leakage (task-routed soft mixture) *and* removing head drift entirely (parameter-free ETF classifier) simultaneously, thereby showing the resulting system trades retention against plasticity cleanly via one interpretable scalar, but leaving open exactly how much of the earlier problem was backbone vs. head.
3. **Repo 3** isolates the two surfaces directly: It hard-guarantees zero backbone interference via row reservation, then reruns the same classifier-orthogonality ablation from Repo 1 on top of that guarantee and finds a further ~12-point retention swing purely from head regularization, proving the head is an independent, non-trivial lever rather than a symptom of backbone leakage alone.

**Organization-level conclusion:** no single mechanism tested so far i.e. soft orthogonality, hard basis reservation, task routing, or a fixed classifier geometry closes the gap to the ~97% single-task ceiling on its own. Backbone isolation and head isolation appear to be **additive, although partially independent problems**. 

---

## How to Contribute
- Open an issue to propose a new project or dataset.
- Fork a project and submit a pull request with:
  - Description of the contribution.
  - Reproducible steps and minimal examples.
  - Tests or evaluation scripts where applicable.
- Follow semantic commits and link related issues.

## Citation
If you use materials from this organization in academic work, please cite the original project and any primary papers referenced within the project you used.

## Contact
For general inquiries, open an issue in the relevant repository or reach out to the maintainers listed in each project.