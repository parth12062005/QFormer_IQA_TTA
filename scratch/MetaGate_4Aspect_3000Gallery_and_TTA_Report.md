# Prompt + Image CLS Meta-Gated 4-Aspect 3,000-Gallery Retrieval & TTA (`No-S2`)

> **Key Finding when `S2` is Removed**:
> Replacing the noisy holistic 3,000-sample gallery (`S2`) with the **4 separate 3,000-sample aspect galleries** ($\mathcal{G}_{\text{Tech}}, \mathcal{G}_{\text{Aes}}, \mathcal{G}_{\text{Nat}}, \mathcal{G}_{\text{Def}}$) gated by `AspectMetaGateNet` significantly improves out-of-distribution generalization:
> - **`Q-Eval (500)`**: Removing `S2` boosts the standalone prior SRCC from `0.3304` -> **`0.3692` (`+0.0388` SRCC)**, and boosts Multi-Step TTA ($T=15$) from `0.4106` -> **`0.4142` SRCC / `0.4205` PLCC (`+7.63%` relative gain)**! Even **`10A_MetaGate_Pure4Gallery_TTA` (with NO `S1`, NO `S2`, NO `S3` at all)** reaches **`0.4119` SRCC / `0.4206` PLCC (`+7.04%` gain)**.
> - **`AGIQA-20K (1,320)`**: Removing `S2` improves the standalone prior to **`0.6074` SRCC / `0.6620` PLCC** and Multi-Step TTA ($T=10$) to **`0.7843` SRCC / `0.7836` PLCC (`+3.26%` gain)**.
> - **`AGHI-QA (800)`**: Multi-Step TTA ($T=15$) without `S2` achieves **`0.5588` SRCC / `0.5663` PLCC (`+6.40%` gain)**.
