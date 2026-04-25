# AUTO REVIEW

Topic: 面向多模态假新闻检测的事实扰动差异学习
Date: 2026-04-24
Status: completed at Round 2 (`almost`, score `7/10`)

## Round 1 (2026-04-24T11:21:51.3884536+08:00)

### Assessment (Summary)
- Score: 3/10
- Verdict: not ready
- Key criticisms:
  - The paper described a text branch with local/global decomposition, attention pooling, mean pooling, and text gating that does not exist in the implementation.
  - The paper described a more complex cross-modal/evidence/fusion design than the code actually uses.
  - The implementation details section incorrectly claimed frozen RoBERTa layers.
  - The experiment section overstated the cleanliness of the current protocol.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

1. Score (1-10)

`3/10`

2. Verdict (ready / almost / not ready)

`not ready`

3. Remaining critical weaknesses (ranked by severity)

1. The text branch in the paper is wrong. The implementation does not have local/global text decomposition, attention pooling, mean pooling, or a text gate. It is just BERT last hidden states fed to a multi-kernel CNN, then a residual projection and `LayerNorm+GELU`.

2. The cross-modal / evidence / fusion part is also wrong in the paper. There is no gated pair encoder, no average relation feature, no counterfactual feature `c`, and no final `LayerNorm` over the concatenated classifier input. The implemented model has two simple CLIP relation features, one evidence feature from `abs` and elementwise product only, and one final fusion gate.

3. The implementation-details text is not faithful to the visible code. CLIP is frozen, but the BERT branch is not frozen in the current model snapshot. The paper currently claims the embedding layer and bottom 8 transformer layers are frozen, which is false for the visible code.

4. The experiment section is not safe as written. The script computes “AUC” from hard labels rather than probabilities, saves the best checkpoint by test accuracy, and also uses test accuracy during hyperparameter selection. So the paper cannot present this as a clean finalized benchmark protocol.

4. Minimum paper fixes needed for each weakness

1. Rewrite the text-branch subsection from scratch. Replace it with: BERT `last_hidden_state` -> CNN with kernels `{1,2,3,5,10}` and 64 channels each -> 320-d pooled feature -> residual projection head -> `LayerNorm+GELU`. Delete all attention/mean/global-gate equations.

2. Rewrite the original/perturbed relation, evidence, and fusion subsections. Keep only:
   `z = Proj([i,s,|i-s|,i*s])`,
   `z' = Proj([i,s',|i-s'|,i*s'])`,
   `e = Proj([|z-z'|, z*z'])`,
   `g = Gate([t,z,e])`,
   `u = g*t + (1-g)*z`,
   final classifier input `[u, z', e]`.
   Remove every mention of pair-level gates, average relation terms, counterfactual feature `c`, and final concat `LayerNorm`.

3. Fix all repeated stale claims across the intro, figure caption, appendix, and Chinese full draft. In particular:
   change “RoBERTa with local/global gating” to a plain CNN-pooled BERT/RoBERTa-style text encoder,
   change “frozen embedding + first 8 layers” to “frozen Chinese CLIP; text encoder trainable in the current snapshot,”
   update the cited model filename/version so it matches the actual snapshot being described.

4. Tone down the experiment text immediately. Minimum safe fix:
   do not claim standard AUC unless it is recomputed from sigmoid scores,
   do not imply a standard held-out test protocol,
   label all current results as preliminary code-snapshot diagnostics until checkpoint selection and hyperparameter search are moved off the test set.

5. A concise revised method outline matching the implementation

1. Encode the original news text with a trainable Chinese BERT/RoBERTa-style encoder and take the last hidden states.

2. Apply a 1D CNN text extractor with kernels `{1,2,3,5,10}` and 64 channels each, max-pool each branch, concatenate to a 320-d text feature, then project to `emb_dim` with a residual projection head and refine with `LayerNorm+GELU`.

3. Encode the image, original text, and perturbed text with frozen Chinese CLIP ViT-B/16. Normalize CLIP outputs, then project image and text embeddings separately to `emb_dim`.

4. Build two cross-modal relation features:
   one for `(image, original text)` and one for `(image, perturbed text)`,
   each from `[image, text, |image-text|, image*text]` followed by a residual projection head and `LayerNorm+GELU`.

5. Build an evidence feature from the two relation features using only `[|z-z'|, z*z']`, then project and refine it.

6. Fuse the CNN text feature and original CLIP relation feature with a single gate conditioned on `[text, z, evidence]`. Concatenate `[fused, z', evidence]`, apply dropout, and classify with an MLP (`512 -> 1`). Train with `BCEWithLogitsLoss + DualBranchProxyContrastiveLoss`, where the original branch uses true labels, the perturbed branch is always assigned fake label `0`, plus real-sample pair loss and proxy-separation regularization.

</details>

### Actions Taken
- Rewrote the Chinese markdown draft method section to match the visible implementation exactly.
- Removed nonexistent components: local/global text decomposition, attention pooling, mean pooling, pair-level relation gates, averaged relation term, counterfactual feature, and final LayerNorm on the classifier input.
- Corrected implementation notes to state that Chinese CLIP is frozen while the text encoder is trainable in the current `model_4_15_Codex.py` snapshot.
- Softened the experiment section to explicitly note the current AUC and test-set selection issues.

### Results
- The markdown draft became method-faithful at the model-description level.
- No experiments were run in this review loop.

### Status
- Continue to Round 2 for repo-level re-review.

## Round 2 (2026-04-24T11:21:51.3884536+08:00)

### Assessment (Summary)
- Score: 7/10
- Verdict: almost
- Key criticisms:
  - The buildable LaTeX paper still used stale sections.
  - The proxy classification term should be written as one CE over concatenated features and labels to match the code exactly.
  - Weibo wording should stay provisional outside the experiments section as well.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

1. Score (1-10)

`7/10`

2. Verdict (ready / almost / not ready)

`almost`

The revised markdown draft is now mostly faithful to the visible implementation. The main blocker is that the compilable LaTeX paper in this repo is still the old, inaccurate version.

3. Remaining critical weaknesses (ranked)

1. The repository is still not safe as a paper package. Your corrected text is in [FactDiff_中文完整版.md](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/FactDiff_中文完整版.md:78>), but [main.tex](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/main.tex:51>) still builds the stale section files, including [3_method.tex](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/sections/3_method.tex:34>), [4_experiments.tex](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/sections/4_experiments.tex:40>), and [A_appendix.tex](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/sections/A_appendix.tex:19>). So the actual submission source still does not match the code.

2. The revised PCL writeup is very close, but the proxy-CE equation is still not exactly the code. The implementation does one `cross_entropy` over the concatenated original and perturbation branches in [pcl_loss2.py](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/Jtx_model/src/model/layers/pcl_loss2.py:52>), while the markdown writes it as `CE(z,y) + CE(z',0)` in [FactDiff_中文完整版.md](</E:/Jin_develpoer/Codex/fake_news/论文_codex版本/paper/FactDiff_中文完整版.md:148>). If `CE` is mean-reduced, that changes the scale.

3. A few high-level experiment statements still need strict wording discipline. The visible code directly instantiates Weibo21 loading; Weibo is still a reserved/planned second benchmark in this snapshot. The markdown mostly handles this well, but any abstract or contribution sentence that sounds like both datasets are equally code-grounded is still a little too strong.

4. Minimum remaining fixes

1. Copy the corrected markdown content into the actual LaTeX section files, or make the revised markdown the canonical source and stop treating `main.tex` as the current draft.

2. Rewrite the proxy classification term to match the implementation exactly: either define it as a single CE over concatenated features and labels, or keep the split form but add the missing averaging note/factor.

3. Keep Weibo phrasing explicitly provisional everywhere outside the experiments section too: “planned final benchmark” or equivalent, not “equally implemented in the current snapshot.”

If I score only the revised `FactDiff_中文完整版.md` method body, it is closer to `8.5/10`; the repo-level score drops because the buildable LaTeX draft is still stale.

</details>

### Actions Taken
- Synchronized the same corrections into the buildable LaTeX sources:
  - `paper/sections/0_abstract.tex`
  - `paper/sections/1_introduction.tex`
  - `paper/sections/3_method.tex`
  - `paper/sections/4_experiments.tex`
  - `paper/sections/A_appendix.tex`
- Rewrote the proxy classification term in both markdown and LaTeX to match the code path that applies one cross-entropy over concatenated original/perturbed features and labels.
- Tightened wording around Weibo so it is explicitly described as a planned second benchmark rather than equally grounded in the current executable snapshot.

### Results
- The markdown draft and the buildable LaTeX draft are now aligned with the visible method implementation.
- Reviewer stop condition reached (`score >= 6` and verdict `almost`).
- LaTeX compilation could not be run in the current environment because neither `latexmk` nor `pdflatex` is installed.

### Status
- Stop at Round 2.

## Final Summary

- Score progression: `3/10 -> 7/10`
- Final verdict: `almost`
- Remaining practical blocker:
  - compile verification is still pending because the local environment does not provide a LaTeX toolchain.

## Method Description

FactDiff uses a trainable Chinese BERT/RoBERTa-style text encoder to obtain token-level hidden states from the original news text, then applies a multi-kernel CNN with kernel sizes `{1,2,3,5,10}` and max pooling to extract a 320-dimensional text feature. This feature is projected into a shared embedding space with a residual projection head and refined by LayerNorm plus GELU. In parallel, a frozen Chinese CLIP encoder extracts image, original-text, and fact-perturbed-text features. After normalization and projection, the model builds two relation features under the same image context: one for the original text and one for the perturbed text, each constructed from the concatenation of the image feature, text feature, absolute difference, and elementwise product.

The method then constructs an evidence feature from the absolute difference and elementwise interaction between the two relation features. A single fusion gate, conditioned on the text feature, original relation feature, and evidence feature, mixes the text branch with the original relation branch. The final classifier operates on the concatenation of the gated fusion feature, the perturbed relation feature, and the evidence feature. Training uses binary cross-entropy together with a dual-branch proxy contrastive loss in which the original branch keeps the true label, the perturbed branch is always assigned fake label `0`, real-news pairs receive an additional separation penalty, and the two learned proxies are regularized to remain distinct.

## Round 1 (2026-04-24T14:37:54.5615817+08:00, new loop)

### Assessment (Summary)
- Score: 4/10
- Verdict: not ready
- Key criticisms:
  - No publishable experimental results yet; prior protocol used hard-label AUC and test-set-based selection.
  - FactDiff requires pre-generated fact-perturbation text at inference, so the LLM component must be documented as fixed offline preprocessing.
  - Perturbation quality is not yet audited; generated text may not reliably produce meaningful factual conflicts.
  - The novelty depends on showing fact perturbation beats generic LLM augmentation and random negatives.
  - The code entry point was not reproducible: the training script imported an older model and the new model imported non-existing helper paths.
  - LaTeX remains a non-submission draft while tables and figures are placeholders.

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

1. Score

`4/10` for current submission readiness.
方法 idea 有潜力到 `6.5-7/10`，但当前不是可投稿状态。

2. Verdict

`not ready`

不是“almost”。上一轮的 `7/10 almost` 主要是因为方法文字和代码对齐了；如果按 NeurIPS/ICML/AAAI 投稿标准看，当前仍有结果缺失、协议污染、推理依赖 LLM 扰动、可复现链路不闭合这些硬伤。

3. Critical Weaknesses Ranked

1. 没有可投稿实验结果，且当前评测协议不干净。表格全是 TBD；AUC 仍用 hard labels 计算；checkpoint 和 grid search 都看 test accuracy。这个会直接导致实验无效。
2. 测试时也需要 LLM 生成的扰动文本，这不是小细节，而是方法设定。当前模型 forward 必须吃 `clip_humiliation`，最终分类也使用扰动分支特征。所以不能写成“LLM 只在训练时离线增强”；它是测试预处理的一部分。若不处理，审稿人会质疑公平性、成本、泄漏、可复现性。
3. 事实扰动的语义质量没有被验证。你把所有扰动分支固定为假标签 0，但 LLM 生成的文本不一定真的与图像冲突；对原本就是假新闻的样本，扰动文本可能只是“另一个假版本”，并不形成有意义的差异学习。最低限度需要人工/自动质检和扰动类型统计。
4. 创新性目前偏“组合式”，必须靠实验把 claim 打实。LLM/LVLM 假新闻检测、LLM 风格增强、知识增强 LVLM、contrastive fake news 都已有活跃工作。FactDiff 的新意在“固定图像下的事实扰动差异”，但没有扰动类型对比、困难子集和核心消融时，这个新意很容易被审稿人看成 CLIP relation + LLM augmentation + contrastive loss 的组合。
5. 代码可复现链路仍不闭合。论文说核心实现是 `model_4_15_Codex.py`，但该文件导入的是不存在于当前树里的 `src.model_humiliation.*_Codex`，而训练脚本实际导入旧的 `model_4_14`。
6. LaTeX 仍是 submission-blocking draft。`TBD` 表、placeholder figure、Current Draft Status 这些不能出现在投稿版。LaTeX 工具链本机也不可用，我无法编译验证。

4. Minimum Fixes

1. 先修协议，不先跑大实验：AUC 改成 `roc_auc_score(true_labels, pred_probs)`；best checkpoint 和 hyperparameter selection 改成 validation metric；test set 只最终评一次。
2. 明确 FactDiff 是“LLM-assisted offline preprocessing at inference”，不是纯原始输入 detector。固定 LLM 名称、版本、prompt、temperature、seed/decoding、生成时间；发布每个 split 的扰动文本和 metadata；声明不使用标签、不看测试统计、不人工按测试表现筛选。
3. 加最便宜但关键的实验：Weibo21 clean main result、`w/o perturb branch`、`w/o evidence`、`w/o PCL`、`paraphrase/style/random negative/fact perturb` 对比。Weibo 第二基准和 leave-one-domain-out 属于 compute-heavy，可放第二阶段。
4. 加一个困难子集：CLIP 原图文相似度高但事实属性容易错的样本。若 FactDiff 在这里提升明显，核心 claim 才有牙齿。
5. 统一代码入口：训练脚本直接 import `model_4_15_Codex.py`；把 PCL/layers import 指到当前 repo 真实路径；把 `humiliation` 字段改名为 `fact_perturbation`，或在论文中说明这是历史字段名。
6. 相关工作降调：不要暗示 FactDiff 超越 LVLM/LLM 系统；把 FKA-Owl、M-DRUM、MMIDR 等列为不同设定。主表只放同输入、同 split、同监督资源的 baseline；LVLM/检索/外部知识方法单独附表。

5. Concrete Text/Code Changes Now

- Code: in `calculate_metrics`, replace hard-label AUC with probability AUC.
- Code: make `validate_model` return full metrics; save best by `val_f1` or `val_auc`, not `test_acc`.
- Code: remove all global-best selection based on final test accuracy.
- Code: add `perturbation_metadata.json` per dataset split.
- Text: add a paragraph: “At inference, FactDiff requires a pre-generated fact-perturbed text for each test instance; we treat the generator as a fixed preprocessing component.”
- Text: replace “LLM is not used at inference” with “LLM is not used as an online judge; its generated perturbation is precomputed and used as an input feature.”
- Text: remove all TBD/placeholder content from submission LaTeX or mark the file explicitly as non-submission draft.

6. If No Experiments Can Be Run

Do not present this as a completed conference paper. Make it an honest method/protocol draft:

- Keep no SOTA language.
- Remove numerical result tables or label them “planned evaluation protocol,” not “results.”
- Move “Current Draft Status and Limitations” into an explicit limitations section.
- Emphasize falsifiable hypotheses: perturbation must beat paraphrase/style/random-negative; gains should concentrate on hard factual-shift cases.
- Say clearly that final claims depend on clean validation-selected reruns.

</details>

### Actions Taken
- Fixed the reproducibility entry point:
  - `Jtx_model/src/model/model/model_4_15_Codex.py` now imports layers and PCL from existing repo paths.
  - `Jtx_model/src/model/model/train_updata_grid_search_model_4_14_2.py` now imports `model_4_15_Codex.py` and the current dataloader.
- Cleaned the evaluation protocol in code:
  - AUC is computed from sigmoid probabilities.
  - `validate_model` returns full metrics.
  - Checkpoint selection uses validation F1, with validation AUC as tie-breaker.
  - Test evaluation is removed from per-epoch training and per-parameter grid search; the global validation-selected checkpoint is tested once at the end.
- Clarified the paper setting:
  - LaTeX and Chinese markdown now state that fact-perturbed text is a fixed offline preprocessing input used during inference.
  - The old “Counterfactual” title wording was changed to “Fact-Perturbation Difference Learning.”
  - The experiment section now describes planned-evaluation placeholders, not completed results.
  - The appendix now requires generator metadata and perturbation-quality statistics.
- Added `paper/perturbation_metadata_template.json` as the release schema for split-level perturbation metadata.

### Results
- Python syntax checks passed for:
  - `Jtx_model/src/model/model/train_updata_grid_search_model_4_14_2.py`
  - `Jtx_model/src/model/model/model_4_15_Codex.py`
- No experiments were run in this round.
- LaTeX compilation was not run because neither `latexmk` nor `pdflatex` is available in the current environment.

### Status
- Stop after implementing the high-priority non-compute fixes.
- Remaining blockers are experimental: rerun Weibo21 under the cleaned protocol, run core ablations, add perturbation-type controls, audit perturbation quality, and replace all placeholders before submission.
