# FactDiff：面向多模态假新闻检测的事实扰动差异学习

## 摘要

多模态假新闻往往能够保持主题连贯，却只改写少量关键事实。由此带来的挑战在于：一条新闻即使在整体语义上与配图看起来相容，也可能在实体、时间、地点、数量或事件细节上发生事实性偏移，因此仅依赖粗粒度图文匹配难以支撑可靠检测。本文提出 **FactDiff**，一种在固定视觉上下文下进行事实扰动学习的多模态假新闻检测框架。具体而言，我们从原始新闻文本出发，利用离线大语言模型生成一个保持主题接近但关键事实被改写的扰动文本，并在共享图像条件下显式比较原始图文关系与事实扰动图文关系。在当前实现中，FactDiff 使用可训练的中文 BERT/RoBERTa 风格文本编码器与多卷积核 CNN 提取文本特征，使用冻结的中文 CLIP 分别构建原始图文关系分支和扰动图文关系分支，并通过显式差异证据建模、门控融合以及双分支代理对比损失学习更具判别性的多模态真实性表示。与只判断图文是否表面相关不同，FactDiff 关注的是同一图像对当前叙事的支持是否具有排他性，即它是否也能同样自然地解释一个最小事实改写后的误导性叙事。需要强调的是，本文中的事实扰动文本并非只在训练阶段使用，而是作为离线生成的辅助输入统一加入训练集、验证集和测试集；生成规则在三个数据划分上保持一致，且不使用标签信息。本文以当前代码快照为依据组织方法与实验说明：训练与评测流程当前直接锚定于 Weibo21，并将 Weibo 保留为后续扩展的第二个基准；实验表格中的数值暂以占位形式保留。整体上，FactDiff 提供了一条从表层语义匹配转向关系级事实一致性学习的建模路径，也展示了如何将受控 LLM 扰动作为多模态假新闻检测中的细粒度监督信号。

## 1 引言

随着社交媒体平台的快速发展，新闻越来越多地以文本与图像协同呈现的形式传播。多模态表达显著提升了信息分发效率，但同时也为虚假信息提供了更强的伪装能力。一条误导性新闻可能在整体主题上保留真实事件的表层轮廓，仅通过篡改一两个关键事实改变受众认知；也可能复用真实但弱相关的历史图片，以视觉真实感增强错误叙事的可信度。因此，多模态假新闻检测不应仅被视为一个“图文是否相关”的问题，更应被理解为一个“图文是否在事实层面相互支撑”的问题。

现有多模态假新闻检测方法通常通过文本编码器、视觉编码器与跨模态交互模块，对原始图文样本进行特征提取、融合和分类。经典方法如 EANN、SAFE 和 CAFE 已经证明，图像信息、文本信息以及二者之间的关系对于假新闻检测至关重要。然而，这类方法的主要监督信号仍然来自原始样本本身。结果是，模型往往更容易学习到“整体主题是否搭配”“图文是否大致相容”这类表层模式，而不一定被迫关注更细粒度的事实偏移。

这一局限在真实社交媒体场景中尤为突出。真实新闻与虚假新闻可能讨论同一事件、同一人物、同一地点，甚至使用几乎相同的叙述方式，它们之间的差异往往只体现在日期、数量、责任主体、因果关系等少数关键事实上。与此同时，新闻图片还可能表现为旧图复用、弱相关配图、局部真实但整体误导，或者在重新编写的文本语境下被再次解释。在这些情况下，仅依赖原始图文对的整体相关性，很难支撑对真实性的精确判别。模型更需要一种机制，去比较“当前新闻叙事”与“最小事实扰动叙事”在同一图像下的关系差异。

基于这一观察，本文提出 **FactDiff**。我们从原始新闻文本出发，利用离线大语言模型生成一个保持主题与文风接近、但关键事实发生变化的事实扰动文本，并保持图像不变。这样，在同一视觉上下文下，模型可以同时观察到两种图文关系：原始新闻-图像关系与事实扰动文本-图像关系。我们的核心目标不再只是判断“图像是否与当前叙事兼容”，而是进一步判断这种支持是否具有排他性：同一图像是否也能够被一个最小改写后的误导性叙事所自然解释。FactDiff 正是通过学习这两种关系之间的差异来建模多模态真实性。

从当前实现看，FactDiff 主要包含四个组成部分。第一，使用可训练的中文 BERT/RoBERTa 风格文本编码器与多卷积核 CNN 构建文本分支，用于提取对关键事实敏感的局部文本信号。第二，使用冻结的中文 CLIP 分别建模原始文本与图像、扰动文本与图像之间的跨模态关系。第三，通过显式差异证据分支对两条图文关系的变化进行编码，以捕捉事实改写带来的关系位移与交互模式变化。第四，引入双分支代理对比损失与门控融合模块，使模型在统一表示空间中更好地区分原始关系与事实扰动关系。

这一视角与近年来基于大语言模型的假新闻检测研究互为补充。已有工作尝试直接利用 LLM 或 LVLM 执行真实性判断、解释生成或检索增强推理，而本文并不将 LLM 作为在线判别器，而是把它用作离线的受控扰动生成器，为监督学习模型提供更困难、也更贴近真实假新闻生成机制的对照样本。需要明确的是，FactDiff 在验证和测试阶段同样需要预先生成的事实扰动文本；因此 LLM 不是在线真假裁判，但其生成结果是固定的离线预处理输入。这样既保留了大模型在文本改写方面的能力，又将额外输入限定为预先生成、协议固定的辅助文本，从而避免在线推理带来的不稳定性。

### 贡献

本文的主要贡献如下：

1. 我们将多模态假新闻检测重新表述为一个**事实差异学习**问题：模型不是只判断原始图文是否相容，而是在共享图像条件下比较观测叙事与最小事实扰动叙事之间的关系差异。
2. 我们提出 **FactDiff** 框架，在统一视觉上下文下联合建模原始图文关系、事实扰动图文关系以及二者之间的显式差异证据，从而学习更具判别性的多模态真实性表示。
3. 我们设计了结合门控融合与双分支代理对比学习的训练目标，使模型在保持实现简洁的同时，更清晰地区分原始关系模式与事实改写后的关系模式。
4. 我们给出了一个与当前代码快照严格对应的实验写作框架，围绕 Weibo21 的可执行训练流程组织实现细节、主结果表、消融设计与案例分析，并将 Weibo 作为后续扩展的第二个评测基准纳入论文结构。

本文后续结构如下：第 2 节回顾相关工作；第 3 节介绍 FactDiff 方法；第 4 节描述实验设计与结果占位表；第 5 节总结全文；附录给出事实扰动提示词与实现说明。

## 2 相关工作

### 2.1 多模态假新闻检测中的图文一致性建模

多模态假新闻检测的核心问题之一，是判断图像与文本之间是否在语义和事实层面相互支撑。真实新闻通常要求图文围绕同一事件形成一致叙事，而虚假新闻则可能通过错配图片、复用旧图、夸大局部事实或改写关键实体来制造“看似相关但事实不一致”的误导关系。因此，图文一致性、匹配度与矛盾性建模构成了该领域最稳定的研究主线。

早期代表方法主要从多模态融合入手。EANN 通过事件对抗训练缓解事件偏置，说明图像与文本的联合表示有助于跨事件检测；SAFE 显式利用图文相似性，把跨模态匹配作为真假判断的重要依据；CAFE 进一步指出，图文之间可能存在相关但不可信的跨模态歧义，因此仅判断粗粒度相关性并不足够。这些工作共同奠定了多模态假新闻检测的基本范式：模型既要理解文本与图像各自的内容，也要建模二者之间的关系。

随着视觉语言预训练模型和细粒度交互模块的发展，近期研究进一步强化了跨模态关系建模。基于 CLIP 或中文 CLIP 的方法利用大规模图文预训练获得更强的语义对齐能力；MIGCL 通过多模态交互和图对比学习捕捉模态内与模态间关联；多粒度一致性检测框架则尝试从细粒度、中粒度和粗粒度层面对图文对齐进行综合建模。这些方法推动了检测器从简单拼接走向更细致的关系建模，但其监督信号大多仍来自原始图文对本身。结果是，模型往往能够学习“图文是否大致相关”，却不一定被迫学习“同一图像是否能排他性地支持当前关键事实”。本文正是在这一更细的关系层面展开：我们不只建模原始图文一致性，还显式比较原始叙事与事实扰动叙事在同一图像下的关系变化。

### 2.2 多域与域感知假新闻检测

假新闻往往跨事件、跨主题和跨社区传播，导致训练域与测试域之间存在明显分布偏移。围绕这一问题，研究逐渐从单域检测扩展到多域假新闻检测，Weibo21 也因此成为中文多域多模态检测中的重要基准。

一类方法主要关注域稳健表示学习。MFGAG 将生成对抗学习、情感风格特征和图网络结合，以缓解不同领域之间的表达差异；TMDA-Net 通过任务导向的域共享/域特定双分支与对抗对齐学习域不变特征。这类方法说明，真假判断不能只依赖某个事件或主题中的局部统计规律，而需要学习跨域稳定的判别线索。

另一类方法直接面向多域多模态场景。MMDFND、DAMMFND 和 DAPT 等工作围绕 Weibo21 与 Weibo 组织实验，分别从多视图融合、域感知表示、模态贡献自适应和提示调优等角度提升跨域泛化能力。尤其是 DAMMFND 明确指出，多域多模态检测同时面临域识别不准、领域样本分布不均衡和不同域中模态贡献变化等挑战。对本文而言，这些方法是最接近实验设定的比较对象，因为 FactDiff 同样以中文多模态数据为主要场景。

不过，多域建模主要解决“不同领域分布不一致”的问题，而本文关注的是另一个互补维度：在同一图像被固定的情况下，关键事实被最小改写后，图文关系是否发生可辨识变化。换言之，域感知方法提升的是跨域稳定性，FactDiff 试图提升的是事实扰动敏感性。二者并不冲突，FactDiff 可以被理解为在域稳健建模之外，为多模态检测器额外提供关系级事实差异监督。

### 2.3 假新闻检测中的反事实推理、事实扰动与数据增强

反事实推理和数据增强为假新闻检测提供了另一条重要路径：通过构造或比较接近原样本但关键因素不同的情形，削弱模型对浅层相关性的依赖，并引导其关注真正影响真假判断的证据。已有研究大致可以分为推理期去偏置和训练期增强两类。

推理期方法通常借助因果干预或反事实推理来剥离偏置影响。例如，多模态场景中的因果干预方法通过建模图像、文本、标签和潜在偏置之间的关系，试图削弱模型对单一模态偏差或数据捷径的依赖；事实核查和短视频虚假信息检测中的类似方法，也常通过构造反事实解释或反事实场景来过滤无关线索。这类方法的优势在于能够在推理阶段对模型决策进行校正，但它们通常不直接改变训练样本分布，也较少在固定图像条件下构造细粒度的跨模态对照。

训练期增强方法则试图从数据源头增加困难样本。传统增强包括随机替换、同义改写、风格扰动和回译等，但这些操作未必改变新闻真假判断所依赖的关键事实。近年来，LLM 使受控增强更容易实现。《Generate First, Then Sample》利用 LLM 生成候选假新闻并通过强化采样选择高价值样本；《Faking Fake News for Real Fake News Detection》表明，表面自然但局部事实被篡改的伪样本可以帮助检测器学习更有效的判别边界；面向鲁棒性的风格攻击与风格增强研究则说明，模型需要区分“表达方式变化”和“事实内容变化”。

与这些工作相比，本文刻意采用更谨慎的表述：FactDiff 中的辅助文本并不是对真实世界完整反事实状态的模拟，而是面向新闻叙事的**事实扰动文本**。它保持主题、语气和叙述框架相近，只在实体、时间、地点、数量、因果关系等关键事实上做受控改写，并与原始图像组成困难跨模态样本。这样做的目的不是简单扩充训练集，而是在同一视觉上下文下制造一组“主题相近但事实不同”的关系对照，从而让模型学习原始图文关系与扰动图文关系之间的差异。

### 2.4 对比学习与大语言模型辅助检测

对比学习已被广泛用于增强假新闻检测的表示判别性。其核心思想是构造正负样本关系，使同类或一致样本在表示空间中更接近，不同类或冲突样本更远离。近年来，结构对比学习、跨模态对比学习、传播网络对比学习和多粒度图对比学习等方法陆续被用于文本、图文和短视频假新闻检测。MIGCL 通过图结构探索模态内与模态间关联，跨模态与传播网络对比学习方法则进一步把文本、图像和传播结构纳入统一对比框架。这些研究共同说明，对比学习的有效性高度依赖于正负样本构造是否贴近真实任务。

现有对比学习方法的局限也由此产生：负样本往往来自随机配对、类别标签差异、语义差异较大的样本，或图结构扰动。这些负样本能够提升表示可分性，但不一定对应真实假新闻中常见的“主题相近、图像相关、关键事实偏移”的误导模式。FactDiff 将原始图像与原始文本构成原始关系分支，再将同一图像与事实扰动文本构成扰动关系分支，本质上是在构造一种更困难的跨模态负样本。双分支代理对比损失的作用，就是把这种高质量负样本显式转化为表示空间中的判别约束。

与此同时，大语言模型和大视觉语言模型正在改变假新闻检测的技术路线。一部分工作将 LLM/LVLM 直接作为检测器、解释器或推理辅助器。例如，基于 LVLM 的 MDrum、FKA-Owl、IMFND 和 MMIDR 分别从操纵推理、知识增强、上下文学习和知识蒸馏角度提升多模态虚假信息识别；面向文本假新闻的 ARG、Re-Search for the Truth 和 Defense Among Competing Wisdom 则强调多轮检索、证据竞争和解释生成。另一部分研究关注 LLM 时代的评测与鲁棒性，例如《Adapting Fake News Detection to the Era of Large Language Models》讨论机器生成/改写文本对传统检测器的影响，TripleFact 则关注 LLM 驱动检测评测中的数据污染风险。

本文与上述 LLM/LVLM 路线的差异在于：FactDiff 不把大模型作为在线真假裁判，也不依赖其在测试时进行开放式推理；我们只利用 LLM 的可控改写能力，离线生成遵循固定协议的事实扰动文本。这样既吸收了大模型在细粒度文本生成上的优势，又把最终检测约束在一个可复现的监督学习框架内。更重要的是，LLM 在本文中不是用来增加一般文本多样性，而是用来构造与图像共享、与原文相近、但关键事实发生偏移的对照输入。

### 2.5 小结与本文位置

综上，现有研究已经形成了几条互补主线：图文一致性建模强调多模态关系，域感知方法强调跨域稳健性，反事实与数据增强方法强调削弱浅层捷径，对比学习强调高质量样本关系，大语言模型相关方法则提供了新的推理和生成能力。然而，这些方向之间仍存在一个没有被充分填补的空白：如何在共享图像条件下，构造“原始叙事”和“事实扰动叙事”的近邻对照，并直接学习二者的图文关系差异。

FactDiff 正处在这一交叉点上。它继承图文一致性建模的基本问题设定，吸收高质量困难样本与对比学习的思想，同时利用 LLM 离线生成受控事实扰动文本。与传统图文匹配方法相比，FactDiff 关注的不只是“图文是否相关”，而是“图像对当前叙事的支持是否具有排他性”；与一般数据增强相比，FactDiff 强调的不是任意扩写或风格变化，而是关键事实的最小扰动；与单纯域感知方法相比，FactDiff 在跨域稳健性之外进一步引入关系级事实差异监督。这构成了本文方法设计的直接动机。

## 3 方法

### 3.1 任务定义

给定一个多模态新闻样本 $(x, v, y)$，其中 $x$ 表示原始新闻文本，$v$ 表示对应图像，$y \in \{0,1\}$ 表示真假标签，我们进一步为每条新闻离线构造一个事实扰动文本 $\tilde{x}$。该扰动文本尽量保持与原文相同的主题、语体与叙述方式，但在实体、时间、地点、数量或因果逻辑等关键事实上进行有约束的改写。本文将 $\tilde{x}$ 视为样本的固定辅助输入，因此在训练、验证和测试三个阶段都使用同一生成协议下得到的扰动文本。

与传统方法只学习原始图文对 $(x, v)$ 不同，FactDiff 同时学习原始图文关系 $(x, v)$ 与事实扰动图文关系 $(\tilde{x}, v)$。我们的核心直觉是：多模态真实性更适合通过**相对支持**而非单次兼容性来刻画。也就是说，如果一张图像对当前新闻叙事具有更具判别性的支持，那么当关键事实被改写后，对应的图文关系应当发生可辨识的变化。

### 3.2 离线事实扰动构造

在当前实现中，事实扰动文本在训练前离线生成，并作为数据集中的额外字段保存。我们使用大语言模型，根据原始新闻文本构造一个“与原文主题相关，但包含事实错误、逻辑矛盾或误导性补充”的改写版本。整个生成过程中仅修改文本，图像保持不变。更重要的是，这一离线生成过程对训练集、验证集和测试集采用完全一致的 prompt、模型和采样参数，并且生成时不使用真假标签或任何测试集标注信息。

这一过程的目的并不是普通的数据增广或同义改写，而是构造一种**困难事实对照样本**：它在表面语义上看起来仍然合理，却在关键事实层面偏离原文。这类样本更接近现实中假新闻“保留主题、篡改关键事实”的伪装方式。

### 3.3 文本分支

FactDiff 首先使用中文预训练文本编码器对原始新闻文本进行编码。在当前代码快照中，该编码器通过 `BertModel.from_pretrained(...)` 加载，并在训练脚本中对应 `chinese_roberta_wwm_base_ext_pytorch`。设原始文本的最后一层隐藏状态为 $H \in \mathbb{R}^{L \times d_t}$。不同于早期草稿中的“局部/全局双路文本建模”，当前实现采用一条轻量的多卷积核 CNN 文本抽取路径：

$$
\mathbf{h}_{\text{cnn}}=
\operatorname{Concat}_{k\in\{1,2,3,5,10\}}
\left(
\operatorname{MaxPool}(\operatorname{Conv}_k(H))
\right).
$$

其中，每个卷积核输出 64 个通道，拼接后得到 320 维文本表示。随后，模型使用残差投影头将其映射到统一嵌入空间，并施加 LayerNorm 与 GELU：

$$
\mathbf{t} = \phi\left(P_t(\mathbf{h}_{\text{cnn}})\right),
$$

其中 $P_t(\cdot)$ 表示残差投影头，$\phi(\cdot)$ 表示“先 LayerNorm、后 GELU”的特征细化操作。该设计保持了文本分支的简洁性，同时保留了对局部事实线索较为敏感的卷积特征。

### 3.4 原始与事实扰动跨模态分支

接下来，我们使用冻结的中文 CLIP 对图像、原始文本和事实扰动文本进行编码。CLIP 输出先做 $L_2$ 归一化，再投影到统一嵌入空间。设图像表示、原始文本表示和扰动文本表示分别为：

$$
\mathbf{i} = \phi(P_i(\operatorname{Norm}(\text{CLIP}_{\text{img}}(v)))),
$$

$$
\mathbf{s} = \phi(P_s(\operatorname{Norm}(\text{CLIP}_{\text{text}}(x)))),
$$

$$
\mathbf{s}' = \phi(P_s(\operatorname{Norm}(\text{CLIP}_{\text{text}}(\tilde{x})))).
$$

对于每个图文对，我们构造一个关系向量，包含图像特征、文本特征、二者绝对差值以及逐元素乘积：

$$
\mathbf{r} = [\mathbf{i}; \mathbf{s}; |\mathbf{i}-\mathbf{s}|; \mathbf{i}\odot\mathbf{s}],
$$

$$
\mathbf{r}' = [\mathbf{i}; \mathbf{s}'; |\mathbf{i}-\mathbf{s}'|; \mathbf{i}\odot\mathbf{s}'].
$$

随后，通过共享形式的残差投影编码器得到原始图文关系表示 $\mathbf{z}$ 和事实扰动图文关系表示 $\mathbf{z}'$：

$$
\mathbf{z} = \phi\left(P_r(\mathbf{r})\right),
$$

$$
\mathbf{z}' = \phi\left(P_r(\mathbf{r}')\right).
$$

其中，$P_r(\cdot)$ 表示输入维度为 $4d$、隐藏维度为 512 的残差投影头。由于原始关系分支与扰动关系分支共享统一表示空间，模型可以直接比较同一图像在两种近邻但事实不同的叙事下的支持变化。

### 3.5 差异证据建模与门控融合

FactDiff 的核心在于：从 $\mathbf{z}$ 到 $\mathbf{z}'$ 的变化本身就是一种真实性证据。因此，模型显式构造差异证据向量：

$$
\mathbf{e} = \phi\left(
P_e\left(
\left[
|\mathbf{z}-\mathbf{z}'|;\,
\mathbf{z}\odot\mathbf{z}'
\right]
\right)\right).
$$

该证据向量同时编码了关系位移强度与关系交互模式，可被理解为“关键事实被改写后，多模态关系改变了多少、以何种方式改变”的压缩表示。

最后，模型将原始文本特征 $\mathbf{t}$、原始图文关系特征 $\mathbf{z}$ 和差异证据 $\mathbf{e}$ 进行门控融合：

$$
\mathbf{g}_f = \sigma(P_f([\mathbf{t}; \mathbf{z}; \mathbf{e}])),
$$

$$
\mathbf{u} = \mathbf{g}_f \odot \mathbf{t} + (1-\mathbf{g}_f)\odot \mathbf{z},
$$

$$
\mathbf{h} = \text{Dropout}\left([\mathbf{u}; \mathbf{z}'; \mathbf{e}]\right).
$$

最终分类器为一个轻量 MLP：

$$
\hat{y} = f_{\text{cls}}(\mathbf{h}).
$$

也就是说，最终用于分类的表示同时包含：门控后的原始文本-图文融合特征、事实扰动图文关系特征以及原始/扰动之间的差异证据。当前实现中的门控模块仅在这一处使用。

### 3.6 双分支代理对比损失

除了最终的二分类损失外，模型还引入了一个双分支代理对比损失，用于约束原始分支和扰动分支的表示结构。设两个可学习代理向量 $\mathbf{p}_0$ 和 $\mathbf{p}_1$ 分别表示“假新闻代理”和“真新闻代理”，$\tau$ 表示温度参数，$\text{sim}(\cdot,\cdot)$ 表示余弦相似度。

在实现中，先对分支特征和代理向量进行 $L_2$ 归一化，再将原始分支特征与扰动分支特征在 batch 维上拼接，并分别赋予标签 $[y; 0]$，即扰动分支统一被视为更接近“假事实模式”的困难分支。记拼接后的特征为 $\mathcal{F}$，拼接后的标签为 $\mathcal{Y}$，则代理分类损失可写为：

$$
\mathcal{L}_{\text{proxy}} =
\text{CE}\left(
\frac{\text{sim}(\mathcal{F},[\mathbf{p}_0;\mathbf{p}_1])}{\tau},
\mathcal{Y}
\right).
$$

此外，代码只对真实新闻样本（即 $y=1$）施加成对约束，避免原始分支与扰动分支过于相似。记真实样本集合为 $\mathcal{B}_{\text{real}}$，则

$$
\mathcal{L}_{\text{pair}} =
\frac{1}{|\mathcal{B}_{\text{real}}|}
\sum_{n \in \mathcal{B}_{\text{real}}}
\max\left(
0,\,
\text{sim}(\mathbf{z}_n,\mathbf{z}'_n)
-
\min\big(
\text{sim}(\mathbf{z}_n,\mathbf{p}_1),
\text{sim}(\mathbf{z}'_n,\mathbf{p}_0)
\big)
+
m
\right),
$$

其中当前实现中的间隔参数为 $m=0.15$。

同时，为了避免两个代理本身过于接近，还引入代理分离约束：

$$
\mathcal{L}_{\text{sep}}=\max\left(0,\text{sim}(\mathbf{p}_0,\mathbf{p}_1)-\delta\right),
$$

其中当前实现中的代理相似度上界为 $\delta=0.1$。因此，总的代理对比损失为

$$
\mathcal{L}_{\text{pcl}}=
\mathcal{L}_{\text{proxy}}+\alpha\mathcal{L}_{\text{pair}}+\beta\mathcal{L}_{\text{sep}},
$$

其中当前实现中 $\alpha=0.5,\ \beta=0.05$。

### 3.7 总体训练目标

分类部分采用二元交叉熵损失：

$$
\mathcal{L}_{\text{cls}} = \text{BCEWithLogits}(\hat{y}, y).
$$

最终总损失为：

$$
\mathcal{L}=\mathcal{L}_{\text{cls}}+\mathcal{L}_{\text{pcl}}.
$$

这一训练目标使模型不仅拟合真假标签本身，还在共享视觉证据下显式拉开原始关系与事实扰动关系之间的距离，从而增强对细粒度事实冲突的敏感性。

## 4 实验

### 4.1 实验目标与评测原则

围绕本文的方法动机，实验部分需要回答四个核心问题。第一，FactDiff 能否在中文多模态假新闻基准上稳定优于经典图文匹配方法和近期多域多模态方法。第二，FactDiff 的提升究竟来自“事实扰动差异学习”，还是仅仅来自额外的数据增强或更复杂的融合结构。第三，FactDiff 是否能在多域场景下保持更稳健的跨域泛化，尤其是在 Weibo21 这类带有域划分的信息环境中。第四，FactDiff 的增益是否主要体现在那些“图像整体相关但关键事实被改写”的困难样本上。

因此，最终版实验需要遵循三个原则。其一，主结果表只比较任务设定尽可能一致的方法，避免把纯文本方法、评论增强方法和额外知识增强方法直接混入同一张表。其二，所有模型选择和 AUC 计算都必须基于清洁协议，即使用验证集选模并用概率重算 ROC-AUC。其三，如果测试时使用 LLM 生成的事实扰动文本，那么该文本必须被视为整个方法定义中的固定辅助输入，并满足训练、验证、测试协议一致、生成规则固定且不使用标签信息。当前训练脚本已经按验证集 F1 选模并用概率计算 AUC，但尚未在该清洁协议下完成重跑，因此本节先给出投稿版应采用的实验设计框架。

### 4.2 数据集与任务设置

本文建议围绕两个中文多模态基准组织实验。

#### 表 1：核心数据集与任务定位

| 数据集 | 任务定位 | 适用原因 | 建议用途 |
|---|---|---|---|
| Weibo21 | 多域多模态假新闻检测主基准 | 带域标签，能直接检验域泛化与域感知建模 | 主结果、域泛化、低资源域实验 |
| Weibo | 传统中文多模态假新闻检测基准 | 被大量中文图文方法使用，便于与经典方法对齐 | 主结果、消融、案例分析 |

从当前可见代码来看，训练脚本已经直接围绕 Weibo21 组织数据读取与训练流程；与此同时，Weibo 可以作为第二个中文基准，用于补足与较早中文多模态方法的可比性。每个样本都包含原始新闻文本、图像、真假标签，以及离线生成的事实扰动文本。当前数据加载器中，事实扰动文本字段沿用历史命名 `humiliation`，论文与数据说明中应将其解释为 `fact_perturbation`。在当前模型定义下，该字段不仅用于训练阶段的对比约束，也参与验证和测试阶段的最终预测。

在正式版本中，Weibo21 需要额外补充域级统计，例如每个域的样本量、真假比例和图像可用比例；Weibo 则需要补充标准划分或与既有工作一致的训练/验证/测试划分说明。若后续采用 MMDFND 系列公开处理版本中的域标签，则应在论文中明确注明其来源。

### 4.3 对比方法与分组

为了让实验结果更有说服力，建议把对比方法分成三层，而不是放进同一张混合表。

第一层是**主比较方法**，即与 FactDiff 在输入形式和任务设定上最接近的多模态方法。这里建议优先纳入 EANN、SAFE、CAFE、BMMFN、MIAN，以及 MMDFND、DAMMFND、DAPT 这一组多域多模态方法。其中，MIAN 明确在 Weibo21 上报告结果，BMMFN 明确在 Weibo 上报告结果，而 MMDFND 系列作者公开代码将 Weibo 与 Weibo21 作为核心多域数据组织。

第二层是**扩展比较方法**，即虽然也是多模态方法，但额外依赖评论、传播结构或更强的外部推理信号。这一层建议纳入 MSSCR，以及在条件允许时加入使用额外知识或 LVLM 推理的方法。它们不一定应该和主表中的内容型方法直接混排，但适合作为扩展结果或补充实验，以回答“FactDiff 相比更重的结构/知识增强路线处于什么位置”。

第三层是**补充比较方法**，即多域但并非多模态主设定的方法，例如 MFGAG 和 TMDA-Net。它们更适合出现在附录或补充实验中，用来说明：即便只从域建模角度出发，也已经证明多域学习有价值；而 FactDiff 的额外收益来自在多模态场景中引入事实扰动差异学习。对于 LLM 相关方法，如 ARG、GenFEND 和 GSFND，也建议主要放在相关工作和补充实验里，而不是直接作为主表对手，因为它们往往依赖不同输入信号或不同任务设定。

### 4.4 投稿版主结果表设计

为了避免一个总表过于稀疏，建议把主结果拆成两张核心表。

#### 表 2：Weibo21 主结果对比（建议）

| 方法类别 | 方法 | ACC | Macro-F1 | Fake-F1 | Real-F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| 文本基线 | BERT/RoBERTa | TBD | TBD | TBD | TBD | TBD |
| 图文基线 | CLIP relation only | TBD | TBD | TBD | TBD | TBD |
| 经典多模态 | EANN | TBD | TBD | TBD | TBD | TBD |
| 经典多模态 | CAFE | TBD | TBD | TBD | TBD | TBD |
| 近期多模态 | MIAN | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | MMDFND | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | DAMMFND | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | DAPT | TBD | TBD | TBD | TBD | TBD |
| 本文方法 | FactDiff | TBD | TBD | TBD | TBD | TBD |

这张表的核心作用是回答：在多域中文多模态场景下，FactDiff 相比“经典图文相关性方法”和“域感知多模态方法”究竟能带来多大收益。若 FactDiff 相比 MMDFND、DAMMFND、DAPT 仍有明显优势，则可以将结论落在“仅靠域建模仍不足以捕捉同图像下的关键事实偏移，事实扰动对照学习提供了额外判别信号”。

#### 表 3：Weibo 主结果对比（建议）

| 方法类别 | 方法 | ACC | Macro-F1 | Fake-F1 | Real-F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| 文本基线 | BERT/RoBERTa | TBD | TBD | TBD | TBD | TBD |
| 图文基线 | CLIP relation only | TBD | TBD | TBD | TBD | TBD |
| 经典多模态 | EANN | TBD | TBD | TBD | TBD | TBD |
| 经典多模态 | SAFE | TBD | TBD | TBD | TBD | TBD |
| 经典多模态 | CAFE | TBD | TBD | TBD | TBD | TBD |
| 近期多模态 | BMMFN | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | MMDFND | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | DAMMFND | TBD | TBD | TBD | TBD | TBD |
| 多域多模态 | DAPT | TBD | TBD | TBD | TBD | TBD |
| 本文方法 | FactDiff | TBD | TBD | TBD | TBD | TBD |

这张表更偏向与中文图文假新闻经典文献对齐。如果 FactDiff 在 Weibo 上同样稳定优于 EANN、SAFE、CAFE 和 BMMFN，则可以说明它的收益并不依赖于 Weibo21 的多域标签本身，而是来自方法对图文事实关系的建模。

### 4.5 关键补充实验

仅有主结果表还不足以支撑本文的核心创新。围绕方法动机，建议至少补充以下几组实验。

#### 表 4：核心消融实验（建议）

| 变体 | Weibo21 Macro-F1 | Weibo Macro-F1 |
|---|---:|---:|
| FactDiff | TBD | TBD |
| 去掉事实扰动分支 | TBD | TBD |
| 去掉代理对比损失 | TBD | TBD |
| 去掉差异证据建模 | TBD | TBD |
| 去掉门控融合 | TBD | TBD |
| 仅文本分支 | TBD | TBD |
| 仅原始图文关系分支 | TBD | TBD |

这组实验回答“哪些模块真正必要”。如果去掉事实扰动分支和差异证据建模后性能显著下降，就能直接支撑本文的中心论点。

#### 表 5：扰动类型对比实验（建议）

| 扰动方式 | Weibo21 Macro-F1 | 说明 |
|---|---:|---|
| 无扰动 | TBD | 退化为普通图文检测 |
| 同义改写 | TBD | 检验是否只是文本扩写收益 |
| 风格扰动 | TBD | 检验是否只是风格增强收益 |
| 随机负样本替换 | TBD | 检验是否只是构造负样本收益 |
| 事实扰动（本文） | TBD | 保持主题接近，仅改写关键事实 |

这一实验极其关键，因为它决定了论文能否把贡献落在“事实扰动”而不是“任何额外增强都有效”。如果本文方法只优于“无扰动”，但与同义改写或随机替换差异不大，创新点就会变弱；反之，若事实扰动显著优于其他扰动方式，就能明确说明本文抓住的是更贴近真实假新闻生成机制的监督信号。对于本文这种测试时也使用扰动文本的设定，该表还承担另一个作用：说明模型的收益不是简单来自“测试时额外多看了一段文本”，而是来自特定的事实扰动协议。

#### 表 6：域泛化与低资源域实验（建议）

| 设定 | 方法 | Macro-F1 |
|---|---|---:|
| Leave-one-domain-out | MMDFND | TBD |
| Leave-one-domain-out | DAMMFND | TBD |
| Leave-one-domain-out | DAPT | TBD |
| Leave-one-domain-out | FactDiff | TBD |
| 目标域 10% 标注 | DAMMFND | TBD |
| 目标域 10% 标注 | DAPT | TBD |
| 目标域 10% 标注 | FactDiff | TBD |

这组实验用于把 FactDiff 与多域方法真正拉开。因为本文如果只在常规随机划分上提升，很容易被理解为“又一个更强的融合器”；只有在域泛化或低资源域设置中也保持优势，才能更有力地说明事实扰动差异学习学到的是更稳定的真实性线索。

此外，还建议加入一组**困难子集评测**。具体做法是从测试集中筛出那些 CLIP 相似度较高、整体主题明显相关、但文本关键事实容易被改写的样本，单独报告各模型在该子集上的性能。如果 FactDiff 的增益主要集中于这一子集，论文动机就会和结果形成强闭环。

### 4.6 实现细节与公平性控制

当前实现采用中文 BERT/RoBERTa 风格的文本编码器，以及中文 CLIP ViT-B/16 作为冻结的图文编码骨干。根据当前代码快照，文本最大长度为 197，batch size 为 64，文本卷积分支输出维度为 320，分类头为隐藏维度 512 的 MLP，文本编码器默认不冻结，中文 CLIP 整体冻结。训练轮数为 20 个 epoch，当前激活的网格搜索范围包括学习率 $\{6\times10^{-5}\}$、weight decay $\{10^{-4}, 2\times10^{-4}\}$ 和温度参数 $\{0.2, 0.45, 0.6\}$。在推理流程上，当前模型并不是“只在训练时读取扰动文本”的辅助学习器，而是一个以原始新闻文本、共享图像和离线生成扰动文本为联合输入的检测器。

当前训练脚本已经修正为基于概率计算 AUC，并使用验证集 F1 进行 checkpoint 与参数选择，测试集仅用于最终评估。但正式投稿前仍需要在该清洁协议下重新运行所有主实验和消融实验，主表中的数值才适合作为最终论文结果。与此同时，论文还应明确报告事实扰动文本的生成协议，包括所用 LLM、prompt 模板、采样参数、离线生成时间点以及“对训练/验证/测试三套数据统一处理且不使用标签”的约束。若后续对比 MMDFND、DAMMFND、DAPT 等方法，也应尽量统一预训练骨干、输入划分和评价指标，以减少由实现差异带来的噪声。

### 4.7 投稿版结果分析写法

在真正填入数值之后，结果分析不应只是重复“本文最好”，而应围绕对比对象分层展开。

第一层是与 EANN、SAFE、CAFE、BMMFN、MIAN 这类方法比较。这里的分析重点应是：普通图文匹配或更强的跨模态交互虽然有效，但仍然更倾向于学习整体相容性，而 FactDiff 通过原始/扰动对照学习显式放大了关键事实偏移带来的关系变化。

第二层是与 MMDFND、DAMMFND、DAPT 这类多域方法比较。这里的分析重点应是：域感知建模能够解决一部分域偏移问题，但它并不直接回答“在同一图像下，关键事实被改写后关系如何变化”；FactDiff 的优势正体现在把域稳健性与事实敏感性结合起来。

第三层是与 MSSCR 或其他依赖评论、结构和 LLM 辅助的方法比较。这里的分析重点应是：更重的外部信号确实有帮助，但本文仅依赖原始文本、共享图像和离线扰动文本就能取得竞争力结果，说明事实扰动差异学习本身具有较高的信息效率。

### 4.8 当前稿件状态与提交前清单

当前版本已经具备比较清晰的投稿版实验框架，但仍处在“实验设计完成、结果待补齐”的阶段。就当前工作区而言，最需要优先补齐的不是更多文字，而是以下实验性证据：

1. 在已修正的验证集选模与概率版 AUC 协议下重跑主实验；
2. Weibo21 主结果表；
3. Weibo 主结果表；
4. 扰动类型对比实验；
5. 域泛化或低资源域实验；
6. 困难子集与案例分析；
7. 事实扰动质量统计与扰动类型控制实验，至少包括同义改写、风格改写、随机负样本和本文事实扰动。

完成这些内容后，实验段就不再只是“占位框架”，而能够真正支撑本文“事实扰动差异学习”这一核心创新。

## 5 结论

本文提出了 **FactDiff**，一种通过受控事实扰动学习多模态假新闻检测的新框架。与仅依赖原始图文样本进行监督的传统方法不同，FactDiff 试图通过**相对支持**来刻画多模态真实性：模型不仅判断一张图像是否与当前新闻叙事兼容，也进一步考察该图像是否同样容易被一个最小事实改写后的叙事所解释。为实现这一目标，模型结合了可训练的中文 BERT/RoBERTa 风格文本分支、冻结的中文 CLIP 图文关系分支、显式差异证据建模、门控融合和双分支代理对比学习，并在训练、验证和测试阶段统一使用离线生成的事实扰动文本作为辅助输入。

这一视角带来两个更广泛的启发。第一，大语言模型在假新闻检测中不一定只能作为最终检测器出现，也可以作为离线受控扰动构造器，为监督学习模型提供更困难、更有信息量的辅助输入。第二，多模态假新闻检测不仅需要建模单一图文对的兼容性，更需要建模图文关系在事实改写下如何发生变化。

在后续工作中，我们将重点推进以下几个方向：

1. 补充 Weibo21 与 Weibo 上的完整实验结果；
2. 清理模型选择与评测流程，使最终协议不再依赖测试集进行超参数选择；
3. 增加案例分析图和方法框架图；
4. 在正式投稿版本中加入更完整的局限性与伦理讨论。

## 附录

### A.1 事实扰动提示词

当前事实扰动文本的离线构造使用如下提示词思路：

> 你是一名专业的内容生成专家。请基于给定新闻内容，生成一个与原文主题相关但包含事实错误、逻辑矛盾或虚假补充的版本。要求：（1）只输出最终生成的内容，不输出额外解释或推理；（2）使用段落形式输出为完整文本块；（3）内容必须与原文主题相关，但在关键事实、数据或逻辑上存在明显错误；（4）保持与原文一致或接近的叙述风格。

在最终论文中，建议进一步补充以下可复现信息：

- 使用的具体 LLM 名称；
- 温度等生成参数；
- 训练集、验证集和测试集使用相同生成协议的说明；
- 生成阶段不使用真假标签或测试标注信息的说明；
- 生成后过滤规则；
- 低质量扰动样本剔除机制；
- 人工检查或自动质量评估策略。

### A.2 当前代码快照对应的实现说明

从当前代码中可以直接确认以下实现细节：

1. **骨干网络**：文本分支通过 `BertModel.from_pretrained(...)` 加载中文预训练编码器，训练脚本中对应 `chinese_roberta_wwm_base_ext_pytorch`；图文分支使用中文 CLIP ViT-B/16。
2. **冻结策略**：当前 `model_4_15_Codex.py` 快照中默认不冻结文本编码器参数，而中文 CLIP 被整体冻结。
3. **文本分支结构**：文本分支仅保留多卷积核 CNN 池化、残差投影与 LayerNorm+GELU 细化，不包含注意力池化、均值池化或文本内部门控。
4. **跨模态结构**：原始文本与事实扰动文本共享同一图像表示形式与投影空间，并分别构造图文关系特征。
5. **差异证据构造**：证据向量由关系绝对差与逐元素交互共同组成，不包含平均关系项。
6. **推理方式**：当前实现的最终分类特征同时包含原始分支、扰动分支及其差异证据，因此验证和测试阶段同样需要提供离线生成的扰动文本。
7. **损失函数**：训练损失由二元分类损失和双分支代理对比损失组成，其中扰动分支统一赋予假新闻标签 0。

### A.3 最终版建议补充内容

在正式投稿前，建议进一步补全以下内容：

1. 将所有数据集统计信息补充完整；
2. 确认 Weibo 与 Weibo21 的最终划分与实验协议；
3. 根据投稿版本要求增加局限性与伦理声明；
4. 用真实图片替换当前方法图与案例图占位内容；
5. 将主结果表与消融表中的占位值替换为真实实验结果。

## 参考文献（与英文稿对应）

以下列出当前中文稿所依赖的核心参考文献，供后续写作与补充实验时统一使用：

1. Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
2. Radford, A., Kim, J. W., Hallacy, C., et al. 2021. Learning Transferable Visual Models From Natural Language Supervision.
3. Yang, A., Pan, J., Lin, J., et al. 2022. Chinese CLIP: Contrastive Vision-Language Pretraining in Chinese.
4. Wang, Y., Ma, F., Jin, Z., et al. 2018. EANN: Event Adversarial Neural Networks for Multi-Modal Fake News Detection.
5. Zhou, X., Wu, J., and Zafarani, R. 2020. SAFE: Similarity-Aware Multi-Modal Fake News Detection.
6. Chen, Y., Wu, Y., Zuo, S., Jiang, M., and Wang, C. 2022. Cross-Modal Ambiguity Learning for Multimodal Fake News Detection.
7. Jin, R., Fu, R., Wen, Z., et al. 2024. Fake News Detection and Manipulation Reasoning via Large Vision-Language Models.
8. Liu, X., Li, P., Huang, H., et al. 2024. FKA-Owl: Advancing Multimodal Fake News Detection through Knowledge-Augmented LVLMs.
9. Jiang, Y., and Wang, Y. 2024. Large Visual-Language Models Are Also Good Classifiers: A Study of In-Context Multimodal Fake News Detection.
10. Wang, L., Xu, X., Zhang, L., et al. 2024. MMIDR: Teaching Large Language Model to Interpret Multimodal Misinformation via Knowledge Distillation.
11. Su, J., Cardie, C., and Nakov, P. 2024. Adapting Fake News Detection to the Era of Large Language Models.
12. Li, G., Lu, W., Zhang, W., et al. 2024. Re-Search for The Truth: Multi-round Retrieval-augmented Large Language Models are Strong Fake News Detectors.
13. Wang, B., Ma, J., Lin, H., et al. 2024. Explainable Fake News Detection With Large Language Model via Defense Among Competing Wisdom.
14. Xu, C., and Yan, N. 2025. TripleFact: Defending Data Contamination in the Evaluation of LLM-driven Fake News Detection.
15. Park, S., Han, S., Xie, X., Lee, J.-G., and Cha, M. 2025. Adversarial Style Augmentation via Large Language Model for Robust Fake News Detection.
16. Wu, J., Guo, J., and Hooi, B. 2024. Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks.
17. Chen, H., Wang, H., Liu, Z., et al. 2025. Multi-modal Robustness Fake News Detection with Cross-Modal and Propagation Network Contrastive Learning.
18. Cao, B., Cao, J., Hua, L., et al. 2025. No Place to Hide: Dual Deep Interaction Channel Network for Fake News Detection With Data Augmentation.
19. Fake News Detection Based on BERT Multi-domain and Multi-modal Fusion Network. 2025.
20. Multimodal Inverse Attention Network with Intrinsic Discriminant Feature Exploitation for Fake News Detection. 2025.
21. MSSCR: Multi-scale Semantic Collaborative Reasoning Model for Explainable Multimodal Rumor Detection. 2025.
22. Multi-domain Fake News Detection Method Based on Generative Adversarial Network and Graph Network. 2025.
23. Task-oriented Multi-domain Adversarial Network for Fake News Detection. 2025.
24. Tong, Y., Lu, W., Zhao, Z., Lai, S., and Shi, T. 2024. MMDFND: Multi-modal Multi-Domain Fake News Detection.
25. Lu, W., Tong, Y., and Ye, Z. 2025. DAMMFND: Domain-Aware Multimodal Multi-view Fake News Detection.
26. Tong, Y., Lu, W., Cui, X., Mao, Y., and Zhao, Z. 2025. DAPT: Domain-Aware Prompt-Tuning for Multimodal Fake News Detection.
27. Cui, W., and Shang, M. 2024. MIGCL: Fake news detection with multimodal interaction and graph contrastive learning networks.
28. ETICD-Net: A Multimodal Fake News Detection Network via Emotion-Topic Injection and Consistency Modeling. 2025.
29. Vo, N., Lee, K., and collaborators. 2021. InfoSurgeon: Cross-Media Fine-grained Information Consistency Checking for Fake News Detection.
30. Causal Intervention and Counterfactual Reasoning for Multi-modal Fake News Detection. 2023.
31. Faking Fake News for Real Fake News Detection. 2023.
32. Xie, N., Lai, F., Doran, D., and Kadav, A. 2019. Visual Entailment: A Novel Task for Fine-Grained Image Understanding.
33. Let Silence Speak: Enhancing Fake News Detection with Generated Comments from Large Language Models. 2024.
34. Tong, Z., Gu, Y., Liu, H., Liu, Q., Wu, S., Shi, H., and Zhang, X.-Y. 2025. Generate First, Then Sample: Enhancing Fake News Detection with LLM-Augmented Reinforced Sampling.
35. Bad Actor, Good Advisor: Exploring the Role of Large Language Models in Fake News Detection. 2024.
