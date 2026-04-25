import torch
import torch.nn as nn
import torch.nn.functional as F


class DualBranchProxyContrastiveLoss(nn.Module):
    """
    双分支代理对比损失：处理新闻特征和幻觉特征
    - 新闻特征使用真实标签（0/1）
    - 幻觉特征固定标签为0
    """

    def __init__(self, feature_dim, temperature=0.45, real_margin=0.15, pair_weight=0.5, separation_weight=0.05, max_proxy_similarity=0.1):
        super(DualBranchProxyContrastiveLoss, self).__init__()
        # 定义两个代理：0=假新闻，1=真新闻
        self.proxy_0 = nn.Parameter(torch.randn(feature_dim))  # 假新闻代理
        self.proxy_1 = nn.Parameter(torch.randn(feature_dim))  # 真新闻代理
        self.temperature = temperature  # 温度参数

        # 初始化代理（正态分布，避免初始值过大）
        nn.init.normal_(self.proxy_0, mean=0.0, std=0.01)
        nn.init.normal_(self.proxy_1, mean=0.0, std=0.01)
        self.real_margin = real_margin
        self.pair_weight = pair_weight
        self.separation_weight = separation_weight
        self.max_proxy_similarity = max_proxy_similarity

    def forward(self, news_features, hallucination_features, news_labels):
        news_labels = news_labels.long()
        """
        Args:
            news_features: 新闻特征，形状 (batch_size, feature_dim)
            hallucination_features: 新闻的幻觉特征，形状 (batch_size, feature_dim)
            news_labels: 新闻的真实标签，形状 (batch_size,)，值为0或1
        Returns:
            loss: 双分支代理对比损失
        """
        # 1. 特征归一化（确保相似度基于角度）
        news_features = F.normalize(news_features, dim=1)
        hallucination_features = F.normalize(hallucination_features, dim=1)

        # 2. 代理归一化
        proxy_0 = F.normalize(self.proxy_0, dim=0)
        proxy_1 = F.normalize(self.proxy_1, dim=0)
        # 合并代理为矩阵 (2, feature_dim)，方便批量计算相似度
        proxies = torch.stack([proxy_0, proxy_1], dim=0)  # [0:假, 1:真]

        # 3. 处理标签：幻觉特征标签全为0
        hallucination_labels = torch.zeros_like(news_labels)  # 形状 (batch_size,)，全0

        # 4. 合并两个分支的特征和标签
        all_features = torch.cat([news_features, hallucination_features], dim=0)  # (2*batch, feature_dim)
        all_labels = torch.cat([news_labels, hallucination_labels], dim=0)  # (2*batch,)

        # 5. 计算所有特征与两个代理的相似度（内积/温度）
        # 相似度形状：(2*batch_size, 2)
        similarity = torch.matmul(all_features, proxies.T) / self.temperature

        # 6. 交叉熵损失：让每个样本与自身标签对应的代理相似度最高
        loss = F.cross_entropy(similarity, all_labels)

        pair_loss = news_features.new_tensor(0.0)
        real_mask = news_labels == 1
        if real_mask.any():
            real_news_features = news_features[real_mask]
            real_hallucination_features = hallucination_features[real_mask]
            news_to_real_proxy = torch.sum(real_news_features * proxy_1.unsqueeze(0), dim=-1)
            hallucination_to_fake_proxy = torch.sum(real_hallucination_features * proxy_0.unsqueeze(0), dim=-1)
            news_to_hallucination = torch.sum(real_news_features * real_hallucination_features, dim=-1)
            hard_negative_anchor = torch.minimum(news_to_real_proxy, hallucination_to_fake_proxy)
            pair_loss = F.relu(news_to_hallucination - hard_negative_anchor + self.real_margin).mean()

        proxy_similarity = torch.sum(proxy_0 * proxy_1, dim=0)
        separation_loss = F.relu(proxy_similarity - self.max_proxy_similarity)
        loss = loss + self.pair_weight * pair_loss + self.separation_weight * separation_loss

        return loss


# ------------------------------
# 集成到模型中的示例
# ------------------------------
class NewsModel(nn.Module):
    def __init__(self, feature_dim=512):
        super(NewsModel, self).__init__()
        # 假设这是你的特征提取器（实际中可替换为BERT/CLIP等）
        self.news_encoder = nn.Sequential(  # 新闻特征提取器
            nn.Linear(768, 1024),  # 假设输入是BERT的768维特征
            nn.ReLU(),
            nn.Linear(1024, feature_dim)
        )
        self.hallucination_encoder = nn.Sequential(  # 幻觉特征提取器（可与新闻共享或独立）
            nn.Linear(768, 1024),
            nn.ReLU(),
            nn.Linear(1024, feature_dim)
        )

        # 分类头（用于最终预测）
        self.classifier = nn.Linear(feature_dim, 2)

        # 初始化双分支代理对比损失
        self.pcl_loss = DualBranchProxyContrastiveLoss(feature_dim=feature_dim)

    def forward(self, news_input, hallucination_input, labels=None):
        # 提取两个分支的特征
        news_feat = self.news_encoder(news_input)  # (batch, feature_dim)
        hallucination_feat = self.hallucination_encoder(hallucination_input)  # (batch, feature_dim)

        # 分类输出（基于新闻特征）
        logits = self.classifier(news_feat)  # (batch, 2)

        if labels is not None:
            # 计算总损失：分类损失 + 双分支代理对比损失
            cls_loss = F.cross_entropy(logits, labels)
            pcl_loss = self.pcl_loss(news_feat, hallucination_feat, labels)
            return logits, cls_loss + 1.0 * pcl_loss  # 可调整权重
        return logits


# ------------------------------
# 训练示例
# ------------------------------
def train_example():
    # 模拟数据
    batch_size = 16
    feature_dim = 512
    # 假设输入是BERT特征（768维）
    news_input = torch.randn(batch_size, 768)  # 新闻输入
    hallucination_input = torch.randn(batch_size, 768)  # 幻觉输入
    labels = torch.randint(0, 2, (batch_size,))  # 新闻真实标签（0/1）

    # 初始化模型和优化器
    model = NewsModel(feature_dim=feature_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 训练一步
    model.train()
    optimizer.zero_grad()
    logits, loss = model(news_input, hallucination_input, labels)
    loss.backward()
    optimizer.step()

    print(f"训练损失: {loss.item():.4f}")


if __name__ == "__main__":
    train_example()
