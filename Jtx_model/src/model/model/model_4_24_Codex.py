import torch
import torch.nn as nn
import torch.nn.functional as F
from cn_clip.clip import load_from_name
from transformers import BertModel


from src.model.layers.layers import (
    DifferenceAwareGate,
    MLP,
    ResidualProjectionHead,
    cnn_extractor,
)
from src.model.layers.pcl_loss2 import DualBranchProxyContrastiveLoss


def refine_feature(feature):
    feature = F.layer_norm(feature, normalized_shape=(feature.size(-1),))
    return F.gelu(feature)


class Model_Humiliation(torch.nn.Module):
    def __init__(self, emb_dim, mlp_dms, tempature, bert, num_classes=2):
        super(Model_Humiliation, self).__init__()
        self.tempature = tempature
        self.num_classes = num_classes
        self.emb_dim = emb_dim
        self.text_dim = 768
        self.clip_dim = 512
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.bert = BertModel.from_pretrained(bert).float()
        #发现了冻结参数，会导致模型的过拟合更严重。
        # for param in self.bert.parameters():
        #     param.requires_grad= False
        self.text_feature_kernel = {1: 64, 2: 64, 3: 64, 5: 64, 10: 64}
        self.cnn_bert = cnn_extractor(self.text_dim, feature_kernel=self.text_feature_kernel).float()

        self.ClipModel, _ = load_from_name("ViT-B-16", device=self.device, download_root="./")
        for param in self.ClipModel.parameters():
            param.requires_grad = False

        self.text_proj = ResidualProjectionHead(320, 384, emb_dim, dropout=0.2).float()
        self.clip_image_proj = ResidualProjectionHead(self.clip_dim, 384, emb_dim, dropout=0.1).float()
        self.clip_text_proj = ResidualProjectionHead(self.clip_dim, 384, emb_dim, dropout=0.1).float()
        self.clip_pair_encoder = ResidualProjectionHead(emb_dim * 4, 512, emb_dim, dropout=0.2).float()
        self.evidence_proj = ResidualProjectionHead(emb_dim * 2, 384, emb_dim, dropout=0.2).float()

        self.fusion_gate = DifferenceAwareGate(emb_dim * 3, 384, emb_dim, dropout=0.2).float()
        self.diff_gate = DifferenceAwareGate(emb_dim * 3, 384, emb_dim, dropout=0.2).float()
        self.feature_dropout = nn.Dropout(p=0.3)

        self.pcl_loss = DualBranchProxyContrastiveLoss(emb_dim, temperature=self.tempature)
        self.classifier = nn.Sequential(
            MLP(emb_dim * 2, mlp_dms, 0.3).float(),
        )

    def _encode_text(self, token_ids, masks):
        bert_out = self.bert(token_ids, attention_mask=masks)
        text_feature = bert_out.last_hidden_state
        text_feature = self.cnn_bert(text_feature)
        text_feature = self.text_proj(text_feature)
        return refine_feature(text_feature)

    def _encode_clip_features(self, clip_image, clip_text, clip_humiliation):
        with torch.no_grad():
            clip_image_feature = self.ClipModel.encode_image(clip_image).float()
            clip_text_feature = self.ClipModel.encode_text(clip_text).float()
            clip_humiliation_feature = self.ClipModel.encode_text(clip_humiliation).float()

            clip_image_feature = F.normalize(clip_image_feature, dim=-1)
            clip_text_feature = F.normalize(clip_text_feature, dim=-1)
            clip_humiliation_feature = F.normalize(clip_humiliation_feature, dim=-1)

        image_feature = refine_feature(self.clip_image_proj(clip_image_feature))
        text_feature = refine_feature(self.clip_text_proj(clip_text_feature))
        humiliation_feature = refine_feature(self.clip_text_proj(clip_humiliation_feature))
        return image_feature, text_feature, humiliation_feature

    def _build_cross_modal_feature(self, image_feature, text_feature):
        discrepancy_feature = torch.abs(image_feature - text_feature)
        interaction_feature = image_feature * text_feature
        pair_feature = torch.cat(
            [image_feature, text_feature, discrepancy_feature, interaction_feature],
            dim=-1,
        )
        pair_feature = self.clip_pair_encoder(pair_feature)
        return refine_feature(pair_feature)

    def forward(self, **kwargs):
        is_train = kwargs.get("is_train", True)
        device = next(self.parameters()).device

        token_ids = kwargs["content"].to(device).long()
        masks = kwargs["content_masks"].to(device).float()
        clip_image = kwargs["clip_image"].to(device).float()
        clip_text = kwargs["clip_text"].to(device).long()
        clip_humiliation = kwargs["clip_humiliation"].to(device).long()

        text_feature = self._encode_text(token_ids, masks)
        image_feature, clip_text_feature, clip_humiliation_feature = self._encode_clip_features(
            clip_image, clip_text, clip_humiliation
        )

        clip_fusion = self._build_cross_modal_feature(image_feature, clip_text_feature)
        clip_fusion_humiliation = self._build_cross_modal_feature(image_feature, clip_humiliation_feature)

        pcl_loss = None
        if is_train:
            labels = kwargs["label"].to(device).long()
            pcl_loss = self.pcl_loss(clip_fusion, clip_fusion_humiliation, labels)

        evidence_gap = torch.abs(clip_fusion - clip_fusion_humiliation)
        evidence_interaction = clip_fusion * clip_fusion_humiliation
        evidence_feature = self.evidence_proj(torch.cat([evidence_gap, evidence_interaction], dim=-1))
        evidence_feature = refine_feature(evidence_feature)

        gate_input = torch.cat([text_feature, clip_fusion, evidence_feature], dim=-1)
        gate_score = self.fusion_gate(gate_input)
        fused_feature = gate_score * text_feature + (1.0 - gate_score) * clip_fusion

        diff_gate_input = torch.cat([clip_fusion, clip_fusion_humiliation, evidence_feature], dim=-1)
        diff_gate_score = self.diff_gate(diff_gate_input)
        diff_feature = diff_gate_score * evidence_feature + (1.0 - diff_gate_score) * clip_fusion_humiliation
        diff_feature = refine_feature(diff_feature)

        final_feat = torch.cat([fused_feature, diff_feature], dim=-1)
        final_feat = self.feature_dropout(final_feat)
        pred_logits = self.classifier(final_feat)

        if is_train:
            return pred_logits, pcl_loss
        return pred_logits
