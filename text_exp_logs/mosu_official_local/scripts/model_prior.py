import torch
import torch.nn as nn
from models.model import TripleSumm


# TripleSumm + prior: our unsupervised score and its terms (LD / GC / UNQ, shot GC / LD) as a 4th stream next to
# visual / text / audio. Same blocks (shared weights per block, as TripleSumm shares them across modalities); the
# prior stream gets its own projection, LayerNorm and type embedding. The prior arrives concatenated to the visual
# features (last prior_dim columns), so the dataset / solver interface is unchanged.
class TripleSummPrior(TripleSumm):
    def __init__(self, prior_dim, **kw):
        super().__init__(**kw)
        d = self.visual_proj.out_features
        self.prior_dim = prior_dim
        self.prior_proj = nn.Linear(prior_dim, d)
        self.prior_ln = nn.LayerNorm(d)
        self.prior_type = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.prior_type, std=0.02)
        nn.init.xavier_uniform_(self.prior_proj.weight)
        nn.init.constant_(self.prior_proj.bias, 0)

    def forward(self, visual, text, audio, mask=None):
        visual, prior = visual[..., :-self.prior_dim], visual[..., -self.prior_dim:]
        visual = self.visual_ln(self.visual_proj(visual))
        text = self.text_ln(self.text_proj(text))
        audio = self.audio_ln(self.audio_proj(audio))
        prior = self.prior_ln(self.prior_proj(prior))

        fusion = (visual + text + audio + prior) / 4

        fusion, visual, text, audio, prior = (self.temporal_pe(x) for x in (fusion, visual, text, audio, prior))
        fusion = fusion + self.modality_embedding(fusion, modality_index=0)
        visual = visual + self.modality_embedding(visual, modality_index=1)
        text = text + self.modality_embedding(text, modality_index=2)
        audio = audio + self.modality_embedding(audio, modality_index=3)
        prior = prior + self.prior_type

        attn_weights_list = []
        for i in range(self.num_model_layers):
            for j in range(self.num_mst_layers):
                wsa = self.temporal_block[i * self.num_mst_layers + j].wsa_layer
                fusion, visual, text, audio, prior = (wsa(x, mask) for x in (fusion, visual, text, audio, prior))
            for j in range(self.num_cmf_layers):
                blk = self.modality_block[i * self.num_cmf_layers + j]
                context = torch.stack((visual, text, audio, prior), dim=2)
                B, T, D = fusion.shape
                q, attn_weights = blk.cma_layer(fusion.reshape(B * T, 1, D), context.reshape(B * T, 4, D))
                fusion = q.reshape(B, T, D)
            if self.get_attn_weights:
                attn_weights_list.append(attn_weights.detach())

        if mask is not None:
            fusion = fusion * mask.unsqueeze(-1).float()
        out = self.head(fusion).squeeze(-1)
        return out, attn_weights_list
