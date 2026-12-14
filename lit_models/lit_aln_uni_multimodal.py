"""CTVSUM on early-fused modalities (input = eccv16_dataset_{name}_vta.h5, see make_trimodal_h5.py).

cfg.model.modalities: subset of 'vta' (visual, text, audio), e.g. 'v', 'vt', 'vta'
cfg.model.fusion:     flat / concat / gate / xattn (attention.MultiModalFusion)
The selected blocks are cut from the input; losses and scoring are CTVSUM's own (lit_aln_uni.LitModel). Neighbours for
local dissimilarity come from the input: cosine on the selected unit-norm blocks = mean per-modality cosine.
"""
import numpy as np
import torch

from attention import TransformerEncoder
from lit_models.lit_aln_uni import LitModel

BLOCKS = {'v': (0, 1024), 't': (1024, 1792), 'a': (1792, 3840)}


class MultiModalLitModel(LitModel):
    def __init__(self, cfg, hpms):
        super().__init__(cfg, hpms)
        self.mods = cfg.model.modalities
        dims = [BLOCKS[m][1] - BLOCKS[m][0] for m in self.mods]
        self.register_buffer('idx', torch.cat([torch.arange(*BLOCKS[m]) for m in self.mods]), persistent=False)
        self.model = TransformerEncoder(d_inp=sum(dims), n_layers=hpms.n_layer, n_head=hpms.n_head,
                                        num_patches=hpms.num_frames, modal_dims=dims, fusion=cfg.model.fusion)

    def select(self, x):
        return x[..., self.idx.to(x.device)]

    def training_step(self, batch, batch_idx):
        return super().training_step(self.select(batch), batch_idx)

    def compute_scores(self, video):
        return super().compute_scores({'features': self.select(torch.Tensor(video['features'][...]))})

    @torch.no_grad()
    def score_components(self, video):
        """CTVSUM's terms in [0, 1] (untrained LD/GC on the selected input, trained LD/GC, UNQ) and, for the gate
        fusion, the mean per-frame modality weights."""
        norm = lambda x: ((x - x.min()) / (x.max() - x.min() + 1e-12)).flatten().cpu().numpy()
        feats = self.select(torch.Tensor(video['features'][...]).to(self.device)).unsqueeze(0)
        proj, unq = self(feats)
        laln_raw, lunif_raw = self.get_values(feats, feats, unq, train=False)
        laln, lunif = self.get_values(feats, proj, unq, train=False)
        out = {'laln_raw': norm(laln_raw), 'lunif_raw': norm(lunif_raw), 'laln': norm(laln), 'lunif': norm(lunif),
               'unq': norm(unq)}
        g = getattr(self.model.proj, 'last_gate', None)
        if g is not None:
            out['gate'] = g[0].cpu().numpy().astype(np.float16)                      # L x M
        return out
