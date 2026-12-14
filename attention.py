import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from modules import *

class CrossModalFusion(nn.Module):
    ''' Visual and caption features of each frame attend to each other, then a linear layer merges them.
        Input: [visual | caption] concatenated along the feature axis; the first d_vis dims are visual. '''

    def __init__(self, d_vis, d_txt, d_model, n_head=1, d_k=64, d_v=64, dropout=0.):
        super().__init__()
        self.d_vis = d_vis
        self.proj_v = nn.Sequential(nn.Linear(d_vis, d_model), nn.LayerNorm(d_model, eps=1e-6))
        self.proj_t = nn.Sequential(nn.Linear(d_txt, d_model), nn.LayerNorm(d_model, eps=1e-6))
        self.v2t = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)   # visual queries, caption keys/values
        self.t2v = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)   # caption queries, visual keys/values
        self.fuse = nn.Linear(2 * d_model, d_model)

    def forward(self, x):
        v = self.proj_v(x[..., :self.d_vis])
        t = self.proj_t(x[..., self.d_vis:])
        v_att, _ = self.v2t(v, t, t)
        t_att, _ = self.t2v(t, v, v)
        return self.fuse(torch.cat([v_att, t_att], dim=-1))


class MultiModalFusion(nn.Module):
    ''' Any number of modalities -> one d_model vector per frame. Input: the modality blocks concatenated along the
        feature axis, block sizes in `dims`.
        flat    one linear layer on the concatenated vector (= CTVSUM with a longer input)
        concat  per-modality linear + LayerNorm, concatenated, then a linear layer
        gate    dynamic: per-modality projections p_m, per-frame weights g = softmax(W [p_1 .. p_M]), output sum_m g_m p_m
        xattn   each modality's frames attend to the frames of all other modalities (keys/values = their sequences
                joined along time), outputs concatenated, then a linear layer (2 modalities = CrossModalFusion)
        gmu     Gated Multimodal Unit (Arevalo et al. 2017): h_m = tanh(W_m x_m), per-dimension gates from the raw
                input z = W_z [x_1 .. x_M] (M x d_model), output sum_m z_m * h_m
                gmu: z_m = sigmoid (paper, each modality independent); gmu-sm: softmax over modalities per dimension '''

    def __init__(self, dims, d_model, mode='concat', n_head=1, d_k=64, d_v=64, dropout=0.):
        super().__init__()
        self.dims, self.mode = list(dims), mode
        M = len(self.dims)
        self.last_gate = None
        if mode == 'flat':
            self.fuse = nn.Linear(sum(self.dims), d_model)
            return
        if mode in ('gmu', 'gmu-sm'):
            # per-modality LayerNorm first: on the unit-norm blocks of the vta h5 the input values are ~0.01, the
            # gate logits stayed ~0 and every gate stuck at 0.5 / (1/M) (trimodal_fusion_gmu_unnormalised.log)
            self.norm = nn.ModuleList([nn.LayerNorm(d, eps=1e-6) for d in self.dims])
            self.h = nn.ModuleList([nn.Linear(d, d_model) for d in self.dims])
            self.gate = nn.Linear(sum(self.dims), M * d_model)
            self.d_model = d_model
            return
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, d_model), nn.LayerNorm(d_model, eps=1e-6))
                                   for d in self.dims])
        if mode == 'gate':
            self.gate = nn.Linear(M * d_model, M)
        elif mode == 'xattn':
            assert M >= 2
            self.attn = nn.ModuleList([MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout) for _ in range(M)])
        if mode in ('concat', 'xattn'):
            self.fuse = nn.Linear(M * d_model, d_model)

    def forward(self, x):
        if self.mode == 'flat':
            return self.fuse(x)
        if self.mode in ('gmu', 'gmu-sm'):
            xs = [ln(b) for ln, b in zip(self.norm, torch.split(x, self.dims, dim=-1))]
            h = torch.stack([torch.tanh(lin(b)) for lin, b in zip(self.h, xs)], -2)        # b x L x M x d
            z = self.gate(torch.cat(xs, -1)).view(*h.shape[:-2], len(self.dims), self.d_model)
            z = torch.sigmoid(z) if self.mode == 'gmu' else F.softmax(z, dim=-2)
            self.last_gate = z.detach().mean(-1)                                            # b x L x M
            return (z * h).sum(-2)
        p = [proj(b) for proj, b in zip(self.proj, torch.split(x, self.dims, dim=-1))]
        if self.mode == 'concat':
            return self.fuse(torch.cat(p, -1))
        if self.mode == 'gate':
            g = F.softmax(self.gate(torch.cat(p, -1)), dim=-1)                     # b x L x M
            self.last_gate = g.detach()
            return (torch.stack(p, -1) * g.unsqueeze(-2)).sum(-1)
        out = []
        for m, q in enumerate(p):
            kv = torch.cat([p[j] for j in range(len(p)) if j != m], dim=1)          # b x (M-1)L x d
            out.append(self.attn[m](q, kv, kv)[0])
        return self.fuse(torch.cat(out, -1))


class TransformerEncoder(nn.Module):
    ''' A encoder model with self attention mechanism. '''

    def __init__(
            self, d_inp=1024, n_layers=4, n_head=1, d_k=64, d_v=64,
            d_model=256, d_inner=512, dropout=0., num_patches=300, d_vis=None, modal_dims=None, fusion='concat'):

        super().__init__()
        self.n_layers = n_layers

        # d_vis set: input is [visual | caption], fused by cross-attention instead of a single linear projection
        # modal_dims set: input is several modality blocks, fused by MultiModalFusion (neighbours from the input)
        self.cross_modal = d_vis is not None
        if modal_dims is not None:
            self.proj = MultiModalFusion(modal_dims, d_model, fusion, n_head, d_k, d_v, dropout=dropout)
        elif self.cross_modal:
            self.proj = CrossModalFusion(d_vis, d_inp - d_vis, d_model, n_head, d_k, d_v, dropout=dropout)
        else:
            self.proj = nn.Linear(d_inp, d_model)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

        self.unq_est = EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
        self.score = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 1),
                nn.Sigmoid()
        )
    def embed(self, src_seq):
        return self.layer_norm(self.proj(src_seq))

    def forward(self, src_seq):
        # -- Forward
        enc_output = self.embed(src_seq)
        for i, enc_layer in enumerate(self.layer_stack):
            enc_output, _ = enc_layer(enc_output)
        scores = self.score(self.unq_est(enc_output.detach())[0])
        return enc_output, scores.squeeze(-1)

if __name__ == '__main__':
    model = TransformerEncoder()
    inp = torch.rand(1,300,1024)
    enc_output = model(inp)
    print(enc_output.shape)
