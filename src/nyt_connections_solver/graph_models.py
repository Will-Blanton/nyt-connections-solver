"""Graph subset scorer used by text/spelling graph checkpoints.

Parameter names and forward computation match the graph experiment notebook.
"""

from functools import lru_cache
import math

import torch
from torch import nn

from .models import MultiheadAttentionBlock, SetDecoder, SetTransformer


class GraphAttentionBlock(MultiheadAttentionBlock):
    def __init__(self, width, heads, dropout, edge_dim, edge_bias_scale):
        super().__init__(width, width, attn_heads=heads, dropout=dropout)
        self.edge_bias_scale = float(edge_bias_scale)
        if self.edge_bias_scale < 0:
            raise ValueError("edge_bias_scale must be nonnegative")
        self.edge_projection = nn.Linear(edge_dim, heads, bias=False)
        # Start from ordinary attention and learn which relationships to use.
        nn.init.zeros_(self.edge_projection.weight)

    def attention_bias(self, edges):
        bias = self.edge_bias_scale * torch.tanh(self.edge_projection(edges))
        # (B, N, N, H) -> (B * H, N, N), as required by MultiheadAttention.
        diagonal = torch.eye(edges.shape[1], device=edges.device, dtype=torch.bool)
        bias = bias.masked_fill(diagonal[None, :, :, None], 0)
        return bias.permute(0, 3, 1, 2).reshape(-1, edges.shape[1], edges.shape[2])

    def forward(self, x, edges):
        # x: (B, N, D); edges: (B, N, N, E)
        bias = None if self.edge_bias_scale == 0 else self.attention_bias(edges).to(x.dtype)
        attended = self.attn(x, x, x, attn_mask=bias, need_weights=False)[0]
        x = self.h_norm(x + attended)
        return self.mab_norm(self.residual_proj(x) + self.ff(x))


class GraphEncoder(nn.Module):
    def __init__(self, width, depth, heads, dropout, edge_dim, edge_bias_scale):
        super().__init__()
        self.mabs = nn.ModuleList([
            GraphAttentionBlock(width, heads, dropout, edge_dim, edge_bias_scale)
            for _ in range(depth)
        ])

    def forward(self, x, edges):
        for block in self.mabs:
            x = block(x, edges)
        return x


class GraphCrossAttentionBlock(MultiheadAttentionBlock):
    def __init__(self, width, heads, dropout, edge_dim, edge_bias_scale):
        super().__init__(width, width, attn_heads=heads, dropout=dropout)
        self.edge_bias_scale = float(edge_bias_scale)
        self.edge_projection = nn.Linear(edge_dim, heads, bias=False)
        nn.init.zeros_(self.edge_projection.weight)

    def forward(self, seeds, words, word_edges):
        # seeds: (B * C, 1, D); words: (B * C, 4, D); word_edges: (B * C, 4, E)
        bias = None
        if self.edge_bias_scale != 0:
            bias = self.edge_bias_scale * torch.tanh(self.edge_projection(word_edges))
            bias = bias.permute(0, 2, 1).reshape(-1, 1, words.shape[1]).to(seeds.dtype)
        attended = self.attn(seeds, words, words, attn_mask=bias, need_weights=False)[0]
        x = self.h_norm(seeds + attended)
        return self.mab_norm(self.residual_proj(x) + self.ff(x))


class GraphSetDecoder(SetDecoder):
    def __init__(self, width, heads, dropout, edge_dim, edge_bias_scale):
        super().__init__(width, width, width, num_seeds=1, mab_attn_heads=heads, dropout=dropout)
        original = self.mab
        self.mab = GraphCrossAttentionBlock(width, heads, dropout, edge_dim, edge_bias_scale)
        self.mab.load_state_dict(original.state_dict(), strict=False)

    def forward(self, x, edges):
        # x: (B * C, 4, D); edges: (B * C, 4, 4, E)
        words = self.ff1(x)
        seeds = self.seed_vectors.unsqueeze(0).expand(x.shape[0], -1, -1)
        # Diagonal edges are zero, so divide by the three other words.
        word_edges = edges.sum(dim=1) / (edges.shape[1] - 1)  # (B * C, 4, E)
        return self.mab(seeds, words, word_edges)


class GraphSetTransformer(SetTransformer):
    """Existing LTR scorer with edge-biased global and candidate attention."""
    def __init__(self, *, edge_dim=3, edge_bias_scale=1.0, **model_config):
        super().__init__(**model_config)
        self.edge_dim = edge_dim
        original = self.full_encoder
        first = original.mabs[0]
        self.full_encoder = GraphEncoder(
            first.attn.embed_dim, len(original.mabs), first.attn.num_heads,
            first.attn.dropout, edge_dim, edge_bias_scale,
        )
        # Preserve the original initialization; scale=0 is the same model.
        self.full_encoder.load_state_dict(original.state_dict(), strict=False)
        original = self.subset_encoder
        first = original.mabs[0]
        self.subset_encoder = GraphEncoder(
            first.attn.embed_dim, len(original.mabs), first.attn.num_heads,
            first.attn.dropout, edge_dim, edge_bias_scale,
        )
        self.subset_encoder.load_state_dict(original.state_dict(), strict=False)
        original = self.subset_decoder
        self.subset_decoder = GraphSetDecoder(
            original.mab.attn.embed_dim, original.mab.attn.num_heads,
            original.mab.attn.dropout, edge_dim, edge_bias_scale,
        )
        self.subset_decoder.load_state_dict(original.state_dict(), strict=False)

    def encode_candidate_words(self, x, group_idx=None, edge_features=None, *, return_stages=False):
        B, N, _ = x.shape
        if edge_features is None or edge_features.shape != (B, N, N, self.edge_dim):
            raise ValueError("Expected edge_features with shape (B, N, N, edge_dim)")
        x = self.proj(self.input_norm(x))  # (B, N, D)
        projected = x if return_stages else None
        x = self.full_encoder(x, edge_features)  # (B, N, D)
        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        x = self.grouper(x, group_idx=idx)  # (B, C, 4, D)
        global_words = x if return_stages else None
        B, C, group_size, D = x.shape
        # Select the same four indices on both edge axes for every candidate.
        candidate_edges = edge_features[:, idx[:, :, None], idx[:, None, :], :]
        candidate_edges = candidate_edges.reshape(B * C, group_size, group_size, self.edge_dim)
        x = x.reshape(B * C, group_size, D)
        x = self.subset_encoder(x, candidate_edges)  # (B * C, 4, D)
        words = x.reshape(B, C, group_size, D)
        edges = candidate_edges.reshape(B, C, group_size, group_size, self.edge_dim)
        if return_stages:
            return words, edges, {"projected": self.grouper(projected, group_idx=idx),
                                  "global": global_words, "candidate": words}
        return words, edges

    def encode_candidates(self, x, group_idx=None, edge_features=None):
        words, edges = self.encode_candidate_words(x, group_idx, edge_features)
        B, C, group_size, D = words.shape
        x = words.reshape(B * C, group_size, D)
        candidate_edges = edges.reshape(B * C, group_size, group_size, self.edge_dim)
        x = self.subset_decoder(x, candidate_edges).squeeze(1)  # (B * C, D)
        return x.reshape(B, C, D)

    def forward(self, x, group_idx=None, edge_features=None):
        return self.scorer(self.encode_candidates(x, group_idx, edge_features))

    def diagnostic_representations(self, nodes, edges):
        """Optional per-word views used by diagnostics, independent of scoring."""
        projected = self.proj(self.input_norm(nodes[None]))
        return {"Learned input projection": projected[0],
                "Learned graph encoder": self.full_encoder(projected, edges[None])[0]}


class GatedEdgeResidual(GraphSetTransformer):
    """Frozen semantic scorer plus a candidate-local, gated edge correction.

    Six unordered pairs are encoded with a shared MLP and mean/max pooled.
    No edge message changes the pretrained semantic representations.
    """

    def __init__(self, *, edge_hidden=32, residual_edge_channels=None, **config):
        if config.get("edge_bias_scale", 0) != 0:
            raise ValueError("The residual experiment requires a text-only base")
        super().__init__(**config)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        mask = torch.ones(self.edge_dim)
        if residual_edge_channels is not None:
            if any(i < 0 or i >= self.edge_dim for i in residual_edge_channels):
                raise ValueError("Residual edge channels must be valid indices")
            mask.zero_()
            mask[list(residual_edge_channels)] = 1
        self.register_buffer("residual_edge_mask", mask, persistent=False)
        width = config.get("attn_width", 512)
        self.edge_encoder = nn.Sequential(
            nn.Linear(self.edge_dim, edge_hidden), nn.ReLU(),
            nn.Linear(edge_hidden, edge_hidden), nn.ReLU(),
        )
        self.edge_correction = nn.Linear(width + edge_hidden * 2, 1)
        self.edge_gate = nn.Linear(width + edge_hidden * 2, 1)
        nn.init.zeros_(self.edge_correction.weight)
        nn.init.zeros_(self.edge_correction.bias)

    def forward(self, x, group_idx=None, edge_features=None):
        with torch.no_grad():
            representation = self.encode_candidates(x, group_idx, edge_features)
            base_score = self.scorer(representation)
        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        pairs = torch.triu_indices(4, 4, offset=1, device=x.device)
        pair_edges = edge_features[:, idx[:, pairs[0]], idx[:, pairs[1]], :]
        encoded = self.edge_encoder(pair_edges * self.residual_edge_mask)
        pooled = torch.cat([encoded.mean(dim=2), encoded.amax(dim=2)], dim=-1)
        combined = torch.cat([representation, pooled], dim=-1)
        return base_score + self.edge_gate(combined).sigmoid() * self.edge_correction(combined)

    def train(self, mode=True):
        super().train(mode)
        for module in (self.input_norm, self.proj, self.full_encoder,
                       self.subset_encoder, self.subset_decoder, self.scorer):
            module.eval()
        return self


class CandidateGINE(nn.Module):
    """Dense GINE on candidates, without diagonal/self messages.

    h'_i = MLP((1 + eps) h_i + sum_{j != i} ReLU(h_j + W_e e_ij)).
    Each layer has its own edge projection, MLP, and trainable scalar epsilon.
    """

    def __init__(self, node_dim, edge_dim, hidden=32, layers=2, nonlinear_edges=False, dropout=0.):
        super().__init__()
        self.node_projection = nn.Linear(node_dim, hidden)
        self.edge_projections = nn.ModuleList([
            nn.Linear(edge_dim, hidden, bias=False) for _ in range(layers)
        ])
        self.updates = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                          nn.Linear(hidden, hidden), nn.ReLU()) for _ in range(layers)
        ])
        if dropout:
            self.updates = nn.ModuleList([
                nn.Sequential(update[0], update[1], nn.Dropout(dropout),
                              update[2], update[3], nn.Dropout(dropout))
                for update in self.updates
            ])
        self.eps = nn.Parameter(torch.zeros(layers))
        if nonlinear_edges:
            # Construct extra weights last to preserve all other initializations
            # relative to the linear-edge variant under a matched seed.
            self.edge_projections = nn.ModuleList([
                nn.Sequential(projection, nn.ReLU(), nn.Linear(hidden, hidden, bias=False))
                for projection in self.edge_projections
            ])

    def forward(self, words, edges, edge_mask=None):
        h = self.node_projection(words)
        diagonal = torch.eye(h.shape[-2], device=h.device, dtype=torch.bool)
        excluded = diagonal if edge_mask is None else diagonal | ~edge_mask
        for layer, (edge_projection, update) in enumerate(zip(self.edge_projections, self.updates)):
            # Axes: (..., receiving word i, sending word j, hidden).
            messages = torch.relu(h.unsqueeze(-3) + edge_projection(edges))
            messages = messages.masked_fill(excluded[..., None], 0)
            h = update((1 + self.eps[layer]) * h + messages.sum(dim=-2))
        return torch.cat([h.mean(dim=-2), h.amax(dim=-2)], dim=-1)


class GatedGINEResidual(GatedEdgeResidual):
    """A frozen semantic scorer corrected by a gated candidate-local GINE."""

    def __init__(self, *, edge_hidden=32, gine_layers=2, nonlinear_edges=False,
                 gine_input_stage="candidate", gine_dropout=0., **config):
        if gine_input_stage not in {"projected", "global", "candidate"}:
            raise ValueError("Unknown GINE input stage")
        super().__init__(edge_hidden=edge_hidden, **config)
        self.gine_input_stage = gine_input_stage
        width = config.get("attn_width", 512)
        self.edge_encoder = CandidateGINE(width, self.edge_dim, edge_hidden, gine_layers, nonlinear_edges, gine_dropout)

    def forward(self, x, group_idx=None, edge_features=None):
        with torch.no_grad():
            if self.gine_input_stage == "candidate":
                words, edges = self.encode_candidate_words(x, group_idx, edge_features)
                branch_words = words
            else:
                words, edges, stages = self.encode_candidate_words(
                    x, group_idx, edge_features, return_stages=True)
                branch_words = stages[self.gine_input_stage]
            B, C, N, D = words.shape
            representation = self.subset_decoder(
                words.reshape(B * C, N, D), edges.reshape(B * C, N, N, self.edge_dim)
            ).reshape(B, C, D)
            base_score = self.scorer(representation)
        pooled = self.edge_encoder(branch_words, edges * self.residual_edge_mask)
        combined = torch.cat([representation, pooled], dim=-1)
        return base_score + self.edge_gate(combined).sigmoid() * self.edge_correction(combined)


class StandaloneCandidateGINE(GatedGINEResidual):
    """Score each candidate with GINE, optionally exposing raw edge summaries.

    No attention scores; edge_summary_width=0 preserves the original readout.
    """

    def __init__(self, *, edge_hidden=32, gine_layers=2, train_text_projection=False,
                 train_input_norm=False, raw_text_embeddings=False,
                 projection_width=None, adapter_hidden=None, single_layer_adapter=False,
                 gine_dropout=0., readout_width=128, sparse_edge_thresholds=None,
                 edge_coherence_scale=0., candidate_edge_channels=(), edge_summary_width=0, **config):
        if isinstance(edge_summary_width, bool) or not isinstance(edge_summary_width, int) or edge_summary_width < 0:
            raise ValueError('edge_summary_width must be a nonnegative integer')
        self.edge_summary_width = edge_summary_width
        if not 0 <= edge_coherence_scale < float('inf'):
            raise ValueError("edge_coherence_scale must be finite and nonnegative")
        self.edge_coherence_scale = float(edge_coherence_scale)
        channels = tuple(candidate_edge_channels)
        if len(set(channels)) != len(channels) or any(isinstance(c, bool) or not isinstance(c, int)
                or c < 0 or c >= config['edge_dim'] for c in channels):
            raise ValueError('Candidate edge channels must be distinct valid channel indices')
        self.candidate_edge_channels = channels
        if single_layer_adapter:
            if adapter_hidden is not None:
                raise ValueError("Choose either a single-layer adapter or a bottleneck adapter")
            adapter_hidden = config["in_dim"]
        super().__init__(edge_hidden=edge_hidden, gine_layers=gine_layers,
                         gine_input_stage="projected", gine_dropout=gine_dropout, **config)
        if sparse_edge_thresholds is not None:
            thresholds = torch.as_tensor(sparse_edge_thresholds)
            if thresholds.shape != (self.edge_dim,) or not torch.isfinite(thresholds).all() or (thresholds < 0).any():
                raise ValueError("Sparse thresholds must be finite nonnegative values, one per edge channel")
        # Stored in model_config; nonpersistent buffer preserves old checkpoint layouts.
        self.register_buffer("sparse_edge_thresholds", None if sparse_edge_thresholds is None else
                             torch.tensor(sparse_edge_thresholds, dtype=torch.float32), persistent=False)
        if projection_width is not None:
            if projection_width < 1 or raw_text_embeddings:
                raise ValueError("projection_width must be positive and requires projected embeddings")
            self.proj = nn.Sequential(nn.Linear(config["in_dim"], projection_width), nn.ReLU())
            self.edge_encoder = CandidateGINE(projection_width, self.edge_dim,
                                              edge_hidden, gine_layers, dropout=gine_dropout)
        self.train_text_projection = train_text_projection
        self.train_input_norm = train_input_norm
        self.raw_text_embeddings = raw_text_embeddings
        self.adapter_hidden = adapter_hidden
        if adapter_hidden is not None:
            if adapter_hidden < 0 or projection_width is not None or raw_text_embeddings:
                raise ValueError("Adapters require a nonnegative bottleneck and unprojected embeddings")
            self.input_norm.requires_grad_(True)
            self.train_input_norm = True
            self.edge_encoder = CandidateGINE(config["in_dim"], self.edge_dim,
                                              edge_hidden, gine_layers, dropout=gine_dropout)
        if train_text_projection:
            self.proj.requires_grad_(True)
        if train_input_norm:
            self.input_norm.requires_grad_(True)
        if raw_text_embeddings:
            self.edge_encoder = CandidateGINE(config["in_dim"], self.edge_dim,
                                              edge_hidden, gine_layers, dropout=gine_dropout)
        self.edge_gate.requires_grad_(False)
        self.edge_correction.requires_grad_(False)
        self.group_readout = nn.Sequential(
            nn.Linear(edge_hidden * 2, readout_width), nn.ReLU(), nn.Linear(readout_width, 1)
        )
        if gine_dropout:
            self.group_readout = nn.Sequential(self.group_readout[0], self.group_readout[1],
                                               nn.Dropout(gine_dropout), self.group_readout[2])
        if adapter_hidden:
            # Construct last so matched seeds retain identical initial GINE/readout tensors.
            if single_layer_adapter:
                self.embedding_adapter = nn.Sequential(
                    nn.Linear(config["in_dim"], config["in_dim"]), nn.ReLU(),
                )
            else:
                self.embedding_adapter = nn.Sequential(
                    nn.Linear(config["in_dim"], adapter_hidden), nn.ReLU(),
                    nn.Linear(adapter_hidden, config["in_dim"]),
                )
                nn.init.zeros_(self.embedding_adapter[-1].weight)
                nn.init.zeros_(self.embedding_adapter[-1].bias)
        if edge_summary_width:
            # Construct last: legacy GINE/readout initialization stays unchanged.
            self.edge_summary_encoder = nn.Sequential(
                nn.Linear(self.edge_dim * 3, edge_summary_width), nn.ReLU(),
                nn.Linear(edge_summary_width, edge_summary_width), nn.ReLU())
            original = self.group_readout[0]
            expanded = nn.Linear(original.in_features + edge_summary_width, original.out_features)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :original.in_features].copy_(original.weight)
                expanded.bias.copy_(original.bias)
            self.group_readout[0] = expanded

    def forward(self, x, group_idx=None, edge_features=None, candidate_edge_features=None):
        B, N, _ = x.shape
        if edge_features is None or edge_features.shape != (B, N, N, self.edge_dim):
            raise ValueError("Expected complete pairwise edge features")
        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        edges = edge_features[:, idx[:, :, None], idx[:, None, :], :]
        words = self.encode_input_words(x)
        candidates = self.grouper(words, group_idx=idx)
        B, C, group_size, D = candidates.shape
        candidate_edges = (edges * self.residual_edge_mask).reshape(B * C, group_size, group_size, self.edge_dim)
        if self.candidate_edge_channels:
            if candidate_edge_features is None or candidate_edge_features.shape != (B, C, len(self.candidate_edge_channels)):
                raise ValueError('Expected candidate_edge_features aligned with group_idx and configured channels')
            if not torch.isfinite(candidate_edge_features).all() or (candidate_edge_features < 0).any() or (candidate_edge_features > 1).any():
                raise ValueError('Candidate edge features must be finite and in [0, 1]')
            candidate_edges = candidate_edges.clone()
            values = candidate_edge_features.reshape(B*C, 1, 1, -1)
            values = values * self.residual_edge_mask[list(self.candidate_edge_channels)]
            off_diagonal = ~torch.eye(group_size, device=x.device, dtype=torch.bool)
            candidate_edges[..., list(self.candidate_edge_channels)] = values * off_diagonal[None,:,:,None]
        elif candidate_edge_features is not None:
            raise ValueError('Configure candidate_edge_channels before supplying candidate features')
        mask = None if self.sparse_edge_thresholds is None else self.edge_connectivity(candidate_edges)
        summary = (self.edge_summary_encoder(self.summarize_candidate_edges(candidate_edges))
                   if self.edge_summary_width else None)
        candidate_edges = self.modify_candidate_edges(candidate_edges)
        pooled = self.edge_encoder(candidates.reshape(B * C, group_size, D), candidate_edges, edge_mask=mask)
        if summary is not None:
            pooled = torch.cat([pooled, summary], dim=-1)
        return self.group_readout(pooled).reshape(B, C, 1)

    @staticmethod
    def summarize_candidate_edges(edges):
        """Per-channel mean, minimum, and weakest word's mean; exclude self edges.

        Uses raw masked candidate edges, including exact shared-witness overrides.
        Symmetric inputs therefore summarize the six unordered quartet pairs.
        Channel identity is retained; no pooling across relation dimensions.
        """
        count = edges.shape[-2]
        if count < 2 or edges.shape[-3] != count:
            raise ValueError('Expected a square candidate graph with at least two words')
        diagonal = torch.eye(count, device=edges.device, dtype=torch.bool)
        off_diagonal = edges.masked_fill(diagonal[..., None], 0)
        mean = off_diagonal.sum(dim=(-3, -2)) / (count * (count - 1))
        minimum = edges.masked_fill(diagonal[..., None], float('inf')).amin(dim=(-3, -2))
        weakest = (off_diagonal.sum(dim=-2) / (count - 1)).amin(dim=-2)
        return torch.cat([mean, minimum, weakest], dim=-1)

    def modify_candidate_edges(self, edges):
        """Amplify a channel when every candidate word supports that relation.

        Coherence is the minimum over words of their mean off-diagonal incoming
        edge value. Compute once on raw candidate edges, before GINE layers;
        preserve relation identity, connectivity, and the unmodified input tensor.
        The default zero scale returns the exact legacy tensor and computation.
        """
        if not self.edge_coherence_scale:
            return edges
        count = edges.shape[-2]
        if count < 2:
            raise ValueError("Coherence requires at least two candidate words")
        diagonal = torch.eye(count, device=edges.device, dtype=torch.bool)
        off_diagonal = edges.masked_fill(diagonal[..., None], 0)
        coherence = (off_diagonal.sum(dim=-2) / (count - 1)).amin(dim=-2)
        # Signed/experimental channels must not invert or attenuate messages.
        coherence = coherence.clamp(0, 1)
        return off_diagonal * (1 + self.edge_coherence_scale * coherence[..., None, None, :])

    def edge_connectivity(self, edges):
        """Keep a pair if any channel clears its training-fitted threshold.

        Zero is absence of evidence even for zero-valued thresholds. No self
        messages or nearest-neighbor fallback; isolated words retain their own
        representation through the usual GINE self term.
        """
        if self.sparse_edge_thresholds is None:
            keep = torch.ones(edges.shape[:-1], dtype=torch.bool, device=edges.device)
        else:
            keep = ((edges > 0) & (edges >= self.sparse_edge_thresholds)).any(dim=-1)
        diagonal = torch.eye(edges.shape[-2], device=edges.device, dtype=torch.bool)
        return keep & ~diagonal

    def encode_input_words(self, x):
        """Representations actually supplied to candidate-local GINE."""
        if self.adapter_hidden is not None:
            words = self.input_norm(x)
            if self.adapter_hidden:
                words = words + self.embedding_adapter(words)
        elif self.raw_text_embeddings:
            words = torch.nn.functional.layer_norm(x, (x.shape[-1],))
        else:
            words = self.proj(self.input_norm(x))
        return words

    def diagnostic_representations(self, nodes, edges):
        # Candidate GINE vectors depend on the other three words. There is no
        # single global GINE vector per word, so do not display inherited attention.
        return {"GINE input words": self.encode_input_words(nodes[None])[0]}

    def train(self, mode=True):
        super().train(mode)
        if self.train_text_projection:
            self.proj.train(mode)
        if self.train_input_norm:
            self.input_norm.train(mode)
        return self


class EdgeBiasedAttentionBlock(nn.Module):
    """Pre-LN Graphormer-style self-attention with edge-biased logits and edge-conditioned values."""

    def __init__(self, dim: int, heads: int, edge_dim: int, *, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.edge_bias = nn.Linear(edge_dim, heads, bias=False)
        self.edge_val = nn.Linear(edge_dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        # x: (B, M, D); edges: (B, M, M, E)
        B, M, D = x.shape
        H, Dh = self.heads, self.head_dim
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, H, Dh).transpose(1, 2)  # (B, H, M, Dh)
        k = k.view(B, M, H, Dh).transpose(1, 2)
        v = v.view(B, M, H, Dh).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / (Dh ** 0.5)  # (B, H, M, M)
        diag = torch.eye(M, device=x.device, dtype=torch.bool)
        eb = self.edge_bias(edges).masked_fill(diag[None, :, :, None], 0.0)  # (B, M, M, H)
        logits = logits + eb.permute(0, 3, 1, 2)
        weights = torch.softmax(logits, dim=-1)  # (B, H, M, M)

        # Standard value aggregation + edge-conditioned value messages.
        node_msg = torch.matmul(weights, v)  # (B, H, M, Dh)
        ev = self.edge_val(edges).masked_fill(diag[None, :, :, None], 0.0)  # (B, M, M, D)
        ev = ev.view(B, M, M, H, Dh).permute(0, 3, 1, 2, 4)  # (B, H, M, M, Dh)
        edge_msg = (weights.unsqueeze(-1) * ev).sum(dim=-2)  # (B, H, M, Dh)

        out = (node_msg + edge_msg).transpose(1, 2).reshape(B, M, D)
        x = x + self.attn_drop(self.out_proj(out))
        return x + self.ffn(self.norm2(x))


class RelationalGraphTransformer(nn.Module):
    """Compact board-global + quartet-local Graph Transformer with internal-vs-external edge contrast.

    Designed for strong synthetic-to-real transfer: keeps node width compact (~0.3-0.5M params)
    and anchors both board/quartet attention and final readout on domain-invariant pairwise edges.
    """

    def __init__(
        self,
        in_dim: int,
        group_idx: torch.Tensor,
        *,
        edge_dim: int = 15,
        attn_width: int = 96,
        attn_layers: int = 2,
        subset_layers: int = 2,
        attn_heads: int = 4,
        edge_summary_width: int = 64,
        lin_width: int = 128,
        dropout: float = 0.1,
        input_dropout: float = 0.1,
        use_external_edges: bool = True,
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.attn_width = attn_width
        self.use_external_edges = use_external_edges
        self.input_norm = nn.LayerNorm(in_dim)
        self.input_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, attn_width),
            nn.GELU(),
            nn.LayerNorm(attn_width),
        )
        self.full_encoder = nn.ModuleList([
            EdgeBiasedAttentionBlock(attn_width, attn_heads, edge_dim, dropout=dropout)
            for _ in range(attn_layers)
        ])
        from .models import Grouper
        self.grouper = Grouper(group_idx)
        self.subset_encoder = nn.ModuleList([
            EdgeBiasedAttentionBlock(attn_width, attn_heads, edge_dim, dropout=dropout)
            for _ in range(subset_layers)
        ])
        # Internal (mean, min, weakest_word) = 3 * E; optional external (max, mean, margin) = +3 * E
        summary_in = edge_dim * (6 if use_external_edges else 3)
        self.edge_summary_encoder = nn.Sequential(
            nn.LayerNorm(summary_in),
            nn.Linear(summary_in, edge_summary_width),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(edge_summary_width, edge_summary_width),
            nn.GELU(),
        )
        readout_in = attn_width * 2 + edge_summary_width
        self.readout_norm = nn.LayerNorm(readout_in)
        self.scorer = nn.Sequential(
            nn.Linear(readout_in, lin_width),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(lin_width, 1),
        )

    @staticmethod
    def _internal_external_summary(
        edge_features: torch.Tensor, idx: torch.Tensor, *, include_external: bool = True
    ) -> torch.Tensor:
        """Compute permutation-invariant internal cohesion (and optional external leakage) per channel."""
        # edge_features: (B, N, N, E); idx: (C, 4)
        B, N, _, E = edge_features.shape
        C, G = idx.shape
        internal = edge_features[:, idx[:, :, None], idx[:, None, :], :]  # (B, C, 4, 4, E)
        diag = torch.eye(G, device=edge_features.device, dtype=torch.bool)
        off_zero = internal.masked_fill(diag[None, None, :, :, None], 0.0)
        off_inf = internal.masked_fill(diag[None, None, :, :, None], float("inf"))

        int_mean = off_zero.sum(dim=(-3, -2)) / (G * (G - 1))            # (B, C, E)
        int_min = off_inf.amin(dim=(-3, -2))                             # (B, C, E)
        int_weakest = (off_zero.sum(dim=-2) / (G - 1)).amin(dim=-2)      # (B, C, E)
        if not include_external:
            return torch.cat([int_mean, int_min, int_weakest], dim=-1)

        # Mask of nodes inside each quartet: (C, N)
        in_quartet = torch.zeros(C, N, device=edge_features.device, dtype=torch.bool)
        in_quartet.scatter_(1, idx, True)
        # Rows of edge_features for the 4 words in each quartet: (B, C, 4, N, E)
        rows = edge_features[:, idx, :, :]
        ext_mask = ~in_quartet[None, :, None, :, None]                   # (1, C, 1, N, 1)
        ext_count = max(1, N - G)
        ext_mean = rows.masked_fill(~ext_mask, 0.0).sum(dim=(-3, -2)) / (G * ext_count)
        ext_max = rows.masked_fill(~ext_mask, -float("inf")).amax(dim=(-3, -2))
        margin = int_mean - ext_max
        return torch.cat([int_mean, int_min, int_weakest, ext_max, ext_mean, margin], dim=-1)

    def forward(self, x: torch.Tensor, group_idx: torch.Tensor | None = None, edge_features: torch.Tensor | None = None):
        B, N, _ = x.shape
        if edge_features is None or edge_features.shape != (B, N, N, self.edge_dim):
            raise ValueError("Expected complete pairwise edge_features (B, N, N, edge_dim)")
        board = self.proj(self.input_drop(self.input_norm(x)))
        for block in self.full_encoder:
            board = block(board, edge_features)

        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        quartets = self.grouper(board, group_idx=idx)  # (B, C, 4, D)
        q_edges = edge_features[:, idx[:, :, None], idx[:, None, :], :]  # (B, C, 4, 4, E)

        B, C, G, D = quartets.shape
        h = quartets.reshape(B * C, G, D)
        qe = q_edges.reshape(B * C, G, G, self.edge_dim)
        for block in self.subset_encoder:
            h = block(h, qe)
        h = h.reshape(B, C, G, D)

        rel_summary = self.edge_summary_encoder(
            self._internal_external_summary(edge_features, idx, include_external=self.use_external_edges)
        )
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2), rel_summary], dim=-1)
        return self.scorer(self.readout_norm(pooled))  # (B, C, 1)


class BoardGINE(nn.Module):
    """Board-global + candidate-local additive GINE with internal-vs-external edge contrast.

    Preserves StandaloneCandidateGINE's transfer-friendly additive ReLU(h_j + W_e e_ij)
    inductive bias (no bilinear Q*K^T attention) while adding:
      1. Mean-normalized board-level GINE message passing across all N remaining words
         (scale-invariant across 8/12/16-word states).
      2. Domain-invariant internal-vs-external pairwise edge summary (3-of-4 trap +
         5-for-4 bridge margin detector).
    """

    def __init__(
        self,
        in_dim: int,
        group_idx: torch.Tensor,
        *,
        edge_dim: int = 15,
        projection_width: int = 256,
        edge_hidden: int = 64,
        board_layers: int = 1,
        gine_layers: int = 3,
        edge_summary_width: int = 64,
        readout_width: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.board_layers = board_layers
        self.input_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(nn.Linear(in_dim, projection_width), nn.ReLU())

        # Mean-normalized board-level additive GINE layers (operates on all N board words).
        self.board_node_proj = nn.Linear(projection_width, edge_hidden) if board_layers > 0 else None
        self.board_edge_projs = nn.ModuleList([
            nn.Linear(edge_dim, edge_hidden, bias=False) for _ in range(board_layers)
        ])
        self.board_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(edge_hidden, edge_hidden), nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(edge_hidden, edge_hidden), nn.ReLU(),
            )
            for _ in range(board_layers)
        ])
        self.board_eps = nn.Parameter(torch.zeros(board_layers)) if board_layers > 0 else None
        self.board_to_proj = nn.Linear(edge_hidden, projection_width) if board_layers > 0 else None
        if self.board_to_proj is not None:
            # Start near StandaloneCandidateGINE and smoothly turn on board context.
            nn.init.zeros_(self.board_to_proj.weight)
            nn.init.zeros_(self.board_to_proj.bias)

        from .models import Grouper
        self.grouper = Grouper(group_idx)
        self.edge_encoder = CandidateGINE(
            projection_width, edge_dim, hidden=edge_hidden, layers=gine_layers, dropout=dropout
        )
        self.edge_summary_encoder = (
            nn.Sequential(
                nn.Linear(edge_dim * 6, edge_summary_width), nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(edge_summary_width, edge_summary_width), nn.ReLU(),
            )
            if edge_summary_width > 0
            else None
        )
        readout_in = edge_hidden * 2 + (edge_summary_width if edge_summary_width > 0 else 0)
        self.group_readout = nn.Sequential(
            nn.Linear(readout_in, readout_width),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(readout_width, 1),
        )

    def forward(self, x: torch.Tensor, group_idx: torch.Tensor | None = None, edge_features: torch.Tensor | None = None):
        B, N, _ = x.shape
        if edge_features is None or edge_features.shape != (B, N, N, self.edge_dim):
            raise ValueError("Expected complete pairwise edge_features (B, N, N, edge_dim)")
        words = self.proj(self.input_norm(x))  # (B, N, D_proj)
        if self.board_layers > 0:
            hb = self.board_node_proj(words)  # (B, N, H)
            diag = torch.eye(N, device=x.device, dtype=torch.bool)
            denom = max(1, N - 1)
            for layer, (ep, upd) in enumerate(zip(self.board_edge_projs, self.board_updates)):
                msgs = torch.relu(hb.unsqueeze(-3) + ep(edge_features))
                msgs = msgs.masked_fill(diag[None, :, :, None], 0.0)
                hb = upd((1.0 + self.board_eps[layer]) * hb + msgs.sum(dim=-2) / denom)
            words = words + self.board_to_proj(hb)

        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        candidates = self.grouper(words, group_idx=idx)  # (B, C, 4, D_proj)
        q_edges = edge_features[:, idx[:, :, None], idx[:, None, :], :]  # (B, C, 4, 4, E)
        B, C, G, D = candidates.shape
        pooled = self.edge_encoder(
            candidates.reshape(B * C, G, D),
            q_edges.reshape(B * C, G, G, self.edge_dim),
        ).reshape(B, C, -1)

        if self.edge_summary_encoder is not None:
            summary = self.edge_summary_encoder(
                RelationalGraphTransformer._internal_external_summary(
                    edge_features, idx, include_external=True
                )
            )
            pooled = torch.cat([pooled, summary], dim=-1)
        return self.group_readout(pooled)  # (B, C, 1)


@lru_cache(maxsize=8)
def _build_disjoint_topology(n_words: int, idx_flat: tuple[int, ...]):
    """Precompute exact disjoint-complement, 1-word-swap, and word-incidence index tables."""
    idx = torch.tensor(idx_flat, dtype=torch.long).view(-1, 4)
    c_count = idx.shape[0]
    if n_words < 8 or c_count != math.comb(n_words, 4):
        return None
    masks = (1 << idx).sum(dim=-1)  # (C,)
    bits = torch.arange(n_words, dtype=torch.long)
    has_word = ((masks[:, None] >> bits[None, :]) & 1).bool()  # (C, N)
    overlap = has_word.to(torch.int16) @ has_word.to(torch.int16).T  # (C, C)

    comp_words = (~has_word).nonzero(as_tuple=False)[:, 1].view(c_count, n_words - 4)
    swap3_idx = (overlap == 3).nonzero(as_tuple=False)[:, 1].view(c_count, 4 * (n_words - 4))
    word_incident_idx = has_word.T.nonzero(as_tuple=False)[:, 1].view(n_words, math.comb(n_words - 1, 3))

    inc_for_comp = word_incident_idx[comp_words]  # (C, N-4, comb(N-1, 3))
    is_disj = (overlap == 0).unsqueeze(1).expand(-1, n_words - 4, -1).gather(2, inc_for_comp)
    word_cover_idx = inc_for_comp[is_disj].view(c_count, n_words - 4, math.comb(n_words - 5, 3))
    return word_cover_idx, swap3_idx, word_incident_idx


class DisjointComplementGINE(nn.Module):
    """Candidate-local GINE plus combinatorial (4 + remaining N-4) complement & swap3 head.

    Scores every quartet Q locally via StandaloneCandidateGINE, then evaluates:
      1. Disjoint-complement viability & orphan detection across all words w in V \\ Q
         using only scalar quartet scores (preventing synthetic board-topic leakage).
      2. One-word-swap (3-of-4) rival comparison on local, complement, and joint partition scores,
         plus per-word rival poaching deficits.
      3. Optional 4-vs-(N-4) domain-invariant internal/external edge-cut margin summary.
    """

    COMPLEMENT_FEATURE_DIM = 18

    def __init__(
        self,
        *,
        group_idx: torch.Tensor,
        comp_hidden: int = 64,
        edge_cut_width: int = 32,
        use_edge_cut: bool = True,
        comp_dropout: float = 0.05,
        cover_chunk_size: int = 260,
        **base_config,
    ):
        super().__init__()
        self.base = StandaloneCandidateGINE(group_idx=group_idx, **base_config)
        self.edge_dim = self.base.edge_dim
        self.candidate_edge_channels = self.base.candidate_edge_channels
        self.use_edge_cut = bool(use_edge_cut and edge_cut_width > 0)
        self.edge_cut_width = int(edge_cut_width) if self.use_edge_cut else 0
        self.cover_chunk_size = int(cover_chunk_size)
        self._device_topo_cache = {}

        self.comp_norm = nn.LayerNorm(self.COMPLEMENT_FEATURE_DIM)
        if self.use_edge_cut:
            cut_in = self.edge_dim * 6
            self.edge_cut_encoder = nn.Sequential(
                nn.LayerNorm(cut_in),
                nn.Linear(cut_in, self.edge_cut_width),
                nn.GELU(),
                nn.Dropout(comp_dropout) if comp_dropout > 0 else nn.Identity(),
                nn.Linear(self.edge_cut_width, self.edge_cut_width),
                nn.GELU(),
            )
        else:
            self.edge_cut_encoder = None

        head_in = self.COMPLEMENT_FEATURE_DIM + self.edge_cut_width
        out_linear = nn.Linear(comp_hidden, 1)
        nn.init.zeros_(out_linear.weight)
        nn.init.zeros_(out_linear.bias)
        self.complement_head = nn.Sequential(
            nn.Linear(head_in, comp_hidden),
            nn.GELU(),
            nn.Dropout(comp_dropout) if comp_dropout > 0 else nn.Identity(),
            nn.Linear(comp_hidden, comp_hidden),
            nn.GELU(),
            out_linear,
        )

    def _get_topology(self, n_words: int, idx: torch.Tensor):
        idx_flat = tuple(idx.detach().cpu().reshape(-1).tolist())
        key = (n_words, idx_flat, idx.device)
        cached = self._device_topo_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            cpu_topo = _build_disjoint_topology(n_words, idx_flat)
            if cpu_topo is None:
                return None
            dev_topo = tuple(tensor.to(idx.device).clone() for tensor in cpu_topo)
        self._device_topo_cache[key] = dev_topo
        return dev_topo

    def _complement_features(self, s0: torch.Tensor, n_words: int, idx: torch.Tensor) -> torch.Tensor:
        B, C = s0.shape
        topo = self._get_topology(n_words, idx)
        if topo is None:
            return s0.new_zeros(B, C, self.COMPLEMENT_FEATURE_DIM)
        word_cover_idx, swap3_idx, word_incident_idx = topo

        mean = s0.mean(dim=-1, keepdim=True)
        std = s0.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
        z0 = (s0 - mean) / std
        m_groups = n_words / 4.0
        log_m = math.log(m_groups)
        log_p0 = torch.log_softmax(s0, dim=-1)
        u0 = log_p0 + log_m

        k_cover = word_cover_idx.shape[-1]
        log_k_cover = math.log(k_cover)
        b_hard_chunks, b_soft_chunks, m_prob_chunks = [], [], []
        for start in range(0, C, self.cover_chunk_size):
            wc = word_cover_idx[start:start + self.cover_chunk_size]  # (c_chunk, N-4, K_cover)
            z_cov = z0[:, wc]
            lp_cov = log_p0[:, wc]
            b_hard_chunks.append(z_cov.amax(dim=-1))
            b_soft_chunks.append(0.5 * (torch.logsumexp(z_cov / 0.5, dim=-1) - log_k_cover))
            m_prob_chunks.append(torch.logsumexp(lp_cov, dim=-1) + log_m)
        b_hard = torch.cat(b_hard_chunks, dim=1)  # (B, C, N-4)
        b_soft = torch.cat(b_soft_chunks, dim=1)
        m_prob = torch.cat(m_prob_chunks, dim=1)

        b_sorted, _ = torch.sort(b_hard, dim=-1)
        orphan_min = b_sorted[..., 0]
        orphan_4th = b_sorted[..., min(3, b_sorted.shape[-1] - 1)]
        comp_mean = b_hard.mean(dim=-1)
        comp_max = b_sorted[..., -1]
        orphan_soft = b_soft.amin(dim=-1)
        comp_soft = b_soft.mean(dim=-1)
        orphan_prob = m_prob.amin(dim=-1)
        comp_prob = m_prob.mean(dim=-1)

        pi0 = z0 + (m_groups - 1.0) * comp_mean
        k_swap = swap3_idx.shape[-1]
        z_sw = z0[:, swap3_idx]
        loc_vs_sw_max = z0 - z_sw.amax(dim=-1)
        loc_vs_sw_lse = z0 - 0.5 * (torch.logsumexp(z_sw / 0.5, dim=-1) - math.log(k_swap))
        comp_vs_sw_max = comp_mean - comp_mean[:, swap3_idx].amax(dim=-1)
        orph_vs_sw_max = orphan_min - orphan_min[:, swap3_idx].amax(dim=-1)
        part_vs_sw_max = pi0 - pi0[:, swap3_idx].amax(dim=-1)

        word_best = z0[:, word_incident_idx].amax(dim=-1)  # (B, N)
        poach = word_best[:, idx] - z0.unsqueeze(-1)       # (B, C, 4)
        poach_max = poach.amax(dim=-1)
        poach_mean = poach.mean(dim=-1)
        state_ind = torch.full_like(z0, (m_groups - 2.0) / 2.0)

        return torch.stack([
            orphan_min, orphan_4th, comp_mean, comp_max,
            orphan_soft, comp_soft, orphan_prob, comp_prob,
            loc_vs_sw_max, loc_vs_sw_lse, comp_vs_sw_max, orph_vs_sw_max, part_vs_sw_max,
            poach_max, poach_mean, z0, u0, state_ind,
        ], dim=-1)

    def _edge_cut_summary(
        self,
        edge_features: torch.Tensor,
        idx: torch.Tensor,
        candidate_edge_features: torch.Tensor | None,
    ) -> torch.Tensor:
        B, N, _, E = edge_features.shape
        C, G = idx.shape
        mask = self.base.residual_edge_mask
        internal = edge_features[:, idx[:, :, None], idx[:, None, :], :] * mask  # (B, C, 4, 4, E)
        if self.candidate_edge_channels:
            if candidate_edge_features is None or candidate_edge_features.shape != (B, C, len(self.candidate_edge_channels)):
                raise ValueError('Expected candidate_edge_features aligned with group_idx and configured channels')
            internal = internal.clone()
            ch_list = list(self.candidate_edge_channels)
            values = candidate_edge_features.reshape(B, C, 1, 1, -1) * mask[ch_list]
            off_diag = ~torch.eye(G, device=edge_features.device, dtype=torch.bool)
            internal[..., ch_list] = values * off_diag[None, None, :, :, None]

        int_summary = StandaloneCandidateGINE.summarize_candidate_edges(internal)  # (B, C, 3 * E)
        int_mean = int_summary[..., :self.edge_dim]
        if N <= G:
            ext_max = torch.zeros_like(int_mean)
            ext_mean = torch.zeros_like(int_mean)
        else:
            in_quartet = torch.zeros(C, N, device=edge_features.device, dtype=torch.bool)
            in_quartet.scatter_(1, idx, True)
            rows = edge_features[:, idx, :, :] * mask  # (B, C, 4, N, E)
            ext_mask = ~in_quartet[None, :, None, :, None]
            ext_mean = rows.masked_fill(~ext_mask, 0.0).sum(dim=(-3, -2)) / (G * (N - G))
            ext_max = rows.masked_fill(~ext_mask, -float('inf')).amax(dim=(-3, -2))
        return torch.cat([int_summary, ext_max, ext_mean, int_mean - ext_max], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        group_idx: torch.Tensor | None = None,
        edge_features: torch.Tensor | None = None,
        candidate_edge_features: torch.Tensor | None = None,
    ):
        idx = self.base.grouper.idx if group_idx is None else group_idx.to(x.device)
        base_out = self.base(
            x,
            group_idx=idx,
            edge_features=edge_features,
            candidate_edge_features=candidate_edge_features,
        )  # (B, C, 1)
        s0 = base_out.squeeze(-1)  # (B, C)
        comp_feats = self.comp_norm(self._complement_features(s0, x.shape[1], idx))
        if self.use_edge_cut:
            cut_feats = self.edge_cut_encoder(
                self._edge_cut_summary(edge_features, idx, candidate_edge_features)
            )
            head_in = torch.cat([comp_feats, cut_feats], dim=-1)
        else:
            head_in = comp_feats
        return base_out + self.complement_head(head_in)


class QuotientGridCandidateGINE(nn.Module):
    """Full-width StandaloneCandidateGINE + 360-param transpose-symmetric 7x7 quotient adapter.

    Accepts edge tensors structured as `[prefix_edge_dim | flattened_7x7_cosine_grid (49)]`.
    The 360-parameter adapter sees only the word-identity-free 7x7 spatial cosine grid
    plus fixed `(position, shift)` coordinate channels, enforces exact undirected pair
    symmetry `0.5 * (phi(G) + phi(G^T))`, and masks self-edges to zero.
    """

    def __init__(
        self,
        *,
        group_idx: torch.Tensor,
        prefix_edge_dim: int = 8,
        out_quotient_dim: int = 8,
        candidate_edge_channels: tuple[int, ...] = (5,),
        **base_config,
    ):
        super().__init__()
        self.prefix_edge_dim = int(prefix_edge_dim)
        self.out_quotient_dim = int(out_quotient_dim)
        self.edge_dim = self.prefix_edge_dim + self.out_quotient_dim
        self.candidate_edge_channels = tuple(int(c) for c in candidate_edge_channels)

        idx = torch.arange(7, dtype=torch.float32)
        rr, cc = torch.meshgrid(idx, idx, indexing="ij")
        coord_pos = (rr + cc) / 12.0
        coord_shift = (cc - rr) / 6.0
        self.register_buffer("coords", torch.stack([coord_pos, coord_shift], dim=0), persistent=False)

        self.q_conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.q_linear = nn.Linear(16, self.out_quotient_dim)
        self.adapter_param_count = sum(p.numel() for p in self.q_conv.parameters()) + sum(
            p.numel() for p in self.q_linear.parameters()
        )

        cfg = dict(
            in_dim=2560,
            edge_hidden=64,
            gine_layers=3,
            readout_width=64,
            projection_width=256,
            gine_dropout=0.0,
            train_text_projection=True,
            train_input_norm=True,
            edge_bias_scale=0.0,
            lin_layers=2,
            lin_width=512,
            attn_layers=1,
            attn_width=256,
            attn_heads=8,
            dropout=0.0,
        )
        cfg.update(base_config)
        cfg["edge_dim"] = self.edge_dim
        cfg["candidate_edge_channels"] = self.candidate_edge_channels
        self.base = StandaloneCandidateGINE(group_idx=group_idx, **cfg)

    def _phi(self, g_grid: torch.Tensor) -> torch.Tensor:
        coords = self.coords.to(g_grid.dtype).unsqueeze(0).expand(g_grid.shape[0], -1, -1, -1)
        inp = torch.cat([g_grid, coords], dim=1)
        h = torch.nn.functional.gelu(self.q_conv(inp))
        h_mean = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        return self.q_linear(torch.cat([h_mean, h_max], dim=-1))

    def compute_quotient_edges(self, grid49: torch.Tensor) -> torch.Tensor:
        b, n, _, _ = grid49.shape
        g = grid49.reshape(b * n * n, 1, 7, 7)
        gt = g.transpose(-1, -2).contiguous()
        e_q = torch.sigmoid(0.5 * (self._phi(g) + self._phi(gt))).reshape(b, n, n, self.out_quotient_dim)
        diag = torch.eye(n, device=grid49.device, dtype=torch.bool)[None, :, :, None]
        return e_q.masked_fill(diag, 0.0)

    def forward(
        self,
        x: torch.Tensor,
        group_idx: torch.Tensor | None = None,
        edge_features: torch.Tensor | None = None,
        candidate_edge_features: torch.Tensor | None = None,
    ):
        prefix = edge_features[..., : self.prefix_edge_dim]
        grid49 = edge_features[..., self.prefix_edge_dim :]
        if grid49.shape[-1] != 49:
            raise ValueError(f"Expected 49 flattened 7x7 grid channels after prefix_edge_dim={self.prefix_edge_dim}, got {grid49.shape[-1]}")
        e_q = self.compute_quotient_edges(grid49).to(prefix.dtype)
        full_edges = torch.cat([prefix, e_q], dim=-1)
        return self.base(
            x,
            group_idx=group_idx,
            edge_features=full_edges,
            candidate_edge_features=candidate_edge_features,
        )
