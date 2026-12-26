"""Shared model architectures used by the notebook and search harness."""

from typing import Sequence

import torch
import torch.nn as nn


ATTENTION_DROPOUT = 0.3
SCORER_DROPOUT = 0.3
DEFAULT_MLP_DROPOUT = 0.1
DEFAULT_MLP_HIDDEN_DIMS = (256, 128)
SCORER_OUTPUT_DIM = 1

DEFAULT_ATTENTION_HEADS = 8
DEFAULT_ATTENTION_LAYERS = 1
BASE_PROJECTION_DIM = 256
DEFAULT_BASE_SCORER_LAYERS = (512, 256, 256)

DEFAULT_SET_LIN_LAYERS = 3
DEFAULT_SET_LIN_WIDTH = 1024
DEFAULT_SET_ATTN_WIDTH = 512
DEFAULT_SET_ATTN_HEADS = 4
GROUP_SUMMARY_SEEDS = 1
SEED_INTERACTION_LAYERS = 1


class MultiheadAttentionBlock(torch.nn.Module):
    def __init__(
            self,
            in_dim,
            out_dim,
            attn_heads=DEFAULT_ATTENTION_HEADS,
            dropout=ATTENTION_DROPOUT,
        ):
        super().__init__()

        # following the notation from the set transformer paper
        self.attn = torch.nn.MultiheadAttention(
            in_dim, num_heads=attn_heads, batch_first=True, dropout=dropout
        )
        self.h_norm = torch.nn.LayerNorm(in_dim)
        self.ff = torch.nn.Sequential(
            torch.nn.Linear(in_dim, out_dim),
            torch.nn.ReLU()
        )
        self.residual_proj = (
            torch.nn.Identity() if in_dim == out_dim else torch.nn.Linear(in_dim, out_dim, bias=False)
        )
        self.mab_norm = torch.nn.LayerNorm(out_dim)

    def forward(self, x, y):
        # H: self-attention with residual
        x = self.h_norm(x + self.attn(x, y, y)[0])

        # MAB. Project the residual whenever this block changes width.
        return self.mab_norm(self.residual_proj(x) + self.ff(x))


class SetEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dims: Sequence[int],
        num_mabs: int,
        attn_heads: Sequence[int],
        dropout: float = ATTENTION_DROPOUT,
    ):
        super().__init__()
        assert num_mabs == len(out_dims) == len(attn_heads), "num_mabs, out_dims, attn_heads must match in length"

        mabs = []
        cur_in = in_dim
        for i in range(num_mabs):
            mabs.append(MultiheadAttentionBlock(
                in_dim=cur_in,
                out_dim=out_dims[i],
                attn_heads=attn_heads[i],
                dropout=dropout,
            ))
            cur_in = out_dims[i]
        self.mabs = nn.ModuleList(mabs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for mab in self.mabs:
            x = mab(x, x)
        return x


class SetDecoder(nn.Module):
    def __init__(
            self,
            in_dim,
            h1,
            out_dim,
            num_seeds,
            h2 = None,
            mab_attn_heads=DEFAULT_ATTENTION_HEADS,
            sab_attn_heads=DEFAULT_ATTENTION_HEADS,
            dropout: float = ATTENTION_DROPOUT,
        ):
        """
            Args:
                k: number of seed vectors
        """
        super().__init__()

        self.num_seeds = num_seeds

        # TODO: use Xavier intiializations?
        self.seed_vectors = nn.Parameter(torch.randn(num_seeds, h1))

        self.ff1 = torch.nn.Sequential(
            torch.nn.Linear(in_dim, h1),
            torch.nn.ReLU()
        )

        self.mab = MultiheadAttentionBlock(
                in_dim=h1,
                out_dim=h2 if num_seeds > 1 else out_dim,
                attn_heads=mab_attn_heads,
                dropout=dropout,
        )

        # only need to use the set encoder when more than 1 vector is produced (model interactions between)
        if num_seeds > 1:
            self.sab = SetEncoder(
                in_dim=h2,
                out_dims=[h2] * SEED_INTERACTION_LAYERS,
                num_mabs=SEED_INTERACTION_LAYERS,
                attn_heads=[sab_attn_heads] * SEED_INTERACTION_LAYERS,
                dropout=dropout,
            )

            self.ff2 = torch.nn.Sequential(
                torch.nn.Linear(h2, out_dim),
                torch.nn.ReLU()
            )

    def forward(self, x):

        x = self.ff1(x)
        seeds = self.seed_vectors.unsqueeze(0).expand(x.shape[0], -1, -1)
        x = self.mab(seeds, x)

        if self.num_seeds > 1:
            x = self.sab(x)
            x = self.ff2(x)

        return x


class MLPScorer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = DEFAULT_MLP_HIDDEN_DIMS,
        dropout: float = DEFAULT_MLP_DROPOUT,
    ):
        """
        Generic configurable MLP scorer.

        Args:
            input_dim:  size of input feature vector (e.g., 4*D)
            hidden_dims: list/tuple of hidden layer sizes
            output_dim: size of output (1 for scalar score)
            dropout: dropout probability between hidden layers
        """
        super().__init__()
        layers = []
        prev_dim = in_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, SCORER_OUTPUT_DIM))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, input_dim)
        return self.mlp(x)


class SemanticWordNetMixer(nn.Module):
    """Project semantic and WordNet vectors separately, then learn a gated mix."""

    def __init__(self, semantic_dim: int, wordnet_dim: int, out_dim: int):
        super().__init__()
        self.semantic_dim = semantic_dim
        self.wordnet_dim = wordnet_dim
        self.semantic_proj = nn.Linear(semantic_dim, out_dim)
        self.wordnet_proj = nn.Linear(wordnet_dim, out_dim)
        self.gate = nn.Linear(out_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        semantic, wordnet = torch.split(
            x, [self.semantic_dim, self.wordnet_dim], dim=-1
        )
        semantic = torch.relu(self.semantic_proj(semantic))
        wordnet = torch.relu(self.wordnet_proj(wordnet))
        gate = torch.sigmoid(self.gate(torch.cat([semantic, wordnet], dim=-1)))
        return self.norm(semantic + gate * wordnet)


class Grouper(nn.Module):
    def __init__(self, group_idx: torch.Tensor):
        super().__init__()
        # Ensure long dtype and register as a buffer so .to(device)/.cuda() moves it
        self.num_groups, self.group_size = group_idx.shape
        self.register_buffer("idx", group_idx.to(dtype=torch.long), persistent=False)

    def forward(self, x, group_idx=None):  #
        """
        Group items in x into all combinations of 4 items
        """
        B, _, D = x.shape
        idx = self.idx if group_idx is None else group_idx.to(device=x.device, dtype=torch.long)
        num_groups, group_size = idx.shape
        idx_flat = idx.reshape(-1)
        out = torch.index_select(x, dim=1, index=idx_flat)
        return out.view(B, num_groups, group_size, D)


# start with a simple model and build our way up
class Baseline(nn.Module):
    def __init__(self, in_dim, group_idx, layers: Sequence[int] = DEFAULT_BASE_SCORER_LAYERS,
                 semantic_dim=None, wordnet_dim=None):
        super().__init__()

        self.proj = self._make_input_projection(
            in_dim, BASE_PROJECTION_DIM, semantic_dim, wordnet_dim
        )

        self.grouper = Grouper(group_idx)
        self.scorer = MLPScorer(
            BASE_PROJECTION_DIM * self.grouper.group_size,
            hidden_dims=layers,
            dropout=SCORER_DROPOUT,
        )

    @staticmethod
    def _make_input_projection(in_dim, out_dim, semantic_dim, wordnet_dim):
        if semantic_dim is None and wordnet_dim is None:
            return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU())
        if semantic_dim is None or wordnet_dim is None or semantic_dim + wordnet_dim != in_dim:
            raise ValueError("semantic_dim + wordnet_dim must equal in_dim")
        return SemanticWordNetMixer(semantic_dim, wordnet_dim, out_dim)

    def forward(self, x, group_idx=None):

        x = self.proj(x)
        x = self.grouper(x, group_idx=group_idx) # (B, num_groups, 4, D)

        # concatenate for scoring
        x = x.flatten(2, 3) # (B, 1820, D * 4)

        return self.scorer(x)  # (B, num_groups, 1)


# start with a simple model and build our way up
class AttentionModel(nn.Module):
    def __init__(
        self,
        in_dim,
        group_idx,
        layers: Sequence[int] = DEFAULT_BASE_SCORER_LAYERS,
        attn_layers=DEFAULT_ATTENTION_LAYERS,
        semantic_dim=None,
        wordnet_dim=None,
    ):
        super().__init__()

        self.proj = Baseline._make_input_projection(
            in_dim, BASE_PROJECTION_DIM, semantic_dim, wordnet_dim
        )

        self.grouper = Grouper(group_idx)
        self.encoder = SetEncoder(
            BASE_PROJECTION_DIM,
            [BASE_PROJECTION_DIM] * attn_layers,
            attn_layers,
            [DEFAULT_ATTENTION_HEADS] * attn_layers
        )
        self.scorer = MLPScorer(
            BASE_PROJECTION_DIM * self.grouper.group_size,
            hidden_dims=layers,
            dropout=SCORER_DROPOUT,
        )

    def forward(self, x, group_idx=None):

        x = self.proj(x)
        x = self.encoder(x)
        x = self.grouper(x, group_idx=group_idx) # (B, num_groups, 4, D)

        # concatenate for scoring
        x = x.flatten(2, 3) # (B, 1820, D * 4)

        return self.scorer(x)  # (B, num_groups, 1)


class SetTransformer(torch.nn.Module):
    def __init__(
            self,
            in_dim,
            group_idx,
            lin_layers=DEFAULT_SET_LIN_LAYERS,
            lin_width=DEFAULT_SET_LIN_WIDTH,
            attn_layers=DEFAULT_ATTENTION_LAYERS,
            attn_width=DEFAULT_SET_ATTN_WIDTH,
            attn_heads=DEFAULT_SET_ATTN_HEADS,
            dropout=SCORER_DROPOUT,
            semantic_dim=None,
            wordnet_dim=None,
        ):
        super().__init__()

        if semantic_dim is None and wordnet_dim is None:
            self.input_norm = nn.LayerNorm(in_dim)
            self.proj = nn.Sequential(nn.Linear(in_dim, attn_width), nn.ReLU())
        else:
            if semantic_dim is None or wordnet_dim is None or semantic_dim + wordnet_dim != in_dim:
                raise ValueError("semantic_dim + wordnet_dim must equal in_dim")
            self.input_norm = nn.Identity()
            self.proj = SemanticWordNetMixer(semantic_dim, wordnet_dim, attn_width)

        self.full_encoder = SetEncoder(
            attn_width,
            [attn_width] * attn_layers,
            attn_layers,
            [attn_heads] * attn_layers,
            dropout=dropout,
        )

        self.grouper = Grouper(group_idx)

        self.subset_encoder = SetEncoder(
            in_dim=attn_width,
            out_dims=[attn_width] * attn_layers,
            num_mabs=attn_layers,
            attn_heads=[attn_heads] * attn_layers,
            dropout=dropout,
        )

        # decode each subset to a single "group vector" to summarize group coherence
        self.subset_decoder = SetDecoder(
            in_dim=attn_width,
            h1=attn_width,
            out_dim=attn_width,
            num_seeds=GROUP_SUMMARY_SEEDS,
            mab_attn_heads=attn_heads,
            dropout=dropout,
        )

        self.scorer = MLPScorer(
            attn_width, hidden_dims=[lin_width] * lin_layers, dropout=dropout
        )

    def forward(self, x, group_idx=None):
        x = self.input_norm(x)
        x = self.proj(x)
        x = self.full_encoder(x)
        x = self.grouper(x, group_idx=group_idx) # (B, num_groups, 4, D)

        B, num_groups, group_size, D = x.shape
        x = x.view(B * num_groups, group_size, D)
        x = self.subset_encoder(x)
        x = self.subset_decoder(x).squeeze(1)
        x = x.view(B, num_groups, D)

        return self.scorer(x)  # (B, num_groups, 1)


class PreLNTransformerBlock(nn.Module):
    """Pre-LN self-attention block with 2-layer GELU FFN and zero attention-weight dropout."""

    def __init__(self, dim: int, heads: int, *, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True, dropout=0.0)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn_drop(self.attn(h, h, h, need_weights=False)[0])
        return x + self.ffn(self.norm2(x))


class ModernSetTransformer(nn.Module):
    """Order-invariant SetTransformer with Pre-LN blocks, coherence pooling, and board contrast."""

    def __init__(
        self,
        in_dim: int,
        group_idx: torch.Tensor,
        *,
        attn_width: int = 256,
        attn_layers: int = 2,
        subset_layers: int = 1,
        attn_heads: int = 8,
        lin_width: int = 256,
        dropout: float = 0.1,
        pair_heads: int = 8,
    ):
        super().__init__()
        if attn_width % pair_heads != 0:
            raise ValueError("attn_width must be divisible by pair_heads")
        self.attn_width = attn_width
        self.pair_heads = pair_heads
        self.input_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, attn_width),
            nn.GELU(),
            nn.LayerNorm(attn_width),
        )
        self.full_encoder = nn.ModuleList([
            PreLNTransformerBlock(attn_width, attn_heads, dropout=dropout)
            for _ in range(attn_layers)
        ])
        self.grouper = Grouper(group_idx)
        self.subset_encoder = nn.ModuleList([
            PreLNTransformerBlock(attn_width, attn_heads, dropout=dropout)
            for _ in range(subset_layers)
        ])
        self.raw_pair_proj = nn.Linear(attn_width, attn_width, bias=False)
        self.ctx_pair_proj = nn.Linear(attn_width, attn_width, bias=False)

        readout_in = attn_width * 4 + pair_heads * 6
        self.readout_norm = nn.LayerNorm(readout_in)
        self.scorer = nn.Sequential(
            nn.Linear(readout_in, lin_width),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(lin_width, SCORER_OUTPUT_DIM),
        )

    def _pairwise_coherence(self, quartets: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        """Compute permutation-invariant (mean, min, weakest-word-mean) cosine stats per subspace."""
        # quartets: (B, C, 4, D)
        B, C, G, D = quartets.shape
        H = self.pair_heads
        z = proj(quartets).view(B, C, G, H, D // H)
        z = nn.functional.normalize(z, dim=-1, eps=1e-6)
        # sim: (B, C, H, 4, 4)
        sim = torch.einsum("bcghd,bckhd->bchgk", z, z)
        diag = torch.eye(G, device=sim.device, dtype=torch.bool)
        off_zero = sim.masked_fill(diag[None, None, None], 0.0)
        off_inf = sim.masked_fill(diag[None, None, None], float("inf"))
        pair_mean = off_zero.sum(dim=(-2, -1)) / (G * (G - 1))
        pair_min = off_inf.amin(dim=(-2, -1))
        weakest_word = (off_zero.sum(dim=-1) / (G - 1)).amin(dim=-1)
        return torch.cat([pair_mean, pair_min, weakest_word], dim=-1)  # (B, C, 3 * H)

    def forward(self, x: torch.Tensor, group_idx: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = x.shape
        raw = self.proj(self.input_norm(x))  # (B, N, D)
        board = raw
        for block in self.full_encoder:
            board = block(board)

        idx = self.grouper.idx if group_idx is None else group_idx.to(x.device)
        raw_q = self.grouper(raw, group_idx=idx)      # (B, C, 4, D)
        board_q = self.grouper(board, group_idx=idx)  # (B, C, 4, D)

        # O(1) mean of the remaining (N - 4) board words for each quartet.
        board_sum = board.sum(dim=1, keepdim=True)    # (B, 1, D)
        rest_mean = (board_sum - board_q.sum(dim=2)) / max(1, N - board_q.shape[2])

        B, C, G, D = board_q.shape
        h = board_q.reshape(B * C, G, D)
        for block in self.subset_encoder:
            h = block(h)
        h = h.reshape(B, C, G, D)

        h_mean = h.mean(dim=2)
        h_std = (h - h_mean.unsqueeze(2)).pow(2).mean(dim=2).add(1e-5).sqrt()
        h_max = h.amax(dim=2)
        contrast = h_mean - rest_mean

        raw_stats = self._pairwise_coherence(raw_q, self.raw_pair_proj)
        ctx_stats = self._pairwise_coherence(h, self.ctx_pair_proj)

        features = torch.cat([h_mean, h_std, h_max, contrast, raw_stats, ctx_stats], dim=-1)
        return self.scorer(self.readout_norm(features))  # (B, C, 1)
