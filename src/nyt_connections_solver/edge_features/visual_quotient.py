"""Debiased rendered-tile quotient-first edge features (locked `quotient_16e` preset).

Renders each word/phrase as a borderless single-line uppercase image (no 2-line
wrapping or variable font-size tier skew), extracts CLIP ViT global `[CLS]` and
7-column spatial patch representations, subtracts train-fitted background mean
vectors (`fit_visual_centering`), and emits `[0, 1]` symmetric pairwise cosines
plus the flattened 7x7 centered spatial cosine grid for `QuotientGridCandidateGINE`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .composer import EdgeFeatureComposer

BG_COLOR = (239, 239, 230)
FG_COLOR = (20, 20, 20)
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"

KEEP_NON_ORTHO_NAMES = (
    "semantic_cosine",
    "sense_jaccard",
    "rare_concept_jaccard",
    "shared_preceding_word",
    "shared_following_word",
    "shared_wordnet_concept_specificity",
)

ALLOWED_EXTRA_DISCRETE = (
    "exact_anagram",
    "both_palindromes",
    "both_consecutive_double_pairs",
)


@lru_cache(maxsize=1)
def _resolve_font_path() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    import glob

    found = glob.glob("/nix/store/*dejavu*/share/fonts/truetype/DejaVuSans-Bold.ttf")
    if found:
        return sorted(found)[0]
    return None


@lru_cache(maxsize=64)
def _find_font(size: int):
    from PIL import ImageFont

    path = _resolve_font_path()
    if path is not None:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _normalize_single_line(word: str) -> str:
    return " ".join(word.strip().upper().split())


def render_tile_fixed_font_1line(word: str, size: int = 224):
    """Single uppercase line, borderless, constant 20pt font (uniformly downscaled if >204px wide)."""
    from PIL import Image, ImageDraw

    text = _normalize_single_line(word)
    font = _find_font(20)
    img = Image.new("RGB", (size, size), color=BG_COLOR)
    draw = ImageDraw.Draw(img)
    bb = draw.textbbox((0, 0), text, font=font)
    tw = max(1, bb[2] - bb[0])
    th = max(1, bb[3] - bb[1])

    margin = 10
    if tw > size - 2 * margin:
        side = max(size, tw + 2 * margin, th + 2 * margin)
        canvas = Image.new("RGB", (side, side), color=BG_COLOR)
        cdraw = ImageDraw.Draw(canvas)
        cdraw.text(((side - tw) / 2.0 - bb[0], (side - th) / 2.0 - bb[1]), text, fill=FG_COLOR, font=font)
        return canvas.resize((size, size), resample=Image.Resampling.BICUBIC)

    draw.text(((size - tw) / 2.0 - bb[0], (size - th) / 2.0 - bb[1]), text, fill=FG_COLOR, font=font)
    return img


def render_tile_tight_crop_1line(word: str, size: int = 224, target_width: int = 184, max_height: int = 204):
    """Single uppercase line at 48pt, tight ink bbox, bicubic-resized to exact 184px width (82%)."""
    from PIL import Image, ImageDraw

    text = _normalize_single_line(word)
    font = _find_font(48)
    tmp_w = max(512, len(text) * 48 + 64)
    tmp_h = 160
    tmp = Image.new("RGB", (tmp_w, tmp_h), color=BG_COLOR)
    draw = ImageDraw.Draw(tmp)
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((20 - bb[0], 20 - bb[1]), text, fill=FG_COLOR, font=font)

    arr = np.asarray(tmp, dtype=np.int16)
    mask = np.abs(arr - np.asarray(BG_COLOR, dtype=np.int16)).sum(axis=-1) > 8
    if mask.any():
        ys, xs = np.nonzero(mask)
        crop = tmp.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    else:
        crop = tmp.crop((20, 20, max(21, 20 + bb[2] - bb[0]), max(21, 20 + bb[3] - bb[1])))

    cw, ch = crop.size
    scale = min(target_width / max(1, cw), max_height / max(1, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), resample=Image.Resampling.BICUBIC)

    out = Image.new("RGB", (size, size), color=BG_COLOR)
    out.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return out


def fit_visual_centering(
    train_words,
    tight_cls_map: dict[str, torch.Tensor],
    fixed_cls_map: dict[str, torch.Tensor],
    cols7_map: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute per-view mean tile-background vectors strictly from training words."""
    words = list(dict.fromkeys(train_words))
    if not words:
        raise ValueError("Expected at least one training word to fit visual centering")
    mu_tight = torch.stack([F.normalize(tight_cls_map[w].float(), dim=-1) for w in words]).mean(dim=0)
    mu_fixed = torch.stack([F.normalize(fixed_cls_map[w].float(), dim=-1) for w in words]).mean(dim=0)
    mu_cols7 = torch.stack([F.normalize(cols7_map[w].float(), dim=-1) for w in words]).mean(dim=0)
    return {
        "mu_tight": mu_tight,
        "mu_fixed": mu_fixed,
        "mu_cols7": mu_cols7,
        "n_train_words": len(words),
    }


def _unit_cos01(vecs: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(vecs.float(), dim=-1)
    sim = ((unit @ unit.T).clamp(-1.0, 1.0) + 1.0) / 2.0
    sim.fill_diagonal_(0.0)
    return sim


class PrunedLexicalSubset(EdgeFeatureComposer):
    """6 non-orthographic base channels + optional vocabulary-free binary invariants.

    Default `extra_discrete_names=()` matches the locked `quotient_16e` preset
    (`prefix_edge_dim=8`, `edge_dim=16` after the 8-channel quotient adapter).
    Pass `("exact_anagram",)` for `pruned_17e`.
    """

    def __init__(self, base_edges: EdgeFeatureComposer, extra_discrete_names: tuple[str, ...] = ()):
        extras = tuple(extra_discrete_names)
        unknown = [n for n in extras if n not in ALLOWED_EXTRA_DISCRETE]
        if unknown:
            raise ValueError(f"Unsupported extra_discrete_names={unknown}; allowed={ALLOWED_EXTRA_DISCRETE}")
        if len(set(extras)) != len(extras):
            raise ValueError("extra_discrete_names must be distinct")

        base_names = list(base_edges.feature_names)
        keep_names = KEEP_NON_ORTHO_NAMES + extras
        keep_idx = [base_names.index(n) for n in keep_names]
        spec_idx = base_names.index("shared_wordnet_concept_specificity")
        if not base_edges.candidate_feature_channels or base_edges.candidate_feature_channels[0] != spec_idx:
            raise ValueError("Expected base_edges.candidate_feature_channels[0] to be shared_wordnet_concept_specificity")

        self.base_edges = base_edges
        self.keep_idx = tuple(keep_idx)
        self.providers = tuple(base_edges.providers)
        self.feature_names = tuple(keep_names)
        self.dim = len(self.feature_names)
        self.cache = base_edges.cache
        self.configuration = [
            {"identity": {"type": "pruned_lexical_subset", "keep": list(self.feature_names)}, "features": list(self.feature_names)}
        ]
        self.candidate_feature_channels = (self.feature_names.index("shared_wordnet_concept_specificity"),)

    @property
    def model_options(self):
        return ({"candidate_edge_channels": list(self.candidate_feature_channels)}
                if self.candidate_feature_channels else {})

    def encode(self, words, _node_features=None):
        base = self.base_edges.encode(words, _node_features)
        return base[..., list(self.keep_idx)]

    def encode_candidates(self, words):
        return self.base_edges.encode_candidates(words)[..., :1]


class VisualQuotientGridComposer(EdgeFeatureComposer):
    """Append centered `tight1l_cls_c`, `fixed1l_cls_c`, and flattened 7x7 spatial cosine grid.

    Supports precomputed embedding dictionaries (`tight_cls_map`, `fixed_cls_map`,
    `cols7_map`) and optional lazy encoding via `openai/clip-vit-base-patch32`
    for unseen words so inference works cleanly on arbitrary new puzzles.
    """

    def __init__(
        self,
        base_composer: EdgeFeatureComposer,
        centering: dict[str, torch.Tensor],
        *,
        tight_cls_map: dict[str, torch.Tensor] | None = None,
        fixed_cls_map: dict[str, torch.Tensor] | None = None,
        cols7_map: dict[str, torch.Tensor] | None = None,
        clip_model_id: str = DEFAULT_CLIP_MODEL,
        device: str | torch.device | None = None,
        allow_lazy_encode: bool = True,
    ):
        self.base_edges = base_composer
        self.base_dim = int(base_composer.dim)
        self.mu_tight = centering["mu_tight"].float().cpu()
        self.mu_fixed = centering["mu_fixed"].float().cpu()
        self.mu_cols7 = centering["mu_cols7"].float().cpu()
        self.tight_cls_map = dict(tight_cls_map) if tight_cls_map is not None else {}
        self.fixed_cls_map = dict(fixed_cls_map) if fixed_cls_map is not None else {}
        self.cols7_map = dict(cols7_map) if cols7_map is not None else {}
        self.clip_model_id = clip_model_id
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.allow_lazy_encode = bool(allow_lazy_encode)
        self._clip_model = None
        self._clip_processor = None

        self.providers = tuple(base_composer.providers)
        grid_names = tuple(f"grid_{r}_{k}" for r in range(7) for k in range(7))
        self.feature_names = tuple(base_composer.feature_names) + ("tight1l_cls_c", "fixed1l_cls_c") + grid_names
        self.dim = len(self.feature_names)
        self.prefix_edge_dim = self.base_dim + 2
        self.cache = base_composer.cache
        self.configuration = list(base_composer.configuration) + [
            {
                "identity": {"type": "visual_quotient_grid49", "clip_model_id": clip_model_id},
                "features": ["tight1l_cls_c", "fixed1l_cls_c"] + list(grid_names),
            }
        ]
        self.candidate_feature_channels = tuple(base_composer.candidate_feature_channels)

    @property
    def model_options(self):
        return {
            **self.base_edges.model_options,
            "prefix_edge_dim": self.prefix_edge_dim,
            "out_quotient_dim": 8,
            "edge_dim": self.prefix_edge_dim + 8,
        }

    def _ensure_words(self, words) -> None:
        missing = sorted({w for w in words if w not in self.tight_cls_map or w not in self.fixed_cls_map or w not in self.cols7_map})
        if not missing:
            return
        if not self.allow_lazy_encode:
            raise KeyError(f"Missing visual embeddings for {len(missing)} words (e.g. {missing[:3]}) and allow_lazy_encode=False")

        from transformers import AutoModel, AutoProcessor

        if self._clip_model is None or self._clip_processor is None:
            self._clip_processor = AutoProcessor.from_pretrained(self.clip_model_id)
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self._clip_model = AutoModel.from_pretrained(self.clip_model_id, dtype=dtype).to(self.device).eval()

        def _pool(feat):
            if torch.is_tensor(feat):
                return feat
            if hasattr(feat, "pooler_output") and feat.pooler_output is not None:
                return feat.pooler_output
            return feat[0]

        with torch.inference_mode():
            for start in range(0, len(missing), 128):
                chunk = missing[start : start + 128]
                # Fixed 20pt single-line [CLS]
                fx_imgs = [render_tile_fixed_font_1line(w) for w in chunk]
                fx_pv = self._clip_processor(images=fx_imgs, return_tensors="pt")["pixel_values"].to(
                    device=self.device, dtype=self._clip_model.dtype
                )
                fx_cls = F.normalize(_pool(self._clip_model.get_image_features(pixel_values=fx_pv)).float().cpu(), dim=-1)
                # Tight-crop 184px single-line [CLS] + 7-column ink-row patch vectors
                tg_imgs = [render_tile_tight_crop_1line(w) for w in chunk]
                tg_pv = self._clip_processor(images=tg_imgs, return_tensors="pt")["pixel_values"].to(
                    device=self.device, dtype=self._clip_model.dtype
                )
                vo = self._clip_model.vision_model(pixel_values=tg_pv)
                tg_cls = F.normalize(self._clip_model.visual_projection(vo.pooler_output).float().cpu(), dim=-1)
                grid = vo.last_hidden_state[:, 1:, :].reshape(-1, 7, 7, 768)[:, 1:6, :, :].mean(dim=1)
                cols7 = F.normalize(
                    self._clip_model.visual_projection(self._clip_model.vision_model.post_layernorm(grid)).float().cpu(),
                    dim=-1,
                )
                for i, w in enumerate(chunk):
                    self.fixed_cls_map[w] = fx_cls[i].to(torch.float16)
                    self.tight_cls_map[w] = tg_cls[i].to(torch.float16)
                    self.cols7_map[w] = cols7[i].to(torch.float16)

    def encode(self, words, _node_features=None):
        words = list(words)
        base = self.base_edges.encode(words, _node_features)
        self._ensure_words(words)

        tv = torch.stack([F.normalize(self.tight_cls_map[w].float(), dim=-1) - self.mu_tight for w in words])
        fv = torch.stack([F.normalize(self.fixed_cls_map[w].float(), dim=-1) - self.mu_fixed for w in words])
        g = F.normalize(
            torch.stack([F.normalize(self.cols7_map[w].float(), dim=-1) - self.mu_cols7 for w in words]),
            dim=-1,
        )
        S = torch.einsum("icd,jkd->ijck", g, g).clamp(-1.0, 1.0)
        G_flat = ((S + 1.0) / 2.0).reshape(len(words), len(words), 49)
        diag = torch.eye(len(words), dtype=torch.bool)
        G_flat[diag] = 0.0

        cls_pair = torch.stack([_unit_cos01(tv), _unit_cos01(fv)], dim=-1)
        out = torch.cat([base, cls_pair, G_flat], dim=-1)
        if not torch.isfinite(out).all() or (out < 0.0).any() or (out > 1.0).any():
            raise ValueError("VisualQuotientGridComposer produced out-of-range or non-finite edge features")
        return out

    def encode_candidates(self, words):
        return self.base_edges.encode_candidates(words)
