"""Frozen text plus deterministic spelling features, with no sense embeddings."""
import hashlib
import math
import torch
import torch.nn.functional as F
from .edge_features.resources import letters
from .edge_features.spelling_structure import spelling_properties


class TextSpellingFeatures:
    structural_names = ('log_length', 'log_letter_count', 'vowel_fraction',
                        'log_token_count', 'has_space', 'has_hyphen', 'has_apostrophe',
                        'digit_fraction', 'double_fraction', 'initial_double',
                        'terminal_double', 'palindrome', 'consecutive_double_pairs')

    def __init__(self, embeddings, *, char_dim=128, use_spelling=True):
        if char_dim < 1:
            raise ValueError('char_dim must be positive')
        self.embeddings = embeddings
        self.char_dim, self.use_spelling = char_dim, use_spelling
        self.dim = embeddings.dim + (char_dim + len(self.structural_names) if use_spelling else 0)
        self.cache_identity = {'type': 'text_spelling', 'version': 1, 'embedding': embeddings.identity,
                               'char_dim': char_dim, 'use_spelling': use_spelling}

    def encode(self, words, convert_to_tensor=True):
        words = list(words)
        result = self.embeddings.cache.get(self.cache_identity, words)
        if result is None:
            semantic = self.embeddings.encode(words)
            result = torch.cat([semantic, self.spelling(words)], dim=-1) if self.use_spelling else semantic
            self.embeddings.cache.put(self.cache_identity, words, result)
        return result if convert_to_tensor else result.numpy()

    def spelling(self, words):
        rows = []
        for word in words:
            w, alpha = word.casefold(), letters(word)
            padded = '^' + w + '$'
            hashed = torch.zeros(self.char_dim)
            for n in (1, 2, 3):
                for i in range(len(padded) - n + 1):
                    digest = hashlib.blake2b(padded[i:i+n].encode(), digest_size=8).digest()
                    hashed[int.from_bytes(digest, 'little') % self.char_dim] += 1
            hashed = F.normalize(hashed, dim=0)
            doubles = sum(a == b for a, b in zip(alpha, alpha[1:]))
            palindrome, initial, consecutive = spelling_properties(word)
            structural = torch.tensor([
                math.log1p(len(w)), math.log1p(len(alpha)),
                sum(c in 'aeiou' for c in alpha) / max(1, len(alpha)),
                math.log1p(len(w.split())), float(' ' in w), float('-' in w), float("'" in w),
                sum(c.isdigit() for c in w) / max(1, len(w)), doubles / max(1, len(alpha)-1),
                initial, float(len(alpha) >= 2 and alpha[-1] == alpha[-2]), palindrome, consecutive,
            ])
            rows.append(torch.cat([hashed, structural]))
        return torch.stack(rows) if rows else torch.empty(0, self.char_dim + len(self.structural_names))


CHAR_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 -'"
CHAR_TO_ID = {ch: idx + 1 for idx, ch in enumerate(CHAR_ALPHABET)}  # 0 = pad, len+1 = unk
CHAR_UNK_ID = len(CHAR_ALPHABET) + 1
CHAR_VOCAB_SIZE = CHAR_UNK_ID + 1


class MultiModalNodeFeatures:
    """Pack frozen text embeddings + CMUdict phone n-grams + exact char IDs/histogram/structure.

    Returns a single (N, D) float32 tensor compatible with ConnectionsDataset and
    SearchHarness. Slices are:
      - [0 : sem_dim]                           frozen semantic vector (e.g. 1024)
      - [sem_dim : sem_dim + phon_dim]          CMUdict signed phone 1/2/3-grams (128)
      - [+1]                                    has_pronunciation flag
      - [+max_chars]                            exact integer char IDs (0=pad)
      - [+26]                                   L2-normalized a-z letter histogram
      - [+13]                                   structural spelling properties
    """

    STRUCTURAL_DIM = len(TextSpellingFeatures.structural_names)
    HIST_DIM = 26

    def __init__(self, embeddings, *, phon_dim=128, max_chars=24, pronunciations=None):
        from .phonetic_nodes import PhoneticNodeFeatures

        self.embeddings = embeddings
        self.sem_dim = embeddings.dim
        self.phon_dim = phon_dim
        self.max_chars = max_chars
        self._phon_helper = PhoneticNodeFeatures(
            TextSpellingFeatures(embeddings, use_spelling=False),
            ngram_dim=phon_dim,
            max_pronunciations=1,
            max_phones=1,
            pronunciations=pronunciations,
        )
        self.extra_dim = phon_dim + 1 + max_chars + self.HIST_DIM + self.STRUCTURAL_DIM
        self.dim = self.sem_dim + self.extra_dim
        self.cache_identity = {
            'type': 'multimodal_nodes',
            'version': 1,
            'embedding': embeddings.identity,
            'phon_dim': phon_dim,
            'max_chars': max_chars,
            'pronunciation': self._phon_helper.pronunciations.identity,
        }
        self._word_extra = {}

    def _encode_word_extra(self, word: str) -> torch.Tensor:
        cached = self._word_extra.get(word)
        if cached is not None:
            return cached
        phon_full = self._phon_helper.word_payload(word)
        phon_ngrams = phon_full[:self.phon_dim]
        has_phon = torch.tensor([1.0 if float(phon_ngrams.abs().sum()) > 0 else 0.0])

        w = word.casefold()
        alpha = letters(word)
        char_ids = torch.zeros(self.max_chars, dtype=torch.float32)
        for i, ch in enumerate(w[:self.max_chars]):
            char_ids[i] = float(CHAR_TO_ID.get(ch, CHAR_UNK_ID))

        hist = torch.zeros(self.HIST_DIM, dtype=torch.float32)
        for ch in alpha:
            idx = ord(ch) - ord('a')
            if 0 <= idx < 26:
                hist[idx] += 1.0
        if hist.sum() > 0:
            hist = F.normalize(hist, dim=0)

        doubles = sum(a == b for a, b in zip(alpha, alpha[1:]))
        palindrome, initial, consecutive = spelling_properties(word)
        structural = torch.tensor([
            math.log1p(len(w)), math.log1p(len(alpha)),
            sum(c in 'aeiou' for c in alpha) / max(1, len(alpha)),
            math.log1p(len(w.split())), float(' ' in w), float('-' in w), float("'" in w),
            sum(c.isdigit() for c in w) / max(1, len(w)), doubles / max(1, len(alpha) - 1),
            initial, float(len(alpha) >= 2 and alpha[-1] == alpha[-2]), palindrome, consecutive,
        ], dtype=torch.float32)

        vec = torch.cat([phon_ngrams, has_phon, char_ids, hist, structural], dim=0)
        self._word_extra[word] = vec
        return vec

    def encode(self, words, convert_to_tensor=True):
        words = list(words)
        semantic = self.embeddings.encode(words)
        if not words:
            result = torch.empty(0, self.dim)
        else:
            extra = torch.stack([self._encode_word_extra(w) for w in words]).to(semantic.dtype)
            result = torch.cat([semantic, extra], dim=-1)
        return result if convert_to_tensor else result.numpy()
