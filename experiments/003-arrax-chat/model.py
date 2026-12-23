"""
Experiment 001 - a character-level transformer, written out by hand.

Everything that makes a transformer a transformer is spelled out here:

  * token embeddings + learned positional embeddings
  * scaled dot-product attention with a causal mask, written out step by step
  * multi-head attention as several attention heads concatenated and projected
  * pre-LayerNorm blocks: attention + residual, MLP + residual
  * weight tying between the token embedding and the output layer

Nothing is delegated to nn.MultiheadAttention or nn.TransformerEncoder. The only
PyTorch pieces used are the building blocks you would use for any neural net:
nn.Linear, nn.LayerNorm, nn.Embedding and autograd.

Read it top to bottom. It is meant to be readable line by line.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head scaled dot-product attention, causal, written out by hand."""

    def __init__(self, d_model, n_head, block_size, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0, "d_model must divide evenly into heads"
        self.n_head = n_head
        self.d_head = d_model // n_head  # size of one head
        self.d_model = d_model

        # One projection each for query, key, value, and one for the output.
        # No bias: the LayerNorm before the block already gives us a free shift.
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: position t is allowed to look at positions <= t only.
        # Registered as a buffer so it moves with the model but is not trained.
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length, channels

        # 1. project the input into queries, keys and values
        q = self.wq(x)  # (B, T, C)
        k = self.wk(x)
        v = self.wv(x)

        # 2. split the channels into heads: (B, T, C) -> (B, n_head, T, d_head)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        # 3. scaled dot-product scores between every pair of positions.
        #    Dividing by sqrt(d_head) keeps the scores from growing with head size.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)

        # 4. causal mask: forbid attention to future positions
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))

        # 5. softmax over the last axis turns scores into weights that sum to 1
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        # 6. weight the values and put the heads back together
        out = weights @ v  # (B, H, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # 7. final projection mixes the heads
        return self.resid_dropout(self.wo(out))


class MLP(nn.Module):
    """The feed-forward half of a block: expand 4x, GELU, project back."""

    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm transformer block: attention + residual, then MLP + residual."""

    def __init__(self, d_model, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        # Normalise first, then add the result back to the untouched input.
        # This "pre-norm" order is what makes deep transformers train stably.
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class CharTransformer(nn.Module):
    """A decoder-only character-level transformer language model."""

    def __init__(self, vocab_size, block_size=128, n_layer=4, n_head=4,
                 d_model=128, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying: the same matrix that turns a token into a vector also
        # turns the final hidden state back into scores over the vocabulary.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, f"sequence of {T} exceeds block_size {self.block_size}"

        pos = torch.arange(T, device=idx.device)  # 0, 1, 2, ... T-1
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, d_model)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # cross entropy over the vocabulary, averaged over every token
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        return logits, loss

    def num_params(self):
        # do not count the tied embedding twice
        return sum(p.numel() for p in self.parameters()) - self.head.weight.numel()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        """Sample tokens one at a time, feeding each prediction back in."""
        for _ in range(max_new_tokens):
            # the model only knows block_size positions, so crop the context
            ctx = idx[:, -self.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # last position predicts next

            if top_k is not None:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))

            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
