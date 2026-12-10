"""The lip reader: a clip of the mouth goes in, a list of guessed sentences comes out.

The network is Auto-AVSR (Ma et al., 2023). A 3D convolution and a ResNet-18 look at
each frame, a 12-layer Conformer reads the frames in order, and a 6-layer Transformer
decoder writes word pieces. This file defines that network in plain PyTorch, with the
same layer names as the published weights, so the weights load straight into it.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nirob import settings

DIM, HEADS, VOCAB = 768, 12, 5049
BLANK, END = 0, VOCAB - 1  # END also starts a sentence
DECODER_DEVICE = torch.device("cpu")


def layer_norm():
    return nn.LayerNorm(DIM, eps=1e-12)


def positions(steps):
    """Sine and cosine codes for the given positions, shape (len(steps), DIM)."""
    rate = torch.exp(torch.arange(0, DIM, 2) * -(math.log(10000.0) / DIM))
    angle = steps.float()[:, None] * rate
    return torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(1)


# ---------------------------------------------------------------- frames to features

class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.bn2(self.conv2(F.silu(self.bn1(self.conv1(x)))))
        return F.silu(y + (x if self.downsample is None else self.downsample(x)))


class Frontend(nn.Module):
    """(frames, 88, 88) gray pictures -> (frames, 512) numbers."""

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
                                        nn.BatchNorm3d(64), nn.SiLU(), nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.trunk = nn.Module()
        width = [64, 64, 128, 256, 512]
        for i in range(4):
            stride = 1 if i == 0 else 2
            setattr(self.trunk, f"layer{i + 1}", nn.Sequential(ResBlock(width[i], width[i + 1], stride),
                                                               ResBlock(width[i + 1], width[i + 1], 1)))

    def forward(self, clip):
        x = self.frontend3D(clip[None, None])[0].transpose(0, 1)  # (frames, 64, 22, 22)
        for i in range(4):
            x = getattr(self.trunk, f"layer{i + 1}")(x)
        return x.mean(dim=(2, 3))


# ---------------------------------------------------------------- shared pieces

class Attention(nn.Module):
    """Multi-head attention. With relative=True it also uses how far apart two frames are."""

    def __init__(self, relative=False):
        super().__init__()
        self.linear_q, self.linear_k = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)
        self.linear_v, self.linear_out = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)
        if relative:
            self.linear_pos = nn.Linear(DIM, DIM, bias=False)
            self.pos_bias_u = nn.Parameter(torch.zeros(HEADS, DIM // HEADS))
            self.pos_bias_v = nn.Parameter(torch.zeros(HEADS, DIM // HEADS))

    def heads(self, x):
        return x.view(x.shape[0], -1, HEADS, DIM // HEADS).transpose(1, 2)

    def keys_values(self, memory):
        return self.heads(self.linear_k(memory)), self.heads(self.linear_v(memory))

    def forward(self, query, memory, distance=None):
        """memory: the sequence to look at, or its keys_values() when those were made ahead."""
        q = self.heads(self.linear_q(query))
        k, v = memory if isinstance(memory, tuple) else self.keys_values(memory)
        if distance is None:
            scores = q @ k.transpose(-2, -1)
        else:
            p = self.heads(self.linear_pos(distance))
            by_content = (q + self.pos_bias_u[:, None]) @ k.transpose(-2, -1)
            by_distance = (q + self.pos_bias_v[:, None]) @ p.transpose(-2, -1)  # (1, heads, T, 2T-1)
            # Line the distance scores up so that column j means "frame j".
            b, h, t, w = by_distance.shape
            padded = F.pad(by_distance, (1, 0)).view(b, h, w + 1, t)[:, :, 1:].reshape(b, h, t, w)
            scores = by_content + padded[..., :t]
        out = torch.softmax(scores / math.sqrt(DIM // HEADS), dim=-1) @ v
        return self.linear_out(out.transpose(1, 2).reshape(query.shape[0], -1, DIM))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, x):
        return self.w_2(torch.relu(self.w_1(x)))


# ---------------------------------------------------------------- encoder

class ConvModule(nn.Module):
    def __init__(self, kernel=31):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(DIM, 2 * DIM, 1)
        self.depthwise_conv = nn.Conv1d(DIM, DIM, kernel, padding=kernel // 2, groups=DIM)
        self.norm = nn.BatchNorm1d(DIM)
        self.pointwise_cov2 = nn.Conv1d(DIM, DIM, 1)

    def forward(self, x):
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), dim=1)
        return self.pointwise_cov2(F.silu(self.norm(self.depthwise_conv(x)))).transpose(1, 2)


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention(relative=True)
        self.feed_forward, self.feed_forward_macaron = FeedForward(), FeedForward()
        self.conv_module = ConvModule()
        self.norm_ff, self.norm_mha, self.norm_ff_macaron = layer_norm(), layer_norm(), layer_norm()
        self.norm_conv, self.norm_final = layer_norm(), layer_norm()

    def forward(self, x, distance):
        x = x + 0.5 * self.feed_forward_macaron(self.norm_ff_macaron(x))
        y = self.norm_mha(x)
        x = x + self.self_attn(y, y, distance)
        x = x + self.conv_module(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward(self.norm_ff(x))
        return self.norm_final(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList(EncoderLayer() for _ in range(12))
        self.after_norm = layer_norm()

    def forward(self, x):
        frames = x.shape[1]
        distance = positions(torch.arange(frames - 1, -frames, -1)).to(x)[None]
        x = x * math.sqrt(DIM)
        for layer in self.encoders:
            x = layer(x, distance)
        return self.after_norm(x)


# ---------------------------------------------------------------- decoder

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.src_attn, self.feed_forward = Attention(), Attention(), FeedForward()
        self.norm1, self.norm2, self.norm3 = layer_norm(), layer_norm(), layer_norm()

    def forward(self, x, memory):
        """x: everything written so far. Returns the output for the newest word piece only."""
        y = self.norm1(x)
        h = x[:, -1:] + self.self_attn(y[:, -1:], y)
        h = h + self.src_attn(self.norm2(h), memory)
        return h + self.feed_forward(self.norm3(h))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Embedding(VOCAB, DIM))
        self.decoders = nn.ModuleList(DecoderLayer() for _ in range(6))
        self.after_norm = layer_norm()
        self.output_layer = nn.Linear(DIM, VOCAB)

    def prepare(self, memory):
        """The video does not change while a sentence is written, so each layer's view of it is made once."""
        return [layer.src_attn.keys_values(memory) for layer in self.decoders]

    def step(self, tokens, views, cache):
        """Log-probability of every possible next word piece, for each sentence start in tokens.
        cache holds each layer's earlier outputs, so only the newest position is computed."""
        x = self.embed(tokens) * math.sqrt(DIM) + positions(torch.arange(tokens.shape[1])).to(views[0][0])
        new_cache = []
        for layer, view, old in zip(self.decoders, views, cache):
            y = layer(x, view)
            x = y if old is None else torch.cat([old, y], dim=1)
            new_cache.append(x)
        return torch.log_softmax(self.output_layer(self.after_norm(x[:, -1])), dim=-1), new_cache


# ---------------------------------------------------------------- the whole model

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend = Frontend()
        self.proj_encoder = nn.Linear(512, DIM)
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.ctc = nn.Module()
        self.ctc.ctc_lo = nn.Linear(DIM, VOCAB)


def ctc_scores(frame_logp, sentences):
    """Second opinion on each sentence: its log-probability under the frame-by-frame
    output of the encoder (the CTC forward algorithm, for all sentences at once)."""
    count, width = len(sentences), 2 * max(len(s) for s in sentences) + 1
    path = torch.zeros(count, width, dtype=torch.long)  # blank, piece, blank, piece, ..., blank
    for i, s in enumerate(sentences):
        path[i, 1:2 * len(s):2] = torch.tensor(s)
    may_skip = torch.zeros(count, width, dtype=torch.bool)
    may_skip[:, 2:] = (path[:, 2:] != BLANK) & (path[:, 2:] != path[:, :-2])
    emit = frame_logp[:, path]  # (frames, count, width)
    low = torch.full((count, 2), -1e30)
    alpha = torch.full((count, width), -1e30)
    alpha[:, :2] = emit[0, :, :2]
    for t in range(1, emit.shape[0]):
        one = torch.cat([low[:, :1], alpha[:, :-1]], dim=1)
        two = torch.where(may_skip, torch.cat([low, alpha[:, :-2]], dim=1), low[:, :1])
        alpha = torch.logsumexp(torch.stack([alpha, one, two]), dim=0) + emit[t]
    end = torch.tensor([2 * len(s) for s in sentences])
    rows = torch.arange(count)
    return torch.logaddexp(alpha[rows, end], alpha[rows, end - 1]).tolist()


class LipReader:
    def __init__(self, weights=settings.LIP_WEIGHTS, pieces=settings.LIP_PIECES, mine=settings.MY_WEIGHTS):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.net = Network()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        if mine and os.path.exists(mine):  # the parts that adapt.py trained on your own mouth
            self.net.load_state_dict(torch.load(mine, map_location="cpu", weights_only=True), strict=False)
            print("Using the lip reader trained on you.")
        self.net.eval()
        # The frame networks are big and run on the GPU. Writing the sentence is many tiny steps,
        # which the CPU does faster.
        self.net.frontend.to(self.device), self.net.proj_encoder.to(self.device), self.net.encoder.to(self.device)
        self.pieces = ["<blank>"] + [line.split()[0] for line in open(pieces, encoding="utf8")] + ["<eos>"]
        self.index = {piece: number for number, piece in enumerate(self.pieces)}
        self.longest = max(len(piece) for piece in self.pieces)
        self.read(np.zeros((25, 88, 88), dtype=np.uint8), beam=2)  # first run is slow on the GPU; do it now

    def text(self, tokens):
        return "".join(self.pieces[t] for t in tokens).replace("▁", " ").strip().lower()

    def split(self, sentence):
        """A sentence as word pieces, longest piece first. None when a character is unknown."""
        text = "▁" + "▁".join(sentence.upper().split())
        tokens, at = [], 0
        while at < len(text):
            size = next((n for n in range(min(self.longest, len(text) - at), 0, -1) if text[at:at + n] in self.index), 0)
            if not size:
                return None
            tokens.append(self.index[text[at:at + size]])
            at += size
        return tokens

    def see(self, crops):
        """crops: uint8 array (frames, 88, 88) -> what the frame networks make of them, (1, frames, DIM)."""
        clip = (torch.from_numpy(crops).to(self.device).float() / 255.0 - 0.421) / 0.165
        return self.net.encoder(self.net.proj_encoder(self.net.frontend(clip))[None]).to(DECODER_DEVICE)

    @torch.no_grad()
    def fits(self, sentences):
        """How well sentences from somewhere else fit the clip that read() just saw. They are
        scored together in one go, with the same score read() gives its own guesses, so the
        two can be compared. A sentence with a character the lip reader does not know gets -inf."""
        rows = [self.split(s) or [] for s in sentences]
        if not any(rows):
            return [-math.inf] * len(rows)
        views, frame_logp = self.last
        width = max(map(len, rows)) + 1  # every sentence closes with END
        target = torch.full((len(rows), width), END)
        for i, row in enumerate(rows):
            target[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        counts = torch.tensor([len(row) for row in rows])
        written = torch.full((len(rows), 1), END)
        cache, first = [None] * len(self.net.decoder.decoders), torch.zeros(len(rows))
        for t in range(width):
            logp, cache = self.net.decoder.step(written, views, cache)
            first += logp.gather(1, target[:, t:t + 1])[:, 0] * (t <= counts)  # short sentences stop counting after their END
            written = torch.cat([written, target[:, t:t + 1]], dim=1)
        second = ctc_scores(frame_logp, rows)
        return [(1 - settings.CTC_WEIGHT) * a + settings.CTC_WEIGHT * b if row else -math.inf
                for row, a, b in zip(rows, first.tolist(), second)]

    @torch.no_grad()
    def read(self, crops, guesses=settings.GUESSES, beam=settings.BEAM):
        """crops: uint8 array (frames, 88, 88). Returns [(sentence, score)], best first."""
        net = self.net
        memory = self.see(crops)
        views = net.decoder.prepare(memory)
        self.last = (views, torch.log_softmax(net.ctc.ctc_lo(memory[0]), dim=-1).cpu())  # kept for fit()

        # Beam search: keep the best `beam` sentence starts and extend them one word piece at a time.
        tokens = torch.full((1, 1), END, device=memory.device)
        scores = torch.zeros(1, device=memory.device)
        cache, finished = [None] * len(net.decoder.decoders), []
        for _ in range(memory.shape[1]):  # a sentence has fewer word pieces than frames
            logp, cache = net.decoder.step(tokens, views, cache)
            top, flat = (scores[:, None] + logp).flatten().topk(min(beam, logp.numel()))
            parent, piece = flat // VOCAB, flat % VOCAB
            ended = piece == END
            finished += [(s, tokens[p, 1:].tolist()) for s, p in zip(top[ended].tolist(), parent[ended].tolist())]
            if ended.all():
                break
            parent, piece, scores = parent[~ended], piece[~ended], top[~ended]
            tokens = torch.cat([tokens[parent], piece[:, None]], dim=1)
            cache = [c[parent] for c in cache]
            # Scores only go down as a sentence grows, so stop once no open start can beat the kept ones.
            if len(finished) >= beam and scores.max().item() < sorted(s for s, _ in finished)[-beam]:
                break

        finished = sorted((f for f in finished if f[1]), key=lambda f: -f[0])[:beam]
        if not finished:
            return []
        second = ctc_scores(self.last[1], [t for _, t in finished])
        best = {}
        for (first, toks), ctc in zip(finished, second):
            sentence, score = self.text(toks), (1 - settings.CTC_WEIGHT) * first + settings.CTC_WEIGHT * ctc
            best[sentence] = max(score, best.get(sentence, -math.inf))
        return sorted(best.items(), key=lambda pair: -pair[1])[:guesses]
