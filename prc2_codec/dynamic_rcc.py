"""
PRC2: K=4 Non-Uniform Causal-KL Dynamic-Chunk Progressive Reverse Channel Coding
================================================================================
Core communication engine for Flow-Aligned Progressive Conditional RCC on Native Sana-600M:
  1. K=4 non-uniform cumulative log-SNR schedule (18% / 40% / 68% / 100%) so ONE
     progressive `.prc2` bitstream covers ultra-low (~0.007 bpp) through full (~0.035-0.05 bpp).
  2. Zero-Side-Info Causal KL-Matched Dynamic Chunking:
       - Both encoder & decoder compute exact per-coord causal KL r_{j,i} = log2(s_{j,i}).
       - Greedily packs coordinates into variable-length chunks with sum(r) <= r_cap.
       - Flat/low-rate regions pack up to 128 dims into 1 chunk (or 0-bit skip when KL < 0.02)
         -> completely eliminates E8 coset bitrate floor.
       - Complex high-KL regions split into small chunks with margin headroom (M <= 2^{max_bits})
         -> completely eliminates fixed-block capacity overflow & signal shrinkage.
  3. Streaming multi-bit-width shifted-Pareto / Zipf rANS coding with 0-ULP prefix decoding.
  4. Pure differentiable 4-stage conditional Gaussian KL training forward supporting
     arbitrary batch sizes (B >= 1) and optional mixed real-PRC2 STE micro-steps.
"""

import math
import struct
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai._CXX import pmf_to_quantized_cdf

from prc2_codec.charm_checkerboard_entropy import _deterministic_fp32_context, ste_round
from prc2_codec.e8_rcc import flow_align_closed_form

# Default K=4 non-uniform cumulative log-SNR fractions
SCHED_FRACS = (0.18, 0.40, 0.68, 1.00)
K_STAGES = len(SCHED_FRACS)
DEFAULT_MAX_BITS = 11
DEFAULT_R_CAP = 5.5
DEFAULT_MARGIN = 5.5
DEFAULT_MAX_CHUNK_LEN = 128
SKIP_KL_EPS = 0.02

# PRC2 binary header (26 bytes total):
# magic(4s), H(H), W(H), zh(H), zw(H), side_len(I), seed(I),
# k_stages(B), max_bits(B), r_cap_x10(B), margin_x10(B), rate_mult_x1000(H)
HEAD_PRC2 = struct.Struct("<4sHHHHIIBBBBH")


def precisions(
    sigma: torch.Tensor,
    fracs: Tuple[float, ...] = SCHED_FRACS,
    c0: float = 0.8,
) -> List[torch.Tensor]:
    """Monotonic precision schedule g_0=0 < g_1 < ... < g_K = sigma^{-2}."""
    g = sigma.reciprocal().square()
    sched = [torch.zeros_like(g)]
    log_term = torch.log1p(c0 * g)
    for f in fracs[:-1]:
        sched.append(torch.expm1(log_term * f) / c0)
    sched.append(g)
    return sched


# ---------------------------------------------------------------------------
# Multi-Bit-Depth Shifted-Pareto / Zipf rANS Tables for ORC Index Compression
# ---------------------------------------------------------------------------
_MODE_SPECS = [
    # Pure Zipf family: p(i) ~ (1 + i)^(-alpha)
    ("zipf", 0.0, 0.50),
    ("zipf", 0.0, 0.85),
    ("zipf", 0.0, 1.20),
    ("zipf", 0.0, 1.65),
    ("zipf", 0.0, 2.20),
    # Shifted Pareto family matched to ORC index scale c ~ ratio * 2^(b_c - 3.5)
    ("pareto", 0.25, 1.30),
    ("pareto", 0.25, 2.00),
    ("pareto", 0.50, 1.50),
    ("pareto", 0.50, 2.20),
    ("pareto", 1.00, 1.50),
    ("pareto", 1.00, 2.20),
    ("pareto", 1.00, 3.00),
    ("pareto", 2.00, 1.80),
    ("pareto", 2.00, 2.80),
]

_RANS_TABLE_CACHE = {}


def _build_rans_tables(max_bits: int = DEFAULT_MAX_BITS):
    tables = []
    for kind, ratio, alpha in _MODE_SPECS:
        cdfs, sizes, offsets = [], [], []
        for b in range(1, max_bits + 1):
            m = 1 << b
            idx = np.arange(m, dtype=np.float64)
            if kind == "zipf":
                p = (1.0 + idx) ** (-alpha)
            else:
                c_scale = max(1.0, ratio * (2.0 ** max(0.0, b - 3.5)))
                p = (1.0 + idx / c_scale) ** (-alpha)
            p = p / p.sum()
            p = np.maximum(p, 1e-8)
            p = p / p.sum()
            cdf = pmf_to_quantized_cdf(p.tolist() + [1e-9], 16)
            cdfs.append(cdf)
            sizes.append(len(cdf))
            offsets.append(0)
        tables.append((cdfs, sizes, offsets))
    return tables


def get_rans_tables(max_bits: int = DEFAULT_MAX_BITS):
    if max_bits not in _RANS_TABLE_CACHE:
        _RANS_TABLE_CACHE[max_bits] = _build_rans_tables(max_bits)
    return _RANS_TABLE_CACHE[max_bits]


def _pack_raw_variable_bits(symbols: List[int], bit_widths: List[int]) -> bytes:
    if not symbols:
        return b""
    total_bits = sum(bit_widths)
    bits_arr = np.empty(total_bits, dtype=np.uint8)
    pos = 0
    for sym, bw in zip(symbols, bit_widths):
        for sh in range(bw - 1, -1, -1):
            bits_arr[pos] = (sym >> sh) & 1
            pos += 1
    return np.packbits(bits_arr).tobytes()


class _RawBitReader:
    def __init__(self, payload: bytes):
        if payload:
            self.bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
        else:
            self.bits = np.empty(0, dtype=np.uint8)
        self.pos = 0

    def read(self, bit_widths: List[int]) -> List[int]:
        out = []
        for bw in bit_widths:
            val = 0
            for _ in range(bw):
                val = (val << 1) | int(self.bits[self.pos])
                self.pos += 1
            out.append(val)
        return out


class _RansStreamReader:
    def __init__(self, payload: bytes, table):
        self.dec = RansDecoder()
        self.dec.set_stream(payload)
        self.cdfs, self.sizes, self.offsets = table

    def read(self, bit_widths: List[int]) -> List[int]:
        if not bit_widths:
            return []
        cdf_idxs = [bw - 1 for bw in bit_widths]
        return self.dec.decode_stream(cdf_idxs, self.cdfs, self.sizes, self.offsets)


def pack_stage_symbols(symbols: List[int], bit_widths: List[int], max_bits: int = DEFAULT_MAX_BITS) -> bytes:
    if not symbols:
        return struct.pack("<BI", 0, 0)
    raw = _pack_raw_variable_bits(symbols, bit_widths)
    best_mode = 0
    best_payload = raw
    cdf_idxs = [bw - 1 for bw in bit_widths]
    tables = get_rans_tables(max_bits)
    for mode_idx, (cdfs, sizes, offsets) in enumerate(tables, start=1):
        enc = BufferedRansEncoder()
        enc.encode_with_indexes(symbols, cdf_idxs, cdfs, sizes, offsets)
        blob = enc.flush()
        if len(blob) < len(best_payload):
            best_mode = mode_idx
            best_payload = blob
    return struct.pack("<BI", best_mode, len(best_payload)) + best_payload


def make_stage_reader(mode: int, payload: bytes, max_bits: int = DEFAULT_MAX_BITS):
    if mode == 0:
        return _RawBitReader(payload)
    tables = get_rans_tables(max_bits)
    assert 1 <= mode <= len(tables), f"Invalid PRC2 mode {mode}"
    return _RansStreamReader(payload, tables[mode - 1])


# ---------------------------------------------------------------------------
# Causal KL-Matched Dynamic Chunk Partitioning & Batched GPU ORC Sampling
# ---------------------------------------------------------------------------
def partition_chunks_causal(
    kl_np: np.ndarray,
    r_cap: float = DEFAULT_R_CAP,
    margin: float = DEFAULT_MARGIN,
    max_bits: int = DEFAULT_MAX_BITS,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
) -> List[Tuple[int, int, int, float]]:
    """
    Deterministic greedy chunking driven strictly by causally known per-coord KL `kl_np`.
    Zero side information required: encoder & decoder execute identical scan on fp32 `kl_np`.
    """
    n = int(kl_np.shape[0])
    chunks: List[Tuple[int, int, int, float]] = []
    cur_start = 0
    cur_kl = 0.0
    for i in range(n):
        v = float(kl_np[i])
        if v < 0.0:
            v = 0.0
        if i > cur_start and (cur_kl + v > r_cap or (i - cur_start) >= max_chunk_len):
            bw = 0 if cur_kl < SKIP_KL_EPS else min(max_bits, max(1, int(math.ceil(cur_kl + margin))))
            chunks.append((cur_start, i, bw, cur_kl))
            cur_start = i
            cur_kl = v
        else:
            cur_kl += v
    if cur_start < n:
        bw = 0 if cur_kl < SKIP_KL_EPS else min(max_bits, max(1, int(math.ceil(cur_kl + margin))))
        chunks.append((cur_start, n, bw, cur_kl))
    return chunks


@torch.no_grad()
def draw_dynamic(
    S: torch.Tensor,
    x: Optional[torch.Tensor],
    mu: torch.Tensor,
    sd: torch.Tensor,
    old_g: torch.Tensor,
    now_g: torch.Tensor,
    mask: torch.Tensor,
    seed: int,
    reader=None,
    r_cap: float = DEFAULT_R_CAP,
    margin: float = DEFAULT_MARGIN,
    max_bits: int = DEFAULT_MAX_BITS,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
):
    def flat(y: torch.Tensor) -> torch.Tensor:
        return y.permute(0, 2, 3, 1)[mask].reshape(-1).float()

    g0 = flat(old_g.expand(-1, S.shape[1], -1, -1))
    g1 = flat(now_g.expand(-1, S.shape[1], -1, -1))
    dg = (g1 - g0).clamp_min(0.0)
    root = dg.sqrt()

    s_flat = flat(S)
    m_flat = flat(mu)
    v_flat = flat(sd).square()
    den = 1.0 + v_flat * g0
    loc = ((m_flat + v_flat * s_flat) / den) * root
    scale = (1.0 + dg * v_flat / den).sqrt()
    x_flat = flat(x) if x is not None else None

    kl_np = torch.log2(scale.clamp_min(1.0)).cpu().numpy().astype(np.float64)
    chunks = partition_chunks_causal(kl_np, r_cap=r_cap, margin=margin, max_bits=max_bits, max_chunk_len=max_chunk_len)

    dev = S.device
    n_total = s_flat.numel()
    eps_all = torch.empty(n_total, device=dev, dtype=torch.float32)

    by_bw = {}
    for st, ed, bw, ckl in chunks:
        by_bw.setdefault(bw, []).append((st, ed, ckl))

    pass_syms: List[int] = []
    pass_bws: List[int] = []
    skipped_coords = 0

    for bw in sorted(by_bw.keys()):
        group_chunks = by_bw[bw]
        if bw == 0:
            tot_len = sum(ed - st for st, ed, _ in group_chunks)
            skipped_coords += tot_len
            gen0 = torch.Generator(device=dev).manual_seed(seed + 17)
            r0 = torch.randn((tot_len,), device=dev, dtype=torch.float32, generator=gen0)
            off = 0
            for st, ed, _ in group_chunks:
                L = ed - st
                eps_all[st:ed] = r0[off:off + L]
                off += L
            continue

        B_b = len(group_chunks)
        max_len = max(ed - st for st, ed, _ in group_chunks)
        M_b = 1 << bw

        gen_pool = torch.Generator(device=dev).manual_seed(seed + bw * 997)
        pool = torch.randn((B_b, M_b, max_len), device=dev, dtype=torch.float32, generator=gen_pool)

        if reader is None:
            loc_p = torch.zeros((B_b, max_len), device=dev, dtype=torch.float32)
            scale_p = torch.ones((B_b, max_len), device=dev, dtype=torch.float32)
            x_p = torch.zeros((B_b, max_len), device=dev, dtype=torch.float32)
            root_p = torch.zeros((B_b, max_len), device=dev, dtype=torch.float32)
            valid_p = torch.zeros((B_b, max_len), device=dev, dtype=torch.float32)
            for bi, (st, ed, _) in enumerate(group_chunks):
                L = ed - st
                loc_p[bi, :L] = loc[st:ed]
                scale_p[bi, :L] = scale[st:ed]
                x_p[bi, :L] = x_flat[st:ed]
                root_p[bi, :L] = root[st:ed]
                valid_p[bi, :L] = 1.0

            shift = (loc_p - x_p * root_p).unsqueeze(1)
            diff = pool * scale_p.unsqueeze(1) + shift
            log_w = 0.5 * ((pool.square() - diff.square()) * valid_p.unsqueeze(1)).sum(dim=2)

            gen_exp = torch.Generator(device=dev).manual_seed(seed + bw * 997 + 1000003)
            r_exp = torch.empty((B_b, M_b), device=dev, dtype=torch.float32).exponential_(generator=gen_exp)
            denom = torch.arange(M_b, 0, -1, dtype=torch.float32, device=dev)
            times = (r_exp * (float(M_b) / denom)).cumsum(dim=1)
            idx_t = (log_w - times.log()).argmax(dim=1)

            idx_list = idx_t.cpu().tolist()
            pass_syms.extend(idx_list)
            pass_bws.extend([bw] * B_b)
        else:
            idx_list = reader.read([bw] * B_b)
            idx_t = torch.as_tensor(idx_list, dtype=torch.long, device=dev)

        chosen = pool[torch.arange(B_b, device=dev), idx_t]
        for bi, (st, ed, _) in enumerate(group_chunks):
            L = ed - st
            eps_all[st:ed] = chosen[bi, :L]

    next_s = s_flat + root * (loc + scale * eps_all)
    z_out = torch.zeros_like(S).permute(0, 2, 3, 1)
    z_out[mask] = next_s.reshape(-1, S.shape[1])
    stats = {
        "n_chunks": len(chunks),
        "n_coded_chunks": len(pass_bws),
        "skipped_coords": skipped_coords,
        "kl_bits": float(kl_np.sum()),
        "raw_bits": int(sum(pass_bws)),
    }
    return z_out.permute(0, 3, 1, 2).contiguous(), pass_syms, pass_bws, stats


@torch.no_grad()
def evolve_dynamic(
    codec,
    feat: torch.Tensor,
    sigma: torch.Tensor,
    seed: int,
    source: Optional[torch.Tensor] = None,
    stage_readers: Optional[list] = None,
    fracs: Tuple[float, ...] = SCHED_FRACS,
    r_cap: float = DEFAULT_R_CAP,
    margin: float = DEFAULT_MARGIN,
    max_bits: int = DEFAULT_MAX_BITS,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
):
    b, _, h, w = sigma.shape
    assert b == 1, "Bit-exact codec operates on batch size 1"
    assert (source is None) != (stage_readers is None)
    n_stages = len(fracs) if stage_readers is None else len(stage_readers)

    S = torch.zeros((b, 32, h, w), device=sigma.device, dtype=torch.float32)
    zero_ctx = S.new_zeros((b, codec.ctx_ch, h, w))
    anc = codec._anchor_mask(b, h, w, S.device, S.dtype)[:, 0].bool()
    sched = precisions(sigma, fracs=fracs)

    for stage in range(n_stages):
        g0, g1 = sched[stage], sched[stage + 1]
        reader = None if stage_readers is None else stage_readers[stage]
        prev_groups = []
        states = []
        stage_syms: List[int] = []
        stage_bws: List[int] = []
        st_agg = {"n_chunks": 0, "n_coded_chunks": 0, "skipped_coords": 0, "kl_bits": 0.0, "raw_bits": 0}

        for group in range(4):
            sl = slice(8 * group, 8 * (group + 1))
            X_g = source[:, sl] if source is not None else None
            part = None
            for p_idx, mask in enumerate([anc, ~anc]):
                ctx = zero_ctx if p_idx == 0 else codec.ckbd_convs[group](part / g1)
                mu, std = codec._predict_group_params(group, feat, prev_groups, ctx)
                new_s, syms, bws, st = draw_dynamic(
                    S[:, sl],
                    X_g,
                    mu,
                    std,
                    g0,
                    g1,
                    mask,
                    seed=seed + stage * 4099 + group * 211 + p_idx * 37,
                    reader=reader,
                    r_cap=r_cap,
                    margin=margin,
                    max_bits=max_bits,
                    max_chunk_len=max_chunk_len,
                )
                stage_syms.extend(syms)
                stage_bws.extend(bws)
                for k_st in st_agg:
                    st_agg[k_st] += st[k_st]
                part = new_s if p_idx == 0 else (part + new_s)
            states.append(part)
            prev_groups.append(part / g1)

        S = torch.cat(states, dim=1)
        sig_k = sigma if (stage == len(fracs) - 1) else g1.rsqrt()
        yield S / g1, sig_k, stage_syms, stage_bws, st_agg


@torch.no_grad()
def encode_prc2(
    codec,
    z: torch.Tensor,
    seed: int,
    rate_scale_mult: float = 1.0,
    fracs: Tuple[float, ...] = SCHED_FRACS,
    r_cap: float = DEFAULT_R_CAP,
    margin: float = DEFAULT_MARGIN,
    max_bits: int = DEFAULT_MAX_BITS,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
):
    """Encode rotated latent `z` (1, 32, H, W) into a single progressive PRC2 byte stream."""
    with _deterministic_fp32_context():
        h = codec.h_a(z)
        zh, zw = h.shape[-2:]
        H, W = z.shape[-2:]
        side = codec.entropy_bottleneck.compress(h)[0]
        h_hat = codec.entropy_bottleneck.decompress([side], (zh, zw))

        mult_u16 = int(round(rate_scale_mult * 1000.0))
        r_cap_u8 = int(round(r_cap * 10.0))
        margin_u8 = int(round(margin * 10.0))
        eff_mult = mult_u16 / 1000.0
        eff_rcap = r_cap_u8 / 10.0
        eff_margin = margin_u8 / 10.0
        feat, sigma = codec._decode_hyper_features(h_hat, (H, W), rate_scale_mult=eff_mult)

        data = bytearray(
            HEAD_PRC2.pack(
                b"PRC2", H, W, zh, zw, len(side), seed, len(fracs), max_bits, r_cap_u8, margin_u8, mult_u16
            )
        )
        data.extend(side)

        encoded = []
        ends = []
        stage_stats = []
        for ztilde, s_k, syms, bws, st in evolve_dynamic(
            codec,
            feat,
            sigma,
            seed,
            source=z,
            fracs=fracs,
            r_cap=eff_rcap,
            margin=eff_margin,
            max_bits=max_bits,
            max_chunk_len=max_chunk_len,
        ):
            stage_blob = pack_stage_symbols(syms, bws, max_bits=max_bits)
            data.extend(stage_blob)
            ends.append(len(data))
            encoded.append((ztilde, s_k))
            st["stage_bytes"] = len(stage_blob)
            st["cum_bytes"] = len(data)
            stage_stats.append(st)

        return bytes(data), ends, encoded, len(side), stage_stats


@torch.no_grad()
def decode_prc2(
    codec,
    raw: bytes,
    fracs: Tuple[float, ...] = SCHED_FRACS,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
):
    """Decode ANY valid prefix (`prefix1..prefixK`) of a PRC2 stream with zero source access."""
    sig, H, W, zh, zw, side_len, seed, k_total, max_bits, r_cap_u8, margin_u8, mult_u16 = HEAD_PRC2.unpack_from(raw)
    assert sig == b"PRC2" and zh * 4 == H and zw * 4 == W
    assert k_total == len(fracs), f"Expected K={len(fracs)}, got {k_total}"
    pos = HEAD_PRC2.size + side_len
    side_bytes = raw[HEAD_PRC2.size:pos]

    readers = []
    while pos < len(raw):
        mode, length = struct.unpack_from("<BI", raw, pos)
        pos += 5
        assert pos + length <= len(raw) and len(readers) < k_total
        readers.append(make_stage_reader(mode, raw[pos:pos + length], max_bits=max_bits))
        pos += length
    assert pos == len(raw) and len(readers) >= 1

    eff_mult = mult_u16 / 1000.0
    eff_rcap = r_cap_u8 / 10.0
    eff_margin = margin_u8 / 10.0

    with _deterministic_fp32_context():
        h_hat = codec.entropy_bottleneck.decompress([side_bytes], (zh, zw))
        feat, sigma = codec._decode_hyper_features(h_hat, (H, W), rate_scale_mult=eff_mult)
        last_z, last_sig = None, None
        for ztilde, s_k, _, _, _ in evolve_dynamic(
            codec,
            feat,
            sigma,
            seed,
            stage_readers=readers,
            fracs=fracs,
            r_cap=eff_rcap,
            margin=eff_margin,
            max_bits=max_bits,
            max_chunk_len=max_chunk_len,
        ):
            last_z, last_sig = ztilde, s_k
        return last_z, last_sig, len(readers), side_len, seed


# ---------------------------------------------------------------------------
# Pure Differentiable Progressive Conditional Gaussian KL Training Forward
# ---------------------------------------------------------------------------
def forward_train_progressive_kl(
    model,
    x: torch.Tensor,
    ode_steps: int = 1,
    draft1: bool = True,
    stage_idx: Optional[int] = None,
    stage_probs: Tuple[float, ...] = (0.20, 0.22, 0.25, 0.33),
    rate_scale_mult: float = 1.0,
    fracs: Tuple[float, ...] = SCHED_FRACS,
    real_orc_mix_seed: Optional[int] = None,
    r_cap: float = DEFAULT_R_CAP,
    margin: float = DEFAULT_MARGIN,
    max_bits: int = DEFAULT_MAX_BITS,
):
    """
    Exact, zero-coset-floor progressive Gaussian KL training pass (works for ANY batch size B >= 1):
      - When `model.encoder_frozen` is True (Stage 2 GAN), runs the encoder & bridge under no_grad.
      - Computes exact non-negative conditional KL across ALL K stages (telescoping cleanly).
      - Randomly supervises prefix stage k in {0..K-1} on every step so all prefixes R1..RK stay sharp.
      - Supports arbitrary B >= 1 when `real_orc_mix_seed` is enabled (samples per-item PRC2 via STE).
    """
    B, _, H_img, W_img = x.shape
    num_pix = float(B * H_img * W_img)
    y0 = model.encode_dcae(x)
    _, _, H, W = y0.shape
    codec = model.e8_codec

    if stage_idx is None:
        probs = torch.tensor(stage_probs, device=x.device, dtype=torch.float32)
        stage_idx = int(torch.multinomial(probs, 1).item())

    def _run_codec_bridge():
        z = model.rot(y0)
        h = codec.h_a(z)
        _, z_lik = codec.entropy_bottleneck(h)
        med = codec.entropy_bottleneck._get_medians()
        h_hat = ste_round(h - med) + med
        hyper_feat, sigma_q_sp = codec._decode_hyper_features(h_hat, (H, W), rate_scale_mult=rate_scale_mult)
        bits_hyper = -torch.log2(z_lik.clamp(min=1e-9)).sum()

        sched = precisions(sigma_q_sp, fracs=fracs)
        anc_mask = codec._anchor_mask(B, H, W, z.device, z.dtype)
        non_mask = 1.0 - anc_mask
        zero_ctx = torch.zeros((B, codec.ctx_ch, H, W), device=z.device, dtype=z.dtype)

        S_prev = torch.zeros_like(z)
        kl_stages = []
        z_tilde_stages = []
        sigma_stages = []
        inv_2ln2 = 0.5 / math.log(2.0)

        for j in range(len(fracs)):
            g0 = sched[j]
            g1 = sched[j + 1]
            dg = (g1 - g0).clamp_min(1e-8)
            root = dg.sqrt()

            eps_j = torch.randn_like(z)
            W_j = root * z + eps_j
            S_j = S_prev + root * W_j
            z_tilde_j = S_j / g1.clamp_min(1e-8)
            sig_j = sigma_q_sp if (j == len(fracs) - 1) else g1.rsqrt()

            prev_groups = []
            kl_j_total = 0.0
            for g_idx in range(4):
                sl = slice(8 * g_idx, 8 * (g_idx + 1))
                z_g = z[:, sl]
                S_prev_g = S_prev[:, sl]
                z_tilde_g = z_tilde_j[:, sl]

                mu_anc, sd_anc = codec._predict_group_params(g_idx, hyper_feat, prev_groups, zero_ctx)
                ckbd_feat = codec.ckbd_convs[g_idx](z_tilde_g * anc_mask)
                mu_non, sd_non = codec._predict_group_params(g_idx, hyper_feat, prev_groups, ckbd_feat)

                mu_g = anc_mask * mu_anc + non_mask * mu_non
                v_g = (anc_mask * sd_anc + non_mask * sd_non).square()

                den = 1.0 + v_g * g0
                m_j = root * (mu_g + v_g * S_prev_g) / den
                s2_j = 1.0 + dg * v_g / den

                kl_g = inv_2ln2 * (torch.log(s2_j) + (1.0 + (root * z_g - m_j).square()) / s2_j - 1.0)
                kl_j_total = kl_j_total + kl_g.sum()
                prev_groups.append(z_tilde_g)

            kl_stages.append(kl_j_total)
            z_tilde_stages.append(z_tilde_j)
            sigma_stages.append(sig_j)
            S_prev = S_j

        z_rec = z_tilde_stages[stage_idx]
        sig_rec = sigma_stages[stage_idx]

        # Optional real dynamic-chunk PRC2 forward via STE (works for arbitrary batch size B >= 1!)
        if real_orc_mix_seed is not None:
            with torch.no_grad():
                z_orc_list = []
                for bi in range(B):
                    z_orc_b = None
                    for idx_s, (zh, _, _, _, _) in enumerate(
                        evolve_dynamic(
                            codec,
                            hyper_feat[bi:bi + 1].detach(),
                            sigma_q_sp[bi:bi + 1].detach(),
                            seed=real_orc_mix_seed + bi * 1009,
                            source=z[bi:bi + 1].detach(),
                            fracs=fracs,
                            r_cap=r_cap,
                            margin=margin,
                            max_bits=max_bits,
                        )
                    ):
                        if idx_s == stage_idx:
                            z_orc_b = zh
                            break
                    z_orc_list.append(z_orc_b)
                z_orc = torch.cat(z_orc_list, dim=0)
            z_rec = z_orc + (z_rec - z_rec.detach())

        y_tilde = model.rot.inverse(z_rec)
        y_t_star, t_star = flow_align_closed_form(y_tilde, sig_rec)
        bpp_total = (sum(kl_stages) + bits_hyper) / num_pix
        return y_t_star, t_star, bpp_total

    if model.encoder_frozen:
        with torch.no_grad():
            y_t_star, t_star, bpp_loss = _run_codec_bridge()
    else:
        y_t_star, t_star, bpp_loss = _run_codec_bridge()

    y0_hat = model.run_flow_ode(y_t_star, t_star, ode_steps=ode_steps, draft1=draft1)
    rec_img = model.decode_dcae(y0_hat)
    lat_mse = F.mse_loss(y0_hat, y0)
    coset_zero = torch.tensor(0.0, device=x.device)
    return rec_img, bpp_loss, coset_zero, lat_mse
