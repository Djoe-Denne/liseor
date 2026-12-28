"""Multi-turn continuous KV-cache packer & 48 kHz inference engine for VoxCPM2.

Guarantees bit-exact training/inference parity across K >= 1 interleaved turns:

    [103, ref_patches, 104,
     T_0, 101, A_0, 102,
     T_1, 101, A_1, 102,
     ...
     T_{K-1}, 101, A_{K-1}, 102]

Key architectural invariant:
- In `VoxCPM2Model.forward`, `combined_embed = text_mask * text_embed + audio_mask * feat_embed`,
  and `feat_cond[t] = audio_feats[t - 1]`.
- At the `101` (`audio_start_token`) position starting Turn `k`:
  - `text_mask == 1` and `audio_mask == 0` (so `base_lm` and `residual_lm` see ONLY `text_embed(101)`).
  - Storing `zeros(1, P, D)` for `k == 0` and `A_{k-1}[-1:]` (last audio patch of Turn `k - 1`)
    for `k > 0` inside `audio_feats[:, pos_101]` feeds `Local DiT` the exact continuous boundary
    patch `cond = A_{k-1}[-1]` on the first patch of Turn `k`, eliminating inter-turn acoustic clicks!
- At inference time, when `stop_head` fires on the last patch `A_k[-1]` of Turn `k`:
  1. `A_k[-1]` is stepped into `base_lm` and `residual_lm` KV-caches,
  2. `[102] + T_{k+1} + [101]` is prefilled/stepped into both KV-caches,
  3. `prefix_feat_cond` stays `A_k[-1]`,
  4. After all `K` turns finish, all latent patches `[A_0, ..., A_{K-1}]` are decoded in ONE
     single continuous `audio_vae.decode(...)` pass at 48 kHz (zero waveform stitching!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from einops import rearrange
import numpy as np
import torch

from .tag_grammar import SceneTurnSpec

AUDIO_START_ID = 101
AUDIO_END_ID = 102
REF_START_ID = 103
REF_END_ID = 104


@dataclass
class PackedTurnTrainInput:
    """One turn's tokenized prompt and pre-encoded `[M_k, P=4, D=64]` AudioVAE patches."""

    text_ids: List[int]
    audio_patches: np.ndarray  # shape [M_k, P, D], float16 or float32


def pack_multiturn_sequence(
    ref_patches: Optional[np.ndarray],
    turns: Sequence[PackedTurnTrainInput],
    *,
    patch_size: int = 4,
    feat_dim: int = 64,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Pack `ref_patches` + `K >= 1` turns into tensors matching `VoxCPM2Model.forward`."""
    if not turns:
        raise ValueError("pack_multiturn_sequence requires at least 1 turn.")
    dev = torch.device(device)
    z1 = torch.zeros((1, patch_size, feat_dim), dtype=torch.float32, device=dev)

    text_parts: List[torch.Tensor] = []
    feat_parts: List[torch.Tensor] = []
    t_mask_parts: List[torch.Tensor] = []
    a_mask_parts: List[torch.Tensor] = []
    l_mask_parts: List[torch.Tensor] = []
    label_parts: List[torch.Tensor] = []

    def _tok(ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor(list(ids), dtype=torch.long, device=dev)

    if ref_patches is not None and len(ref_patches) > 0:
        ref_t = torch.as_tensor(ref_patches, dtype=torch.float32, device=dev)
        if ref_t.ndim != 3 or ref_t.shape[1:] != (patch_size, feat_dim):
            raise ValueError(f"Expected ref_patches [R, {patch_size}, {feat_dim}], got {tuple(ref_t.shape)}")
        r_len = int(ref_t.shape[0])
        text_parts.extend([_tok([REF_START_ID]), torch.zeros(r_len, dtype=torch.long, device=dev), _tok([REF_END_ID])])
        feat_parts.extend([z1, ref_t, z1])
        t_mask_parts.extend([torch.ones(1, device=dev), torch.zeros(r_len, device=dev), torch.ones(1, device=dev)])
        a_mask_parts.extend([torch.zeros(1, device=dev), torch.ones(r_len, device=dev), torch.zeros(1, device=dev)])
        l_mask_parts.extend([torch.zeros(1 + r_len + 1, device=dev)])
        label_parts.extend([torch.zeros(1 + r_len + 1, dtype=torch.long, device=dev)])

    prev_last_patch: torch.Tensor = z1
    for k, turn in enumerate(turns):
        t_ids = list(turn.text_ids)
        if not t_ids:
            raise ValueError(f"Turn {k} has empty text_ids.")
        a_t = torch.as_tensor(turn.audio_patches, dtype=torch.float32, device=dev)
        if a_t.ndim != 3 or a_t.shape[1:] != (patch_size, feat_dim) or a_t.shape[0] < 1:
            raise ValueError(f"Turn {k} invalid audio_patches shape: {tuple(a_t.shape)}")

        txt_len = len(t_ids)
        aud_len = int(a_t.shape[0])
        z_txt = torch.zeros((txt_len, patch_size, feat_dim), dtype=torch.float32, device=dev)
        cond_at_101 = z1 if k == 0 else prev_last_patch

        # [T_k, 101, A_k, 102]
        text_parts.extend(
            [
                _tok(t_ids),
                _tok([AUDIO_START_ID]),
                torch.zeros(aud_len, dtype=torch.long, device=dev),
                _tok([AUDIO_END_ID]),
            ]
        )
        feat_parts.extend([z_txt, cond_at_101, a_t, z1])
        t_mask_parts.extend(
            [
                torch.ones(txt_len, device=dev),
                torch.ones(1, device=dev),
                torch.zeros(aud_len, device=dev),
                torch.ones(1, device=dev),
            ]
        )
        a_mask_parts.extend(
            [
                torch.zeros(txt_len, device=dev),
                torch.zeros(1, device=dev),
                torch.ones(aud_len, device=dev),
                torch.zeros(1, device=dev),
            ]
        )
        l_mask_parts.extend(
            [
                torch.zeros(txt_len + 1, device=dev),
                torch.ones(aud_len, device=dev),
                torch.zeros(1, device=dev),
            ]
        )
        turn_lbl = torch.zeros(txt_len + 1 + aud_len + 1, dtype=torch.long, device=dev)
        turn_lbl[txt_len + 1 + aud_len - 1] = 1  # stop_flag = 1 on the last audio patch of Turn k
        label_parts.append(turn_lbl)

        prev_last_patch = a_t[-1:, :, :].clone()

    text_tokens = torch.cat(text_parts, dim=0)
    audio_feats = torch.cat(feat_parts, dim=0)
    text_mask = torch.cat(t_mask_parts, dim=0).to(torch.int32)
    audio_mask = torch.cat(a_mask_parts, dim=0).to(torch.int32)
    loss_mask = torch.cat(l_mask_parts, dim=0).to(torch.int32)
    labels = torch.cat(label_parts, dim=0)
    position_ids = torch.arange(0, text_tokens.size(0), dtype=torch.long, device=dev)

    return {
        "text_tokens": text_tokens,
        "text_mask": text_mask,
        "audio_feats": audio_feats,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "labels": labels,
    }


def collate_multiturn_batch(samples: Sequence[Dict[str, torch.Tensor]], max_len: int = 4096) -> Dict[str, torch.Tensor]:
    """Pad a list of `pack_multiturn_sequence` dicts into a `[B, T, ...]` batch."""
    if not samples:
        raise ValueError("Empty batch in collate_multiturn_batch.")
    dev = samples[0]["text_tokens"].device
    eff_max = min(max_len, max(int(s["text_tokens"].size(0)) for s in samples))

    def _pad1d(x: torch.Tensor, val: int = 0) -> torch.Tensor:
        if x.size(0) >= eff_max:
            return x[:eff_max]
        return torch.cat([x, torch.full((eff_max - x.size(0),), val, dtype=x.dtype, device=dev)], dim=0)

    def _pad3d(x: torch.Tensor) -> torch.Tensor:
        if x.size(0) >= eff_max:
            return x[:eff_max]
        pad = torch.zeros((eff_max - x.size(0),) + x.shape[1:], dtype=x.dtype, device=dev)
        return torch.cat([x, pad], dim=0)

    pos_list: List[torch.Tensor] = []
    for s in samples:
        n = min(eff_max, int(s["text_tokens"].size(0)))
        p = torch.arange(0, n, dtype=torch.long, device=dev)
        if n < eff_max:
            p = torch.cat([p, torch.zeros(eff_max - n, dtype=torch.long, device=dev)], dim=0)
        pos_list.append(p)

    return {
        "text_tokens": torch.stack([_pad1d(s["text_tokens"], 0) for s in samples], dim=0),
        "text_mask": torch.stack([_pad1d(s["text_mask"], 0) for s in samples], dim=0),
        "audio_feats": torch.stack([_pad3d(s["audio_feats"]) for s in samples], dim=0),
        "audio_mask": torch.stack([_pad1d(s["audio_mask"], 0) for s in samples], dim=0),
        "loss_mask": torch.stack([_pad1d(s["loss_mask"], 0) for s in samples], dim=0),
        "position_ids": torch.stack(pos_list, dim=0),
        "labels": torch.stack([_pad1d(s["labels"], 0) for s in samples], dim=0),
    }


def _step_text_token(
    tts_model: Any,
    token_id: int,
    scale_emb: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Step a single text/control token (`text_mask=1, audio_mask=0`) into `base_lm` & `residual_lm` KV-caches."""
    dev = tts_model.device
    tok_t = torch.tensor([token_id], dtype=torch.long, device=dev)
    t_emb = (tts_model.base_lm.embed_tokens(tok_t) * scale_emb).to(dtype)  # [1, H]
    pos_b = torch.tensor([tts_model.base_lm.kv_cache.step()], device=dev)
    lm_h = tts_model.base_lm.forward_step(t_emb, pos_b).clone().to(dtype)
    # Note: in forward(), fsq_layer is ONLY applied where audio_mask == 1! For text_mask == 1, enc_outputs stays unquantized!
    z_feat = torch.zeros_like(lm_h)
    res_in = tts_model.fusion_concat_proj(torch.cat((lm_h, z_feat), dim=-1))
    pos_r = torch.tensor([tts_model.residual_lm.kv_cache.step()], device=dev)
    res_h = tts_model.residual_lm.forward_step(res_in, pos_r).clone().to(dtype)
    return lm_h, res_h


def _step_audio_patch(
    tts_model: Any,
    patch_feat: torch.Tensor,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Step a single `[1, P, D]` audio patch (`text_mask=0, audio_mask=1`) into `base_lm` & `residual_lm` KV-caches."""
    dev = tts_model.device
    prefill_enc = getattr(tts_model, "_feat_encoder_raw", tts_model.feat_encoder)
    f_emb = tts_model.enc_to_lm_proj(prefill_enc(patch_feat.unsqueeze(1).to(dtype)))[:, 0, :].to(dtype)  # [1, H]
    pos_b = torch.tensor([tts_model.base_lm.kv_cache.step()], device=dev)
    lm_h = tts_model.base_lm.forward_step(f_emb, pos_b).clone().to(dtype)
    lm_h = tts_model.fsq_layer(lm_h).to(dtype)
    res_in = tts_model.fusion_concat_proj(torch.cat((lm_h, f_emb), dim=-1))
    pos_r = torch.tensor([tts_model.residual_lm.kv_cache.step()], device=dev)
    res_h = tts_model.residual_lm.forward_step(res_in, pos_r).clone().to(dtype)
    return lm_h, res_h


def extract_room_tone_patch(ref_feat: Optional[torch.Tensor], patch_size: int, feat_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Select the quietest natural breathing/room-tone patch `[1, P, D]` from `ref_feat` (or calm low-energy fallback)."""
    if ref_feat is not None and ref_feat.size(0) >= 2:
        # Lowest L2 variance across the 4 frames inside a patch = quietest room-tone / inter-word pause in the speaker's recording
        rf = ref_feat.to(device=device, dtype=torch.float32)
        energies = rf.var(dim=1).mean(dim=-1) + 0.15 * rf.pow(2).mean(dim=(1, 2))
        idx = int(torch.argmin(energies).item())
        return rf[idx : idx + 1].to(dtype)
    return torch.zeros((1, patch_size, feat_dim), device=device, dtype=dtype)


def _prefill_turns_into_kv_cache(
    tts_model: Any,
    ref_feat: Optional[torch.Tensor],
    history_turns: Sequence[Tuple[List[int], torch.Tensor]],
    next_turn_ids: Sequence[int],
    *,
    scale_emb: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prefill `[103, ref, 104] + history_turns[(T_j, 101, A_j, 102)...] + [T_next, 101]` cleanly into KV-caches."""
    dev = torch.device(tts_model.device)
    patch_size = int(tts_model.patch_size)
    feat_dim = int(tts_model.feat_dim)
    z1 = torch.zeros((1, patch_size, feat_dim), dtype=dtype, device=dev)

    tok_parts: List[torch.Tensor] = []
    feat_parts: List[torch.Tensor] = []
    tm_parts: List[torch.Tensor] = []
    am_parts: List[torch.Tensor] = []

    if ref_feat is not None and ref_feat.size(0) > 0:
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = tts_model._make_ref_prefix(ref_feat.float(), dev)
        tok_parts.append(ref_tokens.long())
        feat_parts.append(ref_feats.to(dtype))
        tm_parts.append(ref_t_mask.to(torch.int32))
        am_parts.append(ref_a_mask.to(torch.int32))

    for t_ids, a_patches in history_turns:
        t_seq = list(t_ids) + [AUDIO_START_ID]
        t_len = len(t_seq)
        a_len = int(a_patches.size(0))
        tok_parts.extend(
            [
                torch.tensor(t_seq, dtype=torch.long, device=dev),
                torch.zeros(a_len, dtype=torch.long, device=dev),
                torch.tensor([AUDIO_END_ID], dtype=torch.long, device=dev),
            ]
        )
        feat_parts.extend(
            [
                torch.zeros((t_len, patch_size, feat_dim), dtype=dtype, device=dev),
                a_patches.to(device=dev, dtype=dtype),
                z1,
            ]
        )
        tm_parts.extend(
            [
                torch.ones(t_len, dtype=torch.int32, device=dev),
                torch.zeros(a_len, dtype=torch.int32, device=dev),
                torch.ones(1, dtype=torch.int32, device=dev),
            ]
        )
        am_parts.extend(
            [
                torch.zeros(t_len, dtype=torch.int32, device=dev),
                torch.ones(a_len, dtype=torch.int32, device=dev),
                torch.zeros(1, dtype=torch.int32, device=dev),
            ]
        )

    nxt_seq = list(next_turn_ids) + [AUDIO_START_ID]
    nxt_len = len(nxt_seq)
    tok_parts.append(torch.tensor(nxt_seq, dtype=torch.long, device=dev))
    feat_parts.append(torch.zeros((nxt_len, patch_size, feat_dim), dtype=dtype, device=dev))
    tm_parts.append(torch.ones(nxt_len, dtype=torch.int32, device=dev))
    am_parts.append(torch.zeros(nxt_len, dtype=torch.int32, device=dev))

    init_tok = torch.cat(tok_parts, dim=0).unsqueeze(0)
    init_feat = torch.cat(feat_parts, dim=0).unsqueeze(0)
    init_t_mask = torch.cat(tm_parts, dim=0).unsqueeze(0)
    init_a_mask = torch.cat(am_parts, dim=0).unsqueeze(0)

    prefill_enc = getattr(tts_model, "_feat_encoder_raw", tts_model.feat_encoder)
    feat_embed = tts_model.enc_to_lm_proj(prefill_enc(init_feat))
    text_embed = tts_model.base_lm.embed_tokens(init_tok) * scale_emb
    combined_embed = init_t_mask.to(dtype).unsqueeze(-1) * text_embed.to(dtype) + init_a_mask.to(dtype).unsqueeze(-1) * feat_embed.to(dtype)

    enc_outputs, kv_tuple = tts_model.base_lm(inputs_embeds=combined_embed, is_causal=True)
    tts_model.base_lm.kv_cache.fill_caches(kv_tuple)
    enc_outputs = enc_outputs.to(dtype)
    enc_outputs = tts_model.fsq_layer(enc_outputs).to(dtype) * init_a_mask.to(dtype).unsqueeze(-1) + enc_outputs * init_t_mask.to(dtype).unsqueeze(-1)
    lm_hidden = enc_outputs[:, -1, :]

    res_inputs = tts_model.fusion_concat_proj(torch.cat((enc_outputs, init_a_mask.to(dtype).unsqueeze(-1) * feat_embed.to(dtype)), dim=-1))
    res_outputs, res_kv_tuple = tts_model.residual_lm(inputs_embeds=res_inputs, is_causal=True)
    tts_model.residual_lm.kv_cache.fill_caches(res_kv_tuple)
    residual_hidden = res_outputs[:, -1, :].to(dtype)
    return lm_hidden, residual_hidden


@torch.inference_mode()
def generate_multiturn_scene(
    tts_model: Any,
    turns: Sequence[SceneTurnSpec],
    *,
    reference_wav_path: Optional[str] = None,
    ref_patches_override: Optional[torch.Tensor] = None,
    cfg_value: float = 2.0,
    inference_timesteps: int = 12,
    min_patches_per_turn: int = 2,
    max_patches_per_turn: int = 500,
    ratio_cap: float = 6.5,
    enforce_exact_pause_clock: bool = True,
    max_kv_turns: int = 5,
    kv_overlap_turns: int = 2,
    teacher_force_patches: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Generate a continuous multi-turn 48 kHz scene in ONE continuous latent stream & AudioVAE decode pass.

    Automatically rolls the KV-cache window (`[ref_anchor] + last kv_overlap_turns`) whenever a long chapter
    excerpt exceeds `max_kv_turns` (kept disabled when `teacher_force_patches` is set), preventing long-horizon
    attention drift on 10..50+ turn scenes while keeping 100% seamless continuous AudioVAE decoding!
    """
    if not turns:
        raise ValueError("generate_multiturn_scene requires at least 1 turn.")

    dev = torch.device(tts_model.device)
    dtype = tts_model._dtype()
    patch_size = int(tts_model.patch_size)
    feat_dim = int(tts_model.feat_dim)
    scale_emb = float(tts_model.config.lm_config.scale_emb) if tts_model.config.lm_config.use_mup else 1.0

    # 1. Encode or accept pre-encoded speaker reference anchor `[R, P, D]`
    ref_feat: Optional[torch.Tensor] = None
    if ref_patches_override is not None:
        ref_feat = ref_patches_override.to(device=dev, dtype=dtype)
    elif reference_wav_path:
        ref_feat = tts_model._encode_wav(reference_wav_path, padding_mode="right", trim_silence_vad=False).to(
            device=dev, dtype=dtype
        )

    # 2. Initial prefill: reference prefix + Turn 0 text + `101`
    t0_ids = list(tts_model.text_tokenizer(turns[0].formatted_prompt()))
    lm_hidden, residual_hidden = _prefill_turns_into_kv_cache(
        tts_model, ref_feat, [], t0_ids, scale_emb=scale_emb, dtype=dtype
    )

    prefix_feat_cond = torch.zeros((1, patch_size, feat_dim), device=dev, dtype=dtype)
    room_patch = extract_room_tone_patch(ref_feat, patch_size, feat_dim, dev, dtype)

    all_patches: List[torch.Tensor] = []  # each [1, 1, P, D]
    completed_turns_history: List[Tuple[List[int], torch.Tensor]] = []
    active_kv_turns = 0
    turn_spans_s: List[Dict[str, Any]] = []
    dit_hiddens_per_turn: List[torch.Tensor] = []
    stop_logits_per_turn: List[torch.Tensor] = []
    cursor_patches = 0

    for k, turn in enumerate(turns):
        tk_ids = list(tts_model.text_tokenizer(turn.formatted_prompt()))
        if k > 0:
            if teacher_force_patches is None and max_kv_turns > 0 and active_kv_turns >= max_kv_turns:
                keep_hist = completed_turns_history[-max(1, kv_overlap_turns) :]
                lm_hidden, residual_hidden = _prefill_turns_into_kv_cache(
                    tts_model, ref_feat, keep_hist, tk_ids, scale_emb=scale_emb, dtype=dtype
                )
                active_kv_turns = len(keep_hist)
            else:
                # Step `[102] + T_k + [101]` into the live KV-caches first (exact training sequence order!).
                tk_seq = [AUDIO_END_ID] + tk_ids + [AUDIO_START_ID]
                for tid in tk_seq:
                    lm_hidden, residual_hidden = _step_text_token(tts_model, int(tid), scale_emb, dtype)

        spoken_tok_len = max(4, len(tts_model.text_tokenizer(turn.text)))
        turn_max_p = min(max_patches_per_turn, int(spoken_tok_len * ratio_cap + 12))
        if teacher_force_patches is not None:
            tf_k = teacher_force_patches[k].to(device=dev, dtype=dtype)
            turn_max_p = int(tf_k.size(0))

        turn_dit_h: List[torch.Tensor] = []
        turn_stop_l: List[torch.Tensor] = []
        turn_patches_list: List[torch.Tensor] = []

        # Causal leading pause clock lock (placed right after `[101]`, matching training's leading silence patches!)
        if k > 0 and enforce_exact_pause_clock and turn.exact_pause_before_ms and turn.exact_pause_before_ms > 0 and teacher_force_patches is None:
            n_pause_p = max(1, int(round(float(turn.exact_pause_before_ms) / 160.0)))
            for _ in range(n_pause_p):
                p_patch = room_patch + 0.01 * torch.randn_like(room_patch)
                all_patches.append(p_patch.unsqueeze(1))
                turn_patches_list.append(p_patch)
                prefix_feat_cond = p_patch
                lm_hidden, residual_hidden = _step_audio_patch(tts_model, p_patch, dtype)

        for i in range(turn_max_p):
            dit_h = torch.cat((tts_model.lm_to_dit_proj(lm_hidden), tts_model.res_to_dit_proj(residual_hidden)), dim=-1)
            stop_logit = tts_model.stop_head(tts_model.stop_actn(tts_model.stop_proj(lm_hidden)))

            if teacher_force_patches is not None:
                turn_dit_h.append(dit_h.detach().float().cpu())
                turn_stop_l.append(stop_logit.detach().float().cpu())
                pred_feat = teacher_force_patches[k][i : i + 1].to(device=dev, dtype=dtype)
            else:
                pred_feat = tts_model.feat_decoder(
                    mu=dit_h,
                    patch_size=patch_size,
                    cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                ).transpose(1, 2)  # [1, P, D]

            all_patches.append(pred_feat.unsqueeze(1))
            turn_patches_list.append(pred_feat)
            prefix_feat_cond = pred_feat

            # CRITICAL PARITY FIX: ALWAYS step `pred_feat` into KV-cache even on the stopping patch,
            # so Turn k+1 sees `A_k[-1]` inside the causal history identically to `VoxCPM2Model.forward`!
            stop_flag = int(stop_logit.argmax(dim=-1)[0].item())
            lm_hidden, residual_hidden = _step_audio_patch(tts_model, pred_feat, dtype)

            if teacher_force_patches is None and (i + 1) >= min_patches_per_turn and stop_flag == 1:
                break

        turn_patch_count = len(turn_patches_list)
        completed_turns_history.append((tk_ids, torch.cat(turn_patches_list, dim=0)))
        active_kv_turns += 1

        if teacher_force_patches is not None:
            dit_hiddens_per_turn.append(torch.cat(turn_dit_h, dim=0))
            stop_logits_per_turn.append(torch.cat(turn_stop_l, dim=0))

        t_start_s = round(cursor_patches * 0.160, 3)
        cursor_patches += turn_patch_count
        t_end_s = round(cursor_patches * 0.160, 3)
        turn_spans_s.append(
            {
                "turn_index": k,
                "segment_kind": turn.segment_kind,
                "instruction": turn.instruction,
                "text": turn.text,
                "exact_pause_before_ms": turn.exact_pause_before_ms,
                "patches": turn_patch_count,
                "start_s": t_start_s,
                "end_s": t_end_s,
            }
        )

    if teacher_force_patches is not None:
        return {
            "dit_hiddens_per_turn": dit_hiddens_per_turn,
            "stop_logits_per_turn": stop_logits_per_turn,
            "turn_spans": turn_spans_s,
        }

    # 3. Chunk-safe continuous 48 kHz AudioVAE decode across ALL turns & latent pauses!
    pred_seq = torch.cat(all_patches, dim=1)  # [1, T_tot, P, D]
    if hasattr(tts_model.audio_vae, "streaming_decode") and int(pred_seq.size(1)) > 60:
        wav_parts = []
        with tts_model.audio_vae.streaming_decode() as vae_dec:
            for step_i in range(0, int(pred_seq.size(1)), 16):
                chunk_p = pred_seq[:, step_i : step_i + 16, :, :]
                chunk_z = rearrange(chunk_p, "b t p d -> b d (t p)", b=1, p=patch_size)
                w_c = vae_dec.decode_chunk(chunk_z.to(torch.float32)).squeeze().detach().cpu().numpy().astype(np.float32)
                wav_parts.append(np.atleast_1d(w_c))
        wav_48k = np.concatenate(wav_parts, axis=0)
    else:
        feat_pred = rearrange(pred_seq, "b t p d -> b d (t p)", b=1, p=patch_size)
        wav_48k = tts_model.audio_vae.decode(feat_pred.to(torch.float32)).squeeze().detach().cpu().numpy().astype(np.float32)
    return {
        "wav": wav_48k,
        "sample_rate": int(tts_model.sample_rate),
        "total_patches": int(pred_seq.size(1)),
        "turn_spans": turn_spans_s,
    }
