"""Rectified Flow Matching + osu! playability, stream-flow, and direct-stack losses for PlacementDiT v2."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mapperatorinator.placement.schema import (
    MIN_SLIDER_SCALE_PX,
    PLAYFIELD_H,
    PLAYFIELD_W,
    compute_end_positions,
)


@dataclass
class PlacementLossWeights:
    slider_vel: float = 1.25
    jump_vec: float = 0.25
    short_dt_jump_mult: float = 2.0  # Extra precision weight on fast <=145ms streams/bursts/stacks
    bounds: float = 0.25
    curve_len: float = 0.15
    stream_flow: float = 0.15      # 2nd-order stream curvature (cos, sin) gated by t^4 (clean-end refinement only)
    stream_space: float = 0.10     # Note-to-note spacing uniformity within streams, gated by t^4
    direct_stack: float = 0.10     # Sharp L1 attraction on true direct stacks (<= 6 px in GT), gated by t^4
    vel_huber_beta: float = 0.5    # Matches v1 velocity scale so flow matching dominates over aux terms
    fine_tail_prob: float = 0.20   # Fraction of samples drawn from U(0.85, 0.999) for 2-15 px stack/stream crispness
    cfg_drop_prob: float = 0.15
    style_drop_prob: float = 0.25  # Independent mapper/tag dropout so style CFG works independently of SR


def sample_logit_normal_t(
    batch_size: int,
    device: torch.device,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    fine_tail_prob: float = 0.20,
) -> torch.Tensor:
    """SD3/Flux logit-normal mixed with a fine-detail tail U(0.85, 0.999) for razor-sharp stacks & streams."""
    u = torch.randn(batch_size, device=device) * std + mean
    t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
    if fine_tail_prob > 0.0:
        tail = torch.empty(batch_size, device=device).uniform_(0.85, 0.999)
        use_tail = torch.rand(batch_size, device=device) < float(fine_tail_prob)
        t = torch.where(use_tail, tail, t)
    return t


def compute_placement_loss(
    model,
    batch: dict[str, torch.Tensor],
    weights: PlacementLossWeights = PlacementLossWeights(),
    *,
    deterministic_t: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    disable_cfg_drop: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Rectified Flow velocity loss + differentiable osu! jump, stream-flow, and stack losses."""
    x1 = batch["target"]  # (B, N, 8)
    mask = batch["mask"]  # (B, N) bool
    is_slider = batch["is_slider"]  # (B, N) float
    is_spinner = batch["is_spinner"]  # (B, N) float
    is_odd_repeat = batch["is_odd_repeat"]  # (B, N) float
    pixel_length = batch["pixel_length"]  # (B, N) float
    dt_prev_tail = batch["dt_prev_tail"]  # (B, N) float

    bsz = x1.shape[0]
    device = x1.device
    doc_id = batch.get("doc_id")  # (B_pack, T_pack) or None
    pos_idx = batch.get("pos_idx")
    block_mask = batch.get("block_mask")

    n_songs = int(batch["global_cond"].shape[0]) if doc_id is not None else bsz
    t = (
        deterministic_t
        if deterministic_t is not None
        else sample_logit_normal_t(n_songs, device, fine_tail_prob=weights.fine_tail_prob)
    )
    x0 = noise if noise is not None else torch.randn_like(x1)
    t_tok = t[doc_id] if doc_id is not None else t[:, None].expand(bsz, x1.shape[1])  # (B, N)
    t_b = t_tok.unsqueeze(-1)  # (B, N, 1)
    x_t = (1.0 - t_b) * x0 + t_b * x1
    v_target = x1 - x0

    if disable_cfg_drop:
        cond_drop = None
        style_drop = None
    else:
        cond_drop = (torch.rand(n_songs, device=device) < weights.cfg_drop_prob) if weights.cfg_drop_prob > 0.0 else None
        style_drop = (torch.rand(n_songs, device=device) < weights.style_drop_prob) if weights.style_drop_prob > 0.0 else None

    v_pred = model(
        x_t,
        t,
        batch["obj_type"],
        batch["obj_cond"],
        batch["beat_pos"],
        batch["global_cond"],
        mask=mask,
        audio_stems=batch.get("audio_stems"),
        mapper_id=batch.get("mapper_id"),
        tag_vec=batch.get("tag_vec"),
        cond_drop_mask=cond_drop,
        style_drop_mask=style_drop,
        doc_id=doc_id,
        pos_idx=pos_idx,
        block_mask=block_mask,
    )

    # 1. Primary Rectified Flow velocity loss (float32 for numerical stability)
    v_pred_f = v_pred.float()
    v_tgt_f = v_target.float()
    valid_obj = mask.float() * (1.0 - is_spinner)
    valid_slider = mask.float() * is_slider
    beta = float(weights.vel_huber_beta)

    head_err = F.smooth_l1_loss(v_pred_f[..., 0:2], v_tgt_f[..., 0:2], reduction="none", beta=beta).mean(dim=-1)
    loss_head = (head_err * valid_obj).sum() / valid_obj.sum().clamp(min=1.0)

    slider_err = F.smooth_l1_loss(v_pred_f[..., 2:8], v_tgt_f[..., 2:8], reduction="none", beta=beta).mean(dim=-1)
    loss_slider = (slider_err * valid_slider).sum() / valid_slider.sum().clamp(min=1.0)

    # Implied clean state x1_hat = x_t + (1 - t) * v_pred.
    # Gate mild geometry terms by t^2 and fine-detail stack/stream terms by t^4 so mid-noise
    # multi-modal jump trajectories never shrink toward the conditional mean.
    x1_hat = x_t.float() + (1.0 - t_b.float()) * v_pred_f
    clean_weight = t_tok.float().pow(2)  # (B, N)
    fine_weight = t_tok.float().pow(4)   # (B, N)

    head_hat_px, end_hat_px = compute_end_positions(x1_hat, pixel_length, is_slider, is_odd_repeat)
    head_gt_px, end_gt_px = compute_end_positions(x1.float(), pixel_length, is_slider, is_odd_repeat)

    # Guard consecutive pairs/triples from ever crossing packed song boundaries
    same_doc_pair = (doc_id[:, 1:] == doc_id[:, :-1]).float() if doc_id is not None else None

    # 2. Tail-to-next-head jump vector loss
    loss_jump = x1_hat.new_tensor(0.0)
    loss_stack = x1_hat.new_tensor(0.0)
    if x1.shape[1] > 1:
        pair_valid = valid_obj[:, 1:] * valid_obj[:, :-1] * (dt_prev_tail[:, 1:] <= 1200.0).float()
        if same_doc_pair is not None:
            pair_valid = pair_valid * same_doc_pair
        step_hat_px = head_hat_px[:, 1:] - end_hat_px[:, :-1]
        step_gt_px = head_gt_px[:, 1:] - end_gt_px[:, :-1]
        cw_pair = clean_weight[:, 1:]

        if weights.jump_vec > 0.0:
            jump_err = F.smooth_l1_loss(step_hat_px / 256.0, step_gt_px / 256.0, reduction="none", beta=0.25).mean(dim=-1)
            short_boost = torch.where(
                dt_prev_tail[:, 1:] <= 145.0,
                jump_err.new_tensor(float(weights.short_dt_jump_mult)),
                jump_err.new_tensor(1.0),
            )
            w_pair = pair_valid * short_boost
            loss_jump = (jump_err * w_pair * cw_pair).sum() / w_pair.sum().clamp(min=1.0)

        # 3. Direct stack sharpness loss (pulls true GT stacks <= 6 px cleanly onto 0 px overlap)
        if weights.direct_stack > 0.0:
            gt_head_dist = torch.linalg.norm(head_gt_px[:, 1:] - head_gt_px[:, :-1], dim=-1)
            hat_head_dist = torch.sqrt((head_hat_px[:, 1:] - head_hat_px[:, :-1]).pow(2).sum(dim=-1) + 1e-4)
            stack_mask = (
                valid_obj[:, 1:]
                * valid_obj[:, :-1]
                * (dt_prev_tail[:, 1:] <= 850.0).float()
                * (gt_head_dist <= 6.0).float()
            )
            if same_doc_pair is not None:
                stack_mask = stack_mask * same_doc_pair
            if stack_mask.sum() > 0:
                stack_err = (hat_head_dist - gt_head_dist).abs() / 32.0
                loss_stack = (stack_err * stack_mask * fine_weight[:, 1:]).sum() / stack_mask.sum().clamp(min=1.0)

    # 4. 2nd-order stream curvature (angular flow) & stream spacing uniformity losses
    loss_flow = x1_hat.new_tensor(0.0)
    loss_stream_space = x1_hat.new_tensor(0.0)
    if x1.shape[1] > 2 and (weights.stream_flow > 0.0 or weights.stream_space > 0.0):
        v1_gt = head_gt_px[:, 1:-1] - end_gt_px[:, :-2]
        v2_gt = head_gt_px[:, 2:] - end_gt_px[:, 1:-1]
        v1_hat = head_hat_px[:, 1:-1] - end_hat_px[:, :-2]
        v2_hat = head_hat_px[:, 2:] - end_hat_px[:, 1:-1]

        n1_gt = torch.linalg.norm(v1_gt, dim=-1)
        n2_gt = torch.linalg.norm(v2_gt, dim=-1)

        # Active on continuous bursts / streams (both consecutive gaps <= 145 ms and moving >= 8 px)
        triple_valid = (
            valid_obj[:, :-2]
            * valid_obj[:, 1:-1]
            * valid_obj[:, 2:]
            * (dt_prev_tail[:, 1:-1] > 0.0).float()
            * (dt_prev_tail[:, 1:-1] <= 145.0).float()
            * (dt_prev_tail[:, 2:] > 0.0).float()
            * (dt_prev_tail[:, 2:] <= 145.0).float()
            * (n1_gt >= 8.0).float()
            * (n2_gt >= 8.0).float()
        )
        if same_doc_pair is not None:
            triple_valid = triple_valid * same_doc_pair[:, :-1] * same_doc_pair[:, 1:]
        t_denom = triple_valid.sum().clamp(min=1.0)
        fw_triple = fine_weight[:, 2:]

        if weights.stream_flow > 0.0 and triple_valid.sum() > 0:
            u1_gt = v1_gt / n1_gt.clamp(min=4.0).unsqueeze(-1)
            u2_gt = v2_gt / n2_gt.clamp(min=4.0).unsqueeze(-1)
            n1_hat_s = torch.sqrt(v1_hat.pow(2).sum(dim=-1) + 16.0)
            n2_hat_s = torch.sqrt(v2_hat.pow(2).sum(dim=-1) + 16.0)
            u1_hat = v1_hat / n1_hat_s.unsqueeze(-1)
            u2_hat = v2_hat / n2_hat_s.unsqueeze(-1)

            cos_gt = (u1_gt * u2_gt).sum(dim=-1)
            sin_gt = u1_gt[..., 0] * u2_gt[..., 1] - u1_gt[..., 1] * u2_gt[..., 0]
            cos_hat = (u1_hat * u2_hat).sum(dim=-1)
            sin_hat = u1_hat[..., 0] * u2_hat[..., 1] - u1_hat[..., 1] * u2_hat[..., 0]

            angle_err = (cos_hat - cos_gt).pow(2) + (sin_hat - sin_gt).pow(2)
            anti_snap = F.relu(-0.4 - cos_hat).pow(2) * (cos_gt > 0.1).float()
            loss_flow = ((angle_err + 2.0 * anti_snap) * triple_valid * fw_triple).sum() / t_denom

        if weights.stream_space > 0.0 and triple_valid.sum() > 0:
            n1_hat = torch.sqrt(v1_hat.pow(2).sum(dim=-1) + 1e-3)
            n2_hat = torch.sqrt(v2_hat.pow(2).sum(dim=-1) + 1e-3)
            diff_hat = (n2_hat - n1_hat) / 64.0
            diff_gt = (n2_gt - n1_gt) / 64.0
            sp_err = F.smooth_l1_loss(diff_hat, diff_gt, reduction="none", beta=0.25)
            loss_stream_space = (sp_err * triple_valid * fw_triple).sum() / t_denom

    # 5. Playfield bounds hinge loss
    loss_bounds = x1_hat.new_tensor(0.0)
    if weights.bounds > 0.0:
        hx = head_hat_px[..., 0]
        hy = head_hat_px[..., 1]
        head_oob = (
            F.relu(12.0 - hx) + F.relu(hx - (PLAYFIELD_W - 12.0))
            + F.relu(12.0 - hy) + F.relu(hy - (PLAYFIELD_H - 12.0))
        ) / 128.0
        oob_sum = (head_oob.pow(2) * valid_obj * clean_weight).sum()

        scale = pixel_length.clamp(min=MIN_SLIDER_SCALE_PX, max=1024.0).unsqueeze(-1)
        slider_oob = x1_hat.new_tensor(0.0)
        for k_idx in (2, 4, 6):
            pt = head_hat_px + scale * x1_hat[..., k_idx : k_idx + 2]
            pt_oob = (
                F.relu(4.0 - pt[..., 0]) + F.relu(pt[..., 0] - (PLAYFIELD_W - 4.0))
                + F.relu(4.0 - pt[..., 1]) + F.relu(pt[..., 1] - (PLAYFIELD_H - 4.0))
            ) / 128.0
            slider_oob = slider_oob + (pt_oob.pow(2) * valid_slider * clean_weight).sum()
        loss_bounds = (oob_sum + slider_oob / 3.0) / valid_obj.sum().clamp(min=1.0)

    # 6. Slider curve polyline length consistency loss
    loss_curve = x1_hat.new_tensor(0.0)
    if weights.curve_len > 0.0 and valid_slider.sum() > 0:
        u_hat = x1_hat[..., 2:8].reshape(bsz, -1, 3, 2)
        u_gt = x1.float()[..., 2:8].reshape(bsz, -1, 3, 2)
        seg_hat = (
            torch.linalg.norm(u_hat[..., 0, :], dim=-1)
            + torch.linalg.norm(u_hat[..., 1, :] - u_hat[..., 0, :], dim=-1)
            + torch.linalg.norm(u_hat[..., 2, :] - u_hat[..., 1, :], dim=-1)
        )
        seg_gt = (
            torch.linalg.norm(u_gt[..., 0, :], dim=-1)
            + torch.linalg.norm(u_gt[..., 1, :] - u_gt[..., 0, :], dim=-1)
            + torch.linalg.norm(u_gt[..., 2, :] - u_gt[..., 1, :], dim=-1)
        )
        tail_overshoot = F.relu(torch.linalg.norm(u_hat[..., 2, :], dim=-1) - 1.05).pow(2)
        curve_err = F.smooth_l1_loss(seg_hat, seg_gt, reduction="none", beta=0.2) + tail_overshoot
        loss_curve = (curve_err * valid_slider * clean_weight).sum() / valid_slider.sum().clamp(min=1.0)

    total = (
        loss_head
        + weights.slider_vel * loss_slider
        + weights.jump_vec * loss_jump
        + weights.stream_flow * loss_flow
        + weights.stream_space * loss_stream_space
        + weights.direct_stack * loss_stack
        + weights.bounds * loss_bounds
        + weights.curve_len * loss_curve
    )
    metrics = {
        "loss": float(total.detach().item()),
        "loss_head": float(loss_head.detach().item()),
        "loss_slider": float(loss_slider.detach().item()),
        "loss_jump": float(loss_jump.detach().item()),
        "loss_flow": float(loss_flow.detach().item()),
        "loss_stream_space": float(loss_stream_space.detach().item()),
        "loss_stack": float(loss_stack.detach().item()),
        "loss_bounds": float(loss_bounds.detach().item()),
        "loss_curve": float(loss_curve.detach().item()),
    }
    return total, metrics
