"""Mathematical & integration tests for Step B3 RLVR (Dr.GRPO, DAPO, SAPO, 80/20 Entropy, Equal-Budget Tree-GRPO)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from track_b.config import RLVRConfig, load_rlvr_config
from track_b.rlvr import (
    AutoCurriculum,
    build_high_entropy_mask,
    compute_group_advantages,
    compute_rlvr_policy_loss,
    compute_tree_token_advantages,
    run_rlvr_training,
)
from track_b.tasks import select_tasks


def test_dr_grpo_eliminates_std_blowup_bias():
    # Two rewards differing by only 0.01 (tiny std): Vanilla GRPO explodes to +-1.0,
    # while Dr. GRPO keeps true small scale (+-0.005)
    rewards = [0.50, 0.51]
    adv_vanilla = compute_group_advantages(rewards, use_std_norm=True)
    adv_dr = compute_group_advantages(rewards, use_std_norm=False)

    assert abs(adv_vanilla[1] - 1.0) < 1e-3
    assert abs(adv_dr[1] - 0.005) < 1e-6
    assert abs(sum(adv_dr)) < 1e-6


def test_equal_budget_tree_grpo_prefix_vs_suffix_credit_assignment():
    # Stem 0 forks at token 3: branch 0 fails (0.0), branch 1 passes (1.0) -> stem mean = 0.5
    # Stem 1 forks at token 4: both fail (0.0, 0.0) -> stem mean = 0.0
    # Prompt mean = 0.25
    rewards = [0.0, 1.0, 0.0, 0.0]
    resp_lens = [6, 7, 6, 6]
    stem_ids = [0, 0, 1, 1]
    fork_pos = [3, 3, 4, 4]

    adv = compute_tree_token_advantages(rewards, resp_lens, stem_ids, fork_pos, alpha=0.5, use_std_norm=False)
    # Shared prefix of stem 0 gets Monte Carlo value (0.5 - 0.25) = +0.25
    assert torch.allclose(adv[0, :3], torch.full((3,), 0.25))
    assert torch.allclose(adv[1, :3], torch.full((3,), 0.25))
    # Shared prefix of stem 1 gets (0.0 - 0.25) = -0.25
    assert torch.allclose(adv[2, :4], torch.full((4,), -0.25))

    # Post-fork suffix cleanly differentiates winning branch 1 vs failing sibling branch 0!
    # Branch 1 suffix: (1.0 - 0.5) + 0.5*(1.0 - 0.25) = +0.875
    # Branch 0 suffix: (0.0 - 0.5) + 0.5*(0.0 - 0.25) = -0.625
    assert torch.allclose(adv[1, 3:7], torch.full((4,), 0.875))
    assert torch.allclose(adv[0, 3:6], torch.full((3,), -0.625))


def test_80_20_high_entropy_mask_selects_top_20_percent_forks():
    # 10 valid tokens with entropies [0.1, 0.2, ..., 1.0] -> top 20% = tokens 8 & 9 (0.9, 1.0)
    ent = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    mask = torch.ones_like(ent)
    he = build_high_entropy_mask(ent, mask, quantile=0.80, min_fork_entropy=0.30)
    assert he.sum().item() == 2.0
    assert he[0, 8].item() == 1.0 and he[0, 9].item() == 1.0
    assert he[0, :8].sum().item() == 0.0

    # Quantile 0.0 keeps all tokens
    full = build_high_entropy_mask(ent, mask, quantile=0.0)
    assert torch.equal(full, mask)


def test_sapo_exact_on_policy_gradient_and_asymmetric_damping():
    """Verify Qwen SAPO (arXiv:2511.20347) theorem: df/dr|_{r=1} == 1.0 for any tau_pos, tau_neg."""
    old_lp = torch.tensor([[-1.5, -2.0]])
    student_lp = old_lp.clone().detach().requires_grad_(True)
    adv = torch.tensor([[+1.0, -1.0]])
    mask = torch.ones_like(adv)

    loss, m = compute_rlvr_policy_loss(
        student_lp,
        old_lp,
        adv,
        mask,
        algo="sapo",
        token_level_loss=True,
        sapo_tau_pos=1.2,
        sapo_tau_neg=2.4,
    )
    loss.backward()
    # At r=1, dL/d(log pi_theta) = -(1/N) * f'(1) * 1 * A = -(1/2) * A -> [-0.5, +0.5]!
    expected_grad = torch.tensor([[-0.5, +0.5]])
    assert torch.allclose(student_lp.grad, expected_grad, atol=1e-5)

    # Off-policy asymmetric damping check: at r = exp(0.4) ~ 1.49, tau_neg=2.4 damps gradient MORE than tau_pos=1.2
    slp_off = (old_lp + 0.4).detach().requires_grad_(True)
    loss_off, _ = compute_rlvr_policy_loss(
        slp_off, old_lp, adv, mask, algo="sapo", token_level_loss=True, sapo_tau_pos=1.2, sapo_tau_neg=2.4
    )
    loss_off.backward()
    assert abs(slp_off.grad[0, 1].item()) < abs(slp_off.grad[0, 0].item())


def test_dapo_clip_higher_preserves_gradient_where_vanilla_grpo_clips():
    # ratio = 1.25 with positive advantage A = +1.0:
    # Vanilla GRPO clips at 1.20 -> zero gradient!
    # DAPO Clip-Higher clips at 1.28 -> preserves exact non-zero gradient!
    old_lp = torch.tensor([[-2.0]])
    log_125 = float(torch.log(torch.tensor(1.25)).item())

    slp_van = (old_lp + log_125).detach().requires_grad_(True)
    loss_van, m_van = compute_rlvr_policy_loss(
        slp_van, old_lp, torch.tensor([[1.0]]), torch.tensor([[1.0]]), algo="vanilla_grpo", clip_low=0.20, clip_high=0.20
    )
    loss_van.backward()
    assert abs(slp_van.grad.item()) == 0.0
    assert m_van["clip_or_gate_frac"] == 1.0

    slp_dapo = (old_lp + log_125).detach().requires_grad_(True)
    loss_dapo, m_dapo = compute_rlvr_policy_loss(
        slp_dapo, old_lp, torch.tensor([[1.0]]), torch.tensor([[1.0]]), algo="dapo_drgrpo", clip_low=0.20, clip_high=0.28
    )
    loss_dapo.backward()
    assert abs(slp_dapo.grad.item()) > 1.0
    assert m_dapo["clip_or_gate_frac"] == 0.0


def test_auto_curriculum_escalates_on_consecutive_perfect_groups():
    tasks = select_tasks(limit=2)
    cur = AutoCurriculum(tasks, seed=0)
    tid = tasks[0].task_id
    assert cur.scale_by_task[tid] == 1.0
    cur.update(tid, passed_count=4, group_size=4)
    assert cur.scale_by_task[tid] == 1.0
    cur.update(tid, passed_count=4, group_size=4)
    assert cur.scale_by_task[tid] == 1.35


def test_end_to_end_3_arm_rlvr_and_configs(tmp_path: Path):
    base = Path(__file__).resolve().parents[1] / "configs"
    for name in (
        "rlvr_arm1_vanilla_grpo.yaml",
        "rlvr_arm2_dapo_drgrpo_8020.yaml",
        "rlvr_arm3_sapo_tree_grpo.yaml",
        "rlvr_toy_local.yaml",
    ):
        cfg = load_rlvr_config(base / name)
        assert cfg.group_size == 4

    # Exercise all 3 RLVR arms end-to-end on TinyCausalLM (CPU, <3s)
    arms = [
        ("arm1_vanilla", "vanilla_grpo", "flat", 0.0),
        ("arm2_dapo_8020", "dapo_drgrpo", "flat", 0.80),
        ("arm3_sapo_tree", "sapo", "tree_fork", 0.80),
    ]
    for run_name, algo, rollout, ent_q in arms:
        cfg = RLVRConfig(
            run_name=run_name,
            output_dir=str(tmp_path),
            backend="toy",
            algo=algo,
            rollout_strategy=rollout,
            entropy_mask_quantile=ent_q,
            min_fork_entropy=0.01,
            dynamic_sampling=False,
            steps=2,
            prompts_per_step=1,
            group_size=4,
            max_new_tokens=16,
            micro_batch_size=2,
            ppo_epochs=2,
            learning_rate=5e-4,
        )
        hist = run_rlvr_training(cfg)
        assert len(hist) == 2
        assert all(row["updated"] for row in hist)
        assert (tmp_path / run_name / "metrics.jsonl").exists()

    # Verify ablation plotter works directly on the 3 run dirs
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from plot_rlvr_ablation import plot_rlvr_ablation

    png = plot_rlvr_ablation(tmp_path, tmp_path / "rlvr_ablation.png")
    assert png.exists() and png.stat().st_size > 5000
