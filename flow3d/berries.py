"""Berry-centric 4DGS360 representation: trainable 3D ellipsoids, strictly surface-locked tangent surfels,
berry-native hierarchical motion (G(t) + shared cluster bases + per-berry rigid residuals), shared world-space
lighting, physical/instance supervision losses, Stage-2 stem spawning, and COLMAP-world export.
"""

import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import roma
import torch
import torch.nn as nn
import torch.nn.functional as F
from cuml import KMeans
from loguru import logger as guru
from pytorch3d.ops import knn_points

from flow3d.loss_utils import compute_arap_loss, compute_se3_smoothness_loss, knn
from flow3d.transforms import (
    cont_6d_to_rmat,
    dq_to_rt,
    normalize_dq,
    rmat_to_cont_6d,
    rt_to_dq,
    rt_to_mat4,
)

COLOR_EPS = 1e-3
MAX_LOG_RADII_DELTA = 0.30  # radii stay smoothly within [0.74x, 1.35x] of init
MAX_TSCALE_LOG_DELTA = 0.25  # tangent scales stay within [0.78x, 1.28x] of nominal spacing
SURFEL_NORMAL_RATIO = 0.02  # normal thickness as fraction of berry's smallest radius
SURFEL_OPACITY_FLOOR = 0.85  # watertight solid berry skin
SURFEL_SLIDE_MAX = 0.12  # max unit-sphere tangent slide around Fibonacci site
ASPECT_FREE_LIMIT = 1.35  # soft aspect penalty starts above this
COLLISION_MARGIN_R0 = 0.03  # allow slight berry-to-berry contact before repelling
STAGE4_MAX_OFFSET_R0 = 0.25  # smooth cap (~2.1 mm) on Stage-4 per-berry translation compliance residual
STAGE4_MAX_TURN_RAD = math.radians(15.0)  # smooth cap on Stage-4 per-berry rotational compliance residual
STEM_KNN = 4  # nearest berries driving each Stage-2 stem/unassigned FG Gaussian
SH_C1 = 0.4886025119
SH_C2_0 = 1.0925484306
SH_C2_1 = 0.3153915653
SH_C2_2 = 0.5462742153


def canonicalize_dq(dq):
    # enforce q_r[..., 3] >= 0 (roma uses xyzw) so small-angle DQB never suffers double-cover cancellation
    sign = torch.where(dq[..., 3:4] < 0, -1.0, 1.0)
    return dq * sign


def compose_rt(R1, t1, R2, t2):
    return R1 @ R2, torch.einsum("...ij,...j->...i", R1, t2) + t1


def fibonacci_sphere(n):
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1.0 - 2.0 * i / n
    phi = math.pi * (1.0 + 5.0 ** 0.5) * i
    r = (1.0 - z ** 2).clamp_min(0.0).sqrt()
    u = torch.stack([r * phi.cos(), r * phi.sin(), z], dim=-1)
    return F.normalize(u, dim=-1)


def build_tangent_frame(normals, twist):
    # singularity-free right-handed SO(3) tangent frame [e1, e2, n]
    use_z = normals[..., 2:3].abs() < 0.9
    ref_z = normals.new_tensor([0.0, 0.0, 1.0])
    ref_x = normals.new_tensor([1.0, 0.0, 0.0])
    ref = torch.where(use_z, ref_z, ref_x)
    t1 = F.normalize(torch.linalg.cross(ref, normals, dim=-1), dim=-1)
    t2 = torch.linalg.cross(normals, t1, dim=-1)
    ct = torch.cos(twist)[..., None]
    st = torch.sin(twist)[..., None]
    e1 = ct * t1 + st * t2
    e2 = -st * t1 + ct * t2
    return e1, e2


class BerrySet(nn.Module):
    """Trainable berry ellipsoids + berry-native hierarchical motion:
    T_b(t) = G(t) Q_b(t) E_b(t), all pinned to identity at cano_t.
    """

    def __init__(
        self,
        ids,
        cano_t,
        centers,
        rots,
        log_radii_init,
        log_radii_delta,
        vis_frac,
        r0_scene,
        global_rots,
        global_transls,
        basis_rots,
        basis_transls,
        basis_coefs,
        offsets,
        turns,
        promoted=None,
    ):
        super().__init__()
        self.register_buffer("ids", ids.long())
        self.register_buffer("cano_t", torch.as_tensor(int(cano_t), dtype=torch.long))
        self.register_buffer("centers_init", centers.detach().clone())
        self.register_buffer("rots_init", rots.detach().clone())
        self.register_buffer("log_radii_init", log_radii_init.detach().clone())
        self.register_buffer("vis_frac", vis_frac.float())
        if promoted is None:
            promoted = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        self.register_buffer("promoted", promoted.bool().to(ids.device))
        self.register_buffer("r0_scene", torch.as_tensor(float(r0_scene), dtype=torch.float32))
        self.params = nn.ParameterDict(
            {
                "centers": nn.Parameter(centers.clone()),  # (B, 3)
                "rots": nn.Parameter(rots.clone()),  # (B, 6)
                "log_radii_delta": nn.Parameter(log_radii_delta.clone()),  # (B, 3)
                "global_rots": nn.Parameter(global_rots.clone()),  # (T, 6)
                "global_transls": nn.Parameter(global_transls.clone()),  # (T, 3)
                "basis_rots": nn.Parameter(basis_rots.clone()),  # (K, T, 6)
                "basis_transls": nn.Parameter(basis_transls.clone()),  # (K, T, 3)
                "basis_coefs": nn.Parameter(basis_coefs.clone()),  # (B, K)
                "offsets": nn.Parameter(offsets.clone()),  # (B, T, 3)
                "turns": nn.Parameter(turns.clone()),  # (B, T, 3)
            }
        )

    @property
    def num_berries(self):
        return self.ids.shape[0]

    @property
    def num_frames(self):
        return self.params["global_transls"].shape[0]

    @property
    def num_bases(self):
        return self.params["basis_transls"].shape[0]

    @staticmethod
    def init_from_state_dict(state_dict, prefix="berries."):
        p = f"{prefix}params."
        b = BerrySet(
            state_dict[f"{prefix}ids"],
            int(state_dict[f"{prefix}cano_t"].item()),
            state_dict[f"{p}centers"],
            state_dict[f"{p}rots"],
            state_dict[f"{prefix}log_radii_init"],
            state_dict[f"{p}log_radii_delta"],
            state_dict[f"{prefix}vis_frac"],
            float(state_dict[f"{prefix}r0_scene"].item()),
            state_dict[f"{p}global_rots"],
            state_dict[f"{p}global_transls"],
            state_dict[f"{p}basis_rots"],
            state_dict[f"{p}basis_transls"],
            state_dict[f"{p}basis_coefs"],
            state_dict[f"{p}offsets"],
            state_dict[f"{p}turns"],
            promoted=state_dict.get(f"{prefix}promoted"),
        )
        b.centers_init.copy_(state_dict[f"{prefix}centers_init"])
        b.rots_init.copy_(state_dict[f"{prefix}rots_init"])
        return b

    def get_rotmats(self):
        return cont_6d_to_rmat(self.params["rots"])

    def get_log_radii(self):
        delta = MAX_LOG_RADII_DELTA * torch.tanh(self.params["log_radii_delta"] / MAX_LOG_RADII_DELTA)
        return self.log_radii_init + delta

    def get_radii(self):
        return self.get_log_radii().exp()

    def get_global_rt(self, ts):
        # G(t) pinned strictly to identity at cano_t
        R_raw = cont_6d_to_rmat(self.params["global_rots"][ts])  # (t, 3, 3)
        t_raw = self.params["global_transls"][ts]  # (t, 3)
        is_cano = ts == self.cano_t
        eye = torch.eye(3, device=R_raw.device, dtype=R_raw.dtype).expand_as(R_raw)
        R_g = torch.where(is_cano[:, None, None], eye, R_raw)
        t_g = torch.where(is_cano[:, None], torch.zeros_like(t_raw), t_raw)
        return R_g, t_g

    def get_basis_rt(self, ts):
        # B_k(t) pinned strictly to identity at cano_t -> (K, t, 3, 3), (K, t, 3)
        R_raw = cont_6d_to_rmat(self.params["basis_rots"][:, ts])
        t_raw = self.params["basis_transls"][:, ts]
        is_cano = ts == self.cano_t
        eye = torch.eye(3, device=R_raw.device, dtype=R_raw.dtype).expand_as(R_raw)
        R_b = torch.where(is_cano[None, :, None, None], eye, R_raw)
        t_b = torch.where(is_cano[None, :, None], torch.zeros_like(t_raw), t_raw)
        return R_b, t_b

    def get_shared_rt(self, ts):
        # Q_b(t): DQB blend of K small cluster-frame bases -> (B, t, 3, 3), (B, t, 3)
        R_k, t_k = self.get_basis_rt(ts)  # (K, t, 3, 3), (K, t, 3)
        dq_k = canonicalize_dq(rt_to_dq(R_k, t_k))  # (K, t, 8)
        w = F.softmax(self.params["basis_coefs"], dim=-1)  # (B, K)
        dq_b = torch.einsum("bk,ktd->btd", w, dq_k)
        dq_b = normalize_dq(dq_b)
        return dq_to_rt(dq_b)

    def get_effective_residuals(self, ts, cap_stage4=False):
        is_cano = ts == self.cano_t
        turns = torch.where(is_cano[None, :, None], torch.zeros_like(self.params["turns"][:, ts]), self.params["turns"][:, ts])
        offsets = torch.where(is_cano[None, :, None], torch.zeros_like(self.params["offsets"][:, ts]), self.params["offsets"][:, ts])
        if cap_stage4:
            max_off = STAGE4_MAX_OFFSET_R0 * self.r0_scene
            off_nrm = offsets.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            offsets = offsets * (max_off * torch.tanh(off_nrm / max_off) / off_nrm)
            turn_nrm = turns.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            turns = turns * (STAGE4_MAX_TURN_RAD * torch.tanh(turn_nrm / STAGE4_MAX_TURN_RAD) / turn_nrm)
        return turns, offsets

    def get_residual_rt(self, ts, cap_stage4=False):
        # Per-berry rigid compliance residual E_b(t) around canonical center c (pinned to identity at cano_t)
        c = self.params["centers"]
        turns, offsets = self.get_effective_residuals(ts, cap_stage4=cap_stage4)
        R_e = roma.rotvec_to_rotmat(turns)  # (B, t, 3, 3)
        t_e = c[:, None] + offsets - torch.einsum("btij,bj->bti", R_e, c)
        return R_e, t_e

    def get_local_transforms(self, ts):
        # L_b(t) = Q_b(t) E_b(t) in cluster-canonical frame (small transforms) -> (B, t, 3, 3), (B, t, 3)
        R_e, t_e = self.get_residual_rt(ts, cap_stage4=False)
        R_q, t_q = self.get_shared_rt(ts)
        return compose_rt(R_q, t_q, R_e, t_e)

    def transforms(self, ts, stem_tree=None):
        # Stage 2: T_b(t) = G(t) Q_b(t) E_b(t); Stage 4 (stem_tree != None): T_b(t) = T_FK(b, t) E_b(t)
        if stem_tree is not None:
            R_fk, t_fk = stem_tree.berry_fk_transforms(ts, self)
            R_e, t_e = self.get_residual_rt(ts, cap_stage4=True)
            R_w, t_w = compose_rt(R_fk, t_fk, R_e, t_e)
            return torch.cat([R_w, t_w[..., None]], dim=-1)
        R_l, t_l = self.get_local_transforms(ts)
        R_g, t_g = self.get_global_rt(ts)
        R_w, t_w = compose_rt(R_g[None], t_g[None], R_l, t_l)
        return torch.cat([R_w, t_w[..., None]], dim=-1)

    def world_poses(self, ts, stem_tree=None):
        # World ellipsoid rotation R_b(t) (B, t, 3, 3) and center c_b(t) (B, t, 3)
        R0 = self.get_rotmats()
        c0 = self.params["centers"]
        if ts is None:
            return R0[:, None], c0[:, None]
        T = self.transforms(ts, stem_tree=stem_tree)
        R_w = T[..., :3] @ R0[:, None]
        c_w = torch.einsum("btij,bj->bti", T[..., :3], c0) + T[..., 3]
        return R_w, c_w

    def compute_stem_transforms(self, ts, points_cano, k=STEM_KNN, stem_tree=None):
        # Stage 4: drive unassigned fg Gaussians by nearest stem segment FK; Stage 2: KNN DQB of nearest berries
        if stem_tree is not None:
            return stem_tree.compute_point_fk_transforms(ts, points_cano, berries=self)
        c = self.params["centers"].detach()
        k_use = min(k, c.shape[0])
        dists_sq, idxs, _ = knn_points(points_cano.detach()[None], c[None], K=k_use)
        dists_sq = dists_sq[0]  # (P, k)
        idxs = idxs[0]  # (P, k)
        sigma = 1.5 * self.r0_scene
        w = F.softmax(-dists_sq / (2.0 * sigma * sigma + 1e-8), dim=-1)  # (P, k)

        R_l, t_l = self.get_local_transforms(ts)  # (B, t, 3, 3), (B, t, 3)
        dq_l = canonicalize_dq(rt_to_dq(R_l, t_l))  # (B, t, 8)
        dq_p = (dq_l[idxs] * w[:, :, None, None]).sum(dim=1)  # (P, t, 8)
        dq_p = normalize_dq(dq_p)
        R_pl, t_pl = dq_to_rt(dq_p)
        R_g, t_g = self.get_global_rt(ts)
        R_w, t_w = compose_rt(R_g[None], t_g[None], R_pl, t_pl)
        return torch.cat([R_w, t_w[..., None]], dim=-1)

    @torch.no_grad()
    def set_residuals_for_fk(self, target_motion, stem_tree):
        # Solve compliance residuals E_b(t) in float64 so T_FK(b, t) E_b(t) matches target_motion (B, T, 3, 4)
        ts = torch.arange(self.num_frames, device=self.ids.device)
        R_fk, t_fk = stem_tree.berry_fk_transforms(ts, self)
        R_fk = R_fk.double()
        t_fk = t_fk.double()
        c = self.params["centers"].double()
        tgt_R = target_motion[..., :3, :3].double()
        tgt_t = target_motion[..., :3, 3].double()
        R_e = R_fk.transpose(-1, -2) @ tgt_R
        t_e = torch.einsum("btji,btj->bti", R_fk, tgt_t - t_fk)
        turns = roma.rotmat_to_rotvec(R_e)
        offsets = torch.einsum("btij,bj->bti", R_e, c) + t_e - c[:, None]
        turns[:, self.cano_t] = 0.0
        offsets[:, self.cano_t] = 0.0
        # Invert the smooth Stage-4 tanh cap cleanly so warm-start residuals stay inside the bounded region.
        max_off = float(STAGE4_MAX_OFFSET_R0 * self.r0_scene.item())
        off_nrm = offsets.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        off_ratio = (off_nrm / max(max_off, 1e-8)).clamp(max=0.95)
        offsets_raw = offsets * (max_off * torch.atanh(off_ratio) / off_nrm)
        turn_nrm = turns.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        turn_ratio = (turn_nrm / max(STAGE4_MAX_TURN_RAD, 1e-8)).clamp(max=0.95)
        turns_raw = turns * (STAGE4_MAX_TURN_RAD * torch.atanh(turn_ratio) / turn_nrm)
        turns_raw[:, self.cano_t] = 0.0
        offsets_raw[:, self.cano_t] = 0.0
        self.params["turns"].data.copy_(turns_raw.float())
        self.params["offsets"].data.copy_(offsets_raw.float())

    @torch.no_grad()
    def set_residuals_for_motion(self, target_motion):
        # Solve offsets & turns in float64 so T_b(t) = G(t) Q_b(t) E_b(t) matches target_motion (B, T, 3, 4) exactly.
        ts = torch.arange(self.num_frames, device=self.ids.device)
        R_g, t_g = self.get_global_rt(ts)
        R_q, t_q = self.get_shared_rt(ts)
        R_gq, t_gq = compose_rt(R_g[None].double(), t_g[None].double(), R_q.double(), t_q.double())
        c = self.params["centers"].double()
        tgt_R = target_motion[..., :3, :3].double()
        tgt_t = target_motion[..., :3, 3].double()
        R_e = R_gq.transpose(-1, -2) @ tgt_R
        t_e = torch.einsum("btji,btj->bti", R_gq, tgt_t - t_gq)
        turns = roma.rotmat_to_rotvec(R_e)
        offsets = torch.einsum("btij,bj->bti", R_e, c) + t_e - c[:, None]
        turns[:, self.cano_t] = 0.0
        offsets[:, self.cano_t] = 0.0
        self.params["turns"].data.copy_(turns.float())
        self.params["offsets"].data.copy_(offsets.float())

    @torch.no_grad()
    def subset(self, keep_idx):
        # Return a new BerrySet restricted to keep_idx (1D LongTensor on self.ids.device)
        keep_idx = keep_idx.long().to(self.ids.device)
        b = BerrySet(
            ids=self.ids[keep_idx],
            cano_t=int(self.cano_t.item()),
            centers=self.params["centers"][keep_idx].detach(),
            rots=self.params["rots"][keep_idx].detach(),
            log_radii_init=self.log_radii_init[keep_idx],
            log_radii_delta=self.params["log_radii_delta"][keep_idx].detach(),
            vis_frac=self.vis_frac[keep_idx],
            r0_scene=float(self.r0_scene.item()),
            global_rots=self.params["global_rots"].detach(),
            global_transls=self.params["global_transls"].detach(),
            basis_rots=self.params["basis_rots"].detach(),
            basis_transls=self.params["basis_transls"].detach(),
            basis_coefs=self.params["basis_coefs"][keep_idx].detach(),
            offsets=self.params["offsets"][keep_idx].detach(),
            turns=self.params["turns"][keep_idx].detach(),
            promoted=self.promoted[keep_idx],
        ).to(self.ids.device)
        b.centers_init.copy_(self.centers_init[keep_idx])
        b.rots_init.copy_(self.rots_init[keep_idx])
        return b

    @torch.no_grad()
    def extend(self, new_ids, new_centers, new_rots, new_radii, new_vis_frac, new_basis_coefs, new_offsets, new_turns):
        # Return a new BerrySet with promoted berries appended
        dev = self.ids.device
        n_new = len(new_ids)
        if n_new == 0:
            return self
        new_log_r = new_radii.clamp_min(1e-6).log().to(dev)
        b = BerrySet(
            ids=torch.cat([self.ids, new_ids.long().to(dev)], dim=0),
            cano_t=int(self.cano_t.item()),
            centers=torch.cat([self.params["centers"].detach(), new_centers.float().to(dev)], dim=0),
            rots=torch.cat([self.params["rots"].detach(), new_rots.float().to(dev)], dim=0),
            log_radii_init=torch.cat([self.log_radii_init, new_log_r], dim=0),
            log_radii_delta=torch.cat([self.params["log_radii_delta"].detach(), torch.zeros(n_new, 3, device=dev)], dim=0),
            vis_frac=torch.cat([self.vis_frac, new_vis_frac.float().to(dev)], dim=0),
            r0_scene=float(self.r0_scene.item()),
            global_rots=self.params["global_rots"].detach(),
            global_transls=self.params["global_transls"].detach(),
            basis_rots=self.params["basis_rots"].detach(),
            basis_transls=self.params["basis_transls"].detach(),
            basis_coefs=torch.cat([self.params["basis_coefs"].detach(), new_basis_coefs.float().to(dev)], dim=0),
            offsets=torch.cat([self.params["offsets"].detach(), new_offsets.float().to(dev)], dim=0),
            turns=torch.cat([self.params["turns"].detach(), new_turns.float().to(dev)], dim=0),
            promoted=torch.cat([self.promoted, torch.ones(n_new, dtype=torch.bool, device=dev)], dim=0),
        ).to(dev)
        b.centers_init.copy_(torch.cat([self.centers_init, new_centers.float().to(dev)], dim=0))
        b.rots_init.copy_(torch.cat([self.rots_init, new_rots.float().to(dev)], dim=0))
        return b


class BerrySurfels(nn.Module):
    """Fixed uniform Fibonacci surfel atlas strictly locked onto each berry ellipsoid's surface.
    Positions lie strictly on ||u|| = 1, normals are analytically locked to the ellipsoid surface,
    normal thickness is fixed ultra-thin, and opacities stay above SURFEL_OPACITY_FLOOR.
    """

    def __init__(self, berry_index, u_init, nbr_idx, base_spacing, base_colors, delta_colors, u_delta, twist, log_tscales, opacities):
        super().__init__()
        self.register_buffer("berry_index", berry_index.long())
        self.register_buffer("u_init", F.normalize(u_init.float(), dim=-1))
        self.register_buffer("nbr_idx", nbr_idx.long())
        self.register_buffer("base_spacing", torch.as_tensor(float(base_spacing), dtype=torch.float32))
        self.params = nn.ParameterDict(
            {
                "base_colors": nn.Parameter(base_colors.clone()),  # (B, 3) logit
                "delta_colors": nn.Parameter(delta_colors.clone()),  # (G, 3) logit residual
                "u_delta": nn.Parameter(u_delta.clone()),  # (G, 3) small bounded slide on unit sphere
                "twist": nn.Parameter(twist.clone()),  # (G,) in-plane tangent rotation
                "log_tscales": nn.Parameter(log_tscales.clone()),  # (G, 2) tangent log-scale delta around nominal
                "opacities": nn.Parameter(opacities.clone()),  # (G,) mapped to [SURFEL_OPACITY_FLOOR, 1.0]
            }
        )

    @property
    def num_gaussians(self):
        return self.berry_index.shape[0]

    @staticmethod
    def init_from_state_dict(state_dict, prefix="berry_gaussians."):
        p = f"{prefix}params."
        return BerrySurfels(
            state_dict[f"{prefix}berry_index"],
            state_dict[f"{prefix}u_init"],
            state_dict[f"{prefix}nbr_idx"],
            float(state_dict[f"{prefix}base_spacing"].item()),
            state_dict[f"{p}base_colors"],
            state_dict[f"{p}delta_colors"],
            state_dict[f"{p}u_delta"],
            state_dict[f"{p}twist"],
            state_dict[f"{p}log_tscales"],
            state_dict[f"{p}opacities"],
        )

    def get_unit_coords(self):
        slide = SURFEL_SLIDE_MAX * torch.tanh(self.params["u_delta"])
        return F.normalize(self.u_init + slide, dim=-1)

    def get_albedo(self):
        logits = self.params["base_colors"][self.berry_index] + self.params["delta_colors"]
        return torch.sigmoid(logits)

    def get_opacities(self):
        return SURFEL_OPACITY_FLOOR + (1.0 - SURFEL_OPACITY_FLOOR) * torch.sigmoid(self.params["opacities"])

    def get_local_geometry(self, berries):
        # Canonical berry-frame coordinates, tangent frame [e1, e2, n_loc], and world scales (G, 3)
        idx = self.berry_index
        r = berries.get_radii()[idx]  # (G, 3)
        u = self.get_unit_coords()  # (G, 3)
        pos_loc = r * u  # (G, 3)
        n_loc = F.normalize(u / r.clamp_min(1e-6), dim=-1)
        e1, e2 = build_tangent_frame(n_loc, self.params["twist"])
        frame_loc = torch.stack([e1, e2, n_loc], dim=-1)  # (G, 3, 3)

        # Exact ellipsoid radius along each tangent axis: 1 / ||e_k / r||
        r_e1 = 1.0 / (e1 / r.clamp_min(1e-6)).norm(dim=-1).clamp_min(1e-6)
        r_e2 = 1.0 / (e2 / r.clamp_min(1e-6)).norm(dim=-1).clamp_min(1e-6)
        nom = 0.52 * self.base_spacing
        t_delta = MAX_TSCALE_LOG_DELTA * torch.tanh(self.params["log_tscales"] / MAX_TSCALE_LOG_DELTA)
        s1 = nom * t_delta[:, 0].exp() * r_e1
        s2 = nom * t_delta[:, 1].exp() * r_e2
        sn = SURFEL_NORMAL_RATIO * r.min(dim=-1).values
        scales = torch.stack([s1, s2, sn], dim=-1)
        return pos_loc, frame_loc, scales

    def compute_world_geometry(self, berries, ts, stem_tree=None):
        # Returns means (G, t, 3), quats wxyz (G, t, 4), normals_w (G, t, 3), scales (G, 3)
        pos_loc, frame_loc, scales = self.get_local_geometry(berries)
        R_b, c_b = berries.world_poses(ts, stem_tree=stem_tree)  # (B, t, 3, 3), (B, t, 3)
        idx = self.berry_index
        R_g = R_b[idx]  # (G, t, 3, 3)
        means = c_b[idx] + torch.einsum("gtij,gj->gti", R_g, pos_loc)
        frame_w = R_g @ frame_loc[:, None]  # (G, t, 3, 3)
        normals_w = frame_w[..., :, 2]  # (G, t, 3)
        quats = roma.quat_xyzw_to_wxyz(roma.rotmat_to_unitquat(frame_w))
        quats = F.normalize(quats, p=2, dim=-1)
        return means, quats, normals_w, scales

    @torch.no_grad()
    def synthesize_unseen_surfels(self, berries, stem_tree, ts):
        # Synthesize photorealistic grape surfels for inferred backside berries by transferring local observed
        # berry skin textures (base_color + rotated delta_color) onto Fibonacci-160 ellipsoid surfels.
        U = stem_tree.num_unseen_berries
        device = self.u_init.device
        if U == 0:
            z = self.u_init
            return (
                z.new_zeros(0, 1, 3),
                z.new_zeros(0, 1, 4),
                z.new_zeros(0, 1, 3),
                z.new_zeros(0, 3),
                z.new_zeros(0, 3),
                z.new_zeros(0),
            )

        B_obs = self.params["base_colors"].shape[0]
        K_s = self.num_gaussians // B_obs
        cache = getattr(self, "_unseen_surfel_cache", None)
        if cache is None or cache["U"] != U or cache["device"] != device:
            gen = torch.Generator(device="cpu").manual_seed(7)
            u_fib = self.u_init[:K_s].detach().clone()  # (K_s, 3)
            # Match each unseen berry to its k=5 nearest observed berries for local cultivar appearance transfer
            c_obs = berries.params["centers"].detach()  # (B_obs, 3)
            c_u0 = stem_tree.unseen_centers_cano.detach()  # (U, 3)
            k_nn = min(5, c_obs.shape[0])
            dmat = torch.cdist(c_u0, c_obs)
            nn_idx = torch.topk(dmat, k=k_nn, largest=False, dim=-1).indices  # (U, k_nn)
            pick = torch.randint(0, k_nn, (U,), generator=gen).to(device)
            donor = nn_idx[torch.arange(U, device=device), pick]  # (U,)

            # Random SO(3) texture rotation per unseen berry mapped onto donor's Fibonacci atlas
            u_donor0 = self.u_init.reshape(B_obs, K_s, 3)[donor]  # (U, K_s, 3)
            rand_q = torch.randn((U, 4), generator=gen).to(device)
            rand_q = F.normalize(rand_q, dim=-1)
            R_tex = roma.unitquat_to_rotmat(rand_q)  # (U, 3, 3)
            u_rot = torch.einsum("uij,kj->uki", R_tex, u_fib)  # (U, K_s, 3)
            # Nearest surfel index on donor for each rotated unit point
            dots = torch.einsum("uki,uji->ukj", u_rot, u_donor0)
            tex_perm = dots.argmax(dim=-1)  # (U, K_s)

            # Subtle organic per-berry tint jitter in logit space (~ +/- 2.5% RGB)
            logit_jitter = (0.09 * torch.randn((U, 1, 3), generator=gen)).clamp(-0.15, 0.15).to(device)
            cache = {
                "U": U,
                "device": device,
                "u_fib": u_fib,
                "nn_idx": nn_idx,
                "donor": donor,
                "tex_perm": tex_perm,
                "logit_jitter": logit_jitter,
            }
            self._unseen_surfel_cache = cache

        u_fib = cache["u_fib"]  # (K_s, 3)
        donor = cache["donor"]  # (U,)
        nn_idx = cache["nn_idx"]  # (U, k_nn)
        tex_perm = cache["tex_perm"]  # (U, K_s)
        logit_jitter = cache["logit_jitter"]  # (U, 1, 3)

        R_u, c_u, r_u = stem_tree.unseen_berry_world_poses(ts, berries=berries)  # (U, t, 3, 3), (U, t, 3), (U, 3)
        t_len = c_u.shape[1]
        r_exp = r_u[:, None, :].expand(U, K_s, 3).reshape(-1, 3)  # (G_u, 3)
        u_exp = u_fib[None, :, :].expand(U, K_s, 3).reshape(-1, 3)  # (G_u, 3)
        pos_loc = r_exp * u_exp
        n_loc = F.normalize(u_exp / r_exp.clamp_min(1e-6), dim=-1)
        e1, e2 = build_tangent_frame(n_loc, torch.zeros(U * K_s, device=device))
        frame_loc = torch.stack([e1, e2, n_loc], dim=-1)  # (G_u, 3, 3)

        r_e1 = 1.0 / (e1 / r_exp.clamp_min(1e-6)).norm(dim=-1).clamp_min(1e-6)
        r_e2 = 1.0 / (e2 / r_exp.clamp_min(1e-6)).norm(dim=-1).clamp_min(1e-6)
        nom = 0.56 * self.base_spacing
        s1 = nom * r_e1
        s2 = nom * r_e2
        sn = SURFEL_NORMAL_RATIO * r_exp.min(dim=-1).values
        scales = torch.stack([s1, s2, sn], dim=-1)  # (G_u, 3)

        u_idx = torch.arange(U, device=device).repeat_interleave(K_s)
        R_g = R_u[u_idx]  # (G_u, t, 3, 3)
        means = c_u[u_idx] + torch.einsum("gtij,gj->gti", R_g, pos_loc)
        frame_w = R_g @ frame_loc[:, None]  # (G_u, t, 3, 3)
        normals_w = frame_w[..., :, 2]
        quats = roma.quat_xyzw_to_wxyz(roma.rotmat_to_unitquat(frame_w))
        quats = F.normalize(quats, p=2, dim=-1)

        # Transfer donor learned grape skin texture blended with local neighborhood base albedo
        base_obs = self.params["base_colors"].detach()  # (B_obs, 3)
        delta_obs = self.params["delta_colors"].detach().reshape(B_obs, K_s, 3)
        donor_base = base_obs[donor][:, None, :]  # (U, 1, 3)
        local_med_base = base_obs[nn_idx].median(dim=1).values[:, None, :]  # (U, 1, 3)
        donor_delta = delta_obs[donor[:, None], tex_perm]  # (U, K_s, 3)
        logits_u = 0.55 * donor_base + 0.45 * local_med_base + 0.45 * donor_delta + logit_jitter
        albedo = torch.sigmoid(logits_u).reshape(-1, 3)
        opacities = torch.full((U * K_s,), 0.985, dtype=torch.float32, device=device)
        return means, quats, normals_w, scales, albedo, opacities

    @torch.no_grad()
    def subset(self, keep_idx):
        # Return a new BerrySurfels restricted to berries in keep_idx (1D LongTensor)
        device = self.u_init.device
        keep_idx = keep_idx.long().to(device)
        B_old = self.params["base_colors"].shape[0]
        K_s = self.num_gaussians // B_old
        B_new = len(keep_idx)
        sel_g = (keep_idx[:, None] * K_s + torch.arange(K_s, device=device)[None, :]).reshape(-1)
        new_bidx = torch.arange(B_new, device=device).repeat_interleave(K_s)
        # Re-index per-berry neighbor indices within each kept berry's K_s block
        nbr_local = (self.nbr_idx[sel_g] % K_s) + new_bidx[:, None] * K_s
        return BerrySurfels(
            berry_index=new_bidx,
            u_init=self.u_init[sel_g],
            nbr_idx=nbr_local,
            base_spacing=float(self.base_spacing.item()),
            base_colors=self.params["base_colors"][keep_idx].detach(),
            delta_colors=self.params["delta_colors"][sel_g].detach(),
            u_delta=self.params["u_delta"][sel_g].detach(),
            twist=self.params["twist"][sel_g].detach(),
            log_tscales=self.params["log_tscales"][sel_g].detach(),
            opacities=self.params["opacities"][sel_g].detach(),
        ).to(device)

    @torch.no_grad()
    def extend(self, new_base_colors):
        # Return a new BerrySurfels with Fibonacci surfel shells appended for new berries
        device = self.u_init.device
        n_new = int(new_base_colors.shape[0])
        if n_new == 0:
            return self
        B_old = self.params["base_colors"].shape[0]
        K_s = self.num_gaussians // B_old
        u_single = self.u_init[:K_s].detach().clone()
        nbr_single = (self.nbr_idx[:K_s] % K_s).detach().clone()
        new_bidx = (B_old + torch.arange(n_new, device=device)).repeat_interleave(K_s)
        new_nbr = (nbr_single[None] + (B_old + torch.arange(n_new, device=device))[:, None, None] * K_s).reshape(-1, nbr_single.shape[-1])
        n_new_g = n_new * K_s
        return BerrySurfels(
            berry_index=torch.cat([self.berry_index, new_bidx], dim=0),
            u_init=torch.cat([self.u_init, u_single.repeat(n_new, 1)], dim=0),
            nbr_idx=torch.cat([self.nbr_idx, new_nbr], dim=0),
            base_spacing=float(self.base_spacing.item()),
            base_colors=torch.cat([self.params["base_colors"].detach(), new_base_colors.float().to(device)], dim=0),
            delta_colors=torch.cat([self.params["delta_colors"].detach(), torch.zeros(n_new_g, 3, device=device)], dim=0),
            u_delta=torch.cat([self.params["u_delta"].detach(), torch.zeros(n_new_g, 3, device=device)], dim=0),
            twist=torch.cat([self.params["twist"].detach(), torch.zeros(n_new_g, device=device)], dim=0),
            log_tscales=torch.cat([self.params["log_tscales"].detach(), torch.zeros(n_new_g, 2, device=device)], dim=0),
            opacities=torch.cat([self.params["opacities"].detach(), torch.zeros(n_new_g, device=device)], dim=0),
        ).to(device)


class SceneLighting(nn.Module):
    """Shared world-space degree-2 SH irradiance + 3-lobe glossy Blinn-Phong specular shading."""

    def __init__(self, sh_irrad=None, spec_dirs=None, spec_tint=None, spec_log_sharp=None):
        super().__init__()
        if sh_irrad is None:
            sh_irrad = torch.zeros(9, 3)
            sh_irrad[0] = 1.0
        if spec_dirs is None:
            spec_dirs = F.normalize(
                torch.tensor([[0.0, 0.0, 1.0], [0.5, -0.3, 0.8], [-0.5, 0.3, 0.8]], dtype=torch.float32),
                dim=-1,
            )
        if spec_tint is None:
            spec_tint = torch.full((3, 3), -3.0)
        if spec_log_sharp is None:
            spec_log_sharp = torch.full((3,), math.log(24.0))
        self.params = nn.ParameterDict(
            {
                "sh_irrad": nn.Parameter(sh_irrad.clone()),  # (9, 3)
                "spec_dirs": nn.Parameter(spec_dirs.clone()),  # (3, 3)
                "spec_tint": nn.Parameter(spec_tint.clone()),  # (3, 3)
                "spec_log_sharp": nn.Parameter(spec_log_sharp.clone()),  # (3,)
            }
        )

    @staticmethod
    def init_from_state_dict(state_dict, prefix="berry_lighting."):
        p = f"{prefix}params."
        return SceneLighting(
            state_dict[f"{p}sh_irrad"],
            state_dict[f"{p}spec_dirs"],
            state_dict[f"{p}spec_tint"],
            state_dict[f"{p}spec_log_sharp"],
        )

    def evaluate_irradiance(self, normals_w):
        nx, ny, nz = normals_w[..., 0], normals_w[..., 1], normals_w[..., 2]
        basis = torch.stack(
            [
                torch.ones_like(nx),
                SH_C1 * ny,
                SH_C1 * nz,
                SH_C1 * nx,
                SH_C2_0 * nx * ny,
                SH_C2_0 * ny * nz,
                SH_C2_1 * (3.0 * nz * nz - 1.0),
                SH_C2_0 * nx * nz,
                SH_C2_2 * (nx * nx - ny * ny),
            ],
            dim=-1,
        )  # (..., 9)
        raw = basis @ self.params["sh_irrad"]
        return 0.25 + F.softplus(raw - 0.25, beta=4.0)

    def shade(self, albedo, normals_w, means_w, cam_pos):
        # albedo (G, 3), normals_w (G, 3), means_w (G, 3), cam_pos (3,)
        irrad = self.evaluate_irradiance(normals_w)
        v_w = F.normalize(cam_pos[None] - means_w, dim=-1)  # (G, 3)
        L = F.normalize(self.params["spec_dirs"], dim=-1)  # (3, 3)
        h = F.normalize(v_w[:, None, :] + L[None, :, :], dim=-1)  # (G, 3, 3)
        ndoth = (normals_w[:, None, :] * h).sum(dim=-1).clamp_min(0.0)  # (G, 3)
        ndotl = (normals_w[:, None, :] * L[None, :, :]).sum(dim=-1).clamp_min(0.0)  # (G, 3)
        sharp = self.params["spec_log_sharp"].exp().clamp(4.0, 128.0)  # (3,)
        tint = 0.5 * torch.sigmoid(self.params["spec_tint"])  # (3, 3)
        spec_w = (ndoth ** sharp[None]) * ndotl  # (G, 3)
        spec = torch.einsum("gl,lc->gc", spec_w, tint)
        return (albedo * irrad + spec).clamp(0.0, 1.0)

    def reg_loss(self):
        sh = self.params["sh_irrad"]
        ambient_anchor = ((sh[0] - 1.0) ** 2).mean()
        higher_sh = (sh[1:] ** 2).mean()
        spec_reg = (0.5 * torch.sigmoid(self.params["spec_tint"])).pow(2).mean()
        return 0.1 * ambient_anchor + 0.02 * higher_sh + 0.05 * spec_reg


def read_berries(path, dataset):
    data = np.load(path)
    frames = np.array([int(name.split("_")[1]) for name in dataset.frame_names])
    if not np.array_equal(data["frames"], frames):
        raise ValueError(
            f"{path} has video frames {data['frames'][0]}-{data['frames'][-1]} ({len(data['frames'])}), the dataset "
            f"{frames[0]}-{frames[-1]} ({len(frames)})"
        )
    return data


def load_berries(path, dataset, cano_t=None):
    # Read berries.npz into dataset's normalized scene frame.
    # Uses berries.npz's own cano_t by default so canonical geometry aligns with fit_berries.
    data = read_berries(path, dataset)
    if cano_t is None:
        cano_t = int(data["cano_t"]) if "cano_t" in data.files else 0
    transform = dataset.transform.double()
    A = transform[:3, :3]
    b = transform[:3, 3]
    s = float(dataset.scale)

    poses = torch.from_numpy(data["poses"]).double()  # (B, T, 4, 4)
    rots = A @ poses[..., :3, :3]
    centers = (torch.einsum("ij,btj->bti", A, poses[..., :3, 3]) + b) / s
    poses_norm = rt_to_mat4(rots, centers)
    motion = poses_norm @ torch.linalg.inv(poses_norm[:, cano_t, None])  # (B, T, 4, 4)

    G_raw = torch.from_numpy(data["G"]).double()  # (T, 4, 4)
    G_rots = A @ G_raw[:, :3, :3]
    G_pos = (torch.einsum("ij,tj->ti", A, G_raw[:, :3, 3]) + b) / s
    G_poses = rt_to_mat4(G_rots, G_pos)
    G_motion = G_poses @ torch.linalg.inv(G_poses[cano_t])[None]  # (T, 4, 4)

    ids = data["ids"].astype(np.int64)
    lut = np.full(65536, -1, dtype=np.int64)
    lut[ids] = np.arange(len(ids), dtype=np.int64)
    index, rgb = [], []
    for t, frame in enumerate(data["frames"]):
        image = dataset.get_image(t).numpy()
        labels = cv2.imread(str(Path(path).parent / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
        if labels is None:
            raise FileNotFoundError(f"no berry id map {frame:06d}.png next to {path}")
        labels = lut[cv2.resize(labels, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)]
        index.append(labels[labels >= 0])
        rgb.append(image[labels >= 0])
    index, rgb = np.concatenate(index), np.concatenate(rgb)
    colors = np.tile(np.median(rgb, axis=0), (len(ids), 1))
    for k in np.unique(index):
        colors[k] = np.median(rgb[index == k], axis=0)

    r0_scene = float(data["r0"]) / s if "r0" in data.files else float(np.median(data["radii"])) / s
    visible = torch.from_numpy(data["state"] <= 2)
    return {
        "ids": torch.from_numpy(ids),
        "centers": centers[:, cano_t].float(),
        "rots": rots[:, cano_t].float(),
        "radii": torch.from_numpy(data["radii"]).float() / s,
        "motion": motion.float(),
        "G_motion": G_motion.float(),
        "visible": visible,
        "vis_frac": visible.float().mean(dim=-1),
        "colors": torch.from_numpy(colors).float().clamp(COLOR_EPS, 1.0 - COLOR_EPS),
        "cano_t": cano_t,
        "r0_scene": r0_scene,
    }


def fit_shared_cluster_bases(init, num_bases, device):
    # Fit K smooth SE(3) shared deformation bases strictly on berries' cluster-frame residuals
    # L_b(t) = G(t)^{-1} motion_b(t) using spatial+velocity K-means and weighted Procrustes.
    B, T = init["visible"].shape
    cano_t = int(init["cano_t"])
    K = min(num_bases, max(1, B // 4))

    c0 = init["centers"].double()  # (B, 3)
    G_inv = torch.linalg.inv(init["G_motion"].double())  # (T, 4, 4)
    L = G_inv[None] @ init["motion"].double()  # (B, T, 4, 4)
    c_local = torch.einsum("btij,bj->bti", L[..., :3, :3], c0) + L[..., :3, 3]  # (B, T, 3)
    disp = (c_local - c0[:, None]).reshape(B, -1).numpy()
    feats = np.concatenate([c0.numpy(), disp], axis=-1).astype(np.float32)

    km = KMeans(n_clusters=K, random_state=42)
    labels = np.asarray(km.fit_predict(feats)).astype(np.int64)
    uniq = np.unique(labels)
    K_eff = len(uniq)
    remap = {old: new for new, old in enumerate(uniq)}
    labels = np.array([remap[x] for x in labels], dtype=np.int64)

    id_rot = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    basis_rots = id_rot[None, None].repeat(K_eff, T, 1)
    basis_transls = torch.zeros(K_eff, T, 3, dtype=torch.float32)
    cluster_centers = torch.zeros(K_eff, 3, dtype=torch.float32)

    for k in range(K_eff):
        sel = torch.from_numpy(labels == k)
        pts0 = c0[sel].float()
        cluster_centers[k] = pts0.mean(dim=0)
        # Berries rotate almost rigidly with G(t) (~0.02 deg residual), so initialize sub-cluster
        # bases with pure mean cluster-frame translation (rotations start at identity, still trainable).
        for t in range(T):
            if t == cano_t:
                continue
            basis_transls[k, t] = (c_local[sel, t].float() - pts0).mean(dim=0)

    dists = torch.norm(c0.float()[:, None] - cluster_centers[None, :], dim=-1)  # (B, K_eff)
    sigma = max(float(init["r0_scene"]) * 2.5, 1e-4)
    basis_coefs = -dists / sigma
    return basis_rots.to(device), basis_transls.to(device), basis_coefs.to(device)


def init_berries_system(init, num_surfels, num_bases, device):
    B, T = init["visible"].shape
    cano_t = int(init["cano_t"])
    global_rots = rmat_to_cont_6d(init["G_motion"][:, :3, :3]).to(device)
    global_transls = init["G_motion"][:, :3, 3].to(device)
    basis_rots, basis_transls, basis_coefs = fit_shared_cluster_bases(init, num_bases, device)

    berries = BerrySet(
        ids=init["ids"].to(device),
        cano_t=cano_t,
        centers=init["centers"].to(device),
        rots=rmat_to_cont_6d(init["rots"]).to(device),
        log_radii_init=init["radii"].clamp_min(1e-6).log().to(device),
        log_radii_delta=torch.zeros(B, 3, device=device),
        vis_frac=init["vis_frac"].to(device),
        r0_scene=init["r0_scene"],
        global_rots=global_rots,
        global_transls=global_transls,
        basis_rots=basis_rots,
        basis_transls=basis_transls,
        basis_coefs=basis_coefs,
        offsets=torch.zeros(B, T, 3, device=device),
        turns=torch.zeros(B, T, 3, device=device),
    )
    berries.set_residuals_for_motion(init["motion"][..., :3, :].to(device))

    u = fibonacci_sphere(num_surfels)  # (M, 3)
    dists, nbr_single = knn(u, 6)
    base_spacing = float(dists[:, :3].mean())
    nbr_single = torch.from_numpy(nbr_single.astype(np.int64))  # (M, 6)
    offsets_idx = (torch.arange(B) * num_surfels)[:, None, None]
    nbr_idx = (nbr_single[None] + offsets_idx).reshape(-1, 6)

    index = torch.arange(B).repeat_interleave(num_surfels)
    surfels = BerrySurfels(
        berry_index=index.to(device),
        u_init=u.repeat(B, 1).to(device),
        nbr_idx=nbr_idx.to(device),
        base_spacing=base_spacing,
        base_colors=torch.logit(init["colors"]).to(device),
        delta_colors=torch.zeros(B * num_surfels, 3, device=device),
        u_delta=torch.zeros(B * num_surfels, 3, device=device),
        twist=torch.zeros(B * num_surfels, device=device),
        log_tscales=torch.zeros(B * num_surfels, 2, device=device),
        opacities=torch.zeros(B * num_surfels, device=device),
    )
    lighting = SceneLighting().to(device)
    guru.info(
        f"berry system init: {B} berries x {num_surfels} surfels = {surfels.num_gaussians} surfels, "
        f"{berries.num_bases} shared cluster bases, cano_t={cano_t}, r0_scene={init['r0_scene']:.4f}"
    )
    return berries, surfels, lighting


def berry_collision_loss(berries, ts, stem_tree=None):
    # Exact directional-radius pairwise ellipsoid non-penetration across batch frames ts
    R_bt, c_bt = berries.world_poses(ts, stem_tree=stem_tree)  # (B, t, 3, 3), (B, t, 3)
    r = berries.get_radii().clamp_min(1e-6)  # (B, 3)
    B, t_len = c_bt.shape[:2]
    r0 = berries.r0_scene

    inv_r2 = 1.0 / (r * r)  # (B, 3)
    # Quadric matrix A_bt = R diag(1/r^2) R^T -> (B, t, 3, 3)
    A = torch.einsum("btij,bj,btkj->btik", R_bt, inv_r2, R_bt)

    diff = c_bt[:, None] - c_bt[None, :]  # (B, B, t, 3)
    dist_sq = (diff * diff).sum(dim=-1)  # (B, B, t)
    triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=c_bt.device), diagonal=1)
    # Pre-filter pairs within 2.5 * sum of max radii
    r_max = r.max(dim=-1).values
    near = triu[:, :, None] & (dist_sq < ((r_max[:, None] + r_max[None, :])[:, :, None] * 1.15) ** 2)
    if not near.any():
        return c_bt.new_tensor(0.0)

    bi, bj, bt = torch.where(near)
    d_vec = diff[bi, bj, bt]  # (P, 3)
    dist = torch.sqrt((d_vec * d_vec).sum(dim=-1) + 1e-10)  # (P,)
    d_hat = d_vec / dist[:, None]
    qa_i = torch.einsum("pi,pij,pj->p", d_hat, A[bi, bt], d_hat).clamp_min(1e-8)
    qa_j = torch.einsum("pi,pij,pj->p", d_hat, A[bj, bt], d_hat).clamp_min(1e-8)
    rad_i = torch.rsqrt(qa_i)
    rad_j = torch.rsqrt(qa_j)
    margin = COLLISION_MARGIN_R0 * r0
    pen = F.relu(rad_i + rad_j - dist - margin) / r0
    return (pen * pen).sum() / (B * t_len)


def berry_interior_repulsion_loss(berries, fg_means):
    # Keep Stage-2 stem/unassigned FG Gaussians strictly outside all berry ellipsoids
    if fg_means.shape[0] == 0:
        return fg_means.new_tensor(0.0)
    c = berries.params["centers"].detach()  # (B, 3)
    R = berries.get_rotmats().detach()  # (B, 3, 3)
    r = berries.get_radii().detach().clamp_min(1e-6)  # (B, 3)
    _, nn_idx, _ = knn_points(fg_means[None], c[None], K=min(3, c.shape[0]))
    nn_idx = nn_idx[0]  # (G, k)
    diff = fg_means[:, None, :] - c[nn_idx]  # (G, k, 3)
    local = torch.einsum("gkji,gkj->gki", R[nn_idx], diff) / r[nn_idx]
    d_ellip = torch.sqrt((local * local).sum(dim=-1) + 1e-8)  # (G, k)
    pen = F.relu(1.03 - d_ellip)
    return (pen * pen).mean()


@torch.no_grad()
def canonical_ellipsoid_overlaps(berries):
    # Exact pairwise directional ellipsoid overlap and center distance at cano_t (in r0 units)
    c = berries.params["centers"].detach()  # (B, 3)
    R = berries.get_rotmats().detach()  # (B, 3, 3)
    r = berries.get_radii().detach().clamp_min(1e-6)  # (B, 3)
    B = c.shape[0]
    r0 = float(berries.r0_scene.item())
    ov = torch.zeros((B, B), device=c.device, dtype=torch.float32)
    dist_r0 = torch.cdist(c, c) / max(r0, 1e-8)
    if B < 2:
        return ov, dist_r0
    inv_r2 = 1.0 / (r * r)
    A = torch.einsum("bij,bj,bkj->bik", R, inv_r2, R)
    diff = c[:, None] - c[None, :]  # (B, B, 3)
    dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))
    triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=c.device), diagonal=1)
    r_max = r.max(dim=-1).values
    near = triu & (dist < (r_max[:, None] + r_max[None, :]) * 1.15)
    if near.any():
        bi, bj = torch.where(near)
        d_vec = diff[bi, bj]
        d_val = dist[bi, bj]
        d_hat = d_vec / d_val[:, None]
        rad_i = torch.rsqrt(torch.einsum("pi,pij,pj->p", d_hat, A[bi], d_hat).clamp_min(1e-8))
        rad_j = torch.rsqrt(torch.einsum("pi,pij,pj->p", d_hat, A[bj], d_hat).clamp_min(1e-8))
        pen = F.relu(rad_i + rad_j - d_val) / max(r0, 1e-8)
        ov[bi, bj] = pen
        ov[bj, bi] = pen
    return ov, dist_r0


def _project_ellipsoid_mask_overlap(c_w, R_w, r, w2c, K, mask_xy, mask_center, mask_r_px):
    # Project 3D ellipsoid onto 2D image and measure fraction of mask_xy inside projected ellipse
    Rc = w2c[:3, :3]
    tc = w2c[:3, 3]
    c_cam = Rc @ c_w + tc
    z = float(c_cam[2].item())
    if z <= 1e-4:
        return 0.0, False
    axes_cam = (Rc @ R_w) * r[None, :]
    Q_cam = axes_cam @ axes_cam.T
    fx, fy = float(K[0, 0].item()), float(K[1, 1].item())
    cx, cy = float(K[0, 2].item()), float(K[1, 2].item())
    u0 = fx * float(c_cam[0].item()) / z + cx
    v0 = fy * float(c_cam[1].item()) / z + cy
    J = c_w.new_tensor(
        [
            [fx / z, 0.0, -fx * float(c_cam[0].item()) / (z * z)],
            [0.0, fy / z, -fy * float(c_cam[1].item()) / (z * z)],
        ]
    )
    B_mat = J @ Q_cam @ J.T + 1e-4 * torch.eye(2, device=c_w.device, dtype=c_w.dtype)
    try:
        B_inv = torch.linalg.inv(B_mat)
    except RuntimeError:
        return 0.0, False
    ctr = c_w.new_tensor([u0, v0])
    d = mask_xy - ctr[None]
    m2 = torch.einsum("pi,ij,pj->p", d, B_inv, d)
    hit_frac = float((m2 <= 1.25).float().mean().item())
    ctr_dist = float(torch.norm(ctr - mask_center).item())
    ctr_ok = ctr_dist <= max(1.15 * mask_r_px, 6.0)
    return hit_frac, ctr_ok


@torch.no_grad()
def recenter_berries_canonical(berries, dataset, lut_ids=None, min_mask_px=15, fg=None):
    # Shift canonical centers of berries unseen at cano_t to remove constant offset bias from their visible frames.
    # Preserves world poses identically on all frames t != cano_t via exact offset compensation, and re-solves
    # canonical stems_fg positions so stems_fg stays aligned in world space before berry promotion.
    B = berries.num_berries
    T = berries.num_frames
    cano_t = int(berries.cano_t.item())
    device = berries.ids.device
    r0 = float(berries.r0_scene.item())

    ids_cur = berries.ids.detach().cpu().numpy().astype(np.int64)
    id_to_row = {int(bid): i for i, bid in enumerate(ids_cur)}
    lut_arr = np.asarray(lut_ids, dtype=np.int64) if lut_ids is not None else ids_cur

    vis_frames = [[] for _ in range(B)]
    for t in range(T):
        bmap = dataset.get_berry_id_map(t)
        if bmap is None:
            continue
        bmap_np = bmap.cpu().numpy()
        valid = bmap_np >= 0
        if not valid.any():
            continue
        u_vals, counts = np.unique(bmap_np[valid], return_counts=True)
        for u_v, cnt in zip(u_vals, counts):
            if cnt < min_mask_px or u_v >= len(lut_arr):
                continue
            row = id_to_row.get(int(lut_arr[int(u_v)]))
            if row is not None:
                vis_frames[row].append(t)

    # Capture pre-shift stems_fg world positions on non-canonical frames so we can keep stems_fg aligned
    has_fg = fg is not None and fg.num_gaussians > 0 and T > 1
    fg_pts_old = None
    fg_world_old = None
    ts_ref = None
    idxs_old = None
    w_old = None
    if has_fg:
        non_cano = [t for t in range(T) if t != cano_t]
        sel_nc = np.unique(np.linspace(0, len(non_cano) - 1, min(8, len(non_cano)), dtype=int))
        ts_ref = torch.tensor([non_cano[int(i)] for i in sel_nc], dtype=torch.long, device=device)
        fg_pts_old = fg.params["means"].detach().clone()
        tf_old = berries.compute_stem_transforms(ts_ref, fg_pts_old)  # (P, F, 3, 4)
        fg_world_old = torch.einsum("pfij,pj->pfi", tf_old[..., :3], fg_pts_old) + tf_old[..., 3]
        c_old = berries.params["centers"].detach()
        k_use = min(STEM_KNN, c_old.shape[0])
        dists_sq, idxs_old, _ = knn_points(fg_pts_old[None], c_old[None], K=k_use)
        sigma = 1.5 * berries.r0_scene
        w_old = F.softmax(-dists_sq[0] / (2.0 * sigma * sigma + 1e-8), dim=-1)

    offsets = berries.params["offsets"].detach()  # (B, T, 3)
    deltas = torch.zeros(B, 3, device=device, dtype=offsets.dtype)
    moved = 0
    shifts_r0 = []
    for b in range(B):
        if berries.promoted[b]:
            continue
        ts_b = vis_frames[b]
        if len(ts_b) < 2 or cano_t in ts_b:
            continue
        ts_t = torch.tensor(ts_b, dtype=torch.long, device=device)
        delta = torch.median(offsets[b, ts_t], dim=0).values
        norm = float(delta.norm().item())
        if norm < 0.08 * r0:
            continue
        max_shift = 2.5 * r0
        if norm > max_shift:
            delta = delta * (max_shift / norm)
        deltas[b] = delta
        berries.params["centers"].data[b] += delta
        berries.params["offsets"].data[b] -= delta[None]
        berries.params["offsets"].data[b, cano_t] = 0.0
        berries.centers_init[b].copy_(berries.params["centers"].data[b])
        moved += 1
        shifts_r0.append(float(delta.norm().item()) / max(r0, 1e-8))

    if moved > 0 and has_fg:
        p_cano = fg_pts_old + (deltas[idxs_old[0]] * w_old[:, :, None]).sum(dim=1)
        for _ in range(2):
            tf_new = berries.compute_stem_transforms(ts_ref, p_cano)
            p_inv = torch.einsum("pfji,pfj->pfi", tf_new[..., :3], fg_world_old - tf_new[..., 3])
            p_cano = torch.median(p_inv, dim=1).values
        fg.params["means"].data.copy_(p_cano)

    if moved > 0:
        guru.info(
            f"Canonical re-centering: shifted {moved}/{B} berries unseen at cano_t "
            f"(median {np.median(shifts_r0):.2f} r0, max {max(shifts_r0):.2f} r0)"
        )
    return moved


@torch.no_grad()
def merge_multiview_duplicate_berries(model, dataset, lut_ids=None, min_mask_px=15):
    # Deterministic multi-view duplicate merge: only merge non-covisible (or concentric single-frame) pairs
    # whose 3D ellipsoids reproject onto each other's 2D masks across observed frames.
    berries = model.berries
    B = berries.num_berries
    T = berries.num_frames
    device = berries.ids.device
    if B < 2:
        return {}, torch.arange(B, device=device)

    ids_cur = berries.ids.detach().cpu().numpy().astype(np.int64)
    id_to_row = {int(bid): i for i, bid in enumerate(ids_cur)}
    lut_arr = np.asarray(lut_ids, dtype=np.int64) if lut_ids is not None else ids_cur

    # Collect per-berry mask frames and 2D pixel samples
    mask_frames = [[] for _ in range(B)]
    mask_xy_cache = {}
    present = np.zeros((B, T), dtype=bool)
    for t in range(T):
        bmap = dataset.get_berry_id_map(t)
        if bmap is None:
            continue
        bmap_np = bmap.cpu().numpy()
        valid = bmap_np >= 0
        if not valid.any():
            continue
        u_vals, counts = np.unique(bmap_np[valid], return_counts=True)
        for u_v, cnt in zip(u_vals, counts):
            if cnt < min_mask_px or u_v >= len(lut_arr):
                continue
            row = id_to_row.get(int(lut_arr[int(u_v)]))
            if row is None:
                continue
            present[row, t] = True
            mask_frames[row].append(t)
            ys, xs = np.nonzero(bmap_np == int(u_v))
            if len(xs) > 120:
                step = max(1, len(xs) // 120)
                xs, ys = xs[::step], ys[::step]
            xy = torch.from_numpy(np.column_stack([xs, ys]).astype(np.float32)).to(device)
            ctr = xy.mean(dim=0)
            r_px = math.sqrt(float(cnt) / math.pi)
            mask_xy_cache[(row, t)] = (xy, ctr, r_px)

    shared = present.astype(np.int32) @ present.astype(np.int32).T
    np.fill_diagonal(shared, 0)

    ov_t, dist_t = canonical_ellipsoid_overlaps(berries)
    ov_np = ov_t.cpu().numpy()
    dist_np = dist_t.cpu().numpy()
    r0 = float(berries.r0_scene.item())

    all_ts = torch.arange(T, device=device)
    R_all, c_all = berries.world_poses(all_ts)
    r_all = berries.get_radii().detach()

    candidates = []
    for i in range(B):
        for j in range(i + 1, B):
            n_sh = int(shared[i, j])
            if n_sh >= 2:
                # Only merge co-visible pairs if they are truly concentric in 3D and 2D on the shared frames themselves
                # (e.g. one berry split into two over-segmented masks), never distinct side-by-side neighbors.
                if ov_np[i, j] < 0.85 and dist_np[i, j] >= 0.70:
                    continue
                sh_ts = np.flatnonzero(present[i] & present[j])
                d3_sh = (c_all[i, sh_ts] - c_all[j, sh_ts]).norm(dim=-1) / max(r0, 1e-8)
                if float(d3_sh.median().item()) >= 0.55:
                    continue
                d2_ratios = []
                for sh_t in sh_ts:
                    _, ci, ri = mask_xy_cache[(i, int(sh_t))]
                    _, cj, rj = mask_xy_cache[(j, int(sh_t))]
                    d2_ratios.append(float(torch.norm(ci - cj).item()) / max(ri + rj, 1e-4))
                if float(np.median(d2_ratios)) >= 0.70:
                    continue
                candidates.append((float(ov_np[i, j]), float(dist_np[i, j]), i, j, True))
                continue
            if n_sh == 1:
                if ov_np[i, j] < 1.0:
                    continue
                sh_t = int(np.flatnonzero(present[i] & present[j])[0])
                _, ci, ri = mask_xy_cache[(i, sh_t)]
                _, cj, rj = mask_xy_cache[(j, sh_t)]
                if float(torch.norm(ci - cj).item()) >= 0.65 * (ri + rj):
                    continue
            if ov_np[i, j] >= 0.70 or dist_np[i, j] < 0.85:
                candidates.append((float(ov_np[i, j]), float(dist_np[i, j]), i, j, False))
    candidates.sort(key=lambda x: (-x[0], x[1]))

    if not candidates:
        return {}, torch.arange(B, device=device)

    w2cs = dataset.w2cs.to(device)
    Ks = dataset.Ks.to(device)

    def check_dir(src_row, tgt_row):
        frames_tgt = [t for t in mask_frames[tgt_row] if not present[src_row, t]]
        if not frames_tgt:
            return 0.0, 0.0
        sel = np.linspace(0, len(frames_tgt) - 1, min(8, len(frames_tgt)), dtype=int)
        hits, c_oks = [], []
        for idx in sel:
            t = frames_tgt[int(idx)]
            xy, ctr, r_px = mask_xy_cache[(tgt_row, t)]
            hf, ok = _project_ellipsoid_mask_overlap(
                c_all[src_row, t], R_all[src_row, t], r_all[src_row], w2cs[t], Ks[t], xy, ctr, r_px
            )
            hits.append(hf)
            c_oks.append(1.0 if ok else 0.0)
        return float(np.median(hits)), float(np.mean(c_oks))

    used = set()
    drop_rows = set()
    merge_map = {}
    for ov_v, dist_v, i, j, is_covis_dup in candidates:
        if i in used or j in used:
            continue
        if is_covis_dup:
            hit_j_on_i, hit_i_on_j = 1.0, 1.0
        else:
            hit_j_on_i, cok_j_on_i = check_dir(j, i)
            hit_i_on_j, cok_i_on_j = check_dir(i, j)
            same_2d = (
                hit_j_on_i >= 0.50
                and hit_i_on_j >= 0.50
                and cok_j_on_i >= 0.50
                and cok_i_on_j >= 0.50
            )
            concentric_3d = dist_v < 0.45 and min(hit_j_on_i, hit_i_on_j) >= 0.35
            if not (same_2d or concentric_3d):
                continue
        used.add(i)
        used.add(j)
        key_i = (len(mask_frames[i]), float(berries.vis_frac[i].item()))
        key_j = (len(mask_frames[j]), float(berries.vis_frac[j].item()))
        keeper, dropped = (i, j) if key_i >= key_j else (j, i)
        drop_rows.add(dropped)
        merge_map[int(ids_cur[dropped])] = int(ids_cur[keeper])
        guru.info(
            f"Multi-view dedup merged berry {int(ids_cur[dropped])} -> {int(ids_cur[keeper])} "
            f"(ov={ov_v:.2f}r0, dist={dist_v:.2f}r0, 2D hits={hit_j_on_i:.2f}/{hit_i_on_j:.2f}, "
            f"shared={int(shared[i, j])})"
        )

    keep_idx = torch.tensor([i for i in range(B) if i not in drop_rows], dtype=torch.long, device=device)
    if drop_rows:
        model.berries = model.berries.subset(keep_idx)
        model.berry_gaussians = model.berry_gaussians.subset(keep_idx)
    return merge_map, keep_idx


def berry_regularization_losses(model, ts):
    berries = model.berries
    surfels = model.berry_gaussians
    stem_tree = getattr(model, "stem_tree", None)
    r0 = berries.r0_scene

    # 1. Collision loss (batch frames + always canonical frame so distinct neighbors separate at cano_t)
    coll = berry_collision_loss(berries, ts, stem_tree=stem_tree)
    cano_coll = berry_collision_loss(berries, berries.cano_t.view(1), stem_tree=stem_tree)

    # 2. Aspect ratio + soft geometric init anchor (relaxed for colliding & promoted berries)
    log_r = berries.get_log_radii()
    spread = log_r.max(dim=-1).values - log_r.min(dim=-1).values
    aspect = (F.relu(spread - math.log(ASPECT_FREE_LIMIT)) ** 2).mean()
    with torch.no_grad():
        ov_cano, _ = canonical_ellipsoid_overlaps(berries)
        is_colliding = ov_cano.max(dim=-1).values > 0.20
    is_prom = berries.promoted
    w_vis = 1.0 + 3.0 * (1.0 - berries.vis_frac)  # (B,)
    w_c = torch.where(is_prom, torch.zeros_like(w_vis), torch.where(is_colliding, torch.full_like(w_vis, 0.15), w_vis))
    w_r = torch.where(is_prom, torch.full_like(w_vis, 0.25), w_vis)
    w_rot = torch.where(is_prom, torch.zeros_like(w_vis), w_vis)
    c_drift = (((berries.params["centers"] - berries.centers_init) / r0) ** 2).sum(dim=-1)
    r_target = torch.where(
        is_prom[:, None],
        torch.full_like(log_r, math.log(max(float(r0.item()), 1e-6))),
        berries.log_radii_init,
    )
    r_drift = ((log_r - r_target) ** 2).sum(dim=-1)
    R_drift = ((berries.get_rotmats() - cont_6d_to_rmat(berries.rots_init)) ** 2).sum(dim=(-1, -2))
    anchor = (c_drift * w_c + 2.0 * r_drift * w_r + 0.5 * R_drift * w_rot).mean()

    # 3. Motion smoothness on total world berry trajectories + shared bases + residual size + ARAP
    all_ts = torch.arange(berries.num_frames, device=r0.device)
    R_all, c_all = berries.world_poses(all_ts, stem_tree=stem_tree)  # (B, T, 3, 3), (B, T, 3)
    c_acc = (2.0 * c_all[:, 1:-1] - c_all[:, :-2] - c_all[:, 2:]) / r0
    R_acc = 2.0 * R_all[:, 1:-1] - R_all[:, :-2] - R_all[:, 2:]
    smooth_world = c_acc.norm(dim=-1).mean() + 0.5 * R_acc.flatten(-2).norm(dim=-1).mean()
    if stem_tree is None:
        smooth_bases = compute_se3_smoothness_loss(
            berries.params["basis_rots"], berries.params["basis_transls"] / r0
        ) + compute_se3_smoothness_loss(
            berries.params["global_rots"][None], berries.params["global_transls"][None] / r0
        )
    else:
        smooth_bases = r0.new_tensor(0.0)
    if stem_tree is not None:
        eff_turns, eff_offsets = berries.get_effective_residuals(all_ts, cap_stage4=True)
        smooth_res = compute_se3_smoothness_loss(eff_turns, eff_offsets / r0)
        small_eff = (((eff_offsets / r0) ** 2).sum(dim=-1).mean() + (eff_turns ** 2).sum(dim=-1).mean())
        small_raw = (((berries.params["offsets"] / r0) ** 2).sum(dim=-1).mean() + (berries.params["turns"] ** 2).sum(dim=-1).mean())
        small_res = 0.7 * small_eff + 0.3 * small_raw
        offset_mean = r0.new_tensor(0.0)
    else:
        offsets, turns = berries.params["offsets"], berries.params["turns"]
        smooth_res = compute_se3_smoothness_loss(turns, offsets / r0)
        small_res = (((offsets / r0) ** 2).sum(dim=-1).mean() + (turns ** 2).sum(dim=-1).mean())
        offset_mean = ((offsets.mean(dim=1) / r0) ** 2).sum(dim=-1).mean()

    curve_ts = torch.arange(0, berries.num_frames, max(1, berries.num_frames // 5), device=r0.device)
    curve = berries.transforms(curve_ts, stem_tree=stem_tree)
    arap = compute_arap_loss(ts, berries.params["centers"], curve, berries.transforms(ts, stem_tree=stem_tree), 5, 1.0, 0.5) / r0

    # 4. Surfel appearance smoothness (spherical kNN on delta_colors) + slide/scale priors
    dc = surfels.params["delta_colors"]
    dc_nbr = dc[surfels.nbr_idx]  # (G, 6, 3)
    surfel_color_smooth = ((dc[:, None, :] - dc_nbr) ** 2).mean() + 0.25 * (dc ** 2).mean()
    surfel_geom_reg = (surfels.params["u_delta"] ** 2).mean() + 0.1 * (surfels.params["log_tscales"] ** 2).mean()
    light_reg = model.berry_lighting.reg_loss() if model.berry_lighting is not None else r0.new_tensor(0.0)

    return {
        "coll": coll,
        "cano_coll": cano_coll,
        "aspect": aspect,
        "anchor": anchor,
        "smooth_world": smooth_world,
        "smooth_bases": smooth_bases,
        "smooth_res": smooth_res,
        "small_res": small_res,
        "offset_mean": offset_mean,
        "arap": arap,
        "surfel_color": surfel_color_smooth,
        "surfel_geom": surfel_geom_reg,
        "light_reg": light_reg,
    }


def sample_rademacher_codes(num_berries, dim, device):
    # Unbiased unit-norm Rademacher vectors: E[e_a . e_b] = delta_ab
    signs = torch.randint(0, 2, (num_berries, dim), device=device, dtype=torch.float32) * 2.0 - 1.0
    return signs / math.sqrt(dim)


def berry_id_ownership_loss(pred_feat, berry_id_map, valid_mask, codes):
    # pred_feat: (B_batch, H, W, D), berry_id_map: (B_batch, H, W) in {-1, 0..B-1}, valid_mask: (B_batch, H, W)
    # Exact unbiased estimator of (1 - alpha_{b*})^2 + sum_{b != b*} alpha_b^2 on labeled valid pixels.
    sel = (berry_id_map >= 0) & (valid_mask > 0.5)
    if not sel.any():
        return pred_feat.new_tensor(0.0)
    target = codes[berry_id_map[sel]]  # (N_px, D)
    pred = pred_feat[sel]  # (N_px, D)
    return ((pred - target) ** 2).sum(dim=-1).mean()


@torch.no_grad()
def spawn_stage2_stem_gaussians(model, dataset, max_points=2500, alpha_thresh=0.35, device="cuda"):
    # Spawn Stage-2 unassigned FG Gaussians strictly on uncovered valid cluster pixels
    # (stems/pedicels/missed berries), outside all berry ellipsoids, filtered by multi-view
    # visual-hull consistency so spawned stem points never stick outside the cluster silhouette.
    berries = model.berries
    T = dataset.num_frames
    W, H = dataset.get_img_wh()
    sample_ts = np.linspace(0, T - 1, min(14, T), dtype=int).tolist()
    grid_x, grid_y = torch.meshgrid(
        torch.arange(W, device=device, dtype=torch.float32),
        torch.arange(H, device=device, dtype=torch.float32),
        indexing="xy",
    )

    c_cano = berries.params["centers"]  # (B, 3)
    R_cano = berries.get_rotmats()  # (B, 3, 3)
    r_cano = berries.get_radii().clamp_min(1e-6)  # (B, 3)
    r0 = float(berries.r0_scene.item())

    # Preload valid cluster/ignore masks for multi-view visual-hull consistency check
    check_ts = np.linspace(0, T - 1, min(16, T), dtype=int).tolist()
    check_cl = torch.stack([(dataset.get_mask(t) == 1) | (dataset.get_ignore_mask(t) > 0.5) for t in check_ts]).to(device)
    check_K = dataset.Ks[check_ts].to(device)
    check_w2c = dataset.w2cs[check_ts].to(device)

    pts_list, cols_list = [], []
    for t in sample_ts:
        w2c = dataset.w2cs[t].to(device)
        K = dataset.Ks[t].to(device)
        img = dataset.get_image(t).to(device)
        depth = dataset.get_depth(t).to(device)
        tri_mask = dataset.get_mask(t).to(device)
        ignore = dataset.get_ignore_mask(t).to(device)
        cluster = (tri_mask == 1) & (ignore < 0.5) & (depth > 0)
        if not cluster.any():
            continue

        rendered = model.render(t, w2c[None], K[None], (W, H), berries_only=True, return_depth=True)
        acc_b = rendered["acc"][0, ..., 0]
        uncovered = cluster & (acc_b < alpha_thresh)
        if not uncovered.any():
            continue

        # Project berry centers to 2D at frame t so each uncovered pixel anchors its depth to nearby berries
        ts_t = torch.tensor([t], device=device)
        _, c_t = berries.world_poses(ts_t)  # (B, 1, 3)
        c_t = c_t[:, 0]
        c_cam = torch.einsum("ij,bj->bi", w2c[:3, :3], c_t) + w2c[:3, 3]
        c_uv = torch.einsum("ij,bj->bi", K, c_cam)
        c_uv = c_uv[:, :2] / c_uv[:, 2:3].clamp_min(1e-6)

        px_uv = torch.stack([grid_x[uncovered], grid_y[uncovered]], dim=-1)  # (P, 2)
        _, nn2d, _ = knn_points(px_uv[None], c_uv[None], K=min(3, c_uv.shape[0]))
        nn2d = nn2d[0]  # (P, 3)
        z_ref = c_cam[nn2d, 2].mean(dim=-1)  # local berry depth at each uncovered pixel
        # Clamp noisy VDA depth tightly around local berry depth (+/- 0.75 r0)
        d_sel = depth[uncovered].clamp(z_ref - 0.75 * r0, z_ref + 0.75 * r0)

        uv1 = torch.cat([px_uv, torch.ones_like(d_sel[:, None])], dim=-1)
        cam_pts = torch.einsum("ij,pj->pi", torch.linalg.inv(K), uv1) * d_sel[:, None]
        c2w = torch.linalg.inv(w2c)
        world_pts = torch.einsum("ij,pj->pi", c2w[:3, :3], cam_pts) + c2w[:3, 3]

        dists_sq, nn_b, _ = knn_points(world_pts[None], c_t[None], K=1)
        nn_b = nn_b[0, :, 0]
        near_cluster = dists_sq[0, :, 0] < (2.2 * r0) ** 2
        if not near_cluster.any():
            continue
        world_pts = world_pts[near_cluster]
        nn_b = nn_b[near_cluster]
        cols = img[uncovered][near_cluster]

        T_bt = berries.transforms(ts_t)[:, 0]  # (B, 3, 4)
        R_bt = T_bt[nn_b, :, :3]
        t_bt = T_bt[nn_b, :, 3]
        cano_pts = torch.einsum("pji,pj->pi", R_bt, world_pts - t_bt)

        # Keep strictly outside all berry ellipsoids (> 1.05 R)
        _, nn3, _ = knn_points(cano_pts[None], c_cano[None], K=min(5, c_cano.shape[0]))
        nn3 = nn3[0]
        local = torch.einsum("pkji,pkj->pki", R_cano[nn3], cano_pts[:, None] - c_cano[nn3]) / r_cano[nn3]
        outside = local.norm(dim=-1).min(dim=-1).values > 1.05
        if outside.any():
            pts_list.append(cano_pts[outside])
            cols_list.append(cols[outside])

    if not pts_list:
        guru.warning("Stage 2 stem spawn: found 0 valid uncovered outside-berry pixels")
        return None

    pts = torch.cat(pts_list, dim=0)
    cols = torch.cat(cols_list, dim=0).clamp(COLOR_EPS, 1.0 - COLOR_EPS)
    if pts.shape[0] > max_points * 4:
        perm = torch.randperm(pts.shape[0], device=device)[: max_points * 4]
        pts = pts[perm]
        cols = cols[perm]

    # Multi-view visual-hull consistency filter: reject points that project outside cluster+ignore on >= 2 check frames
    check_ts_t = torch.tensor(check_ts, device=device)
    transfms = berries.compute_stem_transforms(check_ts_t, pts)  # (P, Tc, 3, 4)
    pts_w = torch.einsum("ptij,pj->pti", transfms[..., :3], pts) + transfms[..., 3]
    pts_cam = torch.einsum("tij,ptj->pti", check_w2c[:, :3, :3], pts_w) + check_w2c[None, :, :3, 3]
    pts_uv = torch.einsum("tij,ptj->pti", check_K, pts_cam)
    u_px = (pts_uv[..., 0] / pts_uv[..., 2].clamp_min(1e-6)).round().long()
    v_px = (pts_uv[..., 1] / pts_uv[..., 2].clamp_min(1e-6)).round().long()
    in_bounds = (pts_cam[..., 2] > 0) & (u_px >= 0) & (u_px < W) & (v_px >= 0) & (v_px < H)
    t_idx = torch.arange(len(check_ts), device=device)[None].expand_as(u_px)
    inside_cl = torch.zeros_like(in_bounds)
    inside_cl[in_bounds] = check_cl[t_idx[in_bounds], v_px[in_bounds], u_px[in_bounds]]
    consistent = inside_cl.float().mean(dim=-1) >= 0.85
    pts = pts[consistent]
    cols = cols[consistent]
    if pts.shape[0] == 0:
        guru.warning("Stage 2 stem spawn: 0 points passed multi-view visual-hull filter")
        return None

    if pts.shape[0] > max_points:
        perm = torch.randperm(pts.shape[0], device=device)[:max_points]
        pts = pts[perm]
        cols = cols[perm]

    if pts.shape[0] >= 4:
        dists_nn, _ = knn(pts, 3)
        scales = torch.from_numpy(dists_nn).to(device).mean(dim=-1, keepdim=True)
        scales = scales.clamp(0.04 * r0, 0.14 * r0).log().repeat(1, 3)
    else:
        scales = torch.full((pts.shape[0], 3), math.log(0.08 * r0), device=device)

    quats = torch.zeros(pts.shape[0], 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((pts.shape[0],), 0.25, device=device))
    guru.info(f"Stage 2 stem spawn: initialized {pts.shape[0]} visual-hull-consistent outside-berry stem Gaussians")
    return {
        "means": pts,
        "quats": quats,
        "scales": scales,
        "colors": torch.logit(cols),
        "opacities": opacities,
    }


def _ellipsoid_clearance_ok(c_cand, r_cand, c_exist, R_exist, r_exist, r0, max_ov_r0=0.45):
    # Return True if spherical candidate (c_cand, r_cand) has directional overlap <= max_ov_r0 with all existing berries
    if c_exist.shape[0] == 0:
        return True
    diff = c_cand[None] - c_exist  # (B, 3)
    dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))
    r_max = r_exist.max(dim=-1).values
    near = dist < (r_max + r_cand) * 1.1
    if not near.any():
        return True
    d_vec = diff[near]
    d_val = dist[near]
    d_hat = d_vec / d_val[:, None]
    R_n = R_exist[near]
    r_n = r_exist[near].clamp_min(1e-6)
    loc_d = torch.einsum("pji,pj->pi", R_n, d_hat) / r_n
    rad_e = torch.rsqrt((loc_d * loc_d).sum(dim=-1).clamp_min(1e-8))
    ov = (rad_e + r_cand - d_val) / max(r0, 1e-8)
    return bool((ov <= max_ov_r0).all().item())


@torch.no_grad()
def _warp_world_to_cano(berries, t, pts_world, c_t=None):
    # Invert BerrySet stem motion at frame t using nearest berry + 1 fixed-point step
    device = pts_world.device
    ts_t = torch.tensor([int(t)], device=device)
    if c_t is None:
        _, c_t = berries.world_poses(ts_t)
        c_t = c_t[:, 0]
    _, nn_b, _ = knn_points(pts_world[None], c_t[None], K=1)
    nn_b = nn_b[0, :, 0]
    T_bt = berries.transforms(ts_t)[:, 0]  # (B, 3, 4)
    p_cano = torch.einsum("pji,pj->pi", T_bt[nn_b, :, :3], pts_world - T_bt[nn_b, :, 3])
    # Refine once with exact kNN DQB stem transform
    T_p = berries.compute_stem_transforms(ts_t, p_cano)[:, 0]  # (P, 3, 4)
    p_cano = torch.einsum("pji,pj->pi", T_p[:, :, :3], pts_world - T_p[:, :, 3])
    return p_cano


@torch.no_grad()
def propose_missed_berries(model, dataset, max_promote=60, device="cuda"):
    # Hybrid 2D+3D visible berry discovery inside 4DGS:
    # Stream 1: lift uncovered raw GrapeSAM 2D masks onto converged stems_fg 3D depth across views.
    # Stream 2: pack r0-scale candidates onto remaining dense, non-1D opaque stems_fg surface blobs.
    berries = model.berries
    T = dataset.num_frames
    W, H = dataset.get_img_wh()
    r0 = float(berries.r0_scene.item())
    c_exist = berries.params["centers"].detach()
    R_exist = berries.get_rotmats().detach()
    r_exist = berries.get_radii().detach().clamp_min(1e-6)

    sample_ts = np.unique(np.linspace(0, T - 1, min(24, T), dtype=int)).tolist()
    check_ts = np.unique(np.linspace(0, T - 1, min(16, T), dtype=int)).tolist()
    check_cl = torch.stack(
        [(dataset.get_mask(t) == 1) | (dataset.get_ignore_mask(t) > 0.5) for t in check_ts]
    ).to(device)
    check_K = dataset.Ks[check_ts].to(device)
    check_w2c = dataset.w2cs[check_ts].to(device)
    check_ts_t = torch.tensor(check_ts, device=device)

    raw_berry_dir = Path(dataset.data_dir).parent / "berries" / "ego"
    has_raw = raw_berry_dir.is_dir()

    # Cache per-frame uncovered maps, depth_fg, and Stream-1 2D mask observations
    frame_cache = {}
    obs_2d = []  # list of dicts: c_cano (3,), r, rgb (3,), t, score
    for t in sample_ts:
        w2c = dataset.w2cs[t].to(device)
        K = dataset.Ks[t].to(device)
        c2w = torch.linalg.inv(w2c)
        K_inv = torch.linalg.inv(K)
        img = dataset.get_image(t).to(device)
        tri_mask = dataset.get_mask(t).to(device)
        ignore = dataset.get_ignore_mask(t).to(device)
        valid_cl = (tri_mask == 1) & (ignore < 0.5)
        if not valid_cl.any():
            continue

        ren_b = model.render(t, w2c[None], K[None], (W, H), berries_only=True, return_depth=True)
        acc_b = ren_b["acc"][0, ..., 0]
        depth_b = ren_b["depth"][0, ..., 0]
        ren_s = model.render(t, w2c[None], K[None], (W, H), stems_only=True, return_depth=True)
        acc_s = ren_s["acc"][0, ..., 0]
        depth_s = ren_s["depth"][0, ..., 0]
        # Uncovered by existing berries: either silhouette gap (acc_b < 0.45) OR stems_fg renders in front
        # of the nearest existing berry (missing front berry sitting in front of existing backside berries).
        front_stem = (acc_s > 0.30) & (depth_s > 1e-4) & ((acc_b < 0.45) | (depth_s < depth_b - 0.15 * r0))
        uncov = valid_cl & front_stem
        frame_cache[t] = (valid_cl, acc_b, depth_b, uncov, w2c, K, c2w)

        if not has_raw or not uncov.any():
            continue

        stem = dataset.frame_names[t].split("_")[-1]
        raw_path = raw_berry_dir / f"{stem}.png"
        if not raw_path.is_file():
            continue
        raw_lab = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
        if raw_lab is None:
            continue
        if raw_lab.shape[:2] != (H, W):
            raw_lab = cv2.resize(raw_lab, (W, H), interpolation=cv2.INTER_NEAREST)

        ts_t = torch.tensor([t], device=device)
        _, c_t = berries.world_poses(ts_t)
        c_t = c_t[:, 0]
        c_cam = torch.einsum("ij,bj->bi", w2c[:3, :3], c_t) + w2c[:3, 3]
        z_med = float(torch.median(c_cam[:, 2]).item())
        z_lo = float(torch.quantile(c_cam[:, 2], 0.05).item()) - 2.2 * r0
        z_hi = float(torch.quantile(c_cam[:, 2], 0.95).item()) + 2.2 * r0
        fx = float(K[0, 0].item())
        r_px_med = r0 * fx / max(z_med, 1e-4)
        area_nom = math.pi * r_px_med * r_px_med
        area_min = max(20.0, 0.18 * area_nom)
        area_max = max(120.0, 2.8 * area_nom)

        raw_t = torch.from_numpy(raw_lab.astype(np.int64)).to(device)
        u_labs = torch.unique(raw_t[uncov])
        for lab_v in u_labs.tolist():
            if lab_v <= 0:
                continue
            m = raw_t == lab_v
            area = float(m.sum().item())
            if area < area_min or area > area_max:
                continue
            m_valid = m & valid_cl
            n_m_valid = float(m_valid.sum().item())
            if n_m_valid < 0.60 * area:
                continue
            m_uncov = m_valid & ((acc_b < 0.45) | front_stem)
            n_uncov = float(m_uncov.sum().item())
            if n_uncov < 0.35 * n_m_valid:
                continue
            m_fg = m_uncov & (acc_s > 0.25) & (depth_s > 1e-4)
            if int(m_fg.sum().item()) < 8:
                continue

            ys_d, xs_d = torch.where(m_fg)
            z_front = float(torch.median(depth_s[ys_d, xs_d]).item())
            z_front = max(max(1e-4, z_lo), min(z_hi, z_front))

            # Use the full valid GrapeSAM mask centroid so partial neighbor overlap does not bias the center
            ys_m, xs_m = torch.where(m_valid)
            u_mid = float(xs_m.float().median().item())
            v_mid = float(ys_m.float().median().item())

            r_est = math.sqrt(area / math.pi) * z_front / max(fx, 1e-4)
            r_est = max(0.72 * r0, min(1.25 * r0, r_est))
            ray_z1 = K_inv @ c_t.new_tensor([u_mid, v_mid, 1.0])
            p_cam = ray_z1 * z_front + F.normalize(ray_z1, dim=0) * (0.85 * r_est)
            p_w = (c2w[:3, :3] @ p_cam + c2w[:3, 3])[None]
            p_cano = _warp_world_to_cano(berries, t, p_w, c_t=c_t)[0]
            rgb_est = torch.median(img[m_uncov], dim=0).values
            obs_2d.append(
                {
                    "c": p_cano,
                    "r": r_est,
                    "rgb": rgb_est,
                    "t": t,
                    "score": n_uncov,
                }
            )

    # Cluster Stream-1 multi-view 2D observations into canonical 3D berry candidates
    candidates = []
    if obs_2d:
        obs_2d.sort(key=lambda d: -d["score"])
        clusters = []
        for ob in obs_2d:
            best_ci = -1
            best_d = 1.15 * r0
            for ci, cl in enumerate(clusters):
                d = float(torch.norm(ob["c"] - cl["c_med"]).item())
                if d < best_d:
                    best_d = d
                    best_ci = ci
            if best_ci >= 0:
                cl = clusters[best_ci]
                cl["items"].append(ob)
                cl["c_med"] = torch.median(torch.stack([x["c"] for x in cl["items"]]), dim=0).values
            else:
                clusters.append({"items": [ob], "c_med": ob["c"]})

        for cl in clusters:
            items = cl["items"]
            distinct_ts = {x["t"] for x in items}
            if len(distinct_ts) < 2:
                continue
            c_med = torch.median(torch.stack([x["c"] for x in items]), dim=0).values
            r_med = float(np.median([x["r"] for x in items]))
            rgb_med = torch.median(torch.stack([x["rgb"] for x in items]), dim=0).values
            if not _ellipsoid_clearance_ok(c_med, r_med, c_exist, R_exist, r_exist, r0, max_ov_r0=0.45):
                continue
            candidates.append(
                {
                    "c": c_med,
                    "r": r_med,
                    "rgb": rgb_med,
                    "source": "2d_mask",
                    "priority": 2,
                    "score": float(len(distinct_ts)) * 1000.0 + sum(x["score"] for x in items),
                }
            )

    n_stream1_raw = len(candidates)

    # Stream 2: 3D stems_fg surface fallback for berries GrapeSAM missed completely
    if model.fg is not None and model.fg.num_gaussians >= 12 and frame_cache:
        fg_op = model.fg.get_opacities().detach()
        keep_op = fg_op > 0.25
        if int(keep_op.sum().item()) >= 12:
            fg_pts = model.fg.params["means"].detach()[keep_op]
            fg_w = fg_op[keep_op]
            fg_rgb = model.fg.get_colors().detach()[keep_op]

            # Keep points near the cluster, outside existing berries
            d_ex_sq, _, _ = knn_points(fg_pts[None], c_exist[None], K=1)
            near_cl = d_ex_sq[0, :, 0] <= (2.4 * r0) ** 2
            fg_pts = fg_pts[near_cl]
            fg_w = fg_w[near_cl]
            fg_rgb = fg_rgb[near_cl]

            if fg_pts.shape[0] >= 12:
                # Filter to points actually observed on >= 2 sampled frames' uncovered regions and accumulate view dir
                ts_fc = sorted(frame_cache.keys())
                ts_fc_t = torch.tensor(ts_fc, device=device)
                transfms_fc = berries.compute_stem_transforms(ts_fc_t, fg_pts)  # (P, F, 3, 4)
                uncov_hits = torch.zeros(fg_pts.shape[0], device=device, dtype=torch.int32)
                view_dir_sum = torch.zeros_like(fg_pts)
                for fi, t in enumerate(ts_fc):
                    _, acc_b, depth_b, uncov, w2c, K, c2w = frame_cache[t]
                    R_tf = transfms_fc[:, fi, :, :3]
                    t_tf = transfms_fc[:, fi, :, 3]
                    pw = torch.einsum("pij,pj->pi", R_tf, fg_pts) + t_tf
                    pc = torch.einsum("ij,pj->pi", w2c[:3, :3], pw) + w2c[:3, 3]
                    uv = torch.einsum("ij,pj->pi", K, pc)
                    u_px = (uv[:, 0] / uv[:, 2].clamp_min(1e-6)).round().long()
                    v_px = (uv[:, 1] / uv[:, 2].clamp_min(1e-6)).round().long()
                    inb = (pc[:, 2] > 1e-4) & (u_px >= 0) & (u_px < W) & (v_px >= 0) & (v_px < H)
                    if not inb.any():
                        continue
                    idx_in = torch.where(inb)[0]
                    vs = v_px[idx_in]
                    us = u_px[idx_in]
                    in_front = (acc_b[vs, us] < 0.45) | (pc[idx_in, 2] < depth_b[vs, us] - 0.10 * r0)
                    hit = uncov[vs, us] & in_front
                    if not hit.any():
                        continue
                    idx_h = idx_in[hit]
                    uncov_hits[idx_h] += 1
                    cam_w = c2w[:3, 3]
                    ray_w = F.normalize(pw[idx_h] - cam_w[None], dim=-1)  # camera -> point (inward)
                    ray_cano = torch.einsum("pji,pj->pi", R_tf[idx_h], ray_w)
                    view_dir_sum[idx_h] += ray_cano

                valid_fg = uncov_hits >= 2
                fg_pts = fg_pts[valid_fg]
                fg_w = fg_w[valid_fg]
                fg_rgb = fg_rgb[valid_fg]
                fg_vdir = F.normalize(view_dir_sum[valid_fg], dim=-1)

                # Exclude points inside existing berries or already explained by Stream-1 candidates
                if fg_pts.shape[0] >= 8:
                    diff_ex = fg_pts[:, None, :] - c_exist[None, :, :]
                    loc_ex = torch.einsum("bji,pbj->pbi", R_exist, diff_ex) / r_exist[None, :, :]
                    mahal_min = loc_ex.norm(dim=-1).min(dim=1).values
                    avail = mahal_min > 1.02
                    if candidates:
                        c_s1 = torch.stack([x["c"] for x in candidates])
                        avail &= torch.cdist(fg_pts, c_s1).min(dim=1).values > 1.30 * r0

                    dmat_fg = torch.cdist(fg_pts, fg_pts)
                    while int(avail.sum().item()) >= 8:
                        idx_av = torch.where(avail)[0]
                        sub_d = dmat_fg[idx_av][:, idx_av]
                        in_ball = sub_d < (0.85 * r0)
                        dens = (in_ball.float() * fg_w[idx_av][None]).sum(dim=1)
                        best_local = int(dens.argmax().item())
                        peak_i = int(idx_av[best_local].item())
                        nbr_mask = avail & (dmat_fg[peak_i] < (0.92 * r0))
                        n_nbr = int(nbr_mask.sum().item())
                        w_sum = float(fg_w[nbr_mask].sum().item())
                        if n_nbr < 8 or w_sum < 3.5:
                            break

                        pts_n = fg_pts[nbr_mask]
                        w_n = fg_w[nbr_mask]
                        c_surf = (pts_n * w_n[:, None]).sum(dim=0) / w_n.sum().clamp_min(1e-6)
                        centered = pts_n - c_surf[None]
                        svals = torch.linalg.svdvals(centered) / math.sqrt(float(n_nbr))
                        # Reject 1D thin stems/pedicels (require 2D surface extent)
                        is_surface = (
                            svals.numel() >= 2
                            and float(svals[0].item()) >= 0.20 * r0
                            and float(svals[1].item()) >= 0.15 * r0
                        )
                        if is_surface:
                            d_in = F.normalize(fg_vdir[nbr_mask].mean(dim=0), dim=0)
                            r_prop = 0.92 * r0
                            c_prop = None
                            for step_f in (0.65, 0.40, 0.20, 0.0):
                                c_try = c_surf + step_f * r0 * d_in
                                if _ellipsoid_clearance_ok(c_try, r_prop, c_exist, R_exist, r_exist, r0, max_ov_r0=0.45):
                                    c_prop = c_try
                                    break
                            if c_prop is not None:
                                rgb_prop = torch.median(fg_rgb[nbr_mask], dim=0).values
                                candidates.append(
                                    {
                                        "c": c_prop,
                                        "r": r_prop,
                                        "rgb": rgb_prop,
                                        "source": "3d_fg",
                                        "priority": 1,
                                        "score": w_sum,
                                    }
                                )
                                avail &= dmat_fg[peak_i] >= (1.35 * r0)
                                avail &= (fg_pts - c_prop[None]).norm(dim=-1) >= (1.35 * r0)
                                continue
                        avail &= ~nbr_mask

    if not candidates:
        guru.info("Berry promotion: found 0 missed-berry candidates")
        return None

    # Multi-view visual-hull + uncovered-footprint verification on all candidates
    c_all_cand = torch.stack([x["c"] for x in candidates])  # (C, 3)
    tf_chk = berries.compute_stem_transforms(check_ts_t, c_all_cand)  # (C, Tc, 3, 4)
    pw_chk = torch.einsum("ctij,cj->cti", tf_chk[..., :3], c_all_cand) + tf_chk[..., 3]
    pc_chk = torch.einsum("tij,ctj->cti", check_w2c[:, :3, :3], pw_chk) + check_w2c[None, :, :3, 3]
    uv_chk = torch.einsum("tij,ctj->cti", check_K, pc_chk)
    u_chk = (uv_chk[..., 0] / uv_chk[..., 2].clamp_min(1e-6)).round().long()
    v_chk = (uv_chk[..., 1] / uv_chk[..., 2].clamp_min(1e-6)).round().long()
    inb_chk = (pc_chk[..., 2] > 1e-4) & (u_chk >= 0) & (u_chk < W) & (v_chk >= 0) & (v_chk < H)
    t_grid = torch.arange(len(check_ts), device=device)[None].expand_as(u_chk)
    in_cl_chk = torch.zeros_like(inb_chk)
    in_cl_chk[inb_chk] = check_cl[t_grid[inb_chk], v_chk[inb_chk], u_chk[inb_chk]]
    vh_frac = in_cl_chk.float().sum(dim=-1) / inb_chk.float().sum(dim=-1).clamp_min(1.0)

    # Check how many sampled frames each candidate projects onto uncovered valid cluster pixels
    ts_fc = sorted(frame_cache.keys())
    ts_fc_t = torch.tensor(ts_fc, device=device)
    tf_fc = berries.compute_stem_transforms(ts_fc_t, c_all_cand)
    r_all_cand = torch.tensor([x["r"] for x in candidates], dtype=torch.float32, device=device)
    uncov_views = torch.zeros(len(candidates), device=device, dtype=torch.int32)
    for fi, t in enumerate(ts_fc):
        valid_cl, acc_b, depth_b, _, w2c, K, _ = frame_cache[t]
        pw = torch.einsum("cij,cj->ci", tf_fc[:, fi, :, :3], c_all_cand) + tf_fc[:, fi, :, 3]
        pc = torch.einsum("ij,cj->ci", w2c[:3, :3], pw) + w2c[:3, 3]
        uv = torch.einsum("ij,cj->ci", K, pc)
        u_px = (uv[:, 0] / uv[:, 2].clamp_min(1e-6)).round().long()
        v_px = (uv[:, 1] / uv[:, 2].clamp_min(1e-6)).round().long()
        inb = (pc[:, 2] > 1e-4) & (u_px >= 0) & (u_px < W) & (v_px >= 0) & (v_px < H)
        if not inb.any():
            continue
        idx_in = torch.where(inb)[0]
        vs = v_px[idx_in]
        us = u_px[idx_in]
        in_front = (acc_b[vs, us] < 0.65) | (pc[idx_in, 2] - 0.45 * r_all_cand[idx_in] < depth_b[vs, us])
        on_uncov = valid_cl[vs, us] & in_front
        uncov_views[idx_in[on_uncov]] += 1

    filtered = []
    for ci, cand in enumerate(candidates):
        if float(vh_frac[ci].item()) < 0.80:
            continue
        if int(uncov_views[ci].item()) < 2:
            continue
        cand["vis_frac"] = float(uncov_views[ci].item()) / max(len(ts_fc), 1)
        filtered.append(cand)

    if not filtered:
        guru.info("Berry promotion: 0 candidates passed visual-hull + uncovered-view checks")
        return None

    # Greedy 3D NMS prioritizing Stream-1 2D-seeded candidates
    filtered.sort(key=lambda x: (-x["priority"], -x["score"]))
    accepted = []
    for cand in filtered:
        if len(accepted) >= int(max_promote):
            break
        if accepted:
            c_acc = torch.stack([x["c"] for x in accepted])
            if float(torch.cdist(cand["c"][None], c_acc).min().item()) < 1.40 * r0:
                continue
        accepted.append(cand)

    if not accepted:
        return None

    n_new = len(accepted)
    n_s1 = sum(1 for x in accepted if x["source"] == "2d_mask")
    n_s2 = n_new - n_s1
    new_centers = torch.stack([x["c"] for x in accepted]).to(device)
    new_radii = torch.tensor([[x["r"], x["r"], x["r"]] for x in accepted], dtype=torch.float32, device=device)
    id_rot6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    new_rots = id_rot6[None].repeat(n_new, 1)
    new_vis_frac = torch.tensor([x["vis_frac"] for x in accepted], dtype=torch.float32, device=device)
    max_id = int(berries.ids.max().item()) if berries.num_berries > 0 else 0
    new_ids = torch.arange(max_id + 1, max_id + 1 + n_new, dtype=torch.long, device=device)

    # Interpolate shared basis_coefs smoothly from nearest existing berries
    k_nn = min(STEM_KNN, c_exist.shape[0])
    d_sq, nn_idx, _ = knn_points(new_centers[None], c_exist[None], K=k_nn)
    sigma = 1.5 * r0
    w_nn = F.softmax(-d_sq[0] / (2.0 * sigma * sigma + 1e-8), dim=-1)  # (n_new, k_nn)
    orig_bcoefs = berries.params["basis_coefs"].detach()
    new_basis_coefs = (orig_bcoefs[nn_idx[0]] * w_nn[:, :, None]).sum(dim=1)
    new_offsets = torch.zeros(n_new, T, 3, dtype=torch.float32, device=device)
    new_turns = torch.zeros(n_new, T, 3, dtype=torch.float32, device=device)

    # De-light initial median RGB by ambient SH irradiance so initial shaded color matches closely
    rgb_raw = torch.stack([x["rgb"] for x in accepted]).to(device)
    if model.berry_lighting is not None:
        amb = model.berry_lighting.params["sh_irrad"][0].detach().clamp(0.45, 1.8)
        alb_init = (rgb_raw / amb[None]).clamp(0.03, 0.97)
    else:
        alb_init = rgb_raw.clamp(0.03, 0.97)
    new_base_colors = torch.logit(alb_init)

    guru.info(
        f"Berry promotion: accepted {n_new} new berries "
        f"(2D-seeded={n_s1} from {n_stream1_raw} raw, 3D-fg={n_s2})"
    )
    return {
        "ids": new_ids,
        "centers": new_centers,
        "rots": new_rots,
        "radii": new_radii,
        "vis_frac": new_vis_frac,
        "basis_coefs": new_basis_coefs,
        "offsets": new_offsets,
        "turns": new_turns,
        "base_colors": new_base_colors,
    }


@torch.no_grad()
def prune_promoted_berries(model, dataset, device="cuda"):
    # Balanced, cultivar-agnostic pruning of promoted berries after joint 4DGS verification:
    # checks geometry, collision, silhouette spill, counterfactual photometric gain, and soft cluster palette.
    berries = model.berries
    surfels = model.berry_gaussians
    prom_idx = torch.where(berries.promoted)[0]
    if prom_idx.numel() == 0:
        return torch.arange(berries.num_berries, device=device), 0

    B = berries.num_berries
    P = int(prom_idx.numel())
    orig_mask = ~berries.promoted
    orig_idx = torch.where(orig_mask)[0]
    T = dataset.num_frames
    W, H = dataset.get_img_wh()
    r0 = float(berries.r0_scene.item())

    # 1. Multi-view counterfactual photometric + exact per-promoted-berry alpha footprint (chunked <= 16 ch for gsplat)
    eval_ts = np.unique(np.linspace(0, T - 1, min(20, T), dtype=int)).tolist()
    chunk_size = 15
    orig_g_mask = (~berries.promoted[surfels.berry_index]).float()[:, None]  # (G_berry, 1)

    # Filter mask excluding promoted berries for baseline orig-berries + BG render
    n_pre = model.fg.num_gaussians + model.num_stem_gaussians
    n_berry = model.num_berry_gaussians
    keep_orig_g = torch.ones(model.num_gaussians, dtype=torch.bool, device=device)
    keep_orig_g[n_pre : n_pre + n_berry] = ~berries.promoted[surfels.berry_index]

    vis_frames = np.zeros(P, dtype=np.int32)
    tot_vis_px = np.zeros(P, dtype=np.float64)
    tot_spill_px = np.zeros(P, dtype=np.float64)
    tot_uncov_px = np.zeros(P, dtype=np.float64)
    err_with_sum = np.zeros(P, dtype=np.float64)
    err_without_sum = np.zeros(P, dtype=np.float64)

    for t in eval_ts:
        w2c = dataset.w2cs[t].to(device)
        K = dataset.Ks[t].to(device)
        img_gt = dataset.get_image(t).to(device)
        tri_mask = dataset.get_mask(t).to(device)
        ignore = dataset.get_ignore_mask(t).to(device)
        valid_cl = (tri_mask == 1) & (ignore < 0.5)
        cl_or_ign = (tri_mask == 1) | (ignore > 0.5)

        ren_all = model.render(t, w2c[None], K[None], (W, H), bg_color=1.0)
        img_all = ren_all["img"][0].clamp(0.0, 1.0)
        ren_orig = model.render(t, w2c[None], K[None], (W, H), bg_color=1.0, filter_mask=keep_orig_g)
        img_orig = ren_orig["img"][0].clamp(0.0, 1.0)

        l1_all = (img_all - img_gt).abs().mean(dim=-1)  # (H, W)
        l1_orig = (img_orig - img_gt).abs().mean(dim=-1)  # (H, W)

        alpha_orig = None
        for c0 in range(0, P, chunk_size):
            c1 = min(P, c0 + chunk_size)
            n_c = c1 - c0
            feats = torch.zeros((surfels.num_gaussians, n_c + 1), dtype=torch.float32, device=device)
            feats[:, 0:1] = orig_g_mask
            for k_c in range(n_c):
                b_row = int(prom_idx[c0 + k_c].item())
                feats[surfels.berry_index == b_row, k_c + 1] = 1.0
            ren_ch = model.render(
                t, w2c[None], K[None], (W, H), berries_only=True, bg_color=0.0, colors_override=feats
            )
            ch_map = ren_ch["img"][0]
            if alpha_orig is None:
                alpha_orig = ch_map[..., 0]
            for k_c in range(n_c):
                pi = c0 + k_c
                ap = ch_map[..., k_c + 1]
                vis_p = ap > 0.35
                n_vis = int(vis_p.sum().item())
                if n_vis == 0:
                    continue
                tot_vis_px[pi] += n_vis
                tot_spill_px[pi] += float((vis_p & ~cl_or_ign).sum().item())
                vis_cl = vis_p & valid_cl
                if int(vis_cl.sum().item()) >= 10:
                    vis_frames[pi] += 1
                uncov_p = vis_cl & (alpha_orig < 0.50)
                n_u = int(uncov_p.sum().item())
                if n_u > 0:
                    tot_uncov_px[pi] += n_u
                    err_with_sum[pi] += float(l1_all[uncov_p].sum().item())
                    err_without_sum[pi] += float(l1_orig[uncov_p].sum().item())

    # 2. Geometry, collision, and cultivar-agnostic palette statistics
    radii = berries.get_radii().detach()
    r_vol = torch.exp(radii.clamp_min(1e-6).log().mean(dim=-1)) / max(r0, 1e-8)
    aspect = radii.max(dim=-1).values / radii.min(dim=-1).values.clamp_min(1e-6)
    ov_cano, _ = canonical_ellipsoid_overlaps(berries)

    albedo_all = torch.sigmoid(surfels.params["base_colors"].detach())  # (B, 3)
    luma_all = 0.299 * albedo_all[:, 0] + 0.587 * albedo_all[:, 1] + 0.114 * albedo_all[:, 2]
    orig_alb = albedo_all[orig_idx] if orig_idx.numel() > 0 else albedo_all
    med_orig_luma = float(torch.median(luma_all[orig_idx]).item()) if orig_idx.numel() > 0 else 0.4

    keep_prom = np.ones(P, dtype=bool)
    prom_score = np.zeros(P, dtype=np.float64)
    reasons_count = {}

    def _reject(pi, reason):
        keep_prom[pi] = False
        reasons_count[reason] = reasons_count.get(reason, 0) + 1

    for pi in range(P):
        b = int(prom_idx[pi].item())
        rv = float(r_vol[b].item())
        asp = float(aspect[b].item())
        if rv < 0.55 or rv > 1.50 or asp > 1.65:
            _reject(pi, "geom")
            continue
        if orig_idx.numel() > 0 and float(ov_cano[b, orig_idx].max().item()) > 0.45:
            _reject(pi, "coll_orig")
            continue
        if vis_frames[pi] < 2 or tot_uncov_px[pi] < 40:
            _reject(pi, "low_vis")
            continue
        spill = tot_spill_px[pi] / max(tot_vis_px[pi], 1.0)
        if spill > 0.22:
            _reject(pi, "spill")
            continue
        err_w = err_with_sum[pi] / max(tot_uncov_px[pi], 1.0)
        err_wo = err_without_sum[pi] / max(tot_uncov_px[pi], 1.0)
        gain = err_wo - err_w
        if err_w > 0.14 or (gain < 0.005 and err_w > 0.075):
            _reject(pi, "photo")
            continue
        luma_p = float(luma_all[b].item())
        k_pal = min(3, orig_alb.shape[0])
        d_pal = float(torch.topk((orig_alb - albedo_all[b][None]).norm(dim=-1), k_pal, largest=False).values.mean().item())
        if (luma_p < 0.10 and luma_p < 0.35 * med_orig_luma) or (d_pal > 0.28 and gain < 0.04):
            _reject(pi, "palette")
            continue
        prom_score[pi] = max(gain, 0.002) * math.sqrt(tot_uncov_px[pi])

    # 3. Resolve promoted-vs-promoted overlaps by keeping higher-scoring berry
    surv_p = [pi for pi in range(P) if keep_prom[pi]]
    surv_p.sort(key=lambda pi: -prom_score[pi])
    final_prom = []
    for pi in surv_p:
        b = int(prom_idx[pi].item())
        if any(float(ov_cano[b, int(prom_idx[pj].item())].item()) > 0.45 for pj in final_prom):
            _reject(pi, "coll_prom")
            continue
        final_prom.append(pi)

    keep_mask = torch.ones(B, dtype=torch.bool, device=device)
    for pi in range(P):
        if not keep_prom[pi]:
            keep_mask[int(prom_idx[pi].item())] = False
    keep_idx = torch.where(keep_mask)[0]
    n_pruned = int(B - keep_idx.numel())
    guru.info(
        f"Promoted berry pruning: kept {len(final_prom)}/{P} promoted berries "
        f"(pruned {n_pruned}: {reasons_count})"
    )
    if n_pruned > 0:
        model.berries = model.berries.subset(keep_idx)
        model.berry_gaussians = model.berry_gaussians.subset(keep_idx)
    return keep_idx, n_pruned


def write_ply(path, points, colors):
    cols_u8 = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    lines = [f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}" for (x, y, z), (r, g, b) in zip(points, cols_u8)]
    Path(path).write_text(header + "\n".join(lines) + "\n")


@torch.no_grad()
def export_berry_outputs(model, dataset, berries_npz_path, export_dir, merge_map=None, promote_stats=None):
    # Export refined berries_refined.npz (exact berries.npz schema in original COLMAP world coords, extended
    # cleanly for promoted berries), updated per-frame 2D berry ID maps, stems_fg.npz/ply, and diagnostics.json.
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    berries = model.berries
    if berries is None:
        return None

    device = berries.ids.device
    orig = dict(np.load(berries_npz_path))
    T = berries.num_frames
    B = berries.num_berries
    all_ts = torch.arange(T, device=device)

    A = dataset.transform[:3, :3].double().cpu().numpy()
    b_vec = dataset.transform[:3, 3].double().cpu().numpy()
    s = float(dataset.scale)

    # Refined berry world poses (normalized -> COLMAP world)
    stem_tree = getattr(model, "stem_tree", None)
    R_norm, c_norm = berries.world_poses(all_ts, stem_tree=stem_tree)  # (B, T, 3, 3), (B, T, 3)
    R_norm = R_norm.double().cpu().numpy()
    c_norm = c_norm.double().cpu().numpy()
    R_colmap = np.einsum("ji,btjk->btik", A, R_norm)
    c_colmap = np.einsum("ji,btj->bti", A, c_norm * s - b_vec[None, None, :])
    poses_colmap = np.zeros((B, T, 4, 4), dtype=np.float32)
    poses_colmap[..., :3, :3] = R_colmap
    poses_colmap[..., :3, 3] = c_colmap
    poses_colmap[..., 3, 3] = 1.0

    radii_colmap = (berries.get_radii().double().cpu().numpy() * s).astype(np.float32)

    # Refined global rigid G(t) (anchored at original G[cano_t] in COLMAP world)
    cano_t = int(berries.cano_t.item())
    if stem_tree is not None:
        R_g_raw = cont_6d_to_rmat(stem_tree.params["root_rots"])
        t_g_raw = stem_tree.params["root_transls"]
        is_cano = all_ts == cano_t
        eye = torch.eye(3, device=device, dtype=R_g_raw.dtype).expand_as(R_g_raw)
        R_g_norm = torch.where(is_cano[:, None, None], eye, R_g_raw).double().cpu().numpy()
        p0 = stem_tree.get_node_xyz_cano(berries)[0][0].double().cpu().numpy()
        t_root = torch.where(is_cano[:, None], torch.zeros_like(t_g_raw), t_g_raw).double().cpu().numpy()
        # G_rel(p) = R_g p + t_g with G_rel(p0) = p0 + t_root -> t_g = p0 + t_root - R_g p0
        t_g_norm = p0[None] + t_root - np.einsum("tij,j->ti", R_g_norm, p0)
    else:
        R_g_norm, t_g_norm = berries.get_global_rt(all_ts)
        R_g_norm = R_g_norm.double().cpu().numpy()
        t_g_norm = t_g_norm.double().cpu().numpy()
    # Conjugate G_motion back to COLMAP world: M_colmap = S^{-1} M_norm S
    R_g_rel = np.einsum("ji,tjk,kl->til", A, R_g_norm, A)
    # t_colmap = A^T (s * t_norm + R_g_norm b - b)
    t_g_rel = np.einsum("ji,tj->ti", A, s * t_g_norm + np.einsum("tjk,k->tj", R_g_norm, b_vec) - b_vec[None])
    G_rel_colmap = np.zeros((T, 4, 4), dtype=np.float64)
    G_rel_colmap[:, :3, :3] = R_g_rel
    G_rel_colmap[:, :3, 3] = t_g_rel
    G_rel_colmap[:, 3, 3] = 1.0
    G_colmap = G_rel_colmap @ orig["G"][cano_t][None]

    G_inv = np.linalg.inv(G_colmap)
    x_cluster = (np.einsum("tij,btj->bti", G_inv[:, :3, :3], c_colmap) + G_inv[None, :, :3, 3]).astype(np.float32)

    kept_ids = berries.ids.cpu().numpy().astype(orig["ids"].dtype)
    promoted_np = berries.promoted.detach().cpu().numpy().astype(bool)
    id_to_orig = {int(bid): i for i, bid in enumerate(orig["ids"])}
    B_orig = len(orig["ids"])
    orig_rows = np.array([id_to_orig.get(int(bid), -1) for bid in kept_ids], dtype=np.int64)
    has_new = bool((orig_rows < 0).any())

    # Render exact visibility and export updated per-frame 2D berry ID maps when promoted berries or merges exist
    W, H = dataset.get_img_wh()
    frames = orig["frames"].astype(np.int64)
    prom_rows_b = np.flatnonzero(orig_rows < 0)
    prom_vis_px = np.zeros((len(prom_rows_b), T), dtype=np.int32)
    prom_in_cl = np.zeros((len(prom_rows_b), T), dtype=bool)
    src_mask_dir = Path(berries_npz_path).parent

    merge_resolved = {}
    kept_set = {int(bid) for bid in kept_ids}
    for src_id, dst_id in (merge_map or {}).items():
        cur = int(dst_id)
        seen = {int(src_id)}
        while cur in (merge_map or {}) and cur not in seen:
            seen.add(cur)
            cur = int(merge_map[cur])
        if cur in kept_set:
            merge_resolved[int(src_id)] = cur

    lut_id_map = np.zeros(65536, dtype=np.uint16)
    for bid in kept_ids:
        lut_id_map[int(bid)] = np.uint16(int(bid))
    for src_id, dst_id in merge_resolved.items():
        lut_id_map[int(src_id)] = np.uint16(int(dst_id))

    if has_new or merge_resolved or not np.array_equal(kept_ids, orig["ids"]):
        surfels = model.berry_gaussians
        chunk_size = 15
        n_prom = len(prom_rows_b)
        orig_g_mask = torch.ones(surfels.num_gaussians, dtype=torch.float32, device=device)
        for br in prom_rows_b:
            orig_g_mask[surfels.berry_index == int(br)] = 0.0
        orig_g_mask = orig_g_mask[:, None]

        for t in range(T):
            fr = int(frames[t])
            src_png = src_mask_dir / f"{fr:06d}.png"
            if src_png.is_file():
                lab = cv2.imread(str(src_png), cv2.IMREAD_UNCHANGED)
                if lab is not None:
                    lab_h, lab_w = lab.shape[:2]
                    out_lab = lut_id_map[lab]
                else:
                    lab_h, lab_w = H, W
                    out_lab = np.zeros((H, W), dtype=np.uint16)
            else:
                lab_h, lab_w = H, W
                out_lab = np.zeros((H, W), dtype=np.uint16)

            if n_prom > 0:
                w2c = dataset.w2cs[t].to(device)
                K = dataset.Ks[t].to(device)
                tri_mask = dataset.get_mask(t).to(device)
                ignore = dataset.get_ignore_mask(t).to(device)
                valid_cl = (tri_mask == 1) & (ignore < 0.5)
                best_alpha = torch.full((H, W), 0.35, dtype=torch.float32, device=device)
                best_bid = torch.zeros((H, W), dtype=torch.int32, device=device)
                alpha_orig = None
                for c0 in range(0, n_prom, chunk_size):
                    c1 = min(n_prom, c0 + chunk_size)
                    n_c = c1 - c0
                    feats = torch.zeros((surfels.num_gaussians, n_c + 1), dtype=torch.float32, device=device)
                    feats[:, 0:1] = orig_g_mask
                    for k_c in range(n_c):
                        br = int(prom_rows_b[c0 + k_c])
                        feats[surfels.berry_index == br, k_c + 1] = 1.0
                    ren_ch = model.render(
                        t, w2c[None], K[None], (W, H), berries_only=True, bg_color=0.0, colors_override=feats
                    )
                    ch_map = ren_ch["img"][0]
                    if alpha_orig is None:
                        alpha_orig = ch_map[..., 0]
                    for k_c in range(n_c):
                        pi = c0 + k_c
                        br = int(prom_rows_b[pi])
                        ap = ch_map[..., k_c + 1]
                        front_vis = (ap > 0.35) & (ap > alpha_orig) & valid_cl
                        prom_vis_px[pi, t] = int(front_vis.sum().item())
                        win = front_vis & (ap > best_alpha)
                        if win.any():
                            best_alpha[win] = ap[win]
                            best_bid[win] = int(kept_ids[br])

                # Check projection inside cluster for occluded-vs-unknown state
                c_p_t = torch.from_numpy(c_norm[prom_rows_b, t].astype(np.float32)).to(device)
                pc = torch.einsum("ij,pj->pi", w2c[:3, :3], c_p_t) + w2c[:3, 3]
                uv = torch.einsum("ij,pj->pi", K, pc)
                u_p = (uv[:, 0] / uv[:, 2].clamp_min(1e-6)).round().long()
                v_p = (uv[:, 1] / uv[:, 2].clamp_min(1e-6)).round().long()
                inb = (pc[:, 2] > 1e-4) & (u_p >= 0) & (u_p < W) & (v_p >= 0) & (v_p < H)
                for pi in range(n_prom):
                    if inb[pi] and bool((tri_mask[v_p[pi], u_p[pi]] == 1).item()):
                        prom_in_cl[pi, t] = True

                prom_map_np = best_bid.cpu().numpy().astype(np.uint16)
                if (lab_h, lab_w) != (H, W):
                    prom_map_np = cv2.resize(prom_map_np, (lab_w, lab_h), interpolation=cv2.INTER_NEAREST)
                paint = (out_lab == 0) & (prom_map_np > 0)
                out_lab[paint] = prom_map_np[paint]

            cv2.imwrite(str(export_dir / f"{fr:06d}.png"), out_lab)
    elif src_mask_dir.resolve() != export_dir.resolve():
        for t in range(T):
            fr = int(frames[t])
            src_png = src_mask_dir / f"{fr:06d}.png"
            if src_png.is_file():
                shutil.copyfile(src_png, export_dir / f"{fr:06d}.png")

    refined = dict(orig)
    r0_col = float(np.median(np.cbrt(np.maximum(radii_colmap.astype(np.float64), 1e-8).prod(axis=1))))
    if has_new or len(kept_ids) != B_orig or not np.array_equal(kept_ids, orig["ids"]):
        defaults_2d = {
            "state": 4,
            "sigma": np.nan,
            "shape_weight": 0.0,
            "cover_px": 0.0,
            "uncovered": 0.0,
            "depth_err": np.nan,
            "free_share": 0.0,
            "edge_px": np.nan,
            "lateral_px": np.nan,
            "outline_px": 0.0,
        }
        for k, v in list(refined.items()):
            if k in ("frames", "w2c", "K", "G", "depth_scale", "gpa_residual", "tracklet_ids", "tracklet_berry", "recip_berry"):
                continue
            if not k.startswith("point_") and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == B_orig:
                fill_val = defaults_2d.get(k, 0)
                if np.issubdtype(v.dtype, np.integer) and isinstance(fill_val, float) and np.isnan(fill_val):
                    fill_val = 0
                new_arr = np.full((B,) + v.shape[1:], fill_val, dtype=v.dtype)
                valid_o = orig_rows >= 0
                if valid_o.any():
                    new_arr[valid_o] = v[orig_rows[valid_o]]
                refined[k] = new_arr

        # Union per-frame visibility metadata from merged duplicates into their surviving berry rows
        if merge_resolved:
            kept_id_to_row = {int(bid): i for i, bid in enumerate(kept_ids)}
            for src_id, dst_id in merge_resolved.items():
                sr = id_to_orig.get(int(src_id), -1)
                dr = kept_id_to_row.get(int(dst_id), -1)
                if sr < 0 or dr < 0:
                    continue
                if "state" in orig and "state" in refined:
                    src_vis = orig["state"][sr] == 1
                    dst_vis = refined["state"][dr] == 1
                    take = src_vis & (~dst_vis)
                    if take.any():
                        refined["state"][dr, take] = 1
                        for mk in ("edge_px", "sigma", "lateral_px", "depth_err"):
                            if mk in orig and mk in refined:
                                refined[mk][dr, take] = orig[mk][sr, take]
                    for ak in ("cover_px", "shape_weight"):
                        if ak in orig and ak in refined:
                            refined[ak][dr] = np.where(
                                src_vis,
                                np.maximum(refined[ak][dr], orig[ak][sr]),
                                refined[ak][dr],
                            )

        # Populate promoted berry per-frame metadata cleanly
        if len(prom_rows_b) > 0:
            for pi, br in enumerate(prom_rows_b):
                vis_mask = prom_vis_px[pi] >= 20
                occ_mask = (~vis_mask) & prom_in_cl[pi]
                if "state" in refined:
                    refined["state"][br] = np.where(vis_mask, 1, np.where(occ_mask, 3, 4)).astype(refined["state"].dtype)
                if "shape_weight" in refined:
                    refined["shape_weight"][br] = np.where(vis_mask, 0.5, 0.0).astype(refined["shape_weight"].dtype)
                if "edge_px" in refined:
                    refined["edge_px"][br] = np.where(vis_mask, 1.0, np.nan).astype(refined["edge_px"].dtype)
                if "cover_px" in refined:
                    refined["cover_px"][br] = prom_vis_px[pi].astype(refined["cover_px"].dtype)
                if "sigma" in refined:
                    refined["sigma"][br] = np.where(vis_mask, 0.075 * r0_col, np.nan).astype(refined["sigma"].dtype)

        if "tracklet_berry" in refined:
            tb = refined["tracklet_berry"].copy()
            for src_id, dst_id in merge_resolved.items():
                tb[tb == src_id] = dst_id
            tb[~np.isin(tb, kept_ids)] = 0
            refined["tracklet_berry"] = tb

    refined["G"] = G_colmap
    refined["radii"] = radii_colmap
    refined["poses"] = poses_colmap
    refined["x"] = x_cluster
    refined["ids"] = kept_ids
    refined["r0"] = np.float64(r0_col)
    refined["berry_promoted"] = promoted_np
    np.savez(export_dir / "berries_refined.npz", **refined)

    # Export Stage-2 stems/unassigned FG Gaussians in COLMAP world coords
    if model.fg is not None and model.fg.num_gaussians > 0:
        fg_means_t, _ = model.compute_poses_fg(all_ts, inds=torch.arange(model.fg.num_gaussians, device=device))
        fg_xyz_norm = fg_means_t.double().cpu().numpy()  # (N_fg, T, 3)
        fg_xyz_colmap = np.einsum("ji,ntj->nti", A, fg_xyz_norm * s - b_vec[None, None, :]).astype(np.float32)
        fg_cano = fg_xyz_colmap[:, cano_t]
        fg_rgb = model.fg.get_colors().detach().cpu().numpy().astype(np.float32)
        fg_op = model.fg.get_opacities().detach().cpu().numpy().astype(np.float32)
        fg_scales = (model.fg.get_scales().detach().cpu().numpy() * s).astype(np.float32)
        _, nn_b, _ = knn_points(model.fg.params["means"].detach()[None], berries.params["centers"].detach()[None], K=1)
        nearest_ids = berries.ids[nn_b[0, :, 0]].cpu().numpy()
        np.savez(
            export_dir / "stems_fg.npz",
            xyz_cano=fg_cano,
            xyz_t=fg_xyz_colmap,
            rgb=fg_rgb,
            opacity=fg_op,
            scales=fg_scales,
            nearest_berry_ids=nearest_ids,
            frames=orig["frames"],
            cano_t=cano_t,
        )
        vis_sel = fg_op > 0.25
        if vis_sel.any():
            write_ply(export_dir / "stems_fg.ply", fg_cano[vis_sel], fg_rgb[vis_sel])

    # Diagnostics report (radii drift, aspect ratios, overlaps, promoted stats)
    r_init = berries.log_radii_init.exp().cpu().numpy()
    r_cur = berries.get_radii().cpu().numpy()
    r_ratio = r_cur / np.maximum(r_init, 1e-8)
    aspect = r_cur.max(axis=-1) / np.maximum(r_cur.min(axis=-1), 1e-8)
    c_init = berries.centers_init.cpu().numpy()
    c_cur = berries.params["centers"].cpu().numpy()
    r0 = float(berries.r0_scene.item())
    c_shift = np.linalg.norm(c_cur - c_init, axis=-1) / r0

    rbar = np.exp(np.mean(np.log(r_cur), axis=-1))
    dmat = np.linalg.norm(c_cur[:, None] - c_cur[None, :], axis=-1)
    triu = np.triu_indices(B, k=1)
    overlap = np.maximum(0.0, rbar[triu[0]] + rbar[triu[1]] - dmat[triu]) / r0
    ov_ellip_t, _ = canonical_ellipsoid_overlaps(berries)
    ov_ellip = ov_ellip_t.cpu().numpy()[triu]
    ids_np = berries.ids.cpu().numpy()
    severe_pairs = [
        {"a": int(ids_np[i]), "b": int(ids_np[j]), "overlap_r0": float(ov), "ellip_overlap_r0": float(oe)}
        for i, j, ov, oe in zip(triu[0], triu[1], overlap, ov_ellip)
        if oe > 0.5
    ]
    diag = {
        "num_berries": int(B),
        "num_berries_orig": int((~promoted_np).sum()),
        "num_berries_promoted": int(promoted_np.sum()),
        "promote_stats": dict(promote_stats) if promote_stats is not None else {},
        "num_berry_surfels": int(model.num_berry_gaussians),
        "num_stem_fg": int(model.fg.num_gaussians if model.fg is not None else 0),
        "num_bg": int(model.num_bg_gaussians),
        "radii_ratio_min_med_max": [float(r_ratio.min()), float(np.median(r_ratio)), float(r_ratio.max())],
        "aspect_med_p95_max": [float(np.median(aspect)), float(np.percentile(aspect, 95)), float(aspect.max())],
        "center_shift_r0_med_p95_max": [float(np.median(c_shift)), float(np.percentile(c_shift, 95)), float(c_shift.max())],
        "overlap_pairs_gt_0.3r0": int((overlap > 0.3).sum()),
        "overlap_pairs_gt_0.5r0": int((overlap > 0.5).sum()),
        "ellip_overlap_pairs_gt_0.3r0": int((ov_ellip > 0.3).sum()),
        "ellip_overlap_pairs_gt_0.5r0": int(len(severe_pairs)),
        "max_overlap_r0": float(overlap.max()) if len(overlap) else 0.0,
        "max_ellip_overlap_r0": float(ov_ellip.max()) if len(ov_ellip) else 0.0,
        "flagged_severe_overlap_pairs": severe_pairs[:25],
    }
    (export_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2))
    guru.info(f"Exported refined berries and diagnostics to {export_dir}")
    return diag
