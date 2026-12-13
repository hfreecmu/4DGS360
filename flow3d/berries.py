"""Berry-centric 4DGS360 representation: trainable 3D ellipsoids, strictly surface-locked tangent surfels,
berry-native hierarchical motion (G(t) + shared cluster bases + per-berry rigid residuals), shared world-space
lighting, physical/instance supervision losses, Stage-2 stem spawning, and COLMAP-world export.
"""

import json
import math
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
    ):
        super().__init__()
        self.register_buffer("ids", ids.long())
        self.register_buffer("cano_t", torch.as_tensor(int(cano_t), dtype=torch.long))
        self.register_buffer("centers_init", centers.detach().clone())
        self.register_buffer("rots_init", rots.detach().clone())
        self.register_buffer("log_radii_init", log_radii_init.detach().clone())
        self.register_buffer("vis_frac", vis_frac.float())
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

    def get_residual_rt(self, ts):
        # Per-berry rigid compliance residual E_b(t) around canonical center c (pinned to identity at cano_t)
        c = self.params["centers"]
        is_cano = ts == self.cano_t
        turns = torch.where(is_cano[None, :, None], torch.zeros_like(self.params["turns"][:, ts]), self.params["turns"][:, ts])
        offsets = torch.where(is_cano[None, :, None], torch.zeros_like(self.params["offsets"][:, ts]), self.params["offsets"][:, ts])
        R_e = roma.rotvec_to_rotmat(turns)  # (B, t, 3, 3)
        t_e = c[:, None] + offsets - torch.einsum("btij,bj->bti", R_e, c)
        return R_e, t_e

    def get_local_transforms(self, ts):
        # L_b(t) = Q_b(t) E_b(t) in cluster-canonical frame (small transforms) -> (B, t, 3, 3), (B, t, 3)
        R_e, t_e = self.get_residual_rt(ts)
        R_q, t_q = self.get_shared_rt(ts)
        return compose_rt(R_q, t_q, R_e, t_e)

    def transforms(self, ts, stem_tree=None):
        # Stage 2: T_b(t) = G(t) Q_b(t) E_b(t); Stage 4 (stem_tree != None): T_b(t) = T_FK(b, t) E_b(t)
        if stem_tree is not None:
            R_fk, t_fk = stem_tree.berry_fk_transforms(ts, self)
            R_e, t_e = self.get_residual_rt(ts)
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
        self.params["turns"].data.copy_(turns.float())
        self.params["offsets"].data.copy_(offsets.float())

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
        ).to(self.ids.device)
        b.centers_init.copy_(self.centers_init[keep_idx])
        b.rots_init.copy_(self.rots_init[keep_idx])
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


def berry_regularization_losses(model, ts):
    berries = model.berries
    surfels = model.berry_gaussians
    stem_tree = getattr(model, "stem_tree", None)
    r0 = berries.r0_scene

    # 1. Collision loss
    coll = berry_collision_loss(berries, ts, stem_tree=stem_tree)

    # 2. Aspect ratio + soft geometric init anchor (stronger for low-visibility berries)
    log_r = berries.get_log_radii()
    spread = log_r.max(dim=-1).values - log_r.min(dim=-1).values
    aspect = (F.relu(spread - math.log(ASPECT_FREE_LIMIT)) ** 2).mean()
    w_vis = 1.0 + 3.0 * (1.0 - berries.vis_frac)  # (B,)
    c_drift = (((berries.params["centers"] - berries.centers_init) / r0) ** 2).sum(dim=-1)
    r_drift = ((log_r - berries.log_radii_init) ** 2).sum(dim=-1)
    R_drift = ((berries.get_rotmats() - cont_6d_to_rmat(berries.rots_init)) ** 2).sum(dim=(-1, -2))
    anchor = ((c_drift + 2.0 * r_drift + 0.5 * R_drift) * w_vis).mean()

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
    offsets, turns = berries.params["offsets"], berries.params["turns"]
    smooth_res = compute_se3_smoothness_loss(turns, offsets / r0)
    small_res = (((offsets / r0) ** 2).sum(dim=-1).mean() + (turns ** 2).sum(dim=-1).mean())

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
        "aspect": aspect,
        "anchor": anchor,
        "smooth_world": smooth_world,
        "smooth_bases": smooth_bases,
        "smooth_res": smooth_res,
        "small_res": small_res,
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
def export_berry_outputs(model, dataset, berries_npz_path, export_dir):
    # Export refined berries_refined.npz (exact berries.npz schema in original COLMAP world coords),
    # Stage-2 stems_fg.npz + stems_fg.ply, and geometry diagnostics.json.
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

    refined = dict(orig)
    kept_ids = berries.ids.cpu().numpy().astype(orig["ids"].dtype)
    if len(kept_ids) != len(orig["ids"]) or not np.array_equal(kept_ids, orig["ids"]):
        id_to_orig = {int(bid): i for i, bid in enumerate(orig["ids"])}
        perm_orig = np.array([id_to_orig[int(bid)] for bid in kept_ids], dtype=np.int64)
        B_orig = len(orig["ids"])
        for k, v in list(refined.items()):
            if k in ("frames", "w2c", "K", "G", "depth_scale", "gpa_residual", "tracklet_ids", "tracklet_berry", "recip_berry"):
                continue
            if not k.startswith("point_") and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == B_orig:
                refined[k] = v[perm_orig]
    refined["G"] = G_colmap
    refined["radii"] = radii_colmap
    refined["poses"] = poses_colmap
    refined["x"] = x_cluster
    refined["ids"] = kept_ids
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

    # Diagnostics report (radii drift, aspect ratios, overlaps, flagged duplicate candidates)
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
    ids_np = berries.ids.cpu().numpy()
    severe_pairs = [
        {"a": int(ids_np[i]), "b": int(ids_np[j]), "overlap_r0": float(ov)}
        for i, j, ov in zip(triu[0], triu[1], overlap)
        if ov > 0.5
    ]
    diag = {
        "num_berries": int(B),
        "num_berry_surfels": int(model.num_berry_gaussians),
        "num_stem_fg": int(model.fg.num_gaussians if model.fg is not None else 0),
        "num_bg": int(model.num_bg_gaussians),
        "radii_ratio_min_med_max": [float(r_ratio.min()), float(np.median(r_ratio)), float(r_ratio.max())],
        "aspect_med_p95_max": [float(np.median(aspect)), float(np.percentile(aspect, 95)), float(aspect.max())],
        "center_shift_r0_med_p95_max": [float(np.median(c_shift)), float(np.percentile(c_shift, 95)), float(c_shift.max())],
        "overlap_pairs_gt_0.3r0": int((overlap > 0.3).sum()),
        "overlap_pairs_gt_0.5r0": int(len(severe_pairs)),
        "max_overlap_r0": float(overlap.max()) if len(overlap) else 0.0,
        "flagged_severe_overlap_pairs": severe_pairs[:25],
    }
    (export_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2))
    guru.info(f"Exported refined berries and diagnostics to {export_dir}")
    return diag
