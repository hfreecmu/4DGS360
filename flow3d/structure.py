"""Stage-4 botanical stem tree (StemTree) and branch-attached cylindrical stem Gaussians
(StemSurfels) for joint 4DGS360 refinement and live viser skeleton visualization.
"""

import json
import math
from pathlib import Path

import numpy as np
import roma
import torch
import torch.nn as nn
import torch.nn.functional as F
from ctgc.structure.export_physics import calibrate_physics, export_all_structure_outputs
from loguru import logger as guru
from pytorch3d.ops import knn_points

from flow3d.transforms import cont_6d_to_rmat, rmat_to_cont_6d

LEVEL_ROOT = 0
LEVEL_RACHIS = 1
LEVEL_PRIMARY = 2
LEVEL_SECONDARY = 3
LEVEL_TERTIARY = 4
LEVEL_PEDICEL = 5

MAX_NODE_DELTA_R0 = 0.50
MAX_SEG_RADIUS_LOG_DELTA = 0.25
STEM_COLOR_EPS = 1e-3


def _compute_depth_buckets(parent_np):
    N = len(parent_np)
    depth = np.zeros(N, dtype=np.int64)
    for i in range(N):
        d = 0
        cur = int(parent_np[i])
        while cur >= 0:
            d += 1
            cur = int(parent_np[cur])
        depth[i] = d
    max_d = int(depth.max()) if N > 0 else 0
    return [np.flatnonzero(depth == d) for d in range(1, max_d + 1)]


def _segment_frames(vecs):
    # Orthonormal frames [e1, e2, z] with z aligned along vecs (..., 3)
    z = F.normalize(vecs, dim=-1)
    use_x = z[..., 0:1].abs() < 0.9
    ref = torch.where(use_x, z.new_tensor([1.0, 0.0, 0.0]), z.new_tensor([0.0, 1.0, 0.0]))
    e1 = F.normalize(torch.linalg.cross(ref, z, dim=-1), dim=-1)
    e2 = torch.linalg.cross(z, e1, dim=-1)
    return torch.stack([e1, e2, z], dim=-1)


class StemTree(nn.Module):
    """Differentiable articulated grape stem tree in SceneModel's normalized world space.
    Edge (parent[i] -> i) rotates around p[parent[i], t] by joint_angles[i, t] (SO(3)),
    preserving exact bone lengths across all frames and pinning to identity at cano_t.
    """

    def __init__(
        self,
        parent,
        level,
        node_berry,
        berry_node_idx,
        berry_ids,
        berry_observed,
        obs_berry_perm,
        calyx_u,
        node_xyz_init,
        radius_init,
        stiffness_w,
        up_dir,
        cano_t,
        r0_scene,
        node_deltas,
        root_rots,
        root_transls,
        joint_angles,
        calyx_twist,
        log_radii_delta,
        node_observed=None,
        unseen_radii=None,
        unseen_centers_cano=None,
        unseen_rots_cano=None,
        node_ids=None,
    ):
        super().__init__()
        self.register_buffer("parent", parent.long())
        if node_ids is None:
            node_ids = torch.arange(parent.shape[0], dtype=torch.long, device=parent.device)
        self.register_buffer("node_ids", node_ids.long())
        self.register_buffer("level", level.long())
        self.register_buffer("node_berry", node_berry.long())
        if node_observed is None:
            node_observed = torch.ones(parent.shape[0], dtype=torch.bool, device=parent.device)
        self.register_buffer("node_observed", node_observed.bool())
        self.register_buffer("berry_node_idx", berry_node_idx.long())
        self.register_buffer("berry_ids", berry_ids.long())
        self.register_buffer("berry_observed", berry_observed.bool())
        # obs_berry_perm[b_model] -> index in berry_node_idx for observed berry b_model
        self.register_buffer("obs_berry_perm", obs_berry_perm.long())
        self.register_buffer("calyx_u", F.normalize(calyx_u.float(), dim=-1))
        self.register_buffer("node_xyz_init", node_xyz_init.float())
        self.register_buffer("radius_init", radius_init.float())
        self.register_buffer("stiffness_w", stiffness_w.float())
        self.register_buffer("up_dir", F.normalize(up_dir.float(), dim=-1))
        self.register_buffer("cano_t", torch.as_tensor(int(cano_t), dtype=torch.long))
        self.register_buffer("r0_scene", torch.as_tensor(float(r0_scene), dtype=torch.float32))
        self.register_buffer("is_interior", (node_berry < 0).bool())

        if unseen_radii is None:
            unseen_radii = torch.zeros(0, 3, dtype=torch.float32, device=parent.device)
        if unseen_centers_cano is None:
            unseen_centers_cano = torch.zeros(0, 3, dtype=torch.float32, device=parent.device)
        if unseen_rots_cano is None:
            n_u = unseen_centers_cano.shape[0]
            unseen_rots_cano = torch.eye(3, dtype=torch.float32, device=parent.device)[None].expand(n_u, 3, 3).clone()
        self.register_buffer("unseen_radii", unseen_radii.float())
        self.register_buffer("unseen_centers_cano", unseen_centers_cano.float())
        self.register_buffer("unseen_rots_cano", unseen_rots_cano.float())

        self._depth_buckets_np = _compute_depth_buckets(parent.detach().cpu().numpy())

        self.params = nn.ParameterDict(
            {
                "node_deltas": nn.Parameter(node_deltas.clone()),  # (N, 3)
                "root_rots": nn.Parameter(root_rots.clone()),  # (T, 6)
                "root_transls": nn.Parameter(root_transls.clone()),  # (T, 3)
                "joint_angles": nn.Parameter(joint_angles.clone()),  # (N, T, 3)
                "calyx_twist": nn.Parameter(calyx_twist.clone()),  # (B_obs, T, 3)
                "log_radii_delta": nn.Parameter(log_radii_delta.clone()),  # (N,)
            }
        )

    @property
    def num_nodes(self):
        return self.parent.shape[0]

    @property
    def num_frames(self):
        return self.params["root_transls"].shape[0]

    @property
    def num_obs_berries(self):
        return self.obs_berry_perm.shape[0]

    @property
    def num_unseen_berries(self):
        return self.unseen_centers_cano.shape[0]

    @staticmethod
    def init_from_state_dict(state_dict, prefix="stem_tree."):
        p = f"{prefix}params."
        return StemTree(
            parent=state_dict[f"{prefix}parent"],
            level=state_dict[f"{prefix}level"],
            node_berry=state_dict[f"{prefix}node_berry"],
            berry_node_idx=state_dict[f"{prefix}berry_node_idx"],
            berry_ids=state_dict[f"{prefix}berry_ids"],
            berry_observed=state_dict[f"{prefix}berry_observed"],
            obs_berry_perm=state_dict[f"{prefix}obs_berry_perm"],
            calyx_u=state_dict[f"{prefix}calyx_u"],
            node_xyz_init=state_dict[f"{prefix}node_xyz_init"],
            radius_init=state_dict[f"{prefix}radius_init"],
            stiffness_w=state_dict[f"{prefix}stiffness_w"],
            up_dir=state_dict[f"{prefix}up_dir"],
            cano_t=int(state_dict[f"{prefix}cano_t"].item()),
            r0_scene=float(state_dict[f"{prefix}r0_scene"].item()),
            node_deltas=state_dict[f"{p}node_deltas"],
            root_rots=state_dict[f"{p}root_rots"],
            root_transls=state_dict[f"{p}root_transls"],
            joint_angles=state_dict[f"{p}joint_angles"],
            calyx_twist=state_dict[f"{p}calyx_twist"],
            log_radii_delta=state_dict[f"{p}log_radii_delta"],
            node_observed=state_dict.get(f"{prefix}node_observed"),
            unseen_radii=state_dict.get(f"{prefix}unseen_radii"),
            unseen_centers_cano=state_dict.get(f"{prefix}unseen_centers_cano"),
            unseen_rots_cano=state_dict.get(f"{prefix}unseen_rots_cano"),
            node_ids=state_dict.get(f"{prefix}node_ids"),
        )

    @staticmethod
    def init_from_structure_npz(path, dataset, berries, device="cuda"):
        d = dict(np.load(path))
        A = dataset.transform[:3, :3].double().cpu().numpy()
        b_vec = dataset.transform[:3, 3].double().cpu().numpy()
        s = float(dataset.scale)

        parent = d["parent"].astype(np.int64)
        level = d["level"].astype(np.int64)
        node_berry = d["node_berry"].astype(np.int64)
        berry_node_idx = d["berry_node_idx"].astype(np.int64)
        berry_ids = d["berry_ids"].astype(np.int64)
        berry_observed = d["berry_observed"].astype(bool)
        cano_t = int(d["cano_t"])

        # Align observed berries in structure.npz with berries.ids order in SceneModel
        model_ids = berries.ids.detach().cpu().numpy().astype(np.int64)
        id_to_struct_b = {int(bid): idx for idx, bid in enumerate(berry_ids) if berry_observed[idx]}
        obs_perm = []
        for bid in model_ids:
            if int(bid) not in id_to_struct_b:
                raise ValueError(f"Berry id {bid} in model not found in observed berries of {path}")
            obs_perm.append(id_to_struct_b[int(bid)])
        obs_perm = np.asarray(obs_perm, dtype=np.int64)

        # Transform canonical nodes, radii, up_dir, root poses, and joint rotations to SceneModel normalized frame
        node_xyz_col = d["node_xyz_colmap"].astype(np.float64)
        node_xyz_norm = (node_xyz_col @ A.T + b_vec[None]) / s
        radius_norm = d["radius_colmap"].astype(np.float64) / s
        up_norm = d["up_dir"].astype(np.float64) @ A.T
        up_norm = up_norm / max(float(np.linalg.norm(up_norm)), 1e-8)

        r0_col = float(d["r0_colmap"])
        r0_scene = r0_col / s

        # Transform root motion: R_norm = A R_col A^T, t_norm = A (t_col_norm * r0_col) / s
        rv_col = d["root_rotvec"].astype(np.float64)  # (T, 3)
        rv_norm = rv_col @ A.T
        R_root_norm = roma.rotvec_to_rotmat(torch.from_numpy(rv_norm).float())
        root_rots = rmat_to_cont_6d(R_root_norm)
        root_transl_col = d["root_transl_norm"].astype(np.float64) * r0_col
        root_transls = torch.from_numpy((root_transl_col @ A.T) / s).float()

        # Transform joint rotvecs by orthogonal A: exp([A theta]_x) = A exp([theta]_x) A^T
        ja_col = d["joint_angles"].astype(np.float64)  # (N, T, 3)
        ja_norm = np.einsum("ij,ntj->nti", A, ja_col)
        ct_col = d["calyx_twist"].astype(np.float64)  # (B_obs_struct, T, 3)
        # Reorder calyx_twist to match model_ids
        obs_struct_indices = np.flatnonzero(berry_observed)
        struct_b_to_obs_row = {int(b_i): row for row, b_i in enumerate(obs_struct_indices)}
        ct_rows = [struct_b_to_obs_row[int(b_i)] for b_i in obs_perm]
        ct_norm = np.einsum("ij,btj->bti", A, ct_col[ct_rows])

        # Stiffness weight normalized by median for bending energy regularization
        k_bend = d["k_bend_nm_rad"].astype(np.float64)
        k_med = float(np.median(k_bend[1:])) if len(k_bend) > 1 else 1.0
        stiff_w = np.clip(k_bend / max(k_med, 1e-10), 0.08, 25.0)
        stiff_w[0] = 0.0

        # Optional unseen berries for viewer/export/360-deg completion
        node_observed = d["node_observed"].astype(bool) if "node_observed" in d else np.ones(len(parent), dtype=bool)
        unseen_sel = ~berry_observed
        if unseen_sel.any():
            unseen_c_col = d["c_berry_fk_colmap"][unseen_sel, cano_t].astype(np.float64)
            unseen_c_norm = torch.from_numpy((unseen_c_col @ A.T + b_vec[None]) / s).float()
            unseen_r_norm = torch.from_numpy(d["berry_radii_colmap"][unseen_sel].astype(np.float64) / s).float()
            unseen_R_col = d["R_berry_fk"][unseen_sel, cano_t].astype(np.float64)
            # Local-to-world orientation transforms by left-multiplying orthogonal A
            unseen_R_norm = torch.from_numpy(np.einsum("ij,ujk->uik", A, unseen_R_col)).float()
        else:
            unseen_c_norm = torch.zeros(0, 3, dtype=torch.float32)
            unseen_r_norm = torch.zeros(0, 3, dtype=torch.float32)
            unseen_R_norm = torch.zeros(0, 3, 3, dtype=torch.float32)

        N = len(parent)
        node_ids = d["node_ids"].astype(np.int64) if "node_ids" in d else np.arange(N, dtype=np.int64)
        tree = StemTree(
            parent=torch.from_numpy(parent),
            level=torch.from_numpy(level),
            node_berry=torch.from_numpy(node_berry),
            berry_node_idx=torch.from_numpy(berry_node_idx),
            berry_ids=torch.from_numpy(berry_ids),
            berry_observed=torch.from_numpy(berry_observed),
            obs_berry_perm=torch.from_numpy(obs_perm),
            calyx_u=torch.from_numpy(d["calyx_u"].astype(np.float32)),
            node_xyz_init=torch.from_numpy(node_xyz_norm.astype(np.float32)),
            radius_init=torch.from_numpy(radius_norm.astype(np.float32)),
            stiffness_w=torch.from_numpy(stiff_w.astype(np.float32)),
            up_dir=torch.from_numpy(up_norm.astype(np.float32)),
            cano_t=cano_t,
            r0_scene=r0_scene,
            node_deltas=torch.zeros(N, 3, dtype=torch.float32),
            root_rots=root_rots,
            root_transls=root_transls,
            joint_angles=torch.from_numpy(ja_norm.astype(np.float32)),
            calyx_twist=torch.from_numpy(ct_norm.astype(np.float32)),
            log_radii_delta=torch.zeros(N, dtype=torch.float32),
            node_observed=torch.from_numpy(node_observed),
            unseen_radii=unseen_r_norm,
            unseen_centers_cano=unseen_c_norm,
            unseen_rots_cano=unseen_R_norm,
            node_ids=torch.from_numpy(node_ids),
        ).to(device)
        guru.info(
            f"Loaded StemTree from {path}: {N} nodes, {len(obs_perm)} observed berries, "
            f"{int(unseen_sel.sum())} unseen berries, cano_t={cano_t}"
        )
        return tree

    def get_seg_radii(self):
        delta = MAX_SEG_RADIUS_LOG_DELTA * torch.tanh(self.params["log_radii_delta"] / MAX_SEG_RADIUS_LOG_DELTA)
        return self.radius_init * delta.exp()

    def get_node_xyz_cano(self, berries=None):
        max_shift = MAX_NODE_DELTA_R0 * self.r0_scene
        delta = max_shift * torch.tanh(self.params["node_deltas"] / max_shift.clamp_min(1e-6))
        xyz = self.node_xyz_init + torch.where(self.is_interior[:, None], delta, torch.zeros_like(delta))
        if berries is not None:
            # Keep observed berry leaf nodes locked strictly onto each berry's canonical calyx surface
            c_b = berries.params["centers"]
            R_b = berries.get_rotmats()
            r_b = berries.get_radii()
            u_obs = self.calyx_u[self.obs_berry_perm]
            v_calyx = torch.einsum("bij,bj->bi", R_b, r_b * u_obs)
            obs_leaves = self.berry_node_idx[self.obs_berry_perm]
            xyz = xyz.index_copy(0, obs_leaves, c_b + v_calyx)
            return xyz, v_calyx
        return xyz, None

    def forward_kinematics(self, ts, berries=None):
        # Returns R_full (N, t, 3, 3), p_full (N, t, 3), xyz_cano (N, 3), v_calyx (B_obs, 3) or None
        xyz_cano, v_calyx = self.get_node_xyz_cano(berries)
        device = xyz_cano.device
        if ts is None:
            R_id = torch.eye(3, device=device, dtype=xyz_cano.dtype)[None, None].expand(self.num_nodes, 1, 3, 3)
            return R_id, xyz_cano[:, None], xyz_cano, v_calyx

        t_len = ts.shape[0]
        is_cano = ts == self.cano_t
        par_safe = self.parent.clamp_min(0)
        offsets = xyz_cano - xyz_cano[par_safe]  # (N, 3)

        R_root_raw = cont_6d_to_rmat(self.params["root_rots"][ts])
        t_root_raw = self.params["root_transls"][ts]
        eye = torch.eye(3, device=device, dtype=xyz_cano.dtype).expand_as(R_root_raw)
        R_root = torch.where(is_cano[:, None, None], eye, R_root_raw)
        t_root = torch.where(is_cano[:, None], torch.zeros_like(t_root_raw), t_root_raw)
        p_root = xyz_cano[0][None] + t_root

        ja = self.params["joint_angles"][:, ts]
        ja = torch.where(is_cano[None, :, None], torch.zeros_like(ja), ja)
        dR_all = roma.rotvec_to_rotmat(ja)  # (N, t, 3, 3)

        R_full = torch.eye(3, device=device, dtype=xyz_cano.dtype)[None, None].expand(self.num_nodes, t_len, 3, 3).clone()
        p_full = xyz_cano[:, None].expand(self.num_nodes, t_len, 3).clone()
        R_full = R_full.index_copy(0, torch.zeros(1, dtype=torch.long, device=device), R_root[None])
        p_full = p_full.index_copy(0, torch.zeros(1, dtype=torch.long, device=device), p_root[None])

        for b_np in self._depth_buckets_np:
            b_idx = torch.as_tensor(b_np, dtype=torch.long, device=device)
            par_idx = self.parent[b_idx]
            R_child = R_full[par_idx] @ dR_all[b_idx]
            p_child = p_full[par_idx] + torch.einsum("ktij,kj->kti", R_child, offsets[b_idx])
            R_full = R_full.index_copy(0, b_idx, R_child)
            p_full = p_full.index_copy(0, b_idx, p_child)

        return R_full, p_full, xyz_cano, v_calyx

    def berry_fk_transforms(self, ts, berries):
        # Rigid world delta transforms (R_fk, t_fk) mapping canonical berry poses to frame ts
        R_full, p_full, _, v_calyx = self.forward_kinematics(ts, berries=berries)
        obs_leaves = self.berry_node_idx[self.obs_berry_perm]
        R_leaf = R_full[obs_leaves]  # (B_obs, t, 3, 3)
        p_leaf = p_full[obs_leaves]  # (B_obs, t, 3)
        if ts is None:
            B_obs = obs_leaves.shape[0]
            R_id = torch.eye(3, device=p_leaf.device, dtype=p_leaf.dtype)[None, None].expand(B_obs, 1, 3, 3)
            return R_id, torch.zeros(B_obs, 1, 3, device=p_leaf.device, dtype=p_leaf.dtype)

        is_cano = ts == self.cano_t
        ct = self.params["calyx_twist"][:, ts]
        ct = torch.where(is_cano[None, :, None], torch.zeros_like(ct), ct)
        R_fk = R_leaf @ roma.rotvec_to_rotmat(ct)  # (B_obs, t, 3, 3)
        c0 = berries.params["centers"]
        c_fk = p_leaf - torch.einsum("btij,bj->bti", R_fk, v_calyx)
        t_fk = c_fk - torch.einsum("btij,bj->bti", R_fk, c0)
        return R_fk, t_fk

    def segment_world_poses(self, ts, berries=None):
        # Returns (R_seg, p_start, p_end, seg_radii) for all segments i = 1..N-1
        R_full, p_full, _, _ = self.forward_kinematics(ts, berries=berries)
        par_idx = self.parent[1:]
        p_start = p_full[par_idx]  # (S, t, 3)
        p_end = p_full[1:]  # (S, t, 3)
        R_seg = R_full[1:]  # (S, t, 3, 3)
        seg_radii = self.get_seg_radii()[1:]  # (S,)
        return R_seg, p_start, p_end, seg_radii

    def unseen_berry_world_poses(self, ts, berries=None):
        # Returns (R_unseen, c_unseen, radii_unseen) for inferred unseen berries (empty if none)
        if self.num_unseen_berries == 0:
            z = self.node_xyz_init
            return z.new_zeros(0, 1, 3, 3), z.new_zeros(0, 1, 3), z.new_zeros(0, 3)
        R_full, p_full, xyz_cano, _ = self.forward_kinematics(ts, berries=berries)
        unseen_leaves = self.berry_node_idx[~self.berry_observed]
        R_leaf = R_full[unseen_leaves]  # (U, t, 3, 3)
        p_leaf = p_full[unseen_leaves]  # (U, t, 3)
        off_c = self.unseen_centers_cano - xyz_cano[unseen_leaves]
        c_u = p_leaf + torch.einsum("utij,uj->uti", R_leaf, off_c)
        R_u = R_leaf @ self.unseen_rots_cano[:, None]
        return R_u, c_u, self.unseen_radii

    def compute_point_fk_transforms(self, ts, points_cano, berries=None):
        # Drive generic Stage-2 fg Gaussians by nearest stem segment's exact FK transform
        if points_cano.shape[0] == 0:
            t_len = 1 if ts is None else ts.shape[0]
            return points_cano.new_empty(0, t_len, 3, 4)
        R_full, p_full, xyz_cano, _ = self.forward_kinematics(ts, berries=berries)
        seg_mid0 = 0.5 * (xyz_cano[self.parent[1:]] + xyz_cano[1:]).detach()
        _, nn_idx, _ = knn_points(points_cano.detach()[None], seg_mid0[None], K=1)
        seg_node = nn_idx[0, :, 0] + 1  # node index 1..N-1
        par_node = self.parent[seg_node]
        R_p = R_full[seg_node]  # (P, t, 3, 3)
        p_base0 = xyz_cano[par_node].detach()
        p_base_t = p_full[par_node]
        t_p = p_base_t - torch.einsum("ptij,pj->pti", R_p, p_base0)
        return torch.cat([R_p, t_p[..., None]], dim=-1)

    def regularization_losses(self, berries, ts):
        r0 = self.r0_scene
        # 1. Euler-Bernoulli flexural bending energy + 2nd-order temporal smoothness
        ja = self.params["joint_angles"]  # (N, T, 3)
        ct = self.params["calyx_twist"]  # (B_obs, T, 3)
        bend = (self.stiffness_w[:, None] * (ja ** 2).sum(dim=-1)).mean() + 0.5 * (ct ** 2).mean()
        if self.num_frames >= 3:
            acc = ja[:, 2:] - 2.0 * ja[:, 1:-1] + ja[:, :-2]
            smooth = (self.stiffness_w[:, None] * (acc ** 2).sum(dim=-1)).mean()
            acc_c = ct[:, 2:] - 2.0 * ct[:, 1:-1] + ct[:, :-2]
            smooth = smooth + 0.3 * (acc_c ** 2).mean()
        else:
            smooth = bend.new_tensor(0.0)

        # 2. Canonical interior node anchor + radius anchor
        xyz_cano, _ = self.get_node_xyz_cano(berries)
        anchor = (((xyz_cano[self.is_interior] - self.node_xyz_init[self.is_interior]) / r0) ** 2).mean()
        anchor = anchor + 0.5 * (self.params["log_radii_delta"] ** 2).mean()

        # 3. Canonical capsule-vs-ellipsoid stem-berry clearance (all observed + unseen berries)
        c_b = berries.params["centers"].detach()
        R_b = berries.get_rotmats().detach()
        r_b = berries.get_radii().detach().clamp_min(1e-6)
        B_tot = len(self.berry_ids)
        c_all = c_b.new_zeros(B_tot, 3)
        R_all = R_b.new_zeros(B_tot, 3, 3)
        r_all = r_b.new_zeros(B_tot, 3)
        c_all[self.obs_berry_perm] = c_b
        R_all[self.obs_berry_perm] = R_b
        r_all[self.obs_berry_perm] = r_b
        if self.num_unseen_berries > 0:
            unseen_mask = ~self.berry_observed
            c_all[unseen_mask] = self.unseen_centers_cano
            R_all[unseen_mask] = self.unseen_rots_cano
            r_all[unseen_mask] = self.unseen_radii.clamp_min(1e-6)
        a = xyz_cano[self.parent[1:]]
        b = xyz_cano[1:]
        r_seg = self.get_seg_radii()[1:]
        own_b = self.node_berry[1:]

        s_vals = torch.tensor([0.15, 0.38, 0.62, 0.85], device=r0.device)
        n_s = len(s_vals)
        pts = (1.0 - s_vals[None, :, None]) * a[:, None, :] + s_vals[None, :, None] * b[:, None, :]
        q = pts.reshape(-1, 3)  # (S*n_s, 3)
        diff = q[:, None, :] - c_all[None, :, :]
        local = torch.einsum("bij,pbj->pbi", R_all.transpose(-1, -2), diff)
        r_exp = r_all[None, :, :] + r_seg.repeat_interleave(n_s)[:, None, None]
        u_norm = (local / r_exp.clamp_min(1e-5)).norm(dim=-1)
        pen = F.relu(1.04 - u_norm)
        own_rep = own_b.repeat_interleave(n_s)
        is_tip = torch.arange(n_s, device=r0.device).repeat(len(a)) == (n_s - 1)
        b_arange = torch.arange(B_tot, device=r0.device)
        mask_self = (own_rep[:, None] == b_arange[None, :]) & is_tip[:, None]
        pen = pen.masked_fill(mask_self, 0.0)
        clearance = (pen ** 2).sum() / max(len(q), 1)

        return {"bend": bend, "smooth": smooth, "anchor": anchor, "clearance": clearance}


class StemSurfels(nn.Module):
    """Branch-attached cylindrical stem Gaussians rigidly driven by each stem segment's FK pose."""

    def __init__(self, seg_idx, s_init, angle_init, base_len, base_rad, colors, opacities, s_delta, log_scales):
        super().__init__()
        self.register_buffer("seg_idx", seg_idx.long())  # index into segments 0..S-1 (node seg_idx+1)
        self.register_buffer("s_init", s_init.float())  # (G_s,) along [0.08, 0.92]
        self.register_buffer("angle_init", angle_init.float())  # (G_s,) azimuth around tube
        self.register_buffer("base_len", base_len.float())  # (G_s,) nominal axial scale
        self.register_buffer("base_rad", base_rad.float())  # (G_s,) nominal radial scale
        self.params = nn.ParameterDict(
            {
                "colors": nn.Parameter(colors.clone()),  # (G_s, 3) logit RGB
                "opacities": nn.Parameter(opacities.clone()),  # (G_s,) logit opacity
                "s_delta": nn.Parameter(s_delta.clone()),  # (G_s,) small axial slide
                "log_scales": nn.Parameter(log_scales.clone()),  # (G_s, 2) radial, axial log delta
            }
        )

    @property
    def num_gaussians(self):
        return self.seg_idx.shape[0]

    @staticmethod
    def init_from_state_dict(state_dict, prefix="stem_gaussians."):
        p = f"{prefix}params."
        return StemSurfels(
            seg_idx=state_dict[f"{prefix}seg_idx"],
            s_init=state_dict[f"{prefix}s_init"],
            angle_init=state_dict[f"{prefix}angle_init"],
            base_len=state_dict[f"{prefix}base_len"],
            base_rad=state_dict[f"{prefix}base_rad"],
            colors=state_dict[f"{p}colors"],
            opacities=state_dict[f"{p}opacities"],
            s_delta=state_dict[f"{p}s_delta"],
            log_scales=state_dict[f"{p}log_scales"],
        )

    @staticmethod
    @torch.no_grad()
    def init_from_stem_tree(stem_tree, berries=None, fg_gaussians=None, device="cuda"):
        _, p_start, p_end, seg_radii = stem_tree.segment_world_poses(None, berries=berries)
        p_start = p_start[:, 0]  # (S, 3)
        p_end = p_end[:, 0]  # (S, 3)
        seg_len = (p_end - p_start).norm(dim=-1).clamp_min(1e-5)
        levels = stem_tree.level[1:].detach().cpu().numpy()
        node_berry = stem_tree.node_berry[1:].detach().cpu().numpy()
        berry_obs = stem_tree.berry_observed.detach().cpu().numpy()

        # Optional color/visibility seed from existing Stage-2 fg Gaussians
        fg_xyz = None
        fg_rgb = None
        if fg_gaussians is not None and fg_gaussians.num_gaussians > 0:
            op = fg_gaussians.get_opacities()
            keep = op > 0.25
            if keep.any():
                fg_xyz = fg_gaussians.params["means"][keep].detach()
                fg_rgb = fg_gaussians.get_colors()[keep].detach()

        seg_list, s_list, ang_list, blen_list, brad_list, col_list, op_list = [], [], [], [], [], [], []
        default_rgb = torch.tensor([0.36, 0.42, 0.22], device=device)
        r0 = float(stem_tree.r0_scene.item())

        for si in range(len(levels)):
            # Skip pedicels of unseen hallucinated berries (never render unseen berries/pedicels into ego RGB)
            nb = int(node_berry[si])
            if nb >= 0 and not berry_obs[nb]:
                continue
            lvl = int(levels[si])
            n_rings = 10 if lvl <= LEVEL_RACHIS else (6 if lvl <= LEVEL_SECONDARY else 4)
            n_around = 2 if lvl <= LEVEL_PRIMARY else 1
            s_vals = torch.linspace(0.08, 0.92, n_rings, device=device)
            ang_vals = torch.linspace(0.0, math.pi, n_around, device=device)
            L_i = float(seg_len[si].item())
            r_i = float(seg_radii[si].item())
            ax_scale = max(L_i / (1.8 * n_rings), r_i * 0.8)

            for sv in s_vals:
                pt = (1.0 - sv) * p_start[si] + sv * p_end[si]
                # Check if near visible Stage-2 stem points to seed color & higher initial opacity
                rgb = default_rgb
                init_op_logit = -2.2  # low opacity (~0.10) for hidden interior stems; sharpens where visible
                if fg_xyz is not None:
                    d_fg = (fg_xyz - pt[None]).norm(dim=-1)
                    d_min, idx_min = d_fg.min(dim=0)
                    if float(d_min.item()) < 0.75 * r0:
                        rgb = fg_rgb[idx_min].clamp(STEM_COLOR_EPS, 1.0 - STEM_COLOR_EPS)
                        init_op_logit = 0.2
                for av in ang_vals:
                    seg_list.append(si)
                    s_list.append(float(sv.item()))
                    ang_list.append(float(av.item()))
                    blen_list.append(ax_scale)
                    brad_list.append(r_i)
                    col_list.append(rgb)
                    op_list.append(init_op_logit)

        G_s = len(seg_list)
        if G_s == 0:
            z = torch.zeros(0, device=device)
            return StemSurfels(
                z.long(), z, z, z, z, torch.zeros(0, 3, device=device), z, z, torch.zeros(0, 2, device=device)
            )
        colors_t = torch.logit(torch.stack(col_list, dim=0).clamp(STEM_COLOR_EPS, 1.0 - STEM_COLOR_EPS))
        surf = StemSurfels(
            seg_idx=torch.tensor(seg_list, dtype=torch.long, device=device),
            s_init=torch.tensor(s_list, dtype=torch.float32, device=device),
            angle_init=torch.tensor(ang_list, dtype=torch.float32, device=device),
            base_len=torch.tensor(blen_list, dtype=torch.float32, device=device),
            base_rad=torch.tensor(brad_list, dtype=torch.float32, device=device),
            colors=colors_t,
            opacities=torch.tensor(op_list, dtype=torch.float32, device=device),
            s_delta=torch.zeros(G_s, dtype=torch.float32, device=device),
            log_scales=torch.zeros(G_s, 2, dtype=torch.float32, device=device),
        ).to(device)
        guru.info(f"Initialized {G_s} branch-attached StemSurfels along {len(levels)} stem segments")
        return surf

    def get_colors(self):
        return torch.sigmoid(self.params["colors"])

    def get_opacities(self):
        return torch.sigmoid(self.params["opacities"])

    def get_scales(self):
        delta = 0.35 * torch.tanh(self.params["log_scales"] / 0.35)
        sr = self.base_rad * delta[:, 0].exp()
        sl = self.base_len * delta[:, 1].exp()
        return torch.stack([sr, sr, sl], dim=-1)

    def compute_world_geometry(self, stem_tree, ts, berries=None):
        # Returns means (G_s, t, 3), quats wxyz (G_s, t, 4), scales (G_s, 3)
        _, p_start, p_end, _ = stem_tree.segment_world_poses(ts, berries=berries)  # (S, t, 3)
        si = self.seg_idx
        a = p_start[si]  # (G_s, t, 3)
        b = p_end[si]  # (G_s, t, 3)
        s_val = (self.s_init + 0.08 * torch.tanh(self.params["s_delta"])).clamp(0.02, 0.98)
        means = (1.0 - s_val[:, None, None]) * a + s_val[:, None, None] * b
        frames = _segment_frames(b - a)  # (G_s, t, 3, 3) with z along segment axis
        quats = roma.quat_xyzw_to_wxyz(roma.rotmat_to_unitquat(frames))
        quats = F.normalize(quats, p=2, dim=-1)
        scales = self.get_scales()
        return means, quats, scales


@torch.no_grad()
def export_refined_structure(model, train_dataset, orig_structure_path, orig_berries_path, export_dir):
    # Export refined Stage-4 StemTree back to COLMAP & metric coordinates (structure_refined.npz, MJCF, URDF, PLY)
    if model.stem_tree is None:
        return
    st = model.stem_tree
    berries = model.berries
    device = st.parent.device
    T = st.num_frames
    all_ts = torch.arange(T, device=device)

    A = train_dataset.transform[:3, :3].double().cpu().numpy()
    b_vec = train_dataset.transform[:3, 3].double().cpu().numpy()
    s = float(train_dataset.scale)

    orig_s = dict(np.load(orig_structure_path))
    orig_b = dict(np.load(orig_berries_path))
    kept_obs_ids = berries.ids.detach().cpu().numpy()
    if len(kept_obs_ids) != len(orig_b["ids"]) or not np.array_equal(kept_obs_ids, orig_b["ids"]):
        id_to_orig = {int(bid): i for i, bid in enumerate(orig_b["ids"])}
        perm_b = np.array([id_to_orig[int(bid)] for bid in kept_obs_ids], dtype=np.int64)
        B_orig = len(orig_b["ids"])
        for k, v in list(orig_b.items()):
            if k in ("frames", "w2c", "K", "G", "depth_scale", "gpa_residual", "tracklet_ids", "tracklet_berry", "recip_berry"):
                continue
            if not k.startswith("point_") and isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == B_orig:
                orig_b[k] = v[perm_b]
    cano_t = int(st.cano_t.item())

    R_full, p_full, xyz_cano, _ = st.forward_kinematics(all_ts, berries=berries)
    R_full_np = R_full.double().cpu().numpy()
    p_full_np = p_full.double().cpu().numpy()
    xyz_cano_np = xyz_cano.double().cpu().numpy()
    seg_rad_np = st.get_seg_radii().double().cpu().numpy()

    # Normalized -> COLMAP world
    xyz_cano_col = np.einsum("ji,nj->ni", A, xyz_cano_np * s - b_vec[None])
    p_world_col = np.einsum("ji,ntj->nti", A, p_full_np * s - b_vec[None, None])
    R_world_col = np.einsum("ji,ntjk,kl->ntil", A, R_full_np, A)
    radius_col = seg_rad_np * s
    parent_np = st.parent.cpu().numpy()
    for bucket in st._depth_buckets_np[1:]:
        idx = np.asarray(bucket, dtype=np.int64)
        radius_col[idx] = np.minimum(radius_col[idx], 0.98 * radius_col[parent_np[idx]])

    # Refined berry FK world poses (observed + unseen)
    R_b_fk_norm, t_b_fk_norm = st.berry_fk_transforms(all_ts, berries)
    R_b0_norm = berries.get_rotmats().double().cpu().numpy()
    c_b0_norm = berries.params["centers"].double().cpu().numpy()
    R_fk_np = R_b_fk_norm.double().cpu().numpy()
    t_fk_np = t_b_fk_norm.double().cpu().numpy()
    R_obs_t_norm = R_fk_np @ R_b0_norm[:, None]
    c_obs_t_norm = np.einsum("btij,bj->bti", R_fk_np, c_b0_norm) + t_fk_np

    R_obs_t_col = np.einsum("ji,btjk->btik", A, R_obs_t_norm)
    c_obs_t_col = np.einsum("ji,btj->bti", A, c_obs_t_norm * s - b_vec[None, None])
    r_obs_col = berries.get_radii().double().cpu().numpy() * s

    obs_mask = st.berry_observed.cpu().numpy()
    obs_perm = st.obs_berry_perm.cpu().numpy()
    B_tot = len(obs_mask)
    c_berry_col = np.zeros((B_tot, T, 3), dtype=np.float64)
    R_berry_col = np.zeros((B_tot, T, 3, 3), dtype=np.float64)
    r_berry_col = np.zeros((B_tot, 3), dtype=np.float64)
    c_berry_col[obs_perm] = c_obs_t_col
    R_berry_col[obs_perm] = R_obs_t_col
    r_berry_col[obs_perm] = r_obs_col
    if (~obs_mask).any():
        R_u_n, c_u_n, r_u_n = st.unseen_berry_world_poses(all_ts, berries=berries)
        c_berry_col[~obs_mask] = np.einsum("ji,utj->uti", A, c_u_n.double().cpu().numpy() * s - b_vec[None, None])
        R_berry_col[~obs_mask] = np.einsum("ji,utjk->utik", A, R_u_n.double().cpu().numpy())
        r_berry_col[~obs_mask] = r_u_n.double().cpu().numpy() * s

    # Transform joint angles and root poses back to COLMAP world
    ja_col = np.einsum("ji,ntj->nti", A, st.params["joint_angles"].double().cpu().numpy())
    ja_col[:, cano_t] = 0.0
    ct_col = np.einsum("ji,btj->bti", A, st.params["calyx_twist"].double().cpu().numpy())
    ct_col[:, cano_t] = 0.0
    R_root_n = cont_6d_to_rmat(st.params["root_rots"]).double().cpu().numpy()
    R_root_col = np.einsum("ji,tjk,kl->til", A, R_root_n, A)
    rv_root_col = roma.rotmat_to_rotvec(torch.from_numpy(R_root_col).float()).double().numpy()
    rv_root_col[cano_t] = 0.0
    r0_col = float(orig_s["r0_colmap"])
    tr_root_col = np.einsum("ji,tj->ti", A, st.params["root_transls"].double().cpu().numpy() * s) / max(r0_col, 1e-8)
    tr_root_col[cano_t] = 0.0

    tree_dict = {
        "c_mean_colmap": orig_s["c_mean_colmap"].astype(np.float64),
        "r0_colmap": r0_col,
        "cano_t": cano_t,
        "up_dir": orig_s["up_dir"].astype(np.float64),
        "node_ids": st.node_ids.cpu().numpy(),
        "parent": st.parent.cpu().numpy(),
        "level": st.level.cpu().numpy(),
        "node_berry": st.node_berry.cpu().numpy(),
        "node_observed": st.node_observed.cpu().numpy(),
        "berry_node_idx": st.berry_node_idx.cpu().numpy(),
        "berry_ids": st.berry_ids.cpu().numpy(),
        "berry_observed": obs_mask,
        "calyx_u": st.calyx_u.cpu().numpy(),
        "node_xyz_colmap": xyz_cano_col,
        "radius_colmap": radius_col,
        "p_world_colmap": p_world_col,
        "R_world": R_world_col,
        "c_berry_fk_colmap": c_berry_col,
        "R_berry_fk": R_berry_col,
        "berry_radii_colmap": r_berry_col,
        "joint_angles": ja_col,
        "calyx_twist": ct_col,
        "root_rotvec": rv_root_col,
        "root_transl": tr_root_col,
        "root_info": {"source": "stage4_joint_refined"},
        "total_swaps": 0,
        "num_stems_vis": 0,
    }
    berry_radius_mm = float(orig_s["berry_radius_mm"]) if "berry_radius_mm" in orig_s else 8.5
    physics = calibrate_physics(tree_dict, orig_b, berry_radius_mm=berry_radius_mm)

    # Audit FK-only error vs Stage-4 compliance residual so residuals never silently hide joint error.
    _, c_tot_norm = berries.world_poses(all_ts, stem_tree=st)
    c_tot_col = np.einsum("ji,btj->bti", A, c_tot_norm.double().cpu().numpy() * s - b_vec[None, None])
    res_mm = np.linalg.norm(c_tot_col - c_obs_t_col, axis=-1) * float(physics["scale_m"]) * 1000.0
    c_orig_col = orig_b["poses"][:, :, :3, 3].astype(np.float64)
    fk_err_r0 = np.linalg.norm(c_obs_t_col - c_orig_col, axis=-1) / max(r0_col, 1e-8)
    tot_err_r0 = np.linalg.norm(c_tot_col - c_orig_col, axis=-1) / max(r0_col, 1e-8)
    obs_vis = orig_b["state"] == 1 if "state" in orig_b else np.ones(fk_err_r0.shape, dtype=bool)
    tree_dict["fk_err_r0"] = fk_err_r0

    summary = export_all_structure_outputs(export_dir, tree_dict, orig_b, physics, prefix="refined")
    summary["stage4_fk_diagnostics"] = {
        "residual_mm_median": float(np.median(res_mm)),
        "residual_mm_p90": float(np.percentile(res_mm, 90)),
        "residual_mm_max": float(np.max(res_mm)),
        "fk_only_obs_rmse_r0": float(np.sqrt(np.mean(fk_err_r0[obs_vis] ** 2))) if obs_vis.any() else 0.0,
        "fk_plus_res_obs_rmse_r0": float(np.sqrt(np.mean(tot_err_r0[obs_vis] ** 2))) if obs_vis.any() else 0.0,
    }
    (Path(export_dir) / "structure_refined.json").write_text(json.dumps(summary, indent=2))
    guru.info(
        f"Exported refined Stage-4 structure (npz/xml/urdf/ply) to {export_dir}: {summary['files']} | "
        f"res_mm(p90={summary['stage4_fk_diagnostics']['residual_mm_p90']:.2f}, max={summary['stage4_fk_diagnostics']['residual_mm_max']:.2f}), "
        f"fk_only_rmse={summary['stage4_fk_diagnostics']['fk_only_obs_rmse_r0']:.3f}r0"
    )
    return summary
