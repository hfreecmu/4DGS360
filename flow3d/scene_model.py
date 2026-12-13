import roma
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat.rendering import rasterization

from flow3d.berries import BerrySet, BerrySurfels, SceneLighting
from flow3d.params import GaussianParams, MotionTree
from flow3d.structure import StemSurfels, StemTree


class SceneModel(nn.Module):
    def __init__(
        self,
        Ks,
        w2cs,
        fg_params,
        motion_tree=None,
        bg_params=None,
        berries=None,
        berry_gaussians=None,
        berry_lighting=None,
        stem_tree=None,
        stem_gaussians=None,
    ):
        super().__init__()
        self.fg = fg_params
        self.motion_tree = motion_tree
        if motion_tree is not None:
            self.num_frames = motion_tree.num_frames
        elif berries is not None:
            self.num_frames = berries.num_frames
        else:
            self.num_frames = w2cs.shape[0]
        self.bg = bg_params
        # berry runs: [generic fg | stem_gaussians | berry_gaussians | bg]
        self.berries = berries
        self.berry_gaussians = berry_gaussians
        self.berry_lighting = berry_lighting
        self.stem_tree = stem_tree
        self.stem_gaussians = stem_gaussians
        scene_scale = 1.0 if bg_params is None else bg_params.scene_scale
        self.register_buffer("bg_scene_scale", torch.as_tensor(scene_scale))
        self.register_buffer("Ks", Ks)
        self.register_buffer("w2cs", w2cs)

        self._current_xys = None
        self._current_radii = None
        self._current_img_wh = None

    @property
    def num_gaussians(self):
        return self.num_bg_gaussians + self.num_fg_gaussians

    @property
    def num_bg_gaussians(self):
        return self.bg.num_gaussians if self.bg is not None else 0

    @property
    def num_fg_gaussians(self):
        return self.fg.num_gaussians + self.num_stem_gaussians + self.num_berry_gaussians

    @property
    def num_stem_gaussians(self):
        return self.stem_gaussians.num_gaussians if self.stem_gaussians is not None else 0

    @property
    def num_berry_gaussians(self):
        return self.berry_gaussians.num_gaussians if self.berry_gaussians is not None else 0

    @property
    def has_bg(self):
        return self.bg is not None

    @torch.no_grad()
    def filter_berries_to_ids(self, keep_ids):
        # Prune observed BerrySet & BerrySurfels to match a filtered subset of berry IDs (e.g. from structure.npz)
        if self.berries is None:
            return
        keep_set = {int(i) for i in keep_ids}
        cur_ids = self.berries.ids.detach().cpu().numpy()
        keep_idx = [i for i, bid in enumerate(cur_ids) if int(bid) in keep_set]
        if len(keep_idx) == len(cur_ids):
            return
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=self.berries.ids.device)
        self.berries = self.berries.subset(idx_t)
        if self.berry_gaussians is not None:
            self.berry_gaussians = self.berry_gaussians.subset(idx_t)

    def gaussian_parts(self):
        # the Gaussian sets in render order, by parameter-name prefix
        return [
            (name, getattr(self, name))
            for name in ["fg", "stem_gaussians", "berry_gaussians", "bg"]
            if getattr(self, name) is not None
        ]

    def compute_poses_bg(self):
        assert self.bg is not None
        return self.bg.params["means"], self.bg.get_quats()

    def compute_stem_geometry(self, ts):
        return self.stem_gaussians.compute_world_geometry(self.stem_tree, ts, berries=self.berries)

    def compute_berry_geometry(self, ts):
        return self.berry_gaussians.compute_world_geometry(self.berries, ts, stem_tree=self.stem_tree)

    def compute_poses_berries(self, ts):
        means, quats, _, _ = self.compute_berry_geometry(ts)
        return means, quats

    def compute_poses_fg(self, ts, inds=None, include_berries=True):
        means = self.fg.params["means"]
        quats = self.fg.get_quats()
        if inds is not None:
            means = means[inds]
            quats = quats[inds]

        t_len = 1 if ts is None else ts.shape[0]
        if means.shape[0] > 0:
            if ts is not None:
                if self.motion_tree is not None:
                    transfms = self.motion_tree.compute_transforms_from_nodes(ts, means)
                elif self.berries is not None:
                    transfms = self.berries.compute_stem_transforms(ts, means, stem_tree=self.stem_tree)
                else:
                    raise RuntimeError("SceneModel has neither motion_tree nor berries to move fg Gaussians")

                means = torch.einsum("pnij,pj->pni", transfms, F.pad(means, (0, 1), value=1.0))
                quats = roma.quat_xyzw_to_wxyz(
                    roma.quat_product(
                        roma.rotmat_to_unitquat(transfms[..., :3, :3]),
                        roma.quat_wxyz_to_xyzw(quats[:, None]),
                    )
                )
                quats = F.normalize(quats, p=2, dim=-1)
            else:
                means = means[:, None]
                quats = quats[:, None]
        else:
            means = means.new_empty(0, t_len, 3)
            quats = quats.new_empty(0, t_len, 4)

        if include_berries and inds is None:
            parts_m = [means]
            parts_q = [quats]
            if self.stem_gaussians is not None and self.stem_tree is not None:
                sm, sq, _ = self.compute_stem_geometry(ts)
                parts_m.append(sm)
                parts_q.append(sq)
            if self.berry_gaussians is not None:
                bm, bq = self.compute_poses_berries(ts)
                parts_m.append(bm)
                parts_q.append(bq)
            means = torch.cat(parts_m, dim=0)
            quats = torch.cat(parts_q, dim=0)
        return means, quats

    def compute_poses_all(self, ts, return_berry_extras=False):
        fg_means, fg_quats = self.compute_poses_fg(ts, include_berries=False)
        parts_m = [fg_means]
        parts_q = [fg_quats]
        stem_scales = None
        if self.stem_gaussians is not None and self.stem_tree is not None:
            sm, sq, stem_scales = self.compute_stem_geometry(ts)
            parts_m.append(sm)
            parts_q.append(sq)
        berry_normals, berry_scales = None, None
        if self.berry_gaussians is not None:
            b_means, b_quats, berry_normals, berry_scales = self.compute_berry_geometry(ts)
            parts_m.append(b_means)
            parts_q.append(b_quats)
        means = torch.cat(parts_m, dim=0)
        quats = torch.cat(parts_q, dim=0)

        if self.has_bg:
            bg_means, bg_quats = self.compute_poses_bg()
            means = torch.cat([means, bg_means[:, None].expand(-1, means.shape[1], -1)], dim=0).contiguous()
            quats = torch.cat([quats, bg_quats[:, None].expand(-1, means.shape[1], -1)], dim=0).contiguous()

        if return_berry_extras:
            return means, quats, berry_normals, berry_scales
        return means, quats

    def get_berry_colors(self, berry_means=None, berry_normals=None, w2c=None):
        albedo = self.berry_gaussians.get_albedo()
        if self.berry_lighting is None or berry_means is None or berry_normals is None or w2c is None:
            return albedo
        cam_pos = -(w2c[:3, :3].T @ w2c[:3, 3])
        return self.berry_lighting.shade(albedo, berry_normals, berry_means, cam_pos)

    def get_colors_all(self, fg_only=False, berry_means=None, berry_normals=None, w2c=None):
        colors = [self.fg.get_colors()]
        if self.stem_gaussians is not None:
            colors.append(self.stem_gaussians.get_colors())
        if self.berry_gaussians is not None:
            colors.append(self.get_berry_colors(berry_means, berry_normals, w2c))
        if self.bg is not None and not fg_only:
            colors.append(self.bg.get_colors())
        return torch.cat(colors, dim=0).contiguous()

    def get_scales_all(self, fg_only=False, berry_scales=None):
        scales = [self.fg.get_scales()]
        if self.stem_gaussians is not None:
            scales.append(self.stem_gaussians.get_scales())
        if self.berry_gaussians is not None:
            if berry_scales is None:
                _, _, berry_scales = self.berry_gaussians.get_local_geometry(self.berries)
            scales.append(berry_scales)
        if self.bg is not None and not fg_only:
            scales.append(self.bg.get_scales())
        return torch.cat(scales, dim=0).contiguous()

    def get_opacities_all(self, fg_only=False):
        opacities = [self.fg.get_opacities()]
        if self.stem_gaussians is not None:
            opacities.append(self.stem_gaussians.get_opacities())
        if self.berry_gaussians is not None:
            opacities.append(self.berry_gaussians.get_opacities())
        if self.bg is not None and not fg_only:
            opacities.append(self.bg.get_opacities())
        return torch.cat(opacities, dim=0).contiguous()

    @staticmethod
    def init_from_state_dict(state_dict, prefix=""):
        fg = GaussianParams.init_from_state_dict(state_dict, prefix=f"{prefix}fg.params.")
        if f"{prefix}fg.visibilities" in state_dict:
            fg.visibilities = state_dict[f"{prefix}fg.visibilities"]

        bg = (
            GaussianParams.init_from_state_dict(state_dict, prefix=f"{prefix}bg.params.")
            if any(k.startswith(f"{prefix}bg.") for k in state_dict)
            else None
        )
        if bg is not None and f"{prefix}bg.visibilities" in state_dict:
            bg.visibilities = state_dict[f"{prefix}bg.visibilities"]

        motion_tree = (
            MotionTree.init_from_state_dict(state_dict, prefix=f"{prefix}motion_tree.")
            if f"{prefix}motion_tree.child_nodes_per_level" in state_dict
            else None
        )
        berries, berry_gaussians, berry_lighting = None, None, None
        if f"{prefix}berries.ids" in state_dict:
            berries = BerrySet.init_from_state_dict(state_dict, prefix=f"{prefix}berries.")
            berry_gaussians = BerrySurfels.init_from_state_dict(state_dict, prefix=f"{prefix}berry_gaussians.")
            if f"{prefix}berry_lighting.params.sh_irrad" in state_dict:
                berry_lighting = SceneLighting.init_from_state_dict(state_dict, prefix=f"{prefix}berry_lighting.")
        stem_tree, stem_gaussians = None, None
        if f"{prefix}stem_tree.parent" in state_dict:
            stem_tree = StemTree.init_from_state_dict(state_dict, prefix=f"{prefix}stem_tree.")
        if f"{prefix}stem_gaussians.seg_idx" in state_dict:
            stem_gaussians = StemSurfels.init_from_state_dict(state_dict, prefix=f"{prefix}stem_gaussians.")
        Ks = state_dict[f"{prefix}Ks"]
        w2cs = state_dict[f"{prefix}w2cs"]
        return SceneModel(
            Ks, w2cs, fg, motion_tree, bg, berries, berry_gaussians, berry_lighting, stem_tree, stem_gaussians
        )

    def render(
        self,
        t,
        w2cs,
        Ks,
        img_wh,
        target_ts=None,
        target_w2cs=None,
        bg_color=1.0,
        colors_override=None,
        means=None,
        quats=None,
        target_means=None,
        berry_normals=None,
        berry_scales=None,
        berry_id_codes=None,
        return_color=True,
        return_depth=False,
        return_mask=False,
        fg_only=False,
        berries_only=False,
        stems_only=False,
        bg_only=False,
        bg_white=False,
        show_inferred=False,
        filter_mask=None,
        show_nodes=False,
    ):
        device = w2cs.device
        C = w2cs.shape[0]
        W, H = img_wh
        ts_t = torch.tensor([t], device=device) if t is not None else None

        if stems_only:
            fg_m, fg_q = self.compute_poses_fg(ts_t, include_berries=False)
            parts_m = [fg_m[:, 0]]
            parts_q = [fg_q[:, 0]]
            parts_s = [self.fg.get_scales()]
            parts_o = [self.fg.get_opacities()]
            parts_c = [self.fg.get_colors()] if return_color else []
            if self.stem_gaussians is not None and self.stem_tree is not None:
                s_means, s_quats, s_scales = self.compute_stem_geometry(ts_t)
                parts_m.append(s_means[:, 0])
                parts_q.append(s_quats[:, 0])
                parts_s.append(s_scales)
                parts_o.append(self.stem_gaussians.get_opacities())
                if return_color:
                    parts_c.append(self.stem_gaussians.get_colors())
            means = torch.cat(parts_m, dim=0).contiguous()
            quats = torch.cat(parts_q, dim=0).contiguous()
            scales = torch.cat(parts_s, dim=0).contiguous()
            opacities = torch.cat(parts_o, dim=0).contiguous()
            N = means.shape[0]
            if colors_override is None:
                colors_override = torch.cat(parts_c, dim=0).contiguous() if return_color else torch.zeros(N, 0, device=device)
        elif berries_only:
            assert self.berry_gaussians is not None
            b_means, b_quats, b_normals, b_scales = self.compute_berry_geometry(ts_t)
            means = b_means[:, 0].contiguous()
            quats = b_quats[:, 0].contiguous()
            scales = b_scales.contiguous()
            opacities = self.berry_gaussians.get_opacities().contiguous()
            N = means.shape[0]
            if colors_override is None:
                if return_color:
                    colors_override = self.get_berry_colors(means, b_normals[:, 0], w2cs[0])
                else:
                    colors_override = torch.zeros(N, 0, device=device)
        elif bg_only:
            assert self.bg is not None
            means, quats = self.compute_poses_bg()
            scales = self.bg.get_scales()
            opacities = self.bg.get_opacities()
            N = means.shape[0]
            if colors_override is None:
                colors_override = self.bg.get_colors() if return_color else torch.zeros(N, 0, device=device)
        else:
            N = self.num_fg_gaussians if fg_only else self.num_gaussians
            n_pre_berry = self.fg.num_gaussians + self.num_stem_gaussians
            n_berry = self.num_berry_gaussians
            if means is None or quats is None:
                if fg_only:
                    fg_m, fg_q = self.compute_poses_fg(ts_t, include_berries=False)
                    parts_m, parts_q = [fg_m[:, 0]], [fg_q[:, 0]]
                    if self.stem_gaussians is not None and self.stem_tree is not None:
                        s_m, s_q, _ = self.compute_stem_geometry(ts_t)
                        parts_m.append(s_m[:, 0])
                        parts_q.append(s_q[:, 0])
                    if self.berry_gaussians is not None:
                        b_m, b_q, b_n, b_s = self.compute_berry_geometry(ts_t)
                        parts_m.append(b_m[:, 0])
                        parts_q.append(b_q[:, 0])
                        berry_normals = b_n[:, 0]
                        berry_scales = b_s
                    means = torch.cat(parts_m, dim=0)
                    quats = torch.cat(parts_q, dim=0)
                else:
                    means_all, quats_all, b_n, b_s = self.compute_poses_all(ts_t, return_berry_extras=True)
                    means, quats = means_all[:, 0], quats_all[:, 0]
                    berry_normals = b_n[:, 0] if b_n is not None else None
                    berry_scales = b_s

            b_means_slice = means[n_pre_berry : n_pre_berry + n_berry] if n_berry > 0 else None
            if n_berry > 0 and berry_normals is None:
                # 3rd column of world surfel orientation is outward surface normal
                b_rot = roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(quats[n_pre_berry : n_pre_berry + n_berry]))
                berry_normals = b_rot[..., :, 2]

            if colors_override is None:
                if return_color:
                    colors_override = self.get_colors_all(
                        fg_only,
                        berry_means=b_means_slice,
                        berry_normals=berry_normals,
                        w2c=w2cs[0],
                    )
                    if bg_white and self.has_bg and not fg_only:
                        colors_override = colors_override.clone()
                        colors_override[self.num_fg_gaussians :] = 1.0
                else:
                    colors_override = torch.zeros(N, 0, device=device)

            scales = self.get_scales_all(fg_only, berry_scales=berry_scales)
            opacities = self.get_opacities_all(fg_only)

        # Optionally append photorealistic synthesized surfels for inferred backside berries (render-time toggle)
        n_unseen_added = 0
        if (
            show_inferred
            and not bg_only
            and not stems_only
            and self.stem_tree is not None
            and self.stem_tree.num_unseen_berries > 0
            and self.berry_gaussians is not None
            and self.berries is not None
            and target_ts is None
            and berry_id_codes is None
        ):
            u_m, u_q, u_n, u_s, u_alb, u_op = self.berry_gaussians.synthesize_unseen_surfels(
                self.berries, self.stem_tree, ts_t
            )
            n_unseen_added = u_m.shape[0]
            if n_unseen_added > 0:
                u_m0 = u_m[:, 0].contiguous()
                u_q0 = u_q[:, 0].contiguous()
                u_n0 = u_n[:, 0].contiguous()
                if return_color:
                    if self.berry_lighting is not None:
                        cam_pos = -(w2cs[0, :3, :3].T @ w2cs[0, :3, 3])
                        u_rgb = self.berry_lighting.shade(u_alb, u_n0, u_m0, cam_pos)
                    else:
                        u_rgb = u_alb
                else:
                    u_rgb = torch.zeros(n_unseen_added, colors_override.shape[-1], device=device)
                means = torch.cat([means, u_m0], dim=0).contiguous()
                quats = torch.cat([quats, u_q0], dim=0).contiguous()
                scales = torch.cat([scales, u_s], dim=0).contiguous()
                opacities = torch.cat([opacities, u_op], dim=0).contiguous()
                colors_override = torch.cat([colors_override, u_rgb], dim=0).contiguous()
                N = means.shape[0]

        D = colors_override.shape[-1]
        if isinstance(bg_color, float):
            bg_color = torch.full((C, D), bg_color, device=device)

        mode = "RGB"
        ds_expected = {"img": D}

        if return_mask and not berries_only and not stems_only and not bg_only:
            if self.has_bg and not fg_only:
                mask_values = torch.zeros((N, 1), device=device)
                mask_values[: self.num_fg_gaussians] = 1.0
                if n_unseen_added > 0:
                    mask_values[N - n_unseen_added :] = 1.0
            else:
                mask_values = torch.ones((N, 1), device=device)
            colors_override = torch.cat([colors_override, mask_values], dim=-1)
            bg_color = torch.cat([bg_color, torch.zeros(C, 1, device=device)], dim=-1)
            ds_expected["mask"] = 1

        if berry_id_codes is not None and self.berry_gaussians is not None and not bg_only and not stems_only:
            d_id = berry_id_codes.shape[-1]
            b_feats = berry_id_codes[self.berry_gaussians.berry_index]
            if berries_only:
                id_vals = b_feats
            else:
                id_vals = torch.zeros((N, d_id), device=device, dtype=b_feats.dtype)
                n_pre_berry = self.fg.num_gaussians + self.num_stem_gaussians
                n_berry = self.num_berry_gaussians
                id_vals[n_pre_berry : n_pre_berry + n_berry] = b_feats
            colors_override = torch.cat([colors_override, id_vals], dim=-1)
            bg_color = torch.cat([bg_color, torch.zeros(C, d_id, device=device)], dim=-1)
            ds_expected["berry_id"] = d_id

        B_tgt = 0
        if target_ts is not None:
            B_tgt = target_ts.shape[0]
            if target_means is None:
                pose_fnc = self.compute_poses_fg if fg_only else self.compute_poses_all
                target_means, _ = pose_fnc(target_ts)
            if target_w2cs is not None:
                target_means = torch.einsum(
                    "bij,pbj->pbi",
                    target_w2cs[:, :3],
                    F.pad(target_means, (0, 1), value=1.0),
                )
            track_3d_vals = target_means.flatten(-2)
            d_track = track_3d_vals.shape[-1]
            colors_override = torch.cat([colors_override, track_3d_vals], dim=-1)
            bg_color = torch.cat([bg_color, torch.zeros(C, d_track, device=device)], dim=-1)
            ds_expected["tracks_3d"] = d_track

        assert colors_override.shape[-1] == sum(ds_expected.values())
        assert bg_color.shape[-1] == sum(ds_expected.values())

        if return_depth:
            mode = "RGB+ED"
            ds_expected["depth"] = 1

        if show_nodes:
            if self.motion_tree is not None:
                level = self.motion_tree.leaf_level
                node_positions = self.motion_tree.motion_nodes[level].get_positions()
            elif self.berries is not None:
                _, node_positions = self.berries.world_poses(ts_t, stem_tree=self.stem_tree)
                node_positions = node_positions[:, 0]
            else:
                node_positions = torch.zeros(0, 3, device=device)
            num_nodes = node_positions.shape[0]
            means = node_positions
            quats = torch.zeros(num_nodes, 4, device=device)
            quats[:, 0] = 1.0
            scales = torch.full((num_nodes, 3), 0.01, device=device)
            opacities = torch.ones(num_nodes, device=device) * 0.5
            colors_override = torch.zeros(num_nodes, sum(ds_expected.values()), device=device)
            if return_color:
                colors_override[:, :3] = torch.tensor([1.0, 0.0, 0.0], device=device)
            N = num_nodes

        if filter_mask is not None and not show_nodes:
            assert filter_mask.shape == (N,)
            means = means[filter_mask]
            quats = quats[filter_mask]
            scales = scales[filter_mask]
            opacities = opacities[filter_mask]
            colors_override = colors_override[filter_mask]

        if means.shape[0] == 0:
            out_dict = {}
            for name, dim in ds_expected.items():
                if name == "tracks_3d":
                    out_dict[name] = torch.zeros(C, H, W, B_tgt, 3, device=device)
                elif name == "img":
                    out_dict[name] = bg_color[:, :dim][:, None, None, :].expand(C, H, W, dim)
                else:
                    out_dict[name] = torch.zeros(C, H, W, dim, device=device)
            out_dict["acc"] = torch.zeros(C, H, W, 1, device=device)
            return out_dict

        render_colors, alphas, info = rasterization(
            means=means.contiguous(),
            quats=quats.contiguous(),
            scales=scales.contiguous(),
            opacities=opacities.contiguous(),
            colors=colors_override.contiguous(),
            backgrounds=bg_color.contiguous(),
            viewmats=w2cs,
            Ks=Ks,
            width=W,
            height=H,
            packed=False,
            render_mode=mode,
        )
        if self.training and info["means2d"].requires_grad and not berries_only and not stems_only and not bg_only:
            self._current_xys = info["means2d"]
            self._current_radii = info["radii"]
            self._current_img_wh = img_wh
            self._current_xys.retain_grad()

        assert render_colors.shape[-1] == sum(ds_expected.values())
        outputs = torch.split(render_colors, list(ds_expected.values()), dim=-1)
        out_dict = {}
        for i, (name, dim) in enumerate(ds_expected.items()):
            x = outputs[i]
            assert x.shape[-1] == dim, f"{x.shape[-1]=} != {dim=}"
            if name == "tracks_3d":
                x = x.reshape(C, H, W, B_tgt, 3)
            out_dict[name] = x
        out_dict["acc"] = alphas
        return out_dict

    @torch.no_grad()
    def find_gaussian_near_node(self, level=None):
        assert self.motion_tree is not None
        if level is None:
            level = self.motion_tree.leaf_level
        gaussian_means = self.compute_poses_fg(None)[0][:, 0]
        node_positions = self.motion_tree.motion_nodes[level].get_positions()
        node_radius = self.motion_tree.motion_nodes[level].get_radius()
        distances = torch.norm(node_positions[:, None, :] - gaussian_means[None, :, :], dim=-1)
        return distances < node_radius[:, None]
