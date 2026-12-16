from pathlib import Path
from typing import Callable, Literal, Optional, Tuple, Union

import numpy as np
import torch
import trimesh
from jaxtyping import Float32, UInt8
from nerfview import CameraState, Viewer
from viser import Icon, ViserServer

from flow3d.vis.playback_panel import add_gui_playback_group
from flow3d.vis.render_panel import populate_render_tab

_ELLIPSOID_SOLID_SPHERE = trimesh.creation.icosphere(subdivisions=2)
_ELLIPSOID_WIRE_SPHERE = trimesh.creation.icosphere(subdivisions=1)
_BERRY_PALETTE = np.random.default_rng(0).integers(60, 256, (256, 3), dtype=np.uint8)[:, ::-1]
_VIEW_MODES_BERRIES = ("Splats", "Ellipsoids", "Splats + Ellipsoids", "Splats + Wireframe")
_VIEW_MODES_FULL = (
    "Splats",
    "Ellipsoids",
    "Skeleton",
    "Translucent + Skeleton",
    "Splats + Skeleton",
    "Splats + Ellipsoids",
    "Splats + Wireframe",
)
_SPLATS_HIDDEN_MODES = ("Ellipsoids", "Skeleton", "Translucent + Skeleton")
_STEM_LEVEL_COLORS = {
    0: (110, 72, 42),
    1: (125, 118, 52),
    2: (84, 152, 62),
    3: (106, 178, 74),
    4: (128, 194, 86),
    5: (152, 206, 98),
}


def _build_ellipsoid_mesh_arrays(R, c, r, sphere):
    verts = np.einsum("nij,vj->nvi", R * r[:, None, :], sphere.vertices) + c[:, None]
    faces = sphere.faces[None] + len(sphere.vertices) * np.arange(len(c))[:, None, None]
    return verts.reshape(-1, 3).astype(np.float32), faces.reshape(-1, 3).astype(np.int32)


def _rot_align_z(vec):
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-8:
        return np.eye(3, dtype=np.float64)
    z = vec / nrm
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x = x / max(float(np.linalg.norm(x)), 1e-8)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _build_skeleton_trimesh(p_start, p_end, levels, radii, node_obs=None, sections=8):
    meshes = []
    for i in range(len(p_start)):
        a = p_start[i]
        b = p_end[i]
        vec = b - a
        L = float(np.linalg.norm(vec))
        if L < 1e-6:
            continue
        r = max(float(radii[i]), 1e-4)
        cyl = trimesh.creation.cylinder(radius=r, height=L, sections=sections)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _rot_align_z(vec)
        T[:3, 3] = 0.5 * (a + b)
        cyl.apply_transform(T)
        if node_obs is not None and not bool(node_obs[i]):
            rgb = (65, 195, 175)
        else:
            rgb = _STEM_LEVEL_COLORS.get(int(levels[i]), (100, 160, 80))
        rgba = np.array([rgb[0], rgb[1], rgb[2], 255], dtype=np.uint8)
        cyl.visual.vertex_colors = np.tile(rgba, (len(cyl.vertices), 1))
        meshes.append(cyl)
    if not meshes:
        return trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), process=False)
    return trimesh.util.concatenate(meshes)


class DynamicViewer(Viewer):
    def __init__(
        self,
        server: ViserServer,
        render_fn: Callable[
            [CameraState, Tuple[int, int]],
            Union[
                UInt8[np.ndarray, "H W 3"],
                Tuple[UInt8[np.ndarray, "H W 3"], Optional[Float32[np.ndarray, "H W"]]],
            ],
        ],
        num_frames: int,
        work_dir: str,
        mode: Literal["rendering", "training"] = "rendering",
        model=None,
    ):
        self.num_frames = num_frames
        self.work_dir = Path(work_dir)
        self.model = model
        self.has_berries = model is not None and getattr(model, "berries", None) is not None
        self.has_structure = model is not None and getattr(model, "stem_tree", None) is not None
        self.has_stem_gaussians = model is not None and getattr(model, "stem_gaussians", None) is not None
        self.has_unseen = self.has_structure and model.stem_tree.num_unseen_berries > 0
        self._berry_solid_handle = None
        self._berry_translucent_handle = None
        self._berry_wire_handle = None
        self._skeleton_handle = None
        self._unseen_handle = None
        self._berry_mesh_state = None
        self._view_mode_dropdown = None
        self._berries_only_checkbox = None
        self._stems_only_checkbox = None
        self._show_inferred_checkbox = None
        super().__init__(server, render_fn, mode)

    def view_mode(self):
        if self._view_mode_dropdown is None:
            return "Splats"
        return self._view_mode_dropdown.value

    def hides_splats(self):
        return self.view_mode() in _SPLATS_HIDDEN_MODES

    def berries_only(self):
        if self._berries_only_checkbox is None:
            return False
        return bool(self._berries_only_checkbox.value)

    def stems_only(self):
        if self._stems_only_checkbox is None:
            return False
        return bool(self._stems_only_checkbox.value)

    def show_inferred(self):
        if self._show_inferred_checkbox is None:
            return False
        return bool(self._show_inferred_checkbox.value)

    def showing_ellipsoids(self):
        return (self.has_berries or self.has_structure) and self.view_mode() != "Splats"

    def _hide_handle(self, handle):
        if handle is not None:
            handle.visible = False

    def update_berry_ellipsoids(self, force=False):
        if not self.has_berries and not self.has_structure:
            return
        mode = self.view_mode()
        show_inf = self.show_inferred()
        if mode == "Splats":
            for h in (
                self._berry_solid_handle,
                self._berry_translucent_handle,
                self._berry_wire_handle,
                self._skeleton_handle,
                self._unseen_handle,
            ):
                self._hide_handle(h)
            self._berry_mesh_state = ("Splats", None, False)
            return

        t = None if self._canonical_checkbox.value else int(self._playback_guis[0].value)
        if not force and self._berry_mesh_state == (mode, t, show_inf):
            return

        need_berries = mode in (
            "Ellipsoids",
            "Translucent + Skeleton",
            "Splats + Ellipsoids",
            "Splats + Wireframe",
        )
        need_skeleton = self.has_structure and mode in ("Skeleton", "Translucent + Skeleton", "Splats + Skeleton")
        need_unseen = self.has_unseen and show_inf and mode in (
            "Ellipsoids",
            "Translucent + Skeleton",
            "Splats + Ellipsoids",
            "Splats + Wireframe",
        )

        R_np, c_np, r_np, ids_np = None, None, None, None
        ps_np, pe_np, lvl_np, srad_np, nobs_np = None, None, None, None, None
        Ru_np, cu_np, ru_np = None, None, None

        with self.lock, torch.no_grad():
            berries = self.model.berries
            stem_tree = getattr(self.model, "stem_tree", None)
            dev = berries.ids.device if berries is not None else stem_tree.parent.device
            ts_t = torch.tensor([t], device=dev) if t is not None else None
            if need_berries and berries is not None:
                R_w, c_w = berries.world_poses(ts_t, stem_tree=stem_tree)
                R_np = R_w[:, 0].detach().cpu().numpy()
                c_np = c_w[:, 0].detach().cpu().numpy()
                r_np = berries.get_radii().detach().cpu().numpy()
                ids_np = berries.ids.detach().cpu().numpy()
            if need_skeleton and stem_tree is not None:
                _, p_start, p_end, seg_rad = stem_tree.segment_world_poses(ts_t, berries=berries)
                ps_np = p_start[:, 0].detach().cpu().numpy()
                pe_np = p_end[:, 0].detach().cpu().numpy()
                lvl_np = stem_tree.level[1:].detach().cpu().numpy()
                srad_np = seg_rad.detach().cpu().numpy()
                if hasattr(stem_tree, "node_observed"):
                    nobs_np = stem_tree.node_observed[1:].detach().cpu().numpy().astype(bool)
                else:
                    nb = stem_tree.node_berry[1:].detach().cpu().numpy()
                    bobs = stem_tree.berry_observed.detach().cpu().numpy()
                    nobs_np = np.array([nb[i] < 0 or bobs[nb[i]] for i in range(len(nb))], dtype=bool)
                # Hide inferred backside branches & pedicels unless Show Inferred Berries is enabled
                if not show_inf:
                    ps_np = ps_np[nobs_np]
                    pe_np = pe_np[nobs_np]
                    lvl_np = lvl_np[nobs_np]
                    srad_np = srad_np[nobs_np]
                    nobs_np = nobs_np[nobs_np]
            if need_unseen and stem_tree is not None:
                R_u, c_u, r_u = stem_tree.unseen_berry_world_poses(ts_t, berries=berries)
                Ru_np = R_u[:, 0].detach().cpu().numpy()
                cu_np = c_u[:, 0].detach().cpu().numpy()
                ru_np = r_u.detach().cpu().numpy()

        # Update berry mesh handle
        if mode == "Splats + Wireframe" and R_np is not None:
            self._hide_handle(self._berry_solid_handle)
            self._hide_handle(self._berry_translucent_handle)
            verts, faces = _build_ellipsoid_mesh_arrays(R_np, c_np, r_np, _ELLIPSOID_WIRE_SPHERE)
            self._berry_wire_handle = self.server.scene.add_mesh_simple(
                "/berries_wire",
                vertices=verts,
                faces=faces,
                color=(0, 235, 255),
                wireframe=True,
                visible=True,
            )
        elif mode == "Translucent + Skeleton" and R_np is not None:
            self._hide_handle(self._berry_solid_handle)
            self._hide_handle(self._berry_wire_handle)
            verts, faces = _build_ellipsoid_mesh_arrays(R_np, c_np, r_np, _ELLIPSOID_SOLID_SPHERE)
            self._berry_translucent_handle = self.server.scene.add_mesh_simple(
                "/berries_translucent",
                vertices=verts,
                faces=faces,
                color=(155, 110, 185),
                opacity=0.26,
                visible=True,
            )
        elif mode in ("Ellipsoids", "Splats + Ellipsoids") and R_np is not None:
            self._hide_handle(self._berry_wire_handle)
            self._hide_handle(self._berry_translucent_handle)
            verts, faces = _build_ellipsoid_mesh_arrays(R_np, c_np, r_np, _ELLIPSOID_SOLID_SPHERE)
            mesh = trimesh.Trimesh(verts, faces, process=False)
            rgb = _BERRY_PALETTE[ids_np % len(_BERRY_PALETTE)]
            rgba = np.c_[rgb, np.full(len(rgb), 255, dtype=np.uint8)]
            mesh.visual.vertex_colors = np.repeat(rgba, len(_ELLIPSOID_SOLID_SPHERE.vertices), axis=0)
            self._berry_solid_handle = self.server.scene.add_mesh_trimesh(
                "/berries_solid",
                mesh,
                visible=True,
            )
        else:
            self._hide_handle(self._berry_solid_handle)
            self._hide_handle(self._berry_translucent_handle)
            self._hide_handle(self._berry_wire_handle)

        # Update stem skeleton handle
        if need_skeleton and ps_np is not None:
            skel_mesh = _build_skeleton_trimesh(ps_np, pe_np, lvl_np, srad_np, node_obs=nobs_np)
            self._skeleton_handle = self.server.scene.add_mesh_trimesh(
                "/stem_skeleton",
                skel_mesh,
                visible=True,
            )
        else:
            self._hide_handle(self._skeleton_handle)

        # Update unseen inferred berries handle
        if need_unseen and Ru_np is not None and len(cu_np) > 0:
            verts_u, faces_u = _build_ellipsoid_mesh_arrays(Ru_np, cu_np, ru_np, _ELLIPSOID_SOLID_SPHERE)
            self._unseen_handle = self.server.scene.add_mesh_simple(
                "/berries_unseen",
                vertices=verts_u,
                faces=faces_u,
                color=(240, 175, 45),
                opacity=0.65,
                visible=True,
            )
        else:
            self._hide_handle(self._unseen_handle)

        self._berry_mesh_state = (mode, t, show_inf)

    def _on_berry_update(self, event):
        self.update_berry_ellipsoids()
        self.rerender(event)

    def _define_guis(self):
        super()._define_guis()
        server = self.server
        self._time_folder = server.gui.add_folder("Time")
        with self._time_folder:
            self._playback_guis = add_gui_playback_group(
                server,
                num_frames=self.num_frames,
                initial_fps=15.0,
            )
            self._playback_guis[0].on_update(self._on_berry_update)
            self._canonical_checkbox = server.gui.add_checkbox("Canonical", False)
            self._canonical_checkbox.on_update(self._on_berry_update)

            _cached_playback_disabled = []

            def _toggle_gui_playing(event):
                if event.target.value:
                    nonlocal _cached_playback_disabled
                    _cached_playback_disabled = [
                        gui.disabled for gui in self._playback_guis
                    ]
                    target_disabled = [True] * len(self._playback_guis)
                else:
                    target_disabled = _cached_playback_disabled
                for gui, disabled in zip(self._playback_guis, target_disabled):
                    gui.disabled = disabled

            self._canonical_checkbox.on_update(_toggle_gui_playing)

        if self.has_berries or self.has_structure:
            modes = _VIEW_MODES_FULL if self.has_structure else _VIEW_MODES_BERRIES
            self._view_mode_dropdown = server.gui.add_dropdown(
                "View Mode",
                modes,
                initial_value="Splats",
            )
            self._view_mode_dropdown.on_update(self._on_berry_update)

        if self.has_berries:
            self._berries_only_checkbox = server.gui.add_checkbox("Berries Only", False)
            self._berries_only_checkbox.on_update(self.rerender)
            self._stems_only_checkbox = server.gui.add_checkbox("Non-Berry FG", False)
            self._stems_only_checkbox.on_update(self.rerender)

        if self.has_unseen:
            self._show_inferred_checkbox = server.gui.add_checkbox("Show Inferred Berries", True)
            self._show_inferred_checkbox.on_update(self._on_berry_update)

        # Add rendering mode checkboxes
        self._fg_only_checkbox = server.gui.add_checkbox("FG Only", False)
        self._fg_only_checkbox.on_update(self.rerender)

        self._visible_only_checkbox = server.gui.add_checkbox("Visible Only", False)
        self._visible_only_checkbox.on_update(self.rerender)

        self._invisible_only_checkbox = server.gui.add_checkbox("Invisible Only", False)
        self._invisible_only_checkbox.on_update(self.rerender)

        self._show_nodes_checkbox = server.gui.add_checkbox("Show Nodes", False)
        self._show_nodes_checkbox.on_update(self.rerender)

        # Add viewpoint visualization controls
        self._show_viewpoints_checkbox = server.gui.add_checkbox("View Points", False)
        self._show_viewpoints_checkbox.on_update(self.rerender)

        self._num_viewpoints_slider = server.gui.add_slider(
            "Num View Points",
            min=10,
            max=1000,
            step=10,
            initial_value=100
        )
        self._num_viewpoints_slider.on_update(self.rerender)

        tabs = server.gui.add_tab_group()
        with tabs.add_tab("Render", Icon.CAMERA):
            self.render_tab_state = populate_render_tab(
                server, Path(self.work_dir) / "camera_paths", self._playback_guis[0]
            )
