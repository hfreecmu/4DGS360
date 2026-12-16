from dataclasses import dataclass, field, replace
import yaml


@dataclass
class FGLRConfig:
    means: float = 1.6e-4
    opacities: float = 1e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2
    motion_coefs: float = 1e-2


@dataclass
class BGLRConfig:
    means: float = 1.6e-4
    opacities: float = 5e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2


@dataclass
class MotionLRConfig:
    rots: float = 1.6e-4
    transls: float = 1.6e-4


@dataclass
class MotionNodeLRConfig:
    positions: float = 1.6e-5
    radius: float = 5e-4
    motion_coefs: float = 1e-2


@dataclass
class BerryLRConfig:
    centers: float = 2e-4
    rots: float = 1e-3
    log_radii_delta: float = 1e-3
    global_rots: float = 3e-4
    global_transls: float = 3e-4
    basis_rots: float = 3e-4
    basis_transls: float = 3e-4
    basis_coefs: float = 5e-3
    offsets: float = 2e-4
    turns: float = 5e-4


@dataclass
class BerryGaussianLRConfig:
    base_colors: float = 1e-2
    delta_colors: float = 1e-2
    u_delta: float = 2e-3
    twist: float = 5e-3
    log_tscales: float = 3e-3
    opacities: float = 1e-2


@dataclass
class BerryLightingLRConfig:
    sh_irrad: float = 5e-3
    spec_dirs: float = 2e-3
    spec_tint: float = 5e-3
    spec_log_sharp: float = 5e-3


@dataclass
class StemTreeLRConfig:
    node_deltas: float = 2e-4
    root_rots: float = 3e-4
    root_transls: float = 3e-4
    joint_angles: float = 8e-4
    calyx_twist: float = 5e-4
    log_radii_delta: float = 1e-3


@dataclass
class StemGaussianLRConfig:
    colors: float = 1e-2
    opacities: float = 2e-2
    s_delta: float = 2e-3
    log_scales: float = 3e-3


@dataclass
class SceneLRConfig:
    fg: FGLRConfig
    bg: BGLRConfig
    motion_bases: MotionLRConfig
    motion_nodes: MotionNodeLRConfig
    berries: BerryLRConfig
    berry_gaussians: BerryGaussianLRConfig
    berry_lighting: BerryLightingLRConfig
    stem_tree: StemTreeLRConfig = field(default_factory=StemTreeLRConfig)
    stem_gaussians: StemGaussianLRConfig = field(default_factory=StemGaussianLRConfig)


@dataclass
class LossesConfig:
    w_rgb: float = 1.0
    w_depth_reg: float = 0.5
    w_depth_const: float = 0.1
    w_depth_grad: float = 1
    w_track: float = 2.0
    w_mask: float = 1.0
    w_smooth_bases: float = 0.1
    w_smooth_tracks: float = 2.0
    w_scale_var: float = 0.01
    w_z_accel: float = 1.0
    w_arap: float = 2.0
    w_radius_reg: float = 0.0001
    invisible_weight: float = 1.0
    rgb_loss_fg_bg: bool = False
    w_structural: float = 0.0
    structural_start_iter: int = 0
    structural_num_rays: int = 30
    structural_patch_size: int = 50
    structural_max_nodes_per_patch: int = 20
    structural_curve_interval: int = 15
    structural_weight_decay: str = "linear"
    # Berry-centric mode (--berries)
    w_berry_rgb_fg: float = 1.0
    w_berry_rgb_bg: float = 0.5
    w_berry_depth_bg: float = 0.1
    w_berry_id: float = 0.20
    w_berry_sil_out: float = 0.5
    w_berry_sil_in_stage2: float = 0.2
    w_berry_acc: float = 0.2
    w_berry_track: float = 0.5
    w_berry_coll: float = 1.0
    w_berry_cano_coll: float = 2.5
    w_berry_aspect: float = 0.5
    w_berry_anchor: float = 0.08
    w_berry_smooth_world: float = 0.05
    w_berry_smooth_bases: float = 0.05
    w_berry_smooth_res: float = 0.05
    w_berry_offset: float = 0.002
    w_berry_offset_mean: float = 0.15
    w_berry_arap: float = 0.05
    w_surfel_color: float = 0.01
    w_surfel_geom: float = 0.005
    w_berry_light: float = 0.05
    w_stem_repel: float = 1.0
    berry_id_dim: int = 12
    # Stage-4 botanical stem tree refinement (--structure)
    w_tree_bend: float = 0.04
    w_tree_smooth: float = 0.06
    w_tree_anchor: float = 0.08
    w_tree_clearance: float = 0.6
    w_tree_res_reg: float = 1.0
    w_stem_surfel_op: float = 0.002


@dataclass
class OptimizerConfig:
    max_steps: int = 5000
    ## Adaptive gaussian control
    warmup_steps: int = 200
    control_every: int = 100
    reset_opacity_every_n_controls: int = 30
    stop_control_by_screen_steps: int = 4000
    stop_control_steps: int = 14000
    start_second_level: int = 4000
    ### Berry two-stage schedule
    berry_geom_warmup_steps: int = 300
    berry_stage2_step: int = 2400
    berry_stage2_max_stems: int = 2500
    berry_bg_stop_control_step: int = 2200
    berry_max_stems_cap: int = 4000
    ### Berry promotion + verification + clean stem re-spawn phase
    berry_promote_step: int = 3600
    berry_prune_step: int = 4300
    berry_promote_max: int = 60
    ### Densify.
    densify_xys_grad_threshold: float = 0.0002
    densify_node_grad_threshold: float = 0.000085
    densify_scale_threshold: float = 0.01
    densify_screen_threshold: float = 0.05
    stop_densify_steps: int = 15000
    stop_node_grad_densify: int = 3500
    node_grad_densify_steps: int = 400
    start_grad_densify_steps: int = 2500
    node_gaussian_densify_steps: int = 200
    node_gaussian_densify_times: int = 5
    ### Cull.
    cull_opacity_threshold: float = 0.1
    cull_scale_threshold: float = 0.5
    cull_screen_threshold: float = 0.15
    ### Debug.
    debug_node_visibility: int = 0


def load_yaml(filepath):
    with open(filepath, "r") as f:
        return yaml.safe_load(f)


def update_dataclass(dc_instance, updates):
    for key, value in updates.items():
        if hasattr(dc_instance, key):
            current_value = getattr(dc_instance, key)
            if isinstance(current_value, dict) and hasattr(current_value, "__dataclass_fields__"):
                update_dataclass(current_value, value)
            else:
                setattr(dc_instance, key, value)
    return dc_instance
