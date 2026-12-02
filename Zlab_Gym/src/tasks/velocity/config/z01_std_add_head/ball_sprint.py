"""Approach the ball in a straight lane and stop without touching it."""

import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.utils.noise import UniformNoiseCfg

from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import _ROOT_BODY_NAME, z01_std_add_head_flat_env_cfg


BALL_RADIUS = 0.11
STABILITY_SPEED = 2.8
PITCH_HALF_LENGTH = 11.0
PITCH_HALF_WIDTH = 7.0
PITCH_START_X = -6.0
DEFAULT_FOOT_FRICTION = (0.35, 1.15)
CHECKPOINT_TASK = "straight-ball-sprint"
STABILITY_STAGE = "stability-2.8"
BALL_CONTACT_SENSOR = "robot_ball_contact"
HELD_JOINTS = r"(?:head_.*|(?:left|right)_wrist_.*)"
MOVING_JOINTS = rf"(?!{HELD_JOINTS}$).*"
STOP_HEADING_RAD = math.radians(12)
STOP_HOLD_SECONDS = 2.0
STANDING_ARM_POSE = {
    "left_shoulder_pitch": 0.0,
    "left_shoulder_roll": 0.20,
    "left_shoulder_yaw": 0.0,
    "left_elbow": -0.12,
    "right_shoulder_pitch": 0.0,
    "right_shoulder_roll": -0.20,
    "right_shoulder_yaw": 0.0,
    "right_elbow": -0.12,
}


def apply_walking_profile(cfg):
    """Match the original actor's joint offsets and motor gains."""
    profile_path = (
        Path(__file__).resolve().parents[4]
        / "assets/robots/Z01_std_add_head/walking_motor_profile.json"
    )
    metadata = json.loads(profile_path.read_text())
    names = metadata["joint_names"]
    default_pose = dict(zip(names, map(float, metadata["default_joint_pos"]), strict=True))
    stiffness = dict(zip(names, map(float, metadata["joint_stiffness"]), strict=True))
    damping = dict(zip(names, map(float, metadata["joint_damping"]), strict=True))
    robot = cfg.scene.entities["robot"]
    robot.init_state = replace(robot.init_state, joint_pos=default_pose, pos=(PITCH_START_X, 0.0, 0.85))
    actuators = []
    for actuator in robot.articulation.actuators:
        base = actuator.base_cfg
        for name in names:
            if any(re.fullmatch(pattern, name) for pattern in base.target_names_expr):
                actuators.append(replace(
                    actuator,
                    base_cfg=replace(base, target_names_expr=(name,),
                                     stiffness=stiffness[name], damping=damping[name]),
                ))
    robot.articulation = replace(robot.articulation, actuators=tuple(actuators))
    # The source scale keys are regexes. Resolve them against actual joint names.
    # Export concrete per-joint scales while keeping all 29 policy outputs.
    action = cfg.actions["joint_pos"]
    action.scale = {
        name: 0.0 if re.fullmatch(HELD_JOINTS, name) else scale
        for pattern, scale in action.scale.items()
        for name in names
        if re.fullmatch(pattern, name)
    }


class BallSprintOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, *args, checkpoint_uploader=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._checkpoint_uploader = checkpoint_uploader
        # Keep the walking actor's input scale during PPO and checkpoint resume.
        self.alg.get_policy().obs_normalizer.until = 0
        motion_clip = os.environ.get("ZLAB_AMP_CLIP")
        if motion_clip:
            from scripts.amp_prior import MotionPriorPPO
            self.alg = MotionPriorPPO(self.alg, self.env, motion_clip,
                                      weight=float(os.environ.get("ZLAB_AMP_WEIGHT", "0.2")),
                                      reset_prior=os.environ.get("ZLAB_AMP_RESET_PRIOR") == "1",
                                      joint_position_std_floor=float(os.environ.get("ZLAB_AMP_POSITION_STD_FLOOR", "0.1")),
                                      pose_guidance_weight=float(os.environ.get("ZLAB_AMP_POSE_GUIDANCE_WEIGHT", "0.0")),
                                      pose_guidance_std=float(os.environ.get("ZLAB_AMP_POSE_GUIDANCE_STD", "0.75")),
                                      discriminator_learning_rate=float(os.environ.get("ZLAB_AMP_DISCRIMINATOR_LR", "1e-4")),
                                      arm_only=os.environ.get("ZLAB_AMP_ARM_ONLY") == "1",
                                      leg_only=os.environ.get("ZLAB_AMP_LEG_ONLY") == "1",
                                      teacher_checkpoint=os.environ.get("ZLAB_AMP_BRAKING_TEACHER"),
                                      braking_guard_data=os.environ.get("ZLAB_AMP_BRAKING_GUARD_DATA"),
                                      braking_guard_anchor=os.environ.get("ZLAB_AMP_BRAKING_GUARD_ANCHOR"),
                                      braking_guard_budget=float(os.environ.get("ZLAB_AMP_BRAKING_GUARD_BUDGET", "0.01")),
                                      feature_mode=os.environ.get("ZLAB_AMP_FEATURE_MODE", "full"),
                                      braking_guard_mode=os.environ.get("ZLAB_AMP_BRAKING_GUARD_MODE", "head"),
                                      braking_guard_scope=os.environ.get("ZLAB_AMP_BRAKING_GUARD_SCOPE", "all"),
                                      functional_guard_projection=os.environ.get("ZLAB_AMP_FUNCTIONAL_GUARD_PROJECTION", "anchor"),
                                      stop_arm_aux=os.environ.get("ZLAB_AMP_STOP_ARM_AUX") == "1",
                                      stop_arm_curriculum_hours=float(os.environ.get("ZLAB_AMP_STOP_ARM_CURRICULUM_HOURS", "0")),
                                      stop_arm_tolerance=float(os.environ.get("ZLAB_AMP_STOP_ARM_TOLERANCE", "0")),
                                      reset_arm_objective=os.environ.get("ZLAB_AMP_RESET_ARM_OBJECTIVE") == "1",
                                      braking_guard_projection=os.environ.get("ZLAB_AMP_BRAKING_GUARD_PROJECTION", "uniform"))

    def save(self, path: str, infos=None):
        command = self.env.unwrapped.command_manager.get_term("twist")
        mode = "ball_stability" if hasattr(command, "stop_steps") else "amp_gait"
        super().save(path, {**(infos or {}), "task": CHECKPOINT_TASK, "stage": STABILITY_STAGE,
                            "training_mode": mode})
        if self._checkpoint_uploader is not None:
            self._checkpoint_uploader.submit(Path(path))


def set_push_strength(cfg, scale: float) -> None:
    if scale == 0.0:
        cfg.events.pop("torso_impulse", None)
        return
    impulse = cfg.events["torso_impulse"]
    impulse.params["force_range"] = (-45.0 * scale, 45.0 * scale)
    impulse.params["torque_range"] = (-3.0 * scale, 3.0 * scale)


def set_foot_friction(cfg, friction: tuple[float, float]) -> None:
    low, high = friction
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError("Foot friction needs positive, finite, ordered limits.")
    cfg.events["foot_friction"].params["ranges"] = friction


def set_observation_noise(cfg, scale: float) -> None:
    actor = cfg.observations["actor"]
    actor.enable_corruption = scale > 0
    if scale == 0:
        return
    amplitudes = {
        "base_lin_vel": 0.08,
        "base_ang_vel": 0.05,
        "projected_gravity": 0.02,
        "joint_pos": 0.005,
        "joint_vel": 0.10,
    }
    for name, amplitude in amplitudes.items():
        actor.terms[name].noise = UniformNoiseCfg(n_min=-scale * amplitude, n_max=scale * amplitude)


def _base_sprint_env_cfg(play: bool):
    cfg = z01_std_add_head_flat_env_cfg(play=play)
    apply_walking_profile(cfg)
    foot_spacing = cfg.rewards["feet_lateral_distance"]
    foot_spacing.params.update(command_name=None, penalize_crossing=True)
    foot_spacing.params["asset_cfg"].preserve_order = True
    cfg.curriculum.pop("command_vel", None)
    cfg.events["reset_base"].params.update(pose_range={}, velocity_range={})
    cfg.events["reset_robot_joints"].params.update(
        position_range=(-0.03, 0.03),
        velocity_range=(-0.05, 0.05),
        asset_cfg=SceneEntityCfg("robot", joint_names=(MOVING_JOINTS,)),
    )
    cfg.events["reset_held_joints"] = EventTermCfg(
        func=env_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(HELD_JOINTS,)),
        },
    )
    for name in ("joint_offset", "encoder_bias"):
        cfg.events[name].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(MOVING_JOINTS,))
    cfg.events.pop("push_robot", None)
    cfg.observations["actor"].enable_corruption = False
    cfg.rewards.pop("foot_gait", None)
    return cfg


def walking_stall(env):
    command = env.command_manager.get_command("twist")[:, 0]
    forward = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    minimum_speed = (0.5 * command).clamp_min(0.1)
    return (command > 0.1) * (1.0 - forward / minimum_speed).clamp(0.0, 1.0)


def outside_robocup_pitch(env):
    position = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return (position[:, 0].abs() > PITCH_HALF_LENGTH) | (position[:, 1].abs() > PITCH_HALF_WIDTH)


def slow_limb_symmetry(env, **kwargs):
    from src.tasks.velocity.mdp.rewards import limb_symmetry
    command = env.command_manager.get_command("twist")
    return limb_symmetry(env, **kwargs) * (command[:, :2].norm(dim=1) < 1.5)


def add_foot_pair_penalty(cfg):
    """Penalize actual opposite-foot impacts without altering contact physics."""
    from mjlab.tasks.velocity.mdp import self_collision_cost
    sensor = ContactSensorCfg(
        name="foot_pair_collision",
        primary=ContactMatch(mode="subtree", pattern="left_ankle_roll_link", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="right_ankle_roll_link", entity="robot"),
        fields=("found", "force"), reduce="maxforce", num_slots=1,
        history_length=cfg.decimation,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (sensor,)
    cfg.rewards["foot_pair_collision"] = RewardTermCfg(
        func=self_collision_cost, weight=-5.0,
        params={"sensor_name": sensor.name, "force_threshold": 10.0},
    )


def amp_gait_env_cfg():
    """Develop running and commanded standing before ball-approach fine-tuning."""
    cfg = _base_sprint_env_cfg(play=False)
    command = cfg.commands["twist"]
    command.ranges.lin_vel_x = (1.5, STABILITY_SPEED)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.ranges.heading = None
    command.heading_command = False
    command.rel_standing_envs = 0.25
    command.resampling_time_range = (6.0, 8.0)
    cfg.episode_length_s = 12.0
    cfg.events["foot_friction"].mode = "reset"
    cfg.events["joint_damping"].params["ranges"] = (0.04, 0.27)
    cfg.events["reset_base"].params.update(
        pose_range={"y": (-0.12, 0.12), "roll": (-0.03, 0.03),
                    "pitch": (-0.03, 0.03), "yaw": (-0.06, 0.06)},
        velocity_range={"x": (-0.08, 0.08), "y": (-0.08, 0.08)},
    )
    cfg.terminations["outside_pitch"] = TerminationTermCfg(func=outside_robocup_pitch)
    # Human running is asymmetric within a stride. Let the motion prior define
    # its coordination, retaining the existing symmetry rewards at low speed.
    for name in ("arm_symmetry", "leg_symmetry"):
        cfg.rewards[name].func = slow_limb_symmetry
    return cfg


def _ball_spec() -> mujoco.MjSpec:
    # Match the mass and contact settings of the RoboCup soccer ball.
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="soccer_ball")
    body.add_freejoint(name="ball_free_joint")
    body.add_geom(
        name="ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(BALL_RADIUS, 0.0, 0.0),
        mass=0.4,
        rgba=(0.2, 0.6, 0.9, 1.0),
        condim=6,
        friction=(0.8, 0.005, 0.004),
        solref=(0.02, 1.0),
        solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
        priority=1,
    )
    return spec


@dataclass(kw_only=True)
class StraightBallSprintCommandCfg(CommandTermCfg):
    speed_cap: float = STABILITY_SPEED
    ball_distance_range: tuple[float, float] = (5.0, 11.0)
    finishing_start_fraction: float = 0.0
    recovery_start_fraction: float = 0.0
    lateral_correction: bool = False
    early_braking: bool = False

    def build(self, env):
        return StraightBallSprintCommand(self, env)


class StraightBallSprintCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._command = torch.zeros((self.num_envs, 3), device=self.device)
        self._speed = torch.full((self.num_envs,), cfg.speed_cap, device=self.device)
        self.ball_spawn_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.stop_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stop_errors = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.bool)
        self.stop_steps_required = math.ceil(STOP_HOLD_SECONDS / env.step_dt)
        self.metrics["peak_forward_mps"] = torch.zeros_like(self._speed)
        self.metrics["target_speed_mps"] = torch.zeros_like(self._speed)

    @property
    def command(self):
        return self._command

    def _resample_command(self, env_ids):
        self._command[env_ids] = 0.0
        self._command[env_ids, 0] = self.cfg.speed_cap
        self.stop_steps[env_ids] = 0

    def _update_command(self):
        env = self._env
        robot = env.scene["robot"].data
        forward_gap = self.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
        target_gap, gain = (0.75, 1.6) if self.cfg.early_braking else (0.60, 1.8)
        remaining = (forward_gap - target_gap).clamp_min(0.0)
        braking_speed = (7.0 * remaining).sqrt().minimum(gain * remaining)
        self._command[:, 0] = braking_speed.minimum(self._speed)

        lateral = robot.root_link_pos_w[:, 1] - self.ball_spawn_xy[:, 1]
        if self.cfg.lateral_correction:
            # Transform pitch-frame correction into the actor's body-frame lateral command.
            yaw = robot.heading_w
            pitch_lateral_speed = (-0.5 * lateral).clamp(-0.35, 0.35)
            body_lateral_speed = pitch_lateral_speed * yaw.cos() - self._command[:, 0] * yaw.sin()
            self._command[:, 1] = body_lateral_speed.clamp(-0.35, 0.35)
        lane_heading = (-0.20 * lateral).clamp(-0.30, 0.30)
        self._command[:, 2] = (1.5 * wrap_to_pi(lane_heading - robot.heading_w)).clamp(-0.6, 0.6)

    def _update_metrics(self):
        pass  # Episode statistics are sampled before automatic resets.

    def record_step(self):
        robot = self._env.scene["robot"].data
        ball_offset = self._env.scene["ball"].data.root_link_pos_w[:, :2] - robot.root_link_pos_w[:, :2]
        self.stop_errors.copy_(torch.stack((
            (ball_offset[:, 0] < 0.35) | (ball_offset[:, 0] > 1.0),
            ball_offset[:, 1].abs() > 0.25,
            wrap_to_pi(robot.heading_w).abs() > STOP_HEADING_RAD,
            robot.root_link_lin_vel_w[:, :2].norm(dim=1) >= 0.25,
        ), dim=1))
        forward = robot.root_link_lin_vel_w[:, 0]
        self.stop_steps.copy_(torch.where(self.in_stop_zone(), self.stop_steps + 1, 0))
        self.metrics["peak_forward_mps"].copy_(
            torch.maximum(self.metrics["peak_forward_mps"], forward)
        )
        self.metrics["target_speed_mps"].copy_(self._speed)

    def in_stop_zone(self):
        robot = self._env.scene["robot"].data
        ball_xy = self._env.scene["ball"].data.root_link_pos_w[:, :2]
        offset = ball_xy - robot.root_link_pos_w[:, :2]
        return (
            (offset[:, 0] >= 0.35)
            & (offset.norm(dim=1) <= 1.0)
            & (offset[:, 1].abs() <= 0.25)
            & (wrap_to_pi(robot.heading_w).abs() <= STOP_HEADING_RAD)
            & (robot.root_link_lin_vel_w[:, :2].norm(dim=1) < 0.25)
            & (robot.projected_gravity_b[:, 2] < -0.9)
            & ~self.missed_ball()
            & ~self._env.termination_manager.get_term("ball_touched")
        )

    def missed_ball(self):
        env = self._env
        ball_xy = env.scene["ball"].data.root_link_pos_w[:, :2]
        robot_xy = env.scene["robot"].data.root_link_pos_w[:, :2]
        pitch_position = robot_xy - env.scene.env_origins[:, :2]
        outside_pitch = (
            (pitch_position[:, 0].abs() > PITCH_HALF_LENGTH)
            | (pitch_position[:, 1].abs() > PITCH_HALF_WIDTH)
        )
        return (
            outside_pitch
            | (robot_xy[:, 0] > self.ball_spawn_xy[:, 0] - 0.25)
            | ((ball_xy - self.ball_spawn_xy).norm(dim=1) > 0.15)
        )


def reset_straight_ball(env, env_ids):
    command = env.command_manager.get_term("twist")
    ball = env.scene["ball"]
    state = ball.data.default_root_state[env_ids].clone()
    distances = torch.empty(len(env_ids), device=env.device).uniform_(*command.cfg.ball_distance_range)
    state[:, 1] = 0.0
    recovery_fraction = command.cfg.recovery_start_fraction
    if recovery_fraction > 0.0:
        draw = torch.rand(len(env_ids), device=env.device)
        recovery = draw < recovery_fraction
        # Sample around the 7.12 m approach where v30 checkpoint 1799 fell locally.
        distances[recovery] = torch.empty_like(distances[recovery]).uniform_(6.70, 7.55)
        recovery_ids = env_ids[recovery]
        if recovery_ids.numel():
            env_mdp.reset_root_state_uniform(
                env, recovery_ids,
                pose_range={"y": (-0.11, -0.025), "roll": (0.0, 0.03),
                            "pitch": (-0.03, 0.0), "yaw": (0.025, 0.065)},
                velocity_range={"x": (-0.08, 0.08), "y": (-0.08, 0.08)},
            )
    if command.cfg.finishing_start_fraction > 0.0:
        if recovery_fraction == 0.0:
            draw = torch.rand(len(env_ids), device=env.device)
        short = (draw >= recovery_fraction) & (draw < recovery_fraction + command.cfg.finishing_start_fraction)
        short_rows = short.nonzero(as_tuple=True)[0]
        short_ids = env_ids[short_rows]
        if short_ids.numel():
            velocities = torch.zeros((short_ids.numel(), 6), device=env.device)
            if command.cfg.lateral_correction:
                distances[short] = torch.empty_like(distances[short]).uniform_(1.5, 3.0)
                offset = torch.empty_like(distances[short]).uniform_(0.35, 0.75)
                left = torch.rand_like(offset) < 0.5
                state[short, 1] = torch.where(left, offset, -offset)
                velocities[:, 0].uniform_(0.35, 0.90)
                # Use two sevenths of the finishing starts for close holds.
                # At the pilot's 35% finishing rate this is 10% of all episodes.
                stationary = torch.rand_like(offset) < 2 / 7
                stationary_rows = short_rows[stationary]
                distances[stationary_rows] = torch.empty_like(distances[stationary_rows]).uniform_(0.68, 0.85)
                state[stationary_rows, 1] = 0.0
                if command.cfg.early_braking:
                    state[stationary_rows, 1] = torch.empty_like(offset[stationary]).uniform_(-0.12, 0.12)
                    velocities[stationary, 0] = torch.empty_like(offset[stationary]).uniform_(-0.18, 0.18)
                    velocities[stationary, 1] = torch.empty_like(offset[stationary]).uniform_(-0.10, 0.10)
                else:
                    velocities[stationary, 0] = 0.0
            else:
                distances[short] = torch.empty_like(distances[short]).uniform_(2.0, 4.5)
                velocities[:, 0].uniform_(0.8, 1.6)
            env.scene["robot"].write_root_link_velocity_to_sim(velocities, env_ids=short_ids)
    state[:, 0] = PITCH_START_X + distances
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, 7:] = 0.0
    command.ball_spawn_xy[env_ids] = state[:, :2]
    ball.write_root_state_to_sim(state, env_ids)


def settled_at_ball(env):
    command = env.command_manager.get_term("twist")
    # The termination manager evaluates this once after physics and before reset.
    command.record_step()
    return command.stop_steps >= command.stop_steps_required


def ball_touched(env):
    contact = env.scene[BALL_CONTACT_SENSOR].data
    # Found covers the latest substep. Force history catches brief impacts.
    return (contact.found > 0).any(dim=1) | (contact.force_history != 0).any(dim=(1, 2, 3))


def missed_ball(env):
    return env.command_manager.get_term("twist").missed_ball()


def ball_touch_penalty(env):
    return env.termination_manager.get_term("ball_touched")


def foot_ball_proximity(env, asset_cfg: SceneEntityCfg):
    feet = env.scene[asset_cfg.name].data.geom_pos_w[:, asset_cfg.geom_ids]
    ball = env.scene["ball"].data.root_link_pos_w
    closest = (feet - ball[:, None]).norm(dim=-1).amin(dim=1)
    # Shape clearance before the swing foot reaches possible contact distance.
    return ((0.28 - closest) / 0.12).clamp(0.0, 2.0).square()


def lateral_velocity_error(robot, command, lateral):
    sideways_speed = robot.root_link_lin_vel_w[:, 1]
    if not command.cfg.lateral_correction:
        return sideways_speed

    yaw = robot.heading_w
    forward_command, sideways_command, _ = command.command.unbind(dim=1)
    target_speed = forward_command * yaw.sin() + sideways_command * yaw.cos()
    # Track the correction off-center and blend toward a stationary hold near the lane.
    blend = ((lateral.abs() - 0.15) / 0.10).clamp(0.0, 1.0)
    return sideways_speed - blend * target_speed


def lane_tracking_error(env):
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    lateral = robot.root_link_pos_w[:, 1] - command.ball_spawn_xy[:, 1]
    sideways_error = lateral_velocity_error(robot, command, lateral)
    heading = wrap_to_pi(robot.heading_w)
    lane_error = (lateral / 0.30).abs()
    # Keep the existing quadratic cost near the lane and grow linearly beyond 0.60 m.
    lane_cost = lane_error.clamp_max(2.0).square() + 4.0 * (lane_error - 2.0).clamp_min(0.0)
    sideways_scale = 0.40
    if command.cfg.lateral_correction:
        gap = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
        # Give sideways tracking more weight as forward motion tapers near the ball.
        near_ball = ((2.20 - gap) / 1.20).clamp(0.0, 1.0)
        off_center = ((lateral.abs() - 0.15) / 0.10).clamp(0.0, 1.0)
        sideways_scale = 0.40 - 0.15 * near_ball * off_center
    return (
        lane_cost
        + (sideways_error / sideways_scale).square().clamp_max(4.0)
        + (heading / math.radians(15)).square().clamp_max(4.0)
    ) / 3.0


def alignment_recovery_terms(env):
    """Training-only lateral recovery signal; valid holds are never penalized."""
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    gap = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
    lateral = robot.root_link_pos_w[:, 1] - command.ball_spawn_xy[:, 1]
    near = ((1.8 - gap) / 0.8).clamp(0.0, 1.0)
    off_center = ((lateral.abs() - 0.20) / 0.15).clamp(0.0, 1.0)
    active = (command.command[:, 0] < 0.5) & (command.stop_steps == 0) & (robot.projected_gravity_b[:, 2] < -0.9)
    vy = robot.root_link_lin_vel_w[:, 1]
    slow = ((0.18 - vy.abs()) / 0.18).clamp(0.0, 1.0)
    idle = near * off_center * active * slow
    progress = near * off_center * active * (-lateral.sign() * vy).clamp(-0.3, 0.3)
    return idle, progress


def off_center_idle(env):
    return alignment_recovery_terms(env)[0]


def lateral_recovery_progress(env):
    return alignment_recovery_terms(env)[1]


def sprint_progress(env):
    robot = env.scene["robot"].data
    forward_command = env.command_manager.get_command("twist")[:, 0]
    return robot.root_link_lin_vel_w[:, 0].clamp_min(0.0).minimum(forward_command)


def settle_reward(env):
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    offset = command.ball_spawn_xy - robot.root_link_pos_w[:, :2]
    target_gap = 0.75 if command.cfg.early_braking else 0.65
    position_error = (offset[:, 0] - target_gap).square() + offset[:, 1].square()
    lateral_error = lateral_velocity_error(robot, command, -offset[:, 1])
    speed_error = robot.root_link_lin_vel_w[:, 0].square() + lateral_error.square()
    return torch.exp(-position_error / 0.45**2 - speed_error / 0.5**2)


def finishing_reward(env):
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    offset = command.ball_spawn_xy - robot.root_link_pos_w[:, :2]
    forward_speed = robot.root_link_lin_vel_w[:, 0]
    sideways_error = lateral_velocity_error(robot, command, -offset[:, 1])
    heading = wrap_to_pi(robot.heading_w)
    # Near the ball, reward controlled correction and a settled finish.
    target_gap = 0.75 if command.cfg.early_braking else 0.65
    distance = ((offset[:, 0] - target_gap) / 0.9).square()
    alignment = (offset[:, 1] / 0.40).square() + (heading / math.radians(20)).square()
    motion = (forward_speed / 0.9).square() + (sideways_error / 0.35).square()
    return torch.exp(-distance - 0.5 * (alignment + motion))


def brake_tracking_error(env):
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    remaining = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
    forward = robot.root_link_lin_vel_w[:, 0]
    excess_speed = (forward - command.command[:, 0]).clamp(0.0, 4.4)
    return (remaining < 3.0) * excess_speed.square()


def forward_ball_clearance_error(env):
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    gap = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
    return ((0.55 - gap) / 0.20).clamp(0.0, 2.0).square()


def sprint_overspeed(env):
    forward = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    return (forward - STABILITY_SPEED - 0.10).clamp(0.0, 2.0).square()


def backward_drift_near_ball(env):
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    gap = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
    near_ball = ((2.2 - gap) / 1.2).clamp(0.0, 1.0)
    reverse_speed = (-robot.root_link_lin_vel_w[:, 0] - 0.10).clamp(0.0, 2.0)
    return near_ball * reverse_speed.square()


def valid_stop_hold(env):
    command = env.command_manager.get_term("twist")
    return (command.stop_steps > 0).float()


class RelaxedStopArms(ManagerTermBase):
    """Encourage arms at the sides once the actor has settled into the hold."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene["robot"]
        self._joint_ids, _ = robot.find_joints(tuple(STANDING_ARM_POSE), preserve_order=True)
        self._target = torch.tensor(list(STANDING_ARM_POSE.values()), device=env.device)

    def pose_error(self):
        target = getattr(self._env, "stop_arm_curriculum_target", self._target)
        return self._env.scene["robot"].data.joint_pos[:, self._joint_ids] - target

    def __call__(self, env):
        hold_seconds = env.command_manager.get_term("twist").stop_steps * env.step_dt
        weight = (hold_seconds - 0.5).clamp(0.0, 1.0)
        # Keep the penalty bounded while still distinguishing large deviations.
        squared_error = self.pose_error().square()
        bounded_error = 2.0 * squared_error / (0.60**2 + squared_error)
        return weight * bounded_error.mean(dim=1)


class SettledArmsDown(RelaxedStopArms):
    """Train the actor to lower its arms once stopping is commanded and settled.

    This changes training reward only; there is no inference action override.
    Unlike the legacy hold-timer gate, a brief hold reset cannot remove the cue.
    """

    def __call__(self, env):
        robot = env.scene["robot"].data
        twist = env.command_manager.get_term("twist")
        command = twist.command
        speed = robot.root_link_lin_vel_w[:, :2].norm(dim=1)
        settled = ((0.40 - speed) / 0.15).clamp(0.0, 1.0)
        gate = ((command[:, :2].norm(dim=1) <= 0.25) | (twist.stop_steps > 0)) & (robot.projected_gravity_b[:, 2] < -0.9)
        # Preserve acceptable resting poses instead of forcing a unique exact angle.
        from scripts.stop_arm_aux import arm_tolerance_residual
        residual = arm_tolerance_residual(self.pose_error(), getattr(env, "stop_arm_tolerance", 0.))
        error = (torch.sqrt(1.0 + (residual / 0.60).square()) - 1.0).mean(dim=1)
        return gate * settled * error.clamp_max(3.0)


def stop_lateral_instability(env):
    command = env.command_manager.get_term("twist")
    robot = env.scene["robot"].data
    gap, lateral = (command.ball_spawn_xy - robot.root_link_pos_w[:, :2]).unbind(dim=1)
    near_ball = ((1.5 - gap) / 0.50).clamp(0.0, 1.0)
    centered = ((0.35 - lateral.abs()) / 0.15).clamp(0.0, 1.0)
    lateral_speed = (robot.root_link_lin_vel_w[:, 1] / 0.25).square()
    tilt = robot.projected_gravity_b[:, :2].square().sum(dim=1) / 0.20**2
    return near_ball * centered * (lateral_speed + tilt).clamp_max(4.0)


def arrival_bonus(env):
    terminations = env.termination_manager
    return (terminations.get_term("ball_reached") & ~terminations.get_term("fell_over")).float()


def failed_attempt(env):
    terms = env.termination_manager
    failed = terms.get_term("fell_over") | terms.get_term("missed_ball") | (
        terms.get_term("time_out") & ~terms.get_term("ball_reached")
    )
    return failed & ~terms.get_term("ball_touched")


def stalled_away_from_ball(env):
    robot = env.scene["robot"].data
    command = env.command_manager.get_term("twist")
    gap = command.ball_spawn_xy[:, 0] - robot.root_link_pos_w[:, 0]
    return (gap > 1.0) * (1.0 - robot.root_link_lin_vel_w[:, 0].clamp(0.0, 1.0))


class TorsoImpulse(env_mdp.apply_body_impulse):
    """Wait a random interval after each reset before the first push."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._initial_delay_s = cfg.params["cooldown_s"]

    def reset(self, env_ids=None):
        super().reset(env_ids)
        indices = slice(None) if env_ids is None else env_ids
        self._interval_time_left[indices] = torch.empty_like(
            self._interval_time_left[indices]
        ).uniform_(*self._initial_delay_s)


def ball_approach_env_cfg(play=False):
    cfg = _base_sprint_env_cfg(play)
    cfg.rewards["walking_stall"] = RewardTermCfg(func=walking_stall, weight=-2.0)
    cfg.events["foot_friction"].mode = "reset"
    set_foot_friction(cfg, DEFAULT_FOOT_FRICTION)
    cfg.events["joint_damping"].params["ranges"] = (0.04, 0.27)
    if not play:
        cfg.events["reset_base"].params.update(
            pose_range={
                "y": (-0.12, 0.12),
                "roll": (-0.03, 0.03), "pitch": (-0.03, 0.03), "yaw": (-0.06, 0.06),
            },
            velocity_range={"x": (-0.08, 0.08), "y": (-0.08, 0.08)},
        )
        cfg.events["torso_impulse"] = EventTermCfg(
            func=TorsoImpulse,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(_ROOT_BODY_NAME,)),
                "force_range": (-45.0, 45.0),
                "torque_range": (-3.0, 3.0),
                "duration_s": (0.08, 0.16),
                "cooldown_s": (0.45, 1.25),
                "body_point_offset": (0.0, 0.0, 0.10),
            },
        )
    cfg.episode_length_s = 18.0
    cfg.is_finite_horizon = True
    cfg.viewer.distance = 5.0
    cfg.commands["twist"] = StraightBallSprintCommandCfg(
        resampling_time_range=(100.0, 100.0),
    )
    cfg.scene.entities["ball"] = EntityCfg(
        spec_fn=_ball_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(PITCH_START_X + 5.0, 0.0, BALL_RADIUS)),
    )
    cfg.scene.sensors += (
        ContactSensorCfg(
            name=BALL_CONTACT_SENSOR,
            primary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
            secondary=ContactMatch(mode="subtree", pattern=_ROOT_BODY_NAME, entity="robot"),
            fields=("found", "force"),
            reduce="maxforce",
            history_length=cfg.decimation,
        ),
    )
    cfg.events["reset_ball"] = EventTermCfg(func=reset_straight_ball, mode="reset")
    cfg.terminations.update(
        ball_touched=TerminationTermCfg(func=ball_touched),
        ball_reached=TerminationTermCfg(func=settled_at_ball),
        missed_ball=TerminationTermCfg(func=missed_ball),
    )
    cfg.rewards["track_linear_velocity"].params["std"] = 0.65
    cfg.rewards["upright"].weight = 2.5
    cfg.rewards["body_ang_vel"].weight = -0.35
    terminal_scale = 1.0 / (cfg.sim.mujoco.timestep * cfg.decimation) if cfg.scale_rewards_by_dt else 1.0
    cfg.rewards.update(
        ball_progress=RewardTermCfg(func=sprint_progress, weight=1.5),
        ball_arrival=RewardTermCfg(func=arrival_bonus, weight=24.0 * terminal_scale),
        settle_at_ball=RewardTermCfg(func=settle_reward, weight=0.8),
        finish_alignment=RewardTermCfg(func=finishing_reward, weight=1.5),
        brake_tracking=RewardTermCfg(func=brake_tracking_error, weight=-1.0),
        sprint_overspeed=RewardTermCfg(func=sprint_overspeed, weight=-2.0),
        backward_drift_near_ball=RewardTermCfg(func=backward_drift_near_ball, weight=-3.0),
        valid_stop_hold=RewardTermCfg(func=valid_stop_hold, weight=2.0),
        relaxed_stop_arms=RewardTermCfg(func=RelaxedStopArms, weight=-0.75),
        lane_tracking=RewardTermCfg(func=lane_tracking_error, weight=-2.0),
        ball_touch=RewardTermCfg(func=ball_touch_penalty, weight=-25.0 * terminal_scale),
        failed_attempt=RewardTermCfg(func=failed_attempt, weight=-10.0 * terminal_scale),
        stalled_away=RewardTermCfg(func=stalled_away_from_ball, weight=-4.0),
    )
    return cfg
