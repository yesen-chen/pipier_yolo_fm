#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Async inference with optional RTC, dataset recording, Rerun display, and YOLO grasp gating.

During the first N camera frames of each episode, a YOLO detector runs on the wrist
camera in real time. If the fraction of frames with a ``true`` detection exceeds
``--yolo.true_threshold`` and ``true`` frame count is greater than ``false``, the
episode continues; otherwise grasping is stopped early.

Supports:
- SmolVLA, Pi0, Pi0.5 (with or without RTC)
- Flow Matching Policy (with or without RTC)
- Diffusion Policy (without RTC, async only)

Usage:
    python examples/rtc/eval_with_real_robot_yolo.py \\
        --robot.type=piper \\
        --robot.can_name=can0 \\
        --robot.cameras='{ wrist: {type: opencv, index_or_path: "/dev/video0", width: 1280, height: 720, fps: 30} }' \\
        --policy.path=/path/to/fm/pretrained_model \\
        --policy.device=cuda \\
        --policy.num_inference_steps=25 \\
        --policy.solver_type=dopri5 \\
        --policy.n_action_steps=64 \\
        --rtc.enabled=true \\
        --rtc.execution_horizon=32 \\
        --rtc.max_guidance_weight=100.0 \\
        --action_queue_size_to_get_new_actions=40 \\
        --yolo.model_path=/path/to/best.pt \\
        --yolo.true_threshold=0.3 \\
        --yolo.num_frames=100 \\
        --dataset.repo_id=0528/eval_pick_pingu_rtc \\
        --dataset.num_episodes=10 \\
        --dataset.single_task=pick_place \\
        --dataset.push_to_hub=false \\
        --dataset.episode_time_s=100000 \\
        --dataset.fps=15 \\
        --image_transforms.resize_to=[224,224] \\
        --display_data=true
"""

import logging
import math
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat
from threading import Event, Lock, Thread

import cv2
import torch
from torch import Tensor

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import RTCAttentionSchedule
from lerobot.datasets.image_writer import safe_stop_image_writer
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import build_dataset_frame, combine_feature_dicts, hw_to_dataset_features
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.latency_tracker import LatencyTracker
from lerobot.processor import InferenceImageTransformProcessorStep, make_default_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_so_follower,
    koch_follower,
    piper,
    so_follower,
)
from lerobot.robots.utils import make_robot_from_config
from lerobot.scripts.lerobot_infer import (
    DatasetRecordConfig,
    InferenceImageTransformConfig,
    _load_training_dataset_features_for_inference,
    _load_training_dataset_stats_for_inference,
    _validate_inference_feature_alignment,
    move_to_initial_position,
    parse_initial_position,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STR
from lerobot.utils.control_utils import (
    init_keyboard_listener,
    is_headless,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.utils.hub import HubMixin
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import get_safe_torch_device, init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

POLICIES_WITH_QUEUES = ["flow_matching", "diffusion"]
RTC_NATIVE_POLICIES = ["smolvla", "pi05", "pi0"]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class YoloGateConfig:
    """YOLO-based grasp gate evaluated on the first N wrist-camera frames."""

    model_path: str = ""
    true_threshold: float = 0.3
    num_frames: int = 100
    camera_key: str = "wrist"
    conf: float = 0.25
    imgsz: int = 640
    device: str | None = None
    # LeRobot OpenCV cameras default to RGB. Ultralytics ``predict()`` expects numpy
    # input in BGR (same as ``cv2.imread`` on images saved by extract_lerobot_images.py).
    input_color_mode: str = "rgb"


class YoloGateMonitor:
    """Run YOLO on the first N frames and decide whether to continue grasping."""

    def __init__(self, cfg: YoloGateConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(cfg.model_path)
        self.class_names = self.model.names
        logger.info(
            "[YOLO] Loaded model from %s | classes=%s | gate_frames=%d | threshold=%.1f%% | "
            "input_color_mode=%s (converted to BGR for Ultralytics)",
            cfg.model_path,
            self.class_names,
            cfg.num_frames,
            cfg.true_threshold * 100,
            cfg.input_color_mode,
        )
        if self.cfg.input_color_mode not in ("rgb", "bgr"):
            raise ValueError(
                f"yolo.input_color_mode must be 'rgb' or 'bgr', got {self.cfg.input_color_mode!r}"
            )
        self.reset()

    @staticmethod
    def _to_yolo_bgr(img, input_color_mode: str):
        """Convert a camera frame to BGR for Ultralytics inference."""
        if input_color_mode == "rgb":
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    def reset(self) -> None:
        self.frame_count = 0
        self.true_frames = 0
        self.false_frames = 0
        self.decision: str | None = None
        self.done = False

    def process_observation(self, obs: dict) -> None:
        if self.done or self.frame_count >= self.cfg.num_frames:
            return

        img = obs.get(self.cfg.camera_key)
        if img is None:
            logger.warning("[YOLO] Camera key '%s' not found in observation", self.cfg.camera_key)
            return

        yolo_img = self._to_yolo_bgr(img, self.cfg.input_color_mode)
        device = self.cfg.device or "cpu"
        results = self.model.predict(
            source=yolo_img,
            conf=self.cfg.conf,
            imgsz=self.cfg.imgsz,
            device=device,
            verbose=False,
        )

        has_true = False
        has_false = False
        for result in results:
            names = result.names
            for box in result.boxes:
                cls_name = names[int(box.cls.item())]
                if cls_name == "True":
                    has_true = True
                elif cls_name == "False":
                    has_false = True

        self.frame_count += 1
        if has_true:
            self.true_frames += 1
        if has_false:
            self.false_frames += 1

        logger.debug(
            "[YOLO] frame=%d/%d true=%s false=%s",
            self.frame_count,
            self.cfg.num_frames,
            has_true,
            has_false,
        )

        if self.frame_count >= self.cfg.num_frames:
            self._make_decision()

    def _make_decision(self) -> None:
        n = self.cfg.num_frames
        true_ratio = self.true_frames / n
        if true_ratio > self.cfg.true_threshold and self.true_frames > self.false_frames:
            self.decision = "continue"
            logger.info(
                "[YOLO] 继续执行抓取 | true_frames=%d false_frames=%d "
                "true_ratio=%.1f%% > threshold=%.1f%%",
                self.true_frames,
                self.false_frames,
                true_ratio * 100,
                self.cfg.true_threshold * 100,
            )
        else:
            self.decision = "stop"
            logger.info(
                "[YOLO] 停止抓取 | true_frames=%d false_frames=%d "
                "true_ratio=%.1f%% threshold=%.1f%%",
                self.true_frames,
                self.false_frames,
                true_ratio * 100,
                self.cfg.true_threshold * 100,
            )
        self.done = True

    def should_stop_grasp(self) -> bool:
        return self.done and self.decision == "stop"


class RobotWrapper:
    """Thread-safe robot wrapper for concurrent observation reads and action sends."""

    def __init__(self, robot: Robot):
        self.robot = robot
        self.lock = Lock()

    def get_observation(self) -> dict:
        with self.lock:
            return self.robot.get_observation()

    def send_action(self, action):
        with self.lock:
            return self.robot.send_action(action)

    @property
    def observation_features(self):
        return self.robot.observation_features

    @property
    def action_features(self):
        return self.robot.action_features

    @property
    def name(self):
        return self.robot.name


@dataclass
class RTCDemoYoloConfig(HubMixin):
    """Configuration for RTC inference with YOLO grasp gating on real robots."""

    robot: RobotConfig
    dataset: DatasetRecordConfig
    policy: PreTrainedConfig | None = None
    yolo: YoloGateConfig = field(default_factory=YoloGateConfig)

    rtc: RTCConfig = field(
        default_factory=lambda: RTCConfig(
            execution_horizon=40,
            max_guidance_weight=1.0,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
        )
    )

    action_queue_size_to_get_new_actions: int = 24
    device: str | None = None
    policy_training_dataset_root: str | Path | None = None
    image_transforms: InferenceImageTransformConfig = field(default_factory=InferenceImageTransformConfig)

    initial_position: str | None = None
    move_to_initial_time_s: float = 3.0

    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    display_compressed_images: bool = False
    play_sounds: bool = True
    resume: bool = False
    log_latency: bool = False

    use_torch_compile: bool = False
    torch_compile_backend: str = "inductor"
    torch_compile_mode: str = "default"
    torch_compile_disable_cudagraphs: bool = True

    # Legacy CLI aliases (mapped to dataset / image_transforms in __post_init__)
    task: str | None = field(default=None, metadata={"help": "Deprecated: use --dataset.single_task"})
    duration: float | None = field(default=None, metadata={"help": "Deprecated: use --dataset.episode_time_s"})
    fps: float | None = field(default=None, metadata={"help": "Deprecated: use --dataset.fps"})
    center_crop_to_square: bool = field(
        default=False, metadata={"help": "Deprecated: use --image_transforms.center_crop_to_square"}
    )
    resize_to: str | None = field(
        default=None, metadata={"help": "Deprecated: use --image_transforms.resize_to, e.g. '[224,224]'"}
    )

    def __post_init__(self):
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path
        else:
            raise ValueError("Policy path is required")

        if self.robot is None:
            raise ValueError("Robot configuration must be provided")

        if not self.yolo.model_path:
            raise ValueError("YOLO model path is required (--yolo.model_path)")

        if not 0.0 <= self.yolo.true_threshold <= 1.0:
            raise ValueError(f"yolo.true_threshold must be in [0, 1], got {self.yolo.true_threshold}")

        if self.yolo.num_frames <= 0:
            raise ValueError(f"yolo.num_frames must be positive, got {self.yolo.num_frames}")

        # Legacy CLI compatibility
        if self.task:
            self.dataset.single_task = self.task
        if self.duration is not None:
            self.dataset.episode_time_s = self.duration
        if self.fps is not None:
            self.dataset.fps = int(self.fps)
        if self.center_crop_to_square:
            self.image_transforms.center_crop_to_square = True
        if self.resize_to is not None and self.image_transforms.resize_to is None:
            resize_str = self.resize_to.strip().strip("[]")
            parts = [int(x.strip()) for x in resize_str.split(",")]
            self.image_transforms.resize_to = tuple(parts) if len(parts) == 2 else parts[0]

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


def _prepare_obs_for_queue_policy(batch: dict[str, Tensor], policy) -> dict[str, Tensor]:
    """Populate internal observation queues for FM/Diffusion policies."""
    from lerobot.policies.utils import populate_queues

    if ACTION in batch:
        batch.pop(ACTION)

    if policy.config.image_features:
        batch = dict(batch)
        images = [batch[key] for key in policy.config.image_features]
        batch[OBS_IMAGES] = torch.stack(images, dim=1)

    policy._queues = populate_queues(policy._queues, batch)
    return batch


def get_actions(
    policy,
    robot: RobotWrapper,
    robot_observation_processor,
    preprocessor,
    postprocessor,
    action_queue: ActionQueue,
    shutdown_event: Event,
    episode_active: Event,
    cfg: RTCDemoYoloConfig,
):
    """Background thread: run RTC policy inference and fill the action queue."""
    try:
        logger.info("[GET_ACTIONS] Thread started")

        latency_tracker = LatencyTracker()
        fps = cfg.dataset.fps
        time_per_chunk = 1.0 / fps
        policy_name = policy.name
        policy_device = get_safe_torch_device(policy.config.device)
        task = cfg.dataset.single_task

        dataset_features = hw_to_dataset_features(robot.observation_features, "observation")

        get_actions_threshold = cfg.action_queue_size_to_get_new_actions
        if not cfg.rtc.enabled:
            get_actions_threshold = 0

        needs_queue_populate = policy_name in POLICIES_WITH_QUEUES

        while not shutdown_event.is_set():
            if not episode_active.wait(timeout=0.05):
                continue

            if action_queue.qsize() <= get_actions_threshold:
                current_time = time.perf_counter()
                action_index_before_inference = action_queue.get_action_index()
                prev_actions = action_queue.get_left_over()

                inference_latency = latency_tracker.max()
                inference_delay = math.ceil(inference_latency / time_per_chunk)

                obs = robot.get_observation()
                obs_processed = robot_observation_processor(obs)

                obs_with_policy_features = build_dataset_frame(
                    dataset_features, obs_processed, prefix=OBS_STR
                )

                for name in obs_with_policy_features:
                    obs_with_policy_features[name] = torch.from_numpy(obs_with_policy_features[name])
                    if "image" in name:
                        obs_with_policy_features[name] = (
                            obs_with_policy_features[name].type(torch.float32) / 255
                        )
                        obs_with_policy_features[name] = (
                            obs_with_policy_features[name].permute(2, 0, 1).contiguous()
                        )
                    obs_with_policy_features[name] = obs_with_policy_features[name].unsqueeze(0)
                    obs_with_policy_features[name] = obs_with_policy_features[name].to(policy_device)

                obs_with_policy_features["task"] = [task]
                obs_with_policy_features["robot_type"] = robot.name

                preprocessed_obs = preprocessor(obs_with_policy_features)

                if needs_queue_populate:
                    preprocessed_obs = _prepare_obs_for_queue_policy(preprocessed_obs, policy)

                grad_ctx = torch.no_grad() if cfg.rtc.enabled else torch.inference_mode()
                with grad_ctx:
                    actions = policy.predict_action_chunk(
                        preprocessed_obs,
                        inference_delay=inference_delay,
                        prev_chunk_left_over=prev_actions,
                    )

                original_actions = actions.squeeze(0).clone()
                postprocessed_actions = postprocessor(actions).squeeze(0)

                new_latency = time.perf_counter() - current_time
                new_delay = math.ceil(new_latency / time_per_chunk)
                latency_tracker.add(new_latency)

                if cfg.rtc.enabled:
                    if cfg.action_queue_size_to_get_new_actions < cfg.rtc.execution_horizon + new_delay:
                        logger.warning(
                            "[GET_ACTIONS] action_queue_size_to_get_new_actions too small. "
                            "Should be higher than inference delay + execution horizon."
                        )
                    if cfg.rtc.execution_horizon <= new_delay:
                        logger.warning(
                            f"[GET_ACTIONS] RTC MISCONFIGURED: execution_horizon={cfg.rtc.execution_horizon} "
                            f"<= inference_delay={new_delay}. "
                            f"Set execution_horizon > {new_delay} to fix violent jerking."
                        )

                action_queue.merge(
                    original_actions, postprocessed_actions, new_delay, action_index_before_inference
                )

                logger.info(
                    f"[GET_ACTIONS] Inference {new_latency * 1000:.0f}ms | "
                    f"delay={new_delay} | queue={action_queue.qsize()}"
                )
            else:
                time.sleep(0.01)

        logger.info("[GET_ACTIONS] Thread shutting down")
    except Exception as e:
        logger.error(f"[GET_ACTIONS] Fatal exception: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)


def actor_control(
    robot: RobotWrapper,
    robot_action_processor,
    robot_observation_processor,
    action_queue: ActionQueue,
    dataset: LeRobotDataset,
    task: str,
    fps: float,
    shutdown_event: Event,
    episode_active: Event,
    events: dict,
    cfg: RTCDemoYoloConfig,
    yolo_monitor: YoloGateMonitor | None = None,
    display_data: bool = False,
    display_compressed_images: bool = False,
):
    """Execution thread: dequeue actions, send to robot, record dataset frames, and display."""
    try:
        logger.info("[ACTOR] Thread started")
        action_count = 0
        action_interval = 1.0 / fps
        action_features = list(robot.action_features.keys())
        last_action_dict: dict | None = None

        while not shutdown_event.is_set():
            if not episode_active.is_set():
                time.sleep(0.01)
                continue

            if events["exit_early"]:
                events["exit_early"] = False
                episode_active.clear()
                break

            start_time = time.perf_counter()

            obs = robot.get_observation()

            if yolo_monitor is not None and episode_active.is_set():
                yolo_monitor.process_observation(obs)
                if yolo_monitor.should_stop_grasp():
                    logger.info("[ACTOR] YOLO gate requested early stop – ending episode")
                    events["exit_early"] = True
                    episode_active.clear()
                    break

            obs_processed = robot_observation_processor(obs)
            action = action_queue.get()

            if action is not None:
                action = action.cpu()
                action_dict = {key: action[i].item() for i, key in enumerate(action_features)}
                last_action_dict = action_dict
            elif last_action_dict is not None:
                action_dict = last_action_dict
                logger.debug("[ACTOR] Queue empty – repeating last action")
            else:
                dt_s = time.perf_counter() - start_time
                time.sleep(max(0, (action_interval - dt_s) - 0.001))
                continue

            action_processed = robot_action_processor((action_dict, obs))
            robot.send_action(action_processed)
            action_count += 1

            if dataset is not None and episode_active.is_set():
                obs_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
                action_frame = build_dataset_frame(dataset.features, action_dict, prefix=ACTION)
                frame = {**obs_frame, **action_frame, "task": task}
                dataset.add_frame(frame)

            if display_data:
                log_rerun_data(
                    observation=obs_processed,
                    action=action_dict,
                    compress_images=display_compressed_images,
                )

            if cfg.log_latency:
                loop_dt = time.perf_counter() - start_time
                logger.info(f"[ACTOR] loop_dt={loop_dt * 1000:.1f}ms  queue={action_queue.qsize()}")

            dt_s = time.perf_counter() - start_time
            time.sleep(max(0, (action_interval - dt_s) - 0.001))

        logger.info(f"[ACTOR] Thread shutting down. Total actions executed: {action_count}")
    except Exception as e:
        logger.error(f"[ACTOR] Fatal exception: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)


def _apply_torch_compile(policy, cfg: RTCDemoYoloConfig):
    if policy.type in ("pi05", "pi0"):
        return policy

    try:
        if not hasattr(torch, "compile"):
            logger.warning(f"torch.compile unavailable (PyTorch {torch.__version__}). Skipping.")
            return policy

        compile_kwargs = {
            "backend": cfg.torch_compile_backend,
            "mode": cfg.torch_compile_mode,
        }
        if cfg.torch_compile_disable_cudagraphs:
            compile_kwargs["options"] = {"triton.cudagraphs": False}

        policy.predict_action_chunk = torch.compile(policy.predict_action_chunk, **compile_kwargs)
        logger.info("Compiled predict_action_chunk with torch.compile")
    except Exception as e:
        logger.error(f"Failed to apply torch.compile: {e}")

    return policy


def _load_policy(cfg: RTCDemoYoloConfig):
    policy_class = get_policy_class(cfg.policy.type)
    config = PreTrainedConfig.from_pretrained(cfg.policy.pretrained_path)

    if cfg.policy.type in ("pi05", "pi0"):
        config.compile_model = cfg.use_torch_compile

    if config.use_peft:
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(cfg.policy.pretrained_path)
        policy = policy_class.from_pretrained(
            pretrained_name_or_path=peft_config.base_model_name_or_path, config=config
        )
        policy = PeftModel.from_pretrained(policy, cfg.policy.pretrained_path, config=peft_config)
    else:
        policy = policy_class.from_pretrained(cfg.policy.pretrained_path, config=config)

    policy.config.rtc_config = cfg.rtc

    if policy.name in RTC_NATIVE_POLICIES:
        policy.init_rtc_processor()
    elif policy.name in POLICIES_WITH_QUEUES:
        if hasattr(policy, "rtc_processor") and policy.rtc_processor is None and cfg.rtc.enabled:
            from lerobot.policies.rtc.modeling_rtc import RTCProcessor

            policy.rtc_processor = RTCProcessor(cfg.rtc)
        logger.info(f"Policy '{policy.name}' configured for async inference (RTC={cfg.rtc.enabled})")
    else:
        logger.warning(f"Policy '{policy.name}' may not fully support RTC. Proceeding anyway.")

    device = cfg.device or cfg.policy.device
    policy = policy.to(get_safe_torch_device(device))
    policy.eval()

    if cfg.use_torch_compile:
        policy = _apply_torch_compile(policy, cfg)

    return policy


@safe_stop_image_writer
def _run_episodes(
    robot_wrapper: RobotWrapper,
    policy,
    preprocessor,
    postprocessor,
    robot_action_processor,
    robot_observation_processor,
    dataset: LeRobotDataset,
    cfg: RTCDemoYoloConfig,
    events: dict,
    yolo_monitor: YoloGateMonitor,
):
    action_queue = ActionQueue(cfg.rtc)
    episode_active = Event()
    shutdown_event = Event()

    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    get_actions_thread = Thread(
        target=get_actions,
        args=(
            policy,
            robot_wrapper,
            robot_observation_processor,
            preprocessor,
            postprocessor,
            action_queue,
            shutdown_event,
            episode_active,
            cfg,
        ),
        daemon=True,
        name="GetActions",
    )
    actor_thread = Thread(
        target=actor_control,
        args=(
            robot_wrapper,
            robot_action_processor,
            robot_observation_processor,
            action_queue,
            dataset,
            cfg.dataset.single_task,
            cfg.dataset.fps,
            shutdown_event,
            episode_active,
            events,
            cfg,
            yolo_monitor,
            cfg.display_data,
            display_compressed_images,
        ),
        daemon=True,
        name="Actor",
    )
    get_actions_thread.start()
    actor_thread.start()
    logger.info("RTC inference and execution threads started")

    try:
        with VideoEncodingManager(dataset):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                log_say(f"Recording episode {dataset.num_episodes}", cfg.play_sounds)
                logger.info(
                    f"[MAIN] Starting episode {recorded_episodes + 1}/{cfg.dataset.num_episodes} "
                    f"(duration={cfg.dataset.episode_time_s}s)"
                )

                policy.reset()
                preprocessor.reset()
                postprocessor.reset()
                action_queue.clear()
                yolo_monitor.reset()

                episode_active.set()
                episode_start = time.perf_counter()

                while (
                    not shutdown_event.is_set()
                    and not events["stop_recording"]
                    and (time.perf_counter() - episode_start) < cfg.dataset.episode_time_s
                ):
                    if events["exit_early"] or not episode_active.is_set():
                        events["exit_early"] = False
                        break
                    time.sleep(0.1)

                episode_active.clear()
                logger.info(f"[MAIN] Episode ended after {time.perf_counter() - episode_start:.1f}s")

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                dataset.save_episode()
                recorded_episodes += 1
                logger.info(f"[MAIN] Saved episode {recorded_episodes}/{cfg.dataset.num_episodes}")

                if not events["stop_recording"] and recorded_episodes < cfg.dataset.num_episodes:
                    log_say("Reset the environment", cfg.play_sounds)
                    reset_start = time.perf_counter()
                    while (time.perf_counter() - reset_start) < cfg.dataset.reset_time_s:
                        if events["exit_early"] or events["stop_recording"]:
                            events["exit_early"] = False
                            break
                        time.sleep(0.1)
    finally:
        logger.info("[MAIN] Stopping RTC threads...")
        shutdown_event.set()
        episode_active.clear()

        if get_actions_thread.is_alive():
            get_actions_thread.join(timeout=3.0)
        if actor_thread.is_alive():
            actor_thread.join(timeout=3.0)


@parser.wrap()
def demo_cli(cfg: RTCDemoYoloConfig) -> LeRobotDataset:
    init_logging()
    logger.info(pformat(asdict(cfg)))

    if cfg.display_data:
        init_rerun(session_name="rtc_recording", ip=cfg.display_ip, port=cfg.display_port)

    robot = make_robot_from_config(cfg.robot)
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    dataset: LeRobotDataset | None = None
    listener = None
    rollout_temp_root: Path | None = None

    try:
        if cfg.resume:
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                vcodec=cfg.dataset.vcodec,
            )
            if hasattr(robot, "cameras") and len(robot.cameras) > 0:
                dataset.start_image_writer(
                    num_processes=cfg.dataset.num_image_writer_processes,
                    num_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            sanity_check_dataset_name(cfg.dataset.repo_id, cfg.policy)
            dataset_root = cfg.dataset.root
            if not cfg.dataset.save_rollout:
                rollout_temp_root = Path(tempfile.mkdtemp(prefix="lerobot_rtc_rollout_"))
                dataset_root = rollout_temp_root / "dataset"
                logger.info(f"save_rollout=False: using temp dir {rollout_temp_root}")
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=dataset_root,
                robot_type=robot.name,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * len(robot.cameras),
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                vcodec=cfg.dataset.vcodec,
            )

        policy = _load_policy(cfg)

        training_dataset_stats = None
        if cfg.policy.pretrained_path:
            policy_obs_features = _load_training_dataset_features_for_inference(
                cfg.policy.pretrained_path,
                training_dataset_root=cfg.policy_training_dataset_root,
            )
            if policy_obs_features is not None:
                logger.info("Running feature alignment validation...")
                _validate_inference_feature_alignment(
                    policy=policy,
                    robot_observation_features=dataset_features,
                    training_observation_features=policy_obs_features,
                )

            training_dataset_stats = _load_training_dataset_stats_for_inference(
                cfg.policy.pretrained_path,
                training_dataset_root=cfg.policy_training_dataset_root,
            )
            if training_dataset_stats is not None:
                logger.info("Loaded training dataset stats for normalisation")
            else:
                logger.warning(
                    "Could not load training dataset stats – falling back to inference dataset stats. "
                    "Specify --policy_training_dataset_root to avoid action offset errors."
                )

        stats_to_use = training_dataset_stats if training_dataset_stats is not None else dataset.meta.stats
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            dataset_stats=rename_stats(stats_to_use, cfg.dataset.rename_map),
            preprocessor_overrides={
                "device_processor": {"device": cfg.policy.device},
                "rename_observations_processor": {"rename_map": cfg.dataset.rename_map},
            },
        )

        if cfg.image_transforms.center_crop_to_square or cfg.image_transforms.resize_to is not None:
            img_step = InferenceImageTransformProcessorStep(
                center_crop_to_square=cfg.image_transforms.center_crop_to_square,
                resize_to=cfg.image_transforms.resize_to,
            )
            preprocessor.steps.insert(0, img_step)
            logger.info(
                f"Added InferenceImageTransformProcessorStep: "
                f"center_crop={cfg.image_transforms.center_crop_to_square}, "
                f"resize_to={cfg.image_transforms.resize_to}"
            )

        logger.info(f"Using device: {policy.config.device}")

        robot.connect()

        initial_position = parse_initial_position(cfg.initial_position)
        if initial_position is not None:
            log_say("Moving to initial position", cfg.play_sounds)
            move_to_initial_position(
                robot=robot,
                target_position=initial_position,
                duration_s=cfg.move_to_initial_time_s,
                fps=cfg.dataset.fps,
            )
            time.sleep(0.5)
            log_say("Ready", cfg.play_sounds)

        robot_wrapper = RobotWrapper(robot)
        listener, events = init_keyboard_listener()

        if cfg.yolo.device is None and cfg.policy.device:
            cfg.yolo.device = str(cfg.policy.device)

        yolo_monitor = YoloGateMonitor(cfg.yolo)

        _run_episodes(
            robot_wrapper=robot_wrapper,
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            robot_action_processor=robot_action_processor,
            robot_observation_processor=robot_observation_processor,
            dataset=dataset,
            cfg=cfg,
            events=events,
            yolo_monitor=yolo_monitor,
        )
    finally:
        log_say("Stop recording", cfg.play_sounds, blocking=True)

        if dataset:
            dataset.finalize()

        if robot.is_connected:
            robot.disconnect()

        if not is_headless() and listener:
            listener.stop()

        if cfg.dataset.push_to_hub and cfg.dataset.save_rollout:
            dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)

        if rollout_temp_root is not None and rollout_temp_root.exists():
            logger.info(f"Deleting temp rollout directory: {rollout_temp_root}")
            shutil.rmtree(rollout_temp_root, ignore_errors=True)

        log_say("Exiting", cfg.play_sounds)

    return dataset


def main():
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    demo_cli()


if __name__ == "__main__":
    main()
