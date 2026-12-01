from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models.tokenizer import EOS_ID
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        model_transforms: Sequence[_transforms.DataTransformFn] = (),
        rtc_shape: tuple[int, int] | None = None,
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            model_transforms: Tokenization and padding applied after robot-space normalization.
            rtc_shape: Action horizon and padded width for adapters accepting absolute RTC commands.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._model_transform = _transforms.compose(model_transforms)
        self._rtc_shape = rtc_shape
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = dict(metadata or {})
        if rtc_shape is not None:
            self._metadata["rtc_action_horizon"] = rtc_shape[0]
            self._metadata["rtc_max_delay"] = model.rtc_max_delay
            self._metadata["rtc_required"] = model.rtc_max_delay > 0
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        self._subtask_tokenizer = None
        sampler = model.sample_actions
        if getattr(model, "subtask_length", 0):
            self._subtask_tokenizer = PaligemmaTokenizer()
            sampler = model.sample_actions_with_subtask
        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = sampler
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(sampler)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        rtc = inputs.pop("rtc", None)
        if self._metadata.get("rtc_required") and rtc is None:
            raise ValueError("This checkpoint requires RTC. Start each episode with RTCChunkBroker.")
        rtc_start = isinstance(rtc, dict) and set(rtc) == {"start"} and rtc["start"] is True
        if rtc_start:
            if self._rtc_shape is None:
                raise ValueError("This serving configuration has no RTC action adapter.")
            rtc = None  # No commands have been queued at the first observation.
        if self._subtask_tokenizer is not None:
            # Offline replay may pass a whole dataset row. Only observations belong in the policy.
            for key in ("actions", "subtask", "subtask_tokens", "fast_action_tokens", "action_loss_mask"):
                inputs.pop(key, None)
        if rtc is not None:
            if self._rtc_shape is None:
                raise ValueError("This serving configuration has no RTC action adapter.")
            if not isinstance(rtc, dict) or not {"actions", "delay"} <= rtc.keys():
                raise ValueError("RTC requires the remaining absolute actions and delay in control ticks.")
            actions = np.asarray(rtc["actions"], dtype=np.float32)
            delay = rtc["delay"]
            if actions.ndim != 2 or not 0 < len(actions) <= self._rtc_shape[0]:
                raise ValueError("RTC overlap must contain between one and a full horizon of actions.")
            if type(delay) is not int or not 0 <= delay <= len(actions):
                raise ValueError("RTC delay must be an integer within the supplied overlap.")
            if self._model.rtc_max_delay and delay > self._model.rtc_max_delay:
                raise ValueError("Requested RTC delay exceeds the configured training range.")
            inputs["actions"] = actions.copy()
        inputs = self._input_transform(inputs)
        rtc_kwargs = {}
        if rtc is not None:
            # The data adapter rebases absolute targets on the NEW observed joints and normalizes them.
            # Remove these actions before text/FAST tokenization: they are actuator commands, not labels.
            prefix = inputs.pop("actions")
            n, dims = prefix.shape
            horizon, width = self._rtc_shape
            target = np.zeros((1, horizon, width), dtype=np.float32)
            weights = np.zeros_like(target)
            target[0, :n, :dims] = prefix
            ramp = np.clip((n - np.arange(n)) / (n - delay + 1), 0.0, 1.0)
            weights[0, :n, :dims] = (ramp * np.expm1(ramp) / np.expm1(1.0))[:, None]
            weights[0, :delay, :dims] = 1.0
            rtc_kwargs = {"rtc_target": target, "rtc_weights": weights}
        inputs = self._model_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        for key, value in rtc_kwargs.items():
            sample_kwargs[key] = (
                torch.as_tensor(value, device=self._pytorch_device) if self._is_pytorch_model else jnp.asarray(value)
            )
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        if self._is_pytorch_model and rtc is not None and self._subtask_tokenizer is None:
            # Use the eager sampler for the input gradient even when plain torch inference is compiled.
            prediction, _ = self._model.sample_actions_with_subtask(
                sample_rng_or_pytorch_device, observation, **sample_kwargs
            )
        else:
            prediction = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        if self._subtask_tokenizer is not None:
            actions, ids = prediction
            ids = ids[0].detach().cpu().numpy() if self._is_pytorch_model else np.asarray(ids[0])
            if EOS_ID not in ids:
                raise ValueError("Subtask generation reached its token budget before EOS.")
            subtask = self._subtask_tokenizer.decode_subtask(ids)
            if not subtask:
                raise ValueError("The planner generated an empty subtask; no action chunk was returned.")
        else:
            actions = prediction
        outputs = {"state": inputs["state"], "actions": actions}
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        if rtc is not None:
            outputs["rtc_applied"] = True
        if self._subtask_tokenizer is not None:
            outputs["subtask"] = subtask
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
