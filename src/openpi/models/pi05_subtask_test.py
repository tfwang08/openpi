"""Regression tests for hierarchical supervision, decoding and action conditioning."""

# ruff: noqa: PT009, PT027, SLF001 -- also runnable with the standard-library test runner.
import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi import transforms
from openpi.models import pi0_config
from openpi.models import siglip
from openpi.models_pytorch import gemma_pytorch
from openpi.models_pytorch import pi0_pytorch
from openpi.policies import policy as serving
from openpi.policies import xlerobot_policy
from openpi.shared import nnx_utils
from openpi.training.subtasks import SubtaskAnnotations


def example():
    config = pi0_config.Pi0Config(
        pi05=True,
        subtask_length=4,
        fast_action_length=3,
        max_token_len=8,
        action_horizon=3,
        action_dim=4,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        pytorch_compile_mode=None,
    )
    obs = config.fake_obs().replace(
        tokenized_prompt=jnp.array([[0, 0, 0, 0, 2, 12, 13, 14]]),
        tokenized_prompt_mask=jnp.array([[False] * 4 + [True] * 4]),
        action_prompt=jnp.array([[2, 7, -1, -2, -3, -4, 8, 0]]),
        subtask_tokens=jnp.array([[19, 20, 1, 0]]),
        fast_action_tokens=jnp.array([[123, 1, 0]]),
        action_loss_mask=jnp.array([[True, False, False]]),
    )
    return config, obs


class SubtaskTest(unittest.TestCase):
    def test_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subtasks.jsonl"
            path.write_text(
                '{"episode_index":0,"start_frame":0,"end_frame":2,"subtask":"Pick up."}\n'
                '{"episode_index":0,"start_frame":2,"end_frame":4,"subtask":"Place."}\n'
            )
            lookup = SubtaskAnnotations(path, {0: {"length": 4}}, 3)
            record = lookup({"episode_index": 0, "frame_index": 1})
            np.testing.assert_array_equal(record["action_loss_mask"], [True, False, False])
            self.assertEqual(lookup({"episode_index": 0, "frame_index": 2})["subtask"], "Place.")
            with self.assertRaises(ValueError):
                SubtaskAnnotations(path, {0: {"length": 5}}, 3)
            path.write_text(path.read_text().replace('"subtask":"Place."', '"subtask":"External.","train":false'))
            excluded = SubtaskAnnotations(path, {0: {"length": 4}}, 3)
            self.assertEqual(excluded.training_indices([0], 4), [0, 1])
            np.testing.assert_array_equal(excluded({"episode_index": 0, "frame_index": 1})["action_loss_mask"], [1, 0, 0])

    def test_jax(self):
        cfg, obs = example()
        original = siglip.Module
        with mock.patch.object(siglip, "Module", side_effect=lambda **kw: original(**{**kw, "variant": "mu/32"})):
            model = cfg.create(jax.random.key(0))
        actions = cfg.fake_act()
        key = jax.random.key(11)
        loss = nnx_utils.module_jit(model.compute_loss)
        first = loss(key, obs, actions)
        np.testing.assert_allclose(first, loss(key, obs, actions.at[:, 1:].set(800)), rtol=1e-5)
        self.assertTrue(np.isfinite(first).all())
        grad = nnx.jit(nnx.grad(lambda m: m.compute_loss(key, obs, actions).mean()))(model)
        self.assertGreater(float(jnp.linalg.norm(grad.action_out_proj.kernel.value)), 0)
        emb_grad = grad.PaliGemma.llm.embedder.input_embedding.value
        self.assertGreater(float(jnp.linalg.norm(emb_grad[19])), 0)
        sample = nnx_utils.module_jit(model.sample_actions_with_subtask)
        output, ids = sample(key, obs, num_steps=1)
        replay, replay_ids = sample(
            key, obs.replace(subtask_tokens=None, fast_action_tokens=None, action_loss_mask=None), num_steps=1
        )
        np.testing.assert_array_equal(ids, replay_ids)
        np.testing.assert_allclose(output, replay, atol=1e-5)
        self.assertEqual(output.shape, actions.shape)
        guided, _ = sample(key, obs, num_steps=1, rtc_target=output + 1, rtc_weights=jnp.ones_like(output))
        self.assertTrue(np.isfinite(guided).all())
        self.assertFalse(np.allclose(guided, output))
        prefix, valid, _ = model.embed_prefix(obs)
        x, _ = model._execution_prefix(prefix, valid, obs, obs.subtask_tokens)
        y, _ = model._execution_prefix(prefix, valid, obs, jnp.array([[21, 22, 1, 0]]))
        self.assertFalse(np.array_equal(x, y))
        # The flow prefix contains the image embeddings and the subtask, independently of the overall goal.
        obs2 = obs.replace(tokenized_prompt=obs.tokenized_prompt.at[:, -1].set(99))
        p2, v2, _ = model.embed_prefix(obs2)
        z, _ = model._execution_prefix(p2, v2, obs2, obs.subtask_tokens)
        np.testing.assert_array_equal(x, z)

    def test_rtc_policy_rebases_commands(self):
        class Probe:
            subtask_length = 4
            rtc_max_delay = 2
            sample_actions = None

            def sample_actions_with_subtask(self, rng, obs, *, rtc_target=None, rtc_weights=None):
                if rtc_target is None:
                    return jnp.zeros((1, 5, 32)), jnp.array([[4, 1]])
                self.target, self.weights = np.asarray(rtc_target), np.asarray(rtc_weights)
                assert obs.subtask_tokens is None
                return rtc_target, jnp.array([[4, 1]])

        model = Probe()
        mask = xlerobot_policy.ARM_DELTA_MASK
        stats = {"actions": transforms.NormStats(mean=np.zeros(12), std=np.full(12, 2.0))}
        with mock.patch.object(nnx_utils, "module_jit", side_effect=lambda f: f), mock.patch.object(
            serving, "PaligemmaTokenizer"
        ) as tokenizer:
            tokenizer.return_value.decode_subtask.return_value = "Pick up."
            policy = serving.Policy(
                model, rtc_shape=(5, 32),
                transforms=[xlerobot_policy.XLeRobotInputs(), transforms.DeltaActions(mask), transforms.Normalize(stats)],
                model_transforms=[transforms.PadStatesAndActions(32)],
                output_transforms=[transforms.Unnormalize(stats), transforms.AbsoluteActions(mask),
                                   xlerobot_policy.XLeRobotOutputs()],
            )
        request = {
            "images": {k: np.zeros((32, 32, 3), np.uint8) for k in xlerobot_policy.CAMERA_KEYS},
            "state": np.arange(12, dtype=np.float32),
            "rtc": {"actions": np.full((3, 12), 20.0), "delay": 1},
        }
        with self.assertRaisesRegex(ValueError, "requires RTC"):
            policy.infer({k: v for k, v in request.items() if k != "rtc"})
        initial = policy.infer({**request, "rtc": {"start": True}})
        self.assertEqual(initial["actions"].shape, (5, 12))
        self.assertNotIn("rtc_applied", initial)
        result = policy.infer(request)
        self.assertTrue(result["rtc_applied"])
        self.assertEqual(result["subtask"], "Pick up.")
        np.testing.assert_allclose(result["actions"][:3], 20.0, atol=2e-5)
        expected = (20 - np.where(mask, request["state"], 0)) / 2
        np.testing.assert_allclose(model.target[0, 0, :12], expected, rtol=1e-5)
        np.testing.assert_array_equal(model.weights[0, 0, :12], 1)
        self.assertTrue(0 < model.weights[0, 2, 0] < model.weights[0, 1, 0] < 1)
        self.assertFalse(model.weights[:, 3:].any())
        self.assertFalse(model.weights[..., 12:].any())

    def test_rtc_jax(self):
        cfg, obs = example()
        cfg = dataclasses.replace(cfg, rtc_max_delay=2)
        original = siglip.Module
        with mock.patch.object(siglip, "Module", side_effect=lambda **kw: original(**{**kw, "variant": "mu/32"})):
            model = cfg.create(jax.random.key(0))
        actions = cfg.fake_act() + 0.7
        obs = obs.replace(action_loss_mask=jnp.array([[True, True, False]]))
        loss = nnx_utils.module_jit(model.compute_loss)
        # Find a draw with one committed step. The last (invalid) step contains only the AR loss.
        for seed in range(16):
            key = jax.random.key(seed)
            values = np.asarray(loss(key, obs, actions))
            if values[0, 0] == values[0, 2]:
                break
        self.assertEqual(values[0, 0], values[0, 2])
        self.assertGreater(values[0, 1], values[0, 2])
        np.testing.assert_allclose(values, loss(key, obs, actions.at[:, 2].set(777)), atol=1e-5)
        grad = nnx.jit(nnx.grad(lambda m: m.compute_loss(key, obs, actions).mean()))(model)
        self.assertGreater(float(jnp.linalg.norm(grad.action_out_proj.kernel.value)), 0)
        # The padded (text-only) position isolates the two AR objectives from flow.
        changed = obs.replace(fast_action_tokens=jnp.array([[313, 1, 0]]))
        self.assertFalse(np.isclose(values[0, 2], np.asarray(loss(key, changed, actions))[0, 2]))
        weights = jnp.zeros_like(actions).at[:, 0].set(1)
        sample = nnx_utils.module_jit(model.sample_actions_with_subtask)
        guided, _ = sample(key, obs, num_steps=2, rtc_target=actions, rtc_weights=weights)
        np.testing.assert_array_equal(guided[:, 0], actions[:, 0])
        self.assertTrue(np.isfinite(guided).all())

    def test_torch(self):
        cfg, obs = example()
        original = gemma_pytorch.PaliGemmaForConditionalGeneration

        def tiny_vision(config):
            vision = config.vision_config
            vision.hidden_size, vision.intermediate_size, vision.projection_dim = 64, 128, 64
            vision.num_hidden_layers, vision.num_attention_heads = 1, 4
            vision.patch_size = 32
            return original(config)

        with mock.patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", side_effect=tiny_vision):
            model = pi0_pytorch.PI0Pytorch(cfg)
        obs = jax.tree.map(lambda x: torch.tensor(np.array(x)), obs)
        obs = dataclasses.replace(obs, images={k: v.permute(0, 3, 1, 2) for k, v in obs.images.items()})
        acts = torch.zeros(1, cfg.action_horizon, cfg.action_dim)
        loss = model(obs, acts).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.action_out_proj.weight.grad.norm().item(), 0)
        self.assertGreater(model.paligemma_with_expert.paligemma.language_model.embed_tokens.weight.grad[19].norm(), 0)
        model.eval()
        y, ids = model.sample_actions_with_subtask("cpu", obs, num_steps=1, noise=acts)
        replay, replay_ids = model.sample_actions_with_subtask(
            "cpu",
            dataclasses.replace(obs, subtask_tokens=None, fast_action_tokens=None, action_loss_mask=None),
            num_steps=1,
            noise=acts,
        )
        torch.testing.assert_close(y, replay)
        torch.testing.assert_close(ids, replay_ids)
        self.assertTrue(torch.isfinite(y).all())
        weights = torch.zeros_like(acts)
        weights[:, 0] = 1
        target = torch.ones_like(acts)
        guided, _ = model.sample_actions_with_subtask(
            "cpu", obs, num_steps=2, noise=acts, rtc_target=target, rtc_weights=weights
        )
        self.assertTrue(torch.isfinite(guided).all())
        self.assertFalse(torch.allclose(guided, model.sample_actions_with_subtask("cpu", obs, num_steps=2, noise=acts)[0]))
        model.rtc_max_delay = 2
        obs = dataclasses.replace(obs, action_loss_mask=torch.tensor([[True, True, False]]))
        with mock.patch("torch.rand", return_value=torch.tensor([0.75])):
            losses = model(obs, acts, noise=target, time=torch.tensor([0.5]))
        torch.testing.assert_close(losses[:, 0], losses[:, 2])
        self.assertGreater(losses[:, 1].mean().item(), losses[:, 2].mean().item())
        model.zero_grad()
        losses.mean().backward()
        self.assertGreater(model.action_out_proj.weight.grad.norm().item(), 0)
        guided, _ = model.sample_actions_with_subtask(
            "cpu", obs, num_steps=2, noise=acts, rtc_target=target, rtc_weights=weights
        )
        torch.testing.assert_close(guided[:, 0], target[:, 0])



if __name__ == "__main__":
    unittest.main()
