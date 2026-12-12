import tempfile
import unittest

import torch

from sftdiff.measure import _observe, load_model, measure


def encoded(name, ids, labels=None):
    return {"id": name, "input_ids": ids, "labels": labels or ids,
            "tokens": [{"piece": str(i)} for i in ids]}


class MeasureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.model = load_model(vocab_size=16, seed=39)
        cls.rows = [encoded("short", [1, 3]), encoded("long", [1, 2, 3, 4])]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_native_hf_loss_recovers_absolute_and_relative_weights(self):
        def result(normalization, **overrides):
            return measure(self.rows, self.model, {"normalization": normalization, **overrides})

        by_token = result("token_mean")
        by_micro = result("microbatch_mean")
        combined = result("token_mean", microbatch_size=2)
        scaled = result("token_mean", loss_scale=3)
        for observed, expected in [(by_token, .25), (by_micro, .5), (combined, .25), (scaled, .75)]:
            first = observed["rows"][0]["tokens"][1]
            self.assertEqual(first["piece"], "3")
            self.assertEqual(first["status"], "measured")
            self.assertAlmostEqual(first["measured_weight"], expected, places=5)
            self.assertEqual(observed["summary"]["unresolved_count"], 0)
        self.assertAlmostEqual(by_token["steps"][0]["gradient_l2"], combined["steps"][0]["gradient_l2"], places=5)
        self.assertAlmostEqual(scaled["summary"]["absolute_weight_sum"], 3.0, places=5)
        self.assertAlmostEqual(scaled["steps"][0]["gradient_l2"], 3*by_token["steps"][0]["gradient_l2"], places=5)

    def test_unshifted_label_denominator_is_not_a_target_count(self):
        rows = [encoded("first", [1, 3], [1, -100]), encoded("second", [1, 2, 3]),
                encoded("empty", [1, 3], [-100, -100])]
        for size in (1, 2):
            by_label = measure(rows, self.model, {"batch_size": 2, "microbatch_size": size,
                                                  "normalization": "unshifted_label_mean"})
            self.assertEqual([s["unshifted_denominator"] for s in by_label["steps"]], [4, 0])
            self.assertEqual(by_label["summary"]["valid_targets"], 2)
            self.assertAlmostEqual(by_label["summary"]["absolute_weight_sum"], 0.5)
            self.assertEqual(by_label["rows"][0]["tokens"][0]["status"], "no_predecessor")
            self.assertAlmostEqual(by_label["rows"][1]["tokens"][1]["measured_weight"], 0.25)

    def test_ignored_tokens_empty_groups_and_partial_last_step(self):
        rows = [encoded("no-labels", [1, 2], [-100, -100]),
                encoded("two-active", [1, 5, 4, 2], [1, 5, -100, 2]),
                encoded("last", [1, 2])]
        result = measure(rows, self.model, {"batch_size": 2, "microbatch_size": 1})
        self.assertEqual(result["rows"][0]["tokens"][1]["status"], "no_targets")
        masked = result["rows"][1]["tokens"][2]
        self.assertEqual((masked["status"], masked["measured_weight"]), ("masked", 0))
        self.assertEqual(result["rows"][1]["tokens"][0]["status"], "no_predecessor")
        self.assertEqual([s["valid_targets"] for s in result["steps"]], [2, 1])
        self.assertAlmostEqual(result["summary"]["absolute_weight_sum"], 2, places=5)

    def test_preserves_model_state_and_reloads_offline(self):
        with tempfile.TemporaryDirectory() as local:
            self.model.save_pretrained(local)
            model = load_model(local, local_files_only=True)
        model.train()
        parameter = next(model.parameters())
        preserved = parameter.detach().clone()
        gradient = torch.ones_like(parameter)
        parameter.grad = gradient
        result = measure(self.rows, model)
        self.assertTrue(model.training)
        self.assertIs(parameter.grad, gradient)
        self.assertTrue(torch.equal(parameter, preserved))
        self.assertEqual(result["summary"]["valid_targets"], 4)

    def test_stopping_at_logits_keeps_weights_and_skips_parameter_backward(self):
        seen = []
        with next(self.model.parameters()).register_hook(lambda g: seen.append(True)):
            result = measure(self.rows, self.model, {"measure_parameter_gradients": False})
        self.assertEqual(seen, [])
        self.assertAlmostEqual(result["summary"]["absolute_weight_sum"], 1, places=5)
        self.assertIsNone(result["steps"][0]["gradient_l2"])

    def test_fp32_objective_and_norm_extreme_scales(self):
        baseline = measure(self.rows, self.model)["steps"][0]
        large = measure(self.rows, self.model, {"loss_scale": 1e20})["steps"][0]
        self.assertAlmostEqual(large["gradient_l2"]/1e20, baseline["gradient_l2"], places=5)
        for scale in (1e40, 1e-100):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "FP32"):
                measure(self.rows, self.model, {"loss_scale": scale})

    def test_disconnected_logits_and_changed_loss_are_reported(self):
        def copy_logits(module, args, output):
            output.logits = output.logits.detach()

        def alter_objective(module, args, output):
            output.loss = output.loss + 1

        for mutate, status in [(copy_logits, "missing_gradient"), (alter_objective, "unsupported_loss")]:
            with self.model.register_forward_hook(mutate):
                result = measure(self.rows, self.model)
            self.assertEqual(result["rows"][0]["tokens"][1]["status"], status)
            self.assertIsNone(result["rows"][0]["tokens"][1]["measured_weight"])
            self.assertEqual(result["summary"]["unresolved_count"], 4)

    def test_saturation_and_off_axis_gradient_do_not_become_weights(self):
        reports = [{"tokens": [{}, {}, {}]}]
        data = [encoded("test", [0, 1, 2])]
        logits = torch.tensor([[[0., 200., 0.], [0., 0., 0.], [0., 0., 0.]]])
        gradient = torch.tensor([[[0., 0., 0.], [1., -1., 0.], [0., 0., 0.]]])
        _observe(logits, gradient, data, reports)
        self.assertEqual(reports[0]["tokens"][1]["status"], "unidentifiable")
        self.assertEqual(reports[0]["tokens"][2]["status"], "non_ce_gradient")

    def test_confident_fp32_target_uses_non_target_gradient_and_replays_loss(self):
        z = torch.tensor([[[0., 20., -3.], [-2., 0., 30.], [0., 0., 0.]]], requires_grad=True)
        loss = torch.nn.functional.cross_entropy(z[0, :2], torch.tensor([1, 2]), reduction="none")
        g, = torch.autograd.grad(loss, z, torch.tensor([.125, .2]))
        self.assertEqual(float(z[0, 0].detach().softmax(-1)[1]), 1.0)
        reports = [{"tokens": [{}, {}, {}]}]
        _observe(z, g, [encoded("high-confidence", [0, 1, 2])], reports)
        for rec, expected in zip(reports[0]["tokens"][1:], [.125, .2]):
            self.assertEqual(rec["status"], "measured")
            self.assertAlmostEqual(rec["measured_weight"], expected, places=7)
        # A representable positive coefficient can still make the non-target
        # signal underflow after multiplication by the unit CE direction.
        _observe(z, torch.zeros_like(g), [encoded("underflow", [0, 1, 2])], reports,
                 expected_weight=1e-37)
        self.assertEqual(reports[0]["tokens"][1]["status"], "unidentifiable")
