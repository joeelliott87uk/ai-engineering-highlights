import copy
import importlib.util
import unittest
from types import SimpleNamespace

HAS_TORCH = importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from highlights.optimizer_offload import CPUOffloadedAdamW, parameter_groups


@unittest.skipUnless(HAS_TORCH, 'Install torch to run optimiser checks')
class OptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = torch.nn.Linear(4, 2)
        self.cfg = SimpleNamespace(weight_decay=0.01, lr=0.001, betas=(0.9, 0.999), eps=1e-8)
        self.opt = CPUOffloadedAdamW(self.model, self.cfg)

    def test_matches_adamw_with_global_clipping(self):
        reference = copy.deepcopy(self.model)
        baseline = torch.optim.AdamW(parameter_groups(reference.named_parameters(), self.cfg.weight_decay),
                                    lr=self.cfg.lr, betas=self.cfg.betas, eps=self.cfg.eps)
        for _ in range(4):
            inputs = torch.randn(5, 4)
            self.model(inputs).square().sum().backward()
            reference(inputs).square().sum().backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
            measured, times = self.opt.step(self.cfg.lr, 0.5)
            baseline.step()
            baseline.zero_grad(set_to_none=True)
            self.assertAlmostEqual(measured, float(norm), places=5)
            self.assertTrue(all(t >= 0 for t in times.values()))
            for actual, expected in zip(self.model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_nonfinite_gradient_does_not_update_parameters(self):
        before = [p.detach().clone() for p in self.model.parameters()]
        for p in self.model.parameters():
            p.grad = torch.full_like(p, float('nan'))
        norm, timing = self.opt.step(self.cfg.lr, 1.0)
        self.assertNotEqual(norm, norm)
        self.assertEqual(timing, {})
        for actual, original in zip(self.model.parameters(), before):
            torch.testing.assert_close(actual, original)

    def test_resume_preserves_next_update(self):
        self.model(torch.ones(2, 4)).sum().backward()
        self.opt.step(self.cfg.lr, 1.0)
        resumed_model = torch.nn.Linear(4, 2)
        resumed = CPUOffloadedAdamW(resumed_model, self.cfg)
        resumed.load(copy.deepcopy(self.opt.weights()), copy.deepcopy(self.opt.state_dict()))
        inputs = torch.randn(2, 4)
        for model, opt in ((self.model, self.opt), (resumed_model, resumed)):
            model(inputs).square().sum().backward()
            opt.step(self.cfg.lr, 1.0)
        for actual, expected in zip(self.model.parameters(), resumed_model.parameters()):
            torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
