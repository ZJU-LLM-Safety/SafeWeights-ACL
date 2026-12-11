import unittest

import torch

from optimizers import IndexedAdamW, MaskedAdamW


class IndexedAdamWTest(unittest.TestCase):
    def test_matches_masked_updates_with_compact_state(self):
        for dtype in (torch.float32, torch.bfloat16):
            for amsgrad in (False, True):
                with self.subTest(dtype=dtype, lr=0.1, amsgrad=amsgrad):
                    ref = torch.nn.Parameter(torch.arange(12, dtype=dtype).view(3, 4))
                    actual = torch.nn.Parameter(ref.detach().clone())
                    mask = torch.zeros_like(ref)
                    coords = torch.tensor([1, 4, 11])
                    mask.view(-1)[coords] = 1
                    dense = MaskedAdamW([ref], {"w": mask}, {ref: "w"}, lr=0.1, amsgrad=amsgrad)
                    indexed = IndexedAdamW({actual: [11, 1, 4, 4]}, lr=0.1, amsgrad=amsgrad)

                    for step in range(5):
                        grad = torch.arange(12, dtype=dtype).reshape_as(ref) - step
                        ref.grad, actual.grad = grad, grad.clone()
                        dense.step()
                        indexed.step()
                        self.assertTrue(torch.equal(ref, actual))

                    for key, value in dense.state[ref].items():
                        if torch.is_tensor(value):
                            self.assertTrue(torch.equal(indexed.state[actual][key], value.take(coords)))

    def test_full_and_empty_selections(self):
        full, skipped = (torch.nn.Parameter(torch.ones(3)) for _ in range(2))
        opt = IndexedAdamW({full: None, skipped: []})
        full.grad, skipped.grad = torch.ones_like(full), torch.ones_like(skipped)
        opt.step()
        self.assertTrue(torch.all(full < 1))
        self.assertTrue(torch.all(skipped == 1))
        self.assertNotIn(skipped, opt.state)
