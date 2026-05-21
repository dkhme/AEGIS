import unittest
import jax.numpy as jnp
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))
from scheduler import BucketedBatchGEMMScheduler, apply_dense_dft
from compiler.hlo_validator import HLOStructuralValidator

class TestIntegration(unittest.TestCase):
    def test_end_to_end_scheduling(self):
        # 1. Schedule Polynomials
        scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)
        polynomials = [jnp.ones(100), jnp.ones(120), jnp.ones(128)]
        A_stack, d_max = scheduler.schedule(polynomials, workload_class="4-limb")
        
        self.assertEqual(d_max, 128)
        self.assertEqual(A_stack.shape, (128, 128)) # N padded to nearest 128
        
        # 2. Apply Matrix-form NTT
        twiddle = jnp.ones((128, 128), dtype=jnp.float32)
        out = apply_dense_dft(A_stack, twiddle)
        self.assertEqual(out.shape, (128, 128))

    def test_hlo_validator_mock(self):
        validator = HLOStructuralValidator()
        hlo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/mock_dispatch.hlo'))
        
        if os.path.exists(hlo_path):
            with open(hlo_path, 'r') as f:
                hlo_content = f.read()
            self.assertTrue(validator.validate_module(hlo_content))

if __name__ == '__main__':
    unittest.main()
