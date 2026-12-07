import unittest

import numpy as np
import torch
from transformers import (GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM)

from platos_key.measure import prefill


class PrefillTest(unittest.TestCase):
    def test_scored_prefix_is_free_running_greedy_iff_all_tokens_match(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        common = dict(vocab_size=24, hidden_size=16, num_hidden_layers=2,
                      num_attention_heads=2, intermediate_size=24, pad_token_id=0,
                      eos_token_id=None, attn_implementation="eager")
        for model in (LlamaForCausalLM(LlamaConfig(**common, num_key_value_heads=2)),
                      GPTNeoXForCausalLM(GPTNeoXConfig(**common, rotary_pct=.5))):
            model.eval()
            layer = model.base_model.layers[0]
            prompts = [[3, 5, 6], [1, 4, 9, 8, 2]]
            with torch.inference_mode():
                answers = [model.generate(torch.tensor([p]), attention_mask=torch.ones((1,len(p)), dtype=torch.long),
                                          do_sample=False, max_new_tokens=3)[0, len(p):].tolist() for p in prompts]
            entries = [(p, 1, t) for p, t in zip(prompts, answers)]
            pred, keys = prefill(model, layer, entries)
            self.assertEqual(pred, answers)
            pred, again = prefill(model, layer, entries, keys)
            self.assertEqual(pred, answers)
            np.testing.assert_array_equal(keys, again)
            wrong = (answers[0][0]+1) % model.config.vocab_size
            bad = [(*entries[0][:2], [wrong, *answers[0][1:]]), entries[1]]
            mismatch, _ = prefill(model, layer, bad)
            self.assertNotEqual(mismatch[0][0], wrong)
            self.assertEqual(mismatch[1], answers[1])
