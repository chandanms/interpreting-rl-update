"""Compat shim for the olmes eval env (eval/.venv), put on PYTHONPATH by rlupdate/olmes.py.

olmes pins lm_eval==0.4.3 and vllm==0.11.0, which are incompatible: lm_eval's VLLM._model_generate
calls LLM.generate(prompt_token_ids=[[...], ...]), a keyword vLLM 0.11 removed (prompts must now be
TokensPrompt dicts). This wraps LLM.generate to translate that one keyword; nothing else changes.
The patch is applied lazily, right after vllm.entrypoints.llm is imported, so processes that never
import vLLM are untouched.
"""
import importlib.abc
import importlib.util
import sys

_TARGET = "vllm.entrypoints.llm"


def _patch(mod):
    LLM = mod.LLM
    if getattr(LLM.generate, "_rlupdate_shim", False):
        return
    orig = LLM.generate

    def generate(self, prompts=None, sampling_params=None, *args, prompt_token_ids=None, **kw):
        if prompt_token_ids is not None:
            if prompts is not None:
                raise TypeError("pass either prompts or prompt_token_ids, not both")
            prompts = [{"prompt_token_ids": list(ids)} for ids in prompt_token_ids]
        return orig(self, prompts, sampling_params, *args, **kw)

    generate._rlupdate_shim = True
    generate.__doc__ = orig.__doc__
    LLM.generate = generate


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)

        loader.exec_module = exec_module
        return spec


if _TARGET in sys.modules:
    _patch(sys.modules[_TARGET])
else:
    sys.meta_path.insert(0, _Finder())
