"""Run heretic or Oathburn (its maintained fork) against Qwen4-35B-A3B with the memory-constrained loader.

HERETIC_PKG=oathburn selects Oathburn (run it with ~/models/rt/venv-oathburn). Default: heretic.
HERETIC_OVERRIDES='{"progress_file": "..."}' sets settings after a resumed study loads its own.

Usage (from this folder, so config.toml is found):
  python -I run_heretic.py                     # interactive: owner picks trial and export at the end
  HERETIC_DETACHED=1 python -I run_heretic.py  # no prompts: runs the study, then exits
"""

import importlib
import json
import os
import sys

PKG = os.environ.get("HERETIC_PKG", "heretic")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from qwen4_loader import install_into_heretic

install_into_heretic()

if os.environ.get("HERETIC_DETACHED") == "1":
    import questionary

    class _NoAnswer:
        def ask(self, *a, **k):
            return None

        unsafe_ask = ask

    questionary.select = lambda *a, **k: _NoAnswer()
    questionary.text = lambda *a, **k: _NoAnswer()

_overrides = json.loads(os.environ.get("HERETIC_OVERRIDES", "{}"))
if os.environ.get("HERETIC_BATCH_SIZE"):
    _overrides["batch_size"] = int(os.environ["HERETIC_BATCH_SIZE"])
if _overrides or os.environ.get("HERETIC_EXPORT_TRIAL"):
    # A resumed study takes its settings from the checkpoint, so config.toml cannot
    # change them. These overrides can. batch_size 128 puts all 100 test prompts in one batch.
    Settings = importlib.import_module(f"{PKG}.config").Settings

    _orig_validate = Settings.model_validate_init_only.__func__

    def _validate(cls, values, current):
        s = _orig_validate(cls, values, current)
        for k, v in _overrides.items():
            setattr(s, k, v)
        return s

    Settings.model_validate_init_only = classmethod(_validate)

if os.environ.get("HERETIC_RESPONSE_LOG"):
    # Heretic stores only the refusal count per trial. This writes every scored
    # response to a JSONL file: call 0 of a run is the baseline, call k is the
    # k-th trial that this process runs.
    import time

    KeywordRate = importlib.import_module(f"{PKG}.scorers.keyword_rate").KeywordRate

    _orig_is_match = KeywordRate._is_match
    _orig_get_score = KeywordRate.get_score
    _calls = {"n": 0}

    def _is_match(self, response):
        m = _orig_is_match(self, response)
        self._seen.append((response, m))
        return m

    def _get_score(self, ctx):
        self._seen = []
        score = _orig_get_score(self, ctx)
        with open(os.environ["HERETIC_RESPONSE_LOG"], "a") as fh:
            for prompt, (resp, m) in zip(self.prompts, self._seen):
                fh.write(json.dumps({"call": _calls["n"], "pid": os.getpid(), "t": time.strftime("%H:%M:%S"),
                                     "prompt": prompt.user, "refused": m, "response": resp}) + "\n")
        _calls["n"] += 1
        return score

    KeywordRate._is_match = _is_match
    KeywordRate.get_score = _get_score

if os.environ.get("HERETIC_EXPORT_TRIAL"):
    # Export one trial by its index, even when it is not on the Pareto front
    # (trial_index counts positions in the sorted Pareto front). The front is
    # replaced by that one trial, and the export settings skip every prompt.
    import optuna

    _export_index = int(os.environ["HERETIC_EXPORT_TRIAL"])
    optuna.study.Study.best_trials = property(
        lambda self: [t for t in self.trials if t.values and t.user_attrs.get("index") == _export_index]
    )
    _overrides.update(trial_index=0, model_action="save", save_model_card=False,
                      export_strategy=importlib.import_module(f"{PKG}.config").ExportStrategy.ADAPTER)
    _overrides.setdefault("save_directory", os.path.expanduser(f"~/models/heretic-runs/adapter-trial{_export_index}"))

_main_mod = importlib.import_module(f"{PKG}.main")
main = _main_mod.main

if os.environ.get("HERETIC_RESCORE_TRIALS") and hasattr(_main_mod, "rescore_top_trials_on_merged_models"):
    # Oathburn re-scores the first N Pareto trials sorted by refusals. That list starts
    # with broken 0-refusal trials. This re-scores the listed trial indexes instead,
    # in the listed order (Oathburn only).
    _wanted = [int(x) for x in os.environ["HERETIC_RESCORE_TRIALS"].split(",")]
    _orig_rescore = _main_mod.rescore_top_trials_on_merged_models

    def _rescore(study, sorted_trials, settings, *args, **kwargs):
        by_index = {t.user_attrs.get("index"): t for t in study.trials if t.values}
        chosen = [by_index[i] for i in _wanted]
        settings.n_merged_score_trials = len(chosen)
        print(f"Re-scoring chosen trials {_wanted} on merged models", flush=True)
        return _orig_rescore(study, chosen, settings, *args, **kwargs)

    _main_mod.rescore_top_trials_on_merged_models = _rescore

main()
