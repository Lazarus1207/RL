"""An end-to-end smoke test of the whole pipeline, without a GPU.

This script exercises the complete path that the training run takes:

    data -> prompt -> rollout -> parse -> verify -> reward -> advantage
         -> group assembly -> (the update itself is skipped on CPU)

Everything except the model forward is deterministic and CPU-only, so this
is the test that catches "it works on my laptop but not on the server"
bugs: a broken import, a wrong group, a reward that is not finite, a mask
that leaks the prompt into the loss.

Usage::

    python -m scripts.smoke_pipeline --data data/dataset
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List

from nl2mp.data import read_records
from nl2mp.prompts import build_prompt_from_record
from nl2mp.reward import RewardAdapter
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


def _check(condition: bool, message: str, failures: List[str]) -> bool:
    """Record a failure and return the condition."""
    if not condition:
        failures.append(message)
    return condition


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end pipeline smoke test.")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="train", help="the split to use")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quota", type=int, default=2, help="problems per task")
    args = parser.parse_args(argv)

    path = os.path.join(args.data, f"{args.split}.jsonl")
    if not os.path.exists(path):
        print(f"The dataset {path} does not exist. Run scripts/build_data.py first.")
        return 1
    records = read_records(path)
    print(f"Loaded {len(records)} records from {path}")

    failures: List[str] = []

    # --- 1. the trusted side -------------------------------------------
    from nl2mp.training.loop import (
        build_problem_contexts,
        diagnose_groups,
        groups_to_batches,
        policy_revision,
        run_rollout_batch,
    )
    from nl2mp.training.grpo import GrpoConfig
    from nl2mp.training.scheduler import DEFAULT_TASK_QUOTAS

    quotas = dict(DEFAULT_TASK_QUOTAS)
    quotas = {task: args.quota for task in quotas}

    config = GrpoConfig(
        output_dir="runs/smoke",
        num_generations=args.num_generations,
        task_quotas=quotas,
        seed=args.seed,
    )

    runtime = VerificationRuntime()
    adapter = RewardAdapter()

    problems = build_problem_contexts(records)
    prompts = [build_prompt_from_record(r.to_dict()) for r in records]
    _check(len(problems) == len(records), "the context count differs", failures)
    _check(len(prompts) == len(records), "the prompt count differs", failures)

    # --- 2. the prompt must not leak the reference ----------------------
    for record, prompt in list(zip(records, prompts))[:20]:
        reference_text = json.dumps(record.reference, ensure_ascii=False)
        _check(
            record.problem_id not in prompt.user,
            f"the prompt of {record.problem_id} leaks the problem id",
            failures,
        )
        _check(
            record.template_id not in prompt.user,
            f"the prompt of {record.problem_id} leaks the template id",
            failures,
        )
        # A distinctive number of the reference must not appear verbatim.
        for symbol in record.reference.get("symbols", [])[:3]:
            symbol_id = symbol.get("id", "")
            if len(symbol_id) > 2:
                _check(
                    f'"{symbol_id}"' not in prompt.user
                    or symbol_id in record.text,
                    f"the prompt of {record.problem_id} leaks the symbol "
                    f"{symbol_id!r}",
                    failures,
                )
        _check(
            reference_text not in prompt.user,
            f"the prompt of {record.problem_id} contains the reference",
            failures,
        )

    # --- 3. the rollout -> verify -> reward path -------------------------
    from nl2mp.rollout import EchoGenerator, RolloutConfig

    lookup = {r.problem_id: r.reference for r in records}
    generator = EchoGenerator(lookup)
    rollout_config = RolloutConfig(
        num_samples=args.num_generations,
        temperature=0.8,
        top_p=1.0,
        max_new_tokens=256,
        seed=args.seed,
    )

    result = run_rollout_batch(
        generator,
        records,
        problems,
        prompts,
        config,
        runtime,
        adapter,
        rollout_config,
        rng=random.Random(args.seed),
        quotas=quotas,
        behavior_revision=policy_revision(1),
    )

    print(
        f"Rollout: {len(result.accepted_groups)} accepted, "
        f"{len(result.quarantined)} quarantined, "
        f"{result.generated_tokens} tokens"
    )

    _check(
        len(result.accepted_groups) > 0,
        "no group was accepted; the rollout produced nothing usable",
        failures,
    )
    _check(
        not result.skipped,
        f"the quota could not be restored: {result.skip_reason}",
        failures,
    )

    # --- 4. the group integrity ------------------------------------------
    for group in result.accepted_groups:
        _check(
            group.size == args.num_generations,
            f"the group of {group.problem_id} has {group.size} candidates",
            failures,
        )
        _check(
            len({r.problem_id for r in group.reports}) == 1,
            f"the group of {group.problem_id} mixes several problems",
            failures,
        )
        _check(
            group.behavior_revision == policy_revision(1),
            f"the group of {group.problem_id} has a foreign revision",
            failures,
        )

    # --- 5. the rewards ---------------------------------------------------
    for group in result.accepted_groups:
        for reward in group.rewards:
            _check(
                reward.reward == reward.reward,  # not NaN
                f"the reward of {reward.candidate_id} is NaN",
                failures,
            )
            _check(
                reward.reward != float("inf") and reward.reward != float("-inf"),
                f"the reward of {reward.candidate_id} is infinite",
                failures,
            )
            _check(
                0.0 <= reward.reward <= 1.0,
                f"the reward of {reward.candidate_id} is out of range: "
                f"{reward.reward}",
                failures,
            )
            _check(
                reward.trainable,
                f"the reward of {reward.candidate_id} is not trainable",
                failures,
            )

    # --- 6. the advantages and the batches --------------------------------
    batches = groups_to_batches(result.accepted_groups, config)
    _check(
        len(batches) == len(result.accepted_groups),
        "the batch count differs from the group count",
        failures,
    )
    for batch in batches:
        _check(
            len(batch.advantages) == args.num_generations,
            f"the batch of {batch.prompt_id} has a wrong advantage count",
            failures,
        )
        _check(
            len(batch.prompt_texts) == args.num_generations,
            f"the batch of {batch.prompt_id} has no prompt for every candidate",
            failures,
        )
        _check(
            abs(sum(a for a, m in zip(batch.advantages, batch.masked) if not m))
            < 1e-9,
            f"the advantages of {batch.prompt_id} are not centred",
            failures,
        )

    # --- 7. the diagnostics ------------------------------------------------
    stats = diagnose_groups(result.accepted_groups)
    print(f"Group statistics: {stats}")
    _check(
        stats["all_pass_groups"] + stats["all_fail_groups"] + stats["mixed_groups"]
        == len(result.accepted_groups),
        "the group statistics do not add up",
        failures,
    )

    # --- 8. the token backend (without a model) ---------------------------
    try:
        import torch  # noqa: F401

        from nl2mp.training.grpo_tokens import IGNORE_INDEX, TokenOps

        class _FakeTokenizer:
            """A whitespace tokenizer, enough to exercise the masking."""

            pad_token_id = 0
            eos_token_id = 0

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(range(len(text.split())))}

        token_ops = TokenOps(_FakeTokenizer(), max_prompt_tokens=64, max_completion_tokens=64)
        encoded = token_ops.encode_group(batches[0])
        _check(
            len(encoded) == args.num_generations,
            "the token backend did not encode every candidate",
            failures,
        )
        for seq in encoded:
            prompt_len = seq["prompt_len"]
            total = len(seq["input_ids"])
            _check(
                seq["completion_mask"][:prompt_len] == [0] * prompt_len,
                "the prompt tokens are not masked out",
                failures,
            )
            _check(
                sum(seq["completion_mask"]) == total - prompt_len,
                "the completion mask does not cover the completion",
                failures,
            )
            _check(
                all(label == IGNORE_INDEX for label in seq["labels"][:prompt_len]),
                "the prompt labels are not masked out",
                failures,
            )
        print("Token backend: the prompt and the padding stay out of the loss.")
    except ImportError:
        print("Token backend: torch is not installed, the check was skipped.")

    # --- 9. the verdict separation ----------------------------------------
    print(f"Verifier statistics: {runtime.stats}")
    _check(
        runtime.stats["error"] == 0,
        "the verifier produced an infrastructure error",
        failures,
    )

    # --- the verdict ------------------------------------------------------
    print()
    if failures:
        print(f"FAILED with {len(failures)} problems:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("The pipeline is intact: rollout -> verify -> reward -> advantage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
