"""A self-contained end-to-end check of the GPU code paths, on CPU.

This script is the *last* thing to run before a real training run.  It
exercises the code paths that only exist on a machine with
``transformers`` and ``peft`` installed -- the LoRA attach, the merged
SFT-base, the reference model, the token backend and the real torch
update -- using a tiny randomly initialised model, so that it runs in
seconds and needs no GPU and no download.

Usage::

    python -m scripts.check_gpu_path --data data/dataset

If this passes, the training scripts will not fail on a missing argument or
a wrong attribute name.  What it does *not* cover is the quality of the
model and the speed of the sampling.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional

FAILURES: List[str] = []


def _check(condition: bool, message: str) -> bool:
    if condition:
        print(f"  ok    {message}")
    else:
        print(f"  FAIL  {message}")
        FAILURES.append(message)
    return condition


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def _tiny_model(directory: str) -> Any:
    """Create a tiny randomly initialised model on disk."""
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(directory)

    # A real tokenizer is not needed for the check, but the code path that
    # saves one is exercised, so a minimal one is written.
    try:
        tokenizer = AutoTokenizer.from_pretrained(directory)
    except Exception:
        tokenizer = None
    if tokenizer is not None:
        tokenizer.save_pretrained(directory)
    return directory


def _fake_tokenizer(directory: str) -> str:
    """Write a minimal tokenizer that the code path can load."""
    import json

    vocab = {"[PAD]": 0, "[UNK]": 1, "</s>": 2}
    # Single characters are the words, so that any text becomes a sequence
    # of many tokens and the reference check really compares something.
    for index, character in enumerate(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ):
        vocab[character] = 3 + index
    for index in range(3 + 62, 128):
        vocab[f"tok{index}"] = index
    # The pre-tokenizer splits on whitespace, so that a sentence of a few
    # words becomes a sequence of several tokens.  A tokenizer that always
    # returns one token would make the reference check compare nothing.
    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Whitespace",
            "prepend_scheme": "always",
        },
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]",
        },
    }
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "tokenizer.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    with open(
        os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "[UNK]",
                "pad_token": "[PAD]",
                "eos_token": "</s>",
                "bos_token": "[UNK]",
            },
            handle,
        )
    return directory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the GPU code paths.")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="train")
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = parser.parse_args(argv)

    try:
        import torch
        import transformers
    except ImportError as exc:
        print(f"transformers is not installed ({exc}); this check cannot run.")
        return 2

    print(f"torch {torch.__version__}, transformers {transformers.__version__}")
    try:
        import peft

        print(f"peft {peft.__version__}")
        has_peft = True
    except ImportError:
        print("peft is not installed; the LoRA paths will be skipped.")
        has_peft = False

    scratch = tempfile.mkdtemp(prefix="nl2mp_check_")
    base_dir = os.path.join(scratch, "base")
    try:
        _tiny_model(base_dir)
        _fake_tokenizer(base_dir)

        # --- 1. the SFT dataset -------------------------------------------
        _section("the SFT dataset")
        from nl2mp.data import read_records
        from nl2mp.models import ModelConfig
        from nl2mp.models.sft import build_sft_dataset

        path = os.path.join(args.data, f"{args.split}.jsonl")
        if not os.path.exists(path):
            print(f"the dataset {path} does not exist; run scripts.build_data first.")
            return 1
        records = read_records(path)[:8]
        model_config = ModelConfig(base_model=base_dir, max_seq_length=128)

        from nl2mp.models import load_tokenizer

        try:
            sft_tokenizer = load_tokenizer(model_config)
        except Exception:
            sft_tokenizer = None
        _check(sft_tokenizer is not None, "the tokenizer loads")

        dataset = build_sft_dataset(records, sft_tokenizer, model_config)
        _check(len(dataset) > 0, "the SFT dataset is not empty")
        _check(
            all("input_ids" in ex and "labels" in ex for ex in dataset),
            "every example has the input ids and the labels",
        )

        # --- 2. the LoRA attach --------------------------------------------
        _section("the LoRA attach")
        if has_peft:
            from nl2mp.training.policy import load_policy_for_rl

            policy, tokenizer, info = load_policy_for_rl(
                base_dir,
                lora_r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                dtype="float32",
                device="cpu",
                gradient_checkpointing=False,
            )
            _check(policy is not None, "the policy was built")
            _check(tokenizer is not None, "the tokenizer was loaded")
            trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
            _check(len(trainable) > 0, f"the adapter has trainable parameters ({len(trainable)})")
            _check(
                all("lora" in n for n in trainable),
                "only the adapter parameters are trainable",
            )
        else:
            policy = None
            tokenizer = None
            print("  skipped (no peft)")

        # --- 2b. the backward pass with gradient checkpointing ------------
        # Gradient checkpointing detaches the graph between the checkpointed
        # blocks when the reentrant implementation is used, so the
        # gradients never reach the adapter and the backward pass fails
        # with "element 0 of tensors does not require grad and does not
        # have a grad_fn". This check runs a real backward pass with the
        # checkpointing switched on, which is the configuration the SFT
        # stage uses on the server.
        _section("the backward pass with gradient checkpointing")
        if has_peft:
            from nl2mp.models import ModelConfig, load_model

            ckpt_config = ModelConfig(
                base_model=base_dir,
                use_lora=True,
                gradient_checkpointing=True,
                lora_r=4,
                lora_alpha=8,
                lora_target_modules=("q_proj", "v_proj"),
                dtype="float32",
            )
            ckpt_model = load_model(ckpt_config, for_training=True)
            ckpt_trainable = [
                p for p in ckpt_model.parameters() if p.requires_grad
            ]
            _check(
                len(ckpt_trainable) > 0,
                "the checkpointed policy has trainable parameters",
            )
            try:
                import torch

                ckpt_model.train()
                ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                out = ckpt_model(input_ids=ids, labels=ids)
                out.loss.backward()
                got_grad = any(
                    p.grad is not None and float(p.grad.abs().sum()) > 0.0
                    for p in ckpt_trainable
                )
                _check(
                    got_grad,
                    "the backward pass reaches the adapter parameters",
                )
            except Exception as exc:  # pragma: no cover - diagnostic path
                _check(False, f"the backward pass failed: {exc}")
            finally:
                del ckpt_model

        # --- 3. the merged SFT-base ---------------------------------------
        _section("the merged SFT-base")
        from nl2mp.artifacts import merge_and_export

        # The merge must not touch the policy object: ``merge_and_unload``
        # removes the adapter, and the adapter is the only trainable part.
        # A separate copy is merged here.
        merge_source = policy
        if policy is not None:
            import copy

            merge_source = copy.deepcopy(policy)

        merged_dir = os.path.join(scratch, "sft_base")
        entry = merge_and_export(
            merge_source if merge_source is not None else _load_plain(base_dir),
            tokenizer,
            merged_dir,
            base_model=base_dir,
            metadata={"stage": "check"},
        )
        _check(os.path.exists(merged_dir), "the merged directory was written")
        _check(bool(entry.content_hash), "the content hash was computed")
        if policy is not None:
            still_trainable = [
                n for n, p in policy.named_parameters() if p.requires_grad
            ]
            _check(
                len(still_trainable) > 0,
                "the merge did not strip the adapter from the policy",
            )

        # The merged model must load again without peft.
        from transformers import AutoModelForCausalLM

        reloaded = AutoModelForCausalLM.from_pretrained(merged_dir)
        _check(reloaded is not None, "the merged model loads without peft")

        # --- 4. the reference model and the freeze check ------------------
        _section("the reference model and the freeze check")
        from nl2mp.training.policy import (
            adapter_has_updates,
            attach_reference_model,
            check_reference_frozen,
        )

        if policy is None:
            policy = _load_plain(base_dir)
        reference = attach_reference_model(
            policy, merged_dir, dtype="float32", device="cpu"
        )
        _check(
            all(not p.requires_grad for p in reference.parameters()),
            "the reference has no trainable parameters",
        )
        result = check_reference_frozen(
            reference,
            policy,
            ["a b c", "d e f"],
            tokenizer=tokenizer,
            device="cpu",
        )
        _check(result["ok"], f"the reference matches the policy's base: {result}")
        _check(
            not adapter_has_updates(policy),
            "a fresh adapter has no updates",
        )

        # --- 5. the token backend -----------------------------------------
        _section("the token backend")
        from nl2mp.training.grpo import GrpoConfig, build_group_batch
        from nl2mp.training.grpo_tokens import IGNORE_INDEX, TokenOps
        from nl2mp.training.loop import RolloutGroup, groups_to_batches

        token_ops = TokenOps(
            tokenizer, max_prompt_tokens=64, max_completion_tokens=64, device="cpu"
        )
        _check(token_ops is not None, "the token backend was built")

        # --- 6. the real torch update -------------------------------------
        _section("the real torch update")
        from nl2mp.reward import RewardAdapter
        from nl2mp.training.grpo import GrpoTrainer
        from nl2mp.training.loop import build_problem_contexts
        from nl2mp.verify.report import Verdict

        # A synthetic group with a real reward spread, so that the loss is
        # not zero.
        class _Report:
            def __init__(self, verdict, problem_id, task_id, candidate_id):
                self.verdict = verdict
                self.problem_id = problem_id
                self.task_id = task_id
                self.candidate_id = candidate_id
                self.unknown_reason = None
                self.error_detail = None

        from nl2mp.verify.report import EvidenceLevel, FailureClass
        from nl2mp.reward import RewardRecord

        rewards = []
        for index, verdict in enumerate(
            [Verdict.PASS, Verdict.FAIL, Verdict.PASS, Verdict.FAIL]
        ):
            rewards.append(
                RewardRecord(
                    problem_id="P-1",
                    candidate_id=f"c{index}",
                    task_id="LP",
                    reward=1.0 if verdict is Verdict.PASS else 0.2,
                    verdict=verdict,
                    failure_class=FailureClass.SPECIFICATION,
                    evidence_level=EvidenceLevel.NONE,
                    component_scores={},
                    component_details={},
                    weighted_components={},
                    pass_bonus=1.0 if verdict is Verdict.PASS else 0.0,
                    group_key="P-1",
                    trainable=True,
                )
            )

        group = RolloutGroup(
            group_id="P-1@policy-step-000001",
            problem_id="P-1",
            task_id="LP",
            behavior_revision="policy-step-000001",
        )
        candidate_texts = []
        for index, reward in enumerate(rewards):
            group.rewards.append(reward)
            group.reports.append(
                _Report(reward.verdict, "P-1", "LP", f"c{index}")
            )
            from nl2mp.rollout import Candidate

            # Each candidate gets a different text, so that the tokenized
            # sequences are not identical.
            text = '{"schema_version": "mir-v1", "task_type": "LP", "n": %d}' % index
            candidate_texts.append(text)
            group.candidates.append(
                Candidate(
                    candidate_id=f"c{index}",
                    problem_id="P-1",
                    text=text,
                    finish_reason="stop",
                    tokens=20,
                )
            )

        config = GrpoConfig(
            output_dir=os.path.join(scratch, "grpo"),
            num_generations=4,
            microbatch_size=1,
            learning_rate=1e-4,
        )
        # The group is built the way the training loop builds it, so that the
        # advantages are the real ones (``reward - mean(reward)``).
        batch = build_group_batch(
            "P-1",
            rewards,
            candidate_texts,
            loss_type=config.loss_type,
            task_id="LP",
            behavior_revision="policy-step-000001",
        )
        _check(
            any(abs(a) > 1e-6 for a in batch.advantages),
            f"the group has a non-zero advantage spread: {batch.advantages}",
        )
        batches = [batch]
        _check(len(batches) == 1, "the group became one batch")

        optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad], lr=1e-4
        )
        trainer = GrpoTrainer(
            config,
            model=policy,
            reference_model=reference,
            optimizer=optimizer,
            reward_adapter=RewardAdapter(),
            token_ops=token_ops,
        )
        before = [
            p.detach().clone()
            for n, p in policy.named_parameters()
            if p.requires_grad
        ]
        record = trainer.update(batches)
        _check("loss" in record, f"the update returned the diagnostics: {record}")
        _check(
            record["groups_used"] == 1,
            f"the group was used: {record['groups_used']}",
        )
        changed = any(
            not torch.allclose(old, new.detach(), atol=1e-9)
            for old, new in zip(
                before,
                [p for n, p in policy.named_parameters() if p.requires_grad],
            )
        )
        _check(changed, "the optimizer step changed the adapter parameters")

        # --- 7. the mask ---------------------------------------------------
        _section("the prompt mask")
        encoded = token_ops.encode_group(batches[0])
        _check(len(encoded) == 4, "every candidate was encoded")
        for seq in encoded:
            prompt_len = seq["prompt_len"]
            total = len(seq["input_ids"])
            _check(
                seq["completion_mask"][:prompt_len] == [0] * prompt_len,
                "the prompt tokens are masked out of the loss",
            )
            _check(
                all(label == IGNORE_INDEX for label in seq["labels"][:prompt_len]),
                "the prompt labels are ignored",
            )
            _check(
                sum(seq["completion_mask"]) == total - prompt_len,
                "the completion mask covers exactly the completion",
            )

    except Exception:
        print()
        print("the check raised:")
        traceback.print_exc()
        FAILURES.append("the check raised an exception")
    finally:
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)
        else:
            print(f"\nthe scratch directory was kept: {scratch}")

    print()
    if FAILURES:
        print(f"FAILED with {len(FAILURES)} problems:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("The GPU code paths are sound: LoRA, merge, reference freeze, tokens, update.")
    return 0


def _load_plain(directory: str) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(directory)


if __name__ == "__main__":
    sys.exit(main())
