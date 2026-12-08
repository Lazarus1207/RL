"""GRPO training with the verifiable reward (M13, section 14.3).

This is the second training stage.  The policy samples several candidates
per problem, the verifier scores them, and the group-normalized advantage
drives the update.

The script is the *driver*; the algorithm lives in ``nl2mp.training`` so
that it can be unit-tested on CPU.

Usage (on the H100 box)::

    python -m scripts.train_grpo \
        --data data/dataset \
        --model runs/sft_base \
        --output runs/grpo \
        --max-steps 600

The checkpoint relationship is the one of section 3.3: ``--model`` must be
the **merged SFT-base**, the RL adapter is attached on top of it, and the KL
reference is the frozen SFT-base.  The script checks the reference forward
twice: once before the first update (so that a zero adapter cannot hide a
misconfiguration) and once after the adapter has non-zero updates.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

from nl2mp.artifacts import ArtifactRegistry
from nl2mp.data import read_records
from nl2mp.prompts import build_prompt_from_record
from nl2mp.reward import RewardAdapter
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


def _parse_quotas(spec: str) -> Dict[str, int]:
    """Parse ``"LP=2,ODE=2,PDE=2"`` into a quota mapping."""
    quotas: Dict[str, int] = {}
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"invalid quota {chunk!r}; expected TASK=COUNT")
        task, count = chunk.split("=", 1)
        quotas[task.strip().upper()] = int(count)
    if not quotas:
        raise ValueError("no task quotas were given")
    return quotas


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GRPO training.")
    parser.add_argument("--data", default="data/dataset")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--model",
        required=True,
        help="the merged SFT-base checkpoint to start from (section 3.3)",
    )
    parser.add_argument("--output", default="runs/grpo")
    parser.add_argument("--num-generations", type=int, default=4, help="the group size G")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=6, help="problems per update")
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--loss-type",
        default="dr_grpo",
        choices=("dr_grpo", "grpo"),
        help="dr_grpo is the main implementation; grpo is the ablation",
    )
    parser.add_argument(
        "--quotas",
        default="LP=2,ODE=2,PDE=2",
        help="the per-task problem quota of one logical update",
    )
    parser.add_argument("--max-refill-groups", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--resume-adapter-from", default="")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--generator",
        default="hf",
        choices=("hf", "vllm", "echo"),
        help=(
            "the sampler; 'echo' returns the reference specification and is "
            "only useful for a dry run of the loop"
        ),
    )
    parser.add_argument(
        "--registry", default="artifacts/registry.jsonl", help="registry path"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run the rollout and the verification but skip the update",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help=(
            "the device the policy runs on; the training path is single-GPU, "
            "so this pins which of the visible GPUs is used"
        ),
    )
    parser.add_argument(
        "--vllm-tensor-parallel",
        type=int,
        default=1,
        help=(
            "how many GPUs the vLLM engine uses for the sampling; the "
            "training itself stays on one GPU"
        ),
    )
    parser.add_argument(
        "--vllm-gpu-memory",
        type=float,
        default=0.0,
        help=(
            "the fraction of the GPU memory the vLLM engine may use; 0 lets "
            "vLLM choose (it defaults to 0.9)"
        ),
    )
    parser.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=0,
        help="the maximum context length of the vLLM engine; 0 lets it choose",
    )
    args = parser.parse_args(argv)

    path = os.path.join(args.data, f"{args.split}.jsonl")
    if not os.path.exists(path):
        print(f"The dataset {path} does not exist. Run scripts/build_data.py first.")
        return 1
    records = read_records(path)
    print(f"Loaded {len(records)} records from {path}")

    # --- the trusted side ------------------------------------------------
    from nl2mp.verify.runtime import VerifierConfig

    runtime = VerificationRuntime(
        VerifierConfig(
            cache_dir=os.path.join(args.output, "cache"),
            cache_enabled=True,
        )
    )
    adapter = RewardAdapter()

    from nl2mp.training.loop import (
        build_problem_contexts,
        diagnose_groups,
        groups_to_batches,
        policy_revision,
        run_rollout_batch,
    )
    from nl2mp.training.grpo import GrpoConfig

    quotas = _parse_quotas(args.quotas)
    config = GrpoConfig(
        output_dir=args.output,
        num_generations=args.num_generations,
        batch_size=args.batch_size,
        grad_accumulation=args.grad_accum,
        microbatch_size=args.microbatch,
        learning_rate=args.lr,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        max_steps=args.max_steps,
        loss_type=args.loss_type,
        scale_rewards="none",
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        save_every=args.save_every,
        task_quotas=quotas,
        max_refill_groups=args.max_refill_groups,
    )

    problems = build_problem_contexts(records)
    prompts = [build_prompt_from_record(r.to_dict()) for r in records]

    # --- the policy ------------------------------------------------------
    from nl2mp.rollout import EchoGenerator, HuggingFaceGenerator, RolloutConfig, VLLMGenerator

    if args.generator == "vllm":
        engine_kwargs: Dict[str, Any] = {
            "tensor_parallel_size": max(1, int(args.vllm_tensor_parallel)),
        }
        if args.vllm_gpu_memory > 0:
            engine_kwargs["gpu_memory_utilization"] = float(args.vllm_gpu_memory)
        if args.vllm_max_model_len > 0:
            engine_kwargs["max_model_len"] = int(args.vllm_max_model_len)
        generator = VLLMGenerator(
            args.model,
            base_model=args.model,
            **engine_kwargs,
        )
    elif args.generator == "echo":
        # The deterministic generator: it returns the reference, so the
        # rollout -> verify -> reward path can be exercised without a GPU.
        generator = EchoGenerator({r.problem_id: r.reference for r in records})
    else:
        # The policy model and the tokenizer are loaded further down, because
        # the trainer needs them.  The generator is handed the same objects
        # once they are available, so it does not load a third copy of the
        # weights and it samples on the same device as the policy.
        generator = HuggingFaceGenerator(args.model, device=args.device)

    rollout_config = RolloutConfig(
        num_samples=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        stop_strings=(),
    )

    trainer = None
    token_ops = None
    model = None
    reference = None
    optimizer = None

    if not args.dry_run:
        try:
            import torch
            from nl2mp.training.grpo_tokens import TokenOps
            from nl2mp.training.policy import (
                attach_reference_model,
                check_reference_frozen,
                load_policy_for_rl,
            )

            device = args.device
            if device.startswith("cuda") and not torch.cuda.is_available():
                print("CUDA is not available; falling back to the CPU.")
                device = "cpu"
            model, tokenizer, policy_info = load_policy_for_rl(
                args.model,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                resume_adapter_from=args.resume_adapter_from,
                device=device,
            )
            # The HF generator samples with the very same weights and the
            # very same tokenizer as the policy.  Sharing them removes one
            # extra copy of the model from the GPU and, more importantly,
            # guarantees that the behaviour policy and the rollout agree.
            if isinstance(generator, HuggingFaceGenerator):
                generator.model = model
                generator.tokenizer = tokenizer
                generator.model_config = None
                generator.base_model = ""
            reference = attach_reference_model(
                model, args.model, device=device
            )
            token_ops = TokenOps(
                tokenizer,
                max_prompt_tokens=config.max_prompt_tokens,
                max_completion_tokens=config.max_new_tokens,
                device=device,
            )
            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable, lr=config.learning_rate, weight_decay=config.weight_decay
            )

            from nl2mp.training.grpo import GrpoTrainer

            trainer = GrpoTrainer(
                config,
                model=model,
                reference_model=reference,
                optimizer=optimizer,
                reward_adapter=adapter,
                token_ops=token_ops,
            )

            # The reference check runs *before* the first update as well, so
            # that a zero adapter cannot hide a configuration error.
            probe = [p.as_plain() for p in prompts[:4]]
            check = check_reference_frozen(
                reference, model, probe, tokenizer=tokenizer, device=device
            )
            print(f"Reference check (before training): {check}")
            if not check["ok"]:
                print("The reference forward does not match the SFT-base. Aborting.")
                return 2
        except ImportError as exc:
            print(f"The training stack is not available: {exc}")
            print("Use --dry-run to exercise the rollout and the verification only.")
            return 2

    # --- the main loop ---------------------------------------------------
    rng = random.Random(config.seed)
    used_problem_ids: set = set()
    step_records: List[Dict[str, Any]] = []
    started = time.perf_counter()
    total_tokens = 0

    for step in range(1, config.max_steps + 1):
        step_started = time.perf_counter()
        revision = policy_revision(step)

        result = run_rollout_batch(
            generator,
            records,
            problems,
            prompts,
            config,
            runtime,
            adapter,
            rollout_config,
            rng=rng,
            quotas=quotas,
            max_refill_groups=config.max_refill_groups,
            behavior_revision=revision,
            used_problem_ids=used_problem_ids,
        )
        used_problem_ids.update(g.problem_id for g in result.accepted_groups)
        total_tokens += result.generated_tokens

        diagnostics: Dict[str, Any] = {
            "step": step,
            "behavior_revision": revision,
            "accepted_groups": len(result.accepted_groups),
            "quarantined_groups": len(result.quarantined),
            "refilled_groups": result.refilled_groups,
            "generated_tokens": result.generated_tokens,
            "verification_ms": round(result.verification_ms, 2),
            "per_task": {
                "problems": result.per_task_problems,
                "tokens": result.per_task_tokens,
                "groups": result.per_task_groups,
                "quarantined": result.per_task_quarantined,
            },
            "truncated_candidates": result.truncated_candidates,
            "skipped": result.skipped,
            "skip_reason": result.skip_reason,
        }
        diagnostics.update(diagnose_groups(result.accepted_groups))

        # The mean reward of the accepted groups; it is reported even when
        # no trainer is attached, so that a dry run still says something
        # about the reward signal.
        all_rewards = [
            reward.reward
            for group in result.accepted_groups
            for reward in group.rewards
        ]
        diagnostics["mean_reward"] = (
            sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
        )
        diagnostics["reward_std"] = _std(all_rewards)

        if result.skipped:
            # The quota could not be restored: the whole logical update is
            # skipped, and the reason is logged (section 9.5).
            diagnostics["loss"] = 0.0
            step_records.append(diagnostics)
            print(
                f"[step {step}] NO_UPDATE: {result.skip_reason} "
                f"(quarantined {len(result.quarantined)} groups)"
            )
            continue

        batches = groups_to_batches(result.accepted_groups, config)

        if trainer is not None:
            record = trainer.update(batches)
            diagnostics["loss"] = record["loss"]
            diagnostics["mean_advantage"] = record["mean_advantage"]
            diagnostics["clip_fraction"] = record["clip_fraction"]
            diagnostics["groups_used"] = record["groups_used"]
            diagnostics["groups_skipped"] = record["groups_skipped"]
        else:
            diagnostics["loss"] = 0.0

        diagnostics["wall_time_seconds"] = round(time.perf_counter() - step_started, 2)
        step_records.append(diagnostics)

        if step % max(1, config.log_every) == 0:
            print(
                f"[step {step}] groups={diagnostics['accepted_groups']} "
                f"loss={diagnostics['loss']:.4f} "
                f"mean_reward={diagnostics.get('mean_reward', 0.0):.3f} "
                f"tokens={diagnostics['generated_tokens']} "
                f"time={diagnostics['wall_time_seconds']}s"
            )

        # --- the periodic reference check --------------------------------
        if trainer is not None and step == 1:
            from nl2mp.training.policy import adapter_has_updates

            if adapter_has_updates(model):
                probe = [p.as_plain() for p in prompts[:4]]
                check = check_reference_frozen(
                    reference, model, probe, tokenizer=tokenizer, device=device
                )
                print(f"Reference check (after the first update): {check}")
                if not check["ok"]:
                    print("The reference drifted. Aborting.")
                    return 3

        # --- saving --------------------------------------------------------
        if trainer is not None and step % max(1, config.save_every) == 0:
            _save_policy(model, tokenizer, args.output, step)

    # --- the final artefacts ---------------------------------------------
    os.makedirs(args.output, exist_ok=True)
    log_path = os.path.join(args.output, "train_log.json")
    with open(log_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": config.to_dict(),
                "quotas": quotas,
                "steps": len(step_records),
                "history": step_records,
                # The same list under the name the report builder reads, so
                # that the deliverable tables can be filled without a
                # hand-written conversion step.
                "step_records": step_records,
                "wall_time_seconds": round(time.perf_counter() - started, 2),
                "generated_tokens": total_tokens,
                "verifier_stats": runtime.stats,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Wrote the training log to {log_path}")

    if trainer is not None:
        _save_policy(model, tokenizer, args.output, "final")

    manifest = _build_manifest(args, config, quotas, records, total_tokens, started)
    manifest_path = os.path.join(args.output, "run_manifest.json")
    manifest.save(manifest_path)
    print(f"Wrote the run manifest to {manifest_path}")

    registry = ArtifactRegistry(args.registry)
    entry = registry.register(
        "report",
        log_path,
        artifact_id=f"grpo-{os.path.basename(os.path.abspath(args.output))}",
        metadata={
            "model": args.model,
            "split": args.split,
            "loss_type": config.loss_type,
            "quotas": quotas,
        },
        metrics={
            "steps": len(step_records),
            "generated_tokens": total_tokens,
            **runtime.stats,
        },
    )
    print(f"Registered {entry.artifact_id}")
    return 0


def _std(values: List[float]) -> float:
    """The standard deviation of a list of numbers."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return variance ** 0.5


def _save_policy(model: Any, tokenizer: Any, output_dir: str, tag: Any) -> str:
    """Save the RL adapter (not the merged weights)."""
    directory = os.path.join(output_dir, f"adapter-{tag}")
    os.makedirs(directory, exist_ok=True)
    model.save_pretrained(directory)
    if tokenizer is not None:
        tokenizer.save_pretrained(directory)
    return directory


def _build_manifest(
    args: Any,
    config: Any,
    quotas: Dict[str, int],
    records: List[Any],
    generated_tokens: int,
    started: float,
) -> Any:
    """Build the RunManifest of this run."""
    from nl2mp.training.manifest import RunManifest, hash_manifest_file

    versions = RunManifest.collect_library_versions()
    manifest = RunManifest(
        run_id=f"grpo-{os.path.basename(os.path.abspath(args.output))}",
        experiment_id="E3",
        base_model_id=args.model,
        sft_base_path=os.path.abspath(args.model),
        rl_adapter_path=os.path.join(os.path.abspath(args.output), "adapter-final"),
        train_manifest_hash=hash_manifest_file(
            os.path.join(args.data, f"{args.split}.jsonl")
        ),
        train_count=len(records),
        model_library_version=versions.get("transformers", ""),
        inference_backend_version=versions.get("vllm", ""),
        symbolic_library_version=versions.get("sympy", ""),
        numerical_backend_version=versions.get("scipy", ""),
        sampling_config={
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_new_tokens": config.max_new_tokens,
            "seed": config.seed,
        },
        logical_batch=config.batch_size,
        microbatch=config.microbatch_size,
        accumulation=config.grad_accumulation,
        num_generations=config.num_generations,
        length_limits={
            "max_new_tokens": config.max_new_tokens,
            "max_prompt_tokens": config.max_prompt_tokens,
        },
        loss_type=config.loss_type,
        reward_scaling=config.scale_rewards,
        beta=config.kl_beta,
        clip=config.clip_eps,
        optimizer="AdamW",
        learning_rate_schedule=config.lr_scheduler,
        learning_rate=config.learning_rate,
        task_quotas=dict(quotas),
        length_constant=config.length_constant,
        random_seeds={"train": config.seed, "data": config.seed},
        selected_checkpoint_rule=(
            "the development-set macro VMA, computed by scripts.evaluate"
        ),
        generated_tokens=generated_tokens,
        wall_time_seconds=time.perf_counter() - started,
        known_limitations=[
            "the numbers are engineering assumptions from the framework, not "
            "measured results",
        ],
    )
    return manifest


if __name__ == "__main__":
    sys.exit(main())
