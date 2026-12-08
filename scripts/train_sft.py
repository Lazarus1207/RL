"""Supervised fine-tuning on the reference solutions (M04).

This is the first training stage.  It teaches the model the output contract:
given a problem statement, emit a JSON model that the parser accepts.

The script is written to run on a single H100.  It does not require
``trl``; the training loop is plain PyTorch, which keeps the dependency
surface small and the behaviour transparent.

Usage (on the H100 box)::

    python -m scripts.train_sft --data data/dataset --output runs/sft
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from nl2mp.artifacts import ArtifactRegistry
from nl2mp.data import read_records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning.")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="train", help="split to train on")
    parser.add_argument("--output", default="runs/sft", help="output directory")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument(
        "--merge-output",
        default="",
        help=(
            "where the merged SFT-base is written; the GRPO stage starts "
            "from this directory and uses it as the frozen reference"
        ),
    )
    parser.add_argument(
        "--registry", default="artifacts/registry.jsonl", help="registry path"
    )
    parser.add_argument(
        "--device",
        default="",
        help="where the model is loaded; empty means the GPU when there is one",
    )
    args = parser.parse_args(argv)

    path = os.path.join(args.data, f"{args.split}.jsonl")
    if not os.path.exists(path):
        print(f"The dataset {path} does not exist. Run scripts/build_data.py first.")
        return 1
    records = read_records(path)
    print(f"Loaded {len(records)} records from {path}")

    from nl2mp.models import ModelConfig, load_model, load_tokenizer, save_model
    from nl2mp.models.sft import SftConfig, train_sft

    model_config = ModelConfig(
        base_model=args.base_model,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        use_lora=not args.no_lora,
        device=args.device,
    )
    sft_config = SftConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        seed=args.seed,
        max_seq_length=args.max_seq_length,
    )

    metrics = train_sft(records, sft_config, model_config)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    registry = ArtifactRegistry(args.registry)
    entry = registry.register(
        "model",
        args.output,
        artifact_id=f"sft-{os.path.basename(os.path.abspath(args.output))}",
        metadata={
            "base_model": args.base_model,
            "stage": "sft",
            "train_records": len(records),
            "split": args.split,
        },
        metrics=metrics,
    )
    print(f"Registered {entry.artifact_id} (hash {entry.content_hash[:16]}...)")

    # --- the merged SFT-base ---------------------------------------------
    # The GRPO stage starts from the *merged* SFT-base, and the frozen
    # reference model is that same merged checkpoint.  Without this step
    # the GRPO stage would have to attach the RL adapter to an adapter,
    # which the framework explicitly forbids (section 3.3).
    if args.merge_output:
        from nl2mp.artifacts import merge_and_export

        # The trained adapter lives in ``args.output``; it has to be loaded
        # and merged into the base weights.  Loading the plain base model
        # here would silently produce the *untrained* model, which is the
        # kind of bug that only shows up as a disappointing final score.
        merged_entry = _merge_sft_base(
            args.output,
            args.merge_output,
            args.base_model,
            registry,
            {
                "stage": "sft-base",
                "source": os.path.abspath(args.output),
                "train_records": len(records),
                "split": args.split,
            },
        )
        print(
            f"Merged the SFT-base into {args.merge_output} "
            f"(registered as {merged_entry.artifact_id})."
        )
        print(f"Use it for GRPO with: --model {args.merge_output}")
    return 0


def _merge_sft_base(
    adapter_dir: str,
    output_dir: str,
    base_model: str,
    registry: Any,
    metadata: Any,
) -> Any:
    """Merge the trained SFT adapter into the base weights.

    Two cases are handled:

    * the directory carries PEFT adapter files (``adapter_config.json``):
      the adapter is loaded on top of the base model and merged;
    * the directory already holds a full model: it is exported as it is.
    """
    import os as _os

    from nl2mp.artifacts import merge_and_export

    if _os.path.exists(_os.path.join(adapter_dir, "adapter_config.json")):
        from peft import PeftModel

        from transformers import AutoModelForCausalLM, AutoTokenizer

        from nl2mp.models import resolve_dtype

        # The dtype has to be requested explicitly.  ``from_pretrained``
        # defaults to float32, which doubles the size of the exported
        # checkpoint and makes every later stage twice as slow as it needs
        # to be.
        base = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=resolve_dtype("bfloat16")
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    else:
        from nl2mp.models import ModelConfig, load_model, load_tokenizer

        config = ModelConfig(base_model=base_model)
        model = load_model(config, for_training=False)
        tokenizer = load_tokenizer(config)

    return merge_and_export(
        model,
        tokenizer,
        output_dir,
        base_model=base_model,
        metadata=metadata,
        registry=registry,
    )


if __name__ == "__main__":
    sys.exit(main())
