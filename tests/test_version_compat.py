"""Regression tests for the compatibility with the library versions.

The training box and the laptop do not run the same releases of
``transformers`` and ``trl``.  A keyword argument that one release accepts
and the next one removed is a hard error at the start of a training run,
so every such place is routed through a helper and is checked here.

The tests do not need ``trl``: they use stand-ins with the same shape.
"""

from __future__ import annotations

import pytest

from nl2mp.models.sft import _filter_config_kwargs, _length_keyword


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    """A tiny randomly initialised model on disk."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from transformers import LlamaConfig, LlamaForCausalLM

    directory = str(tmp_path_factory.mktemp("compat_base"))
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
    LlamaForCausalLM(config).save_pretrained(directory)
    return directory


class _OldStyleConfig:
    """A config like the one of trl 0.15 and older."""

    def __init__(
        self,
        output_dir=None,
        num_train_epochs=None,
        max_seq_length=None,
        learning_rate=None,
    ):
        self.output_dir = output_dir
        self.num_train_epochs = num_train_epochs
        self.max_seq_length = max_seq_length
        self.learning_rate = learning_rate


class _NewStyleConfig:
    """A config like the one of trl 0.20 and newer."""

    def __init__(
        self,
        output_dir=None,
        num_train_epochs=None,
        max_length=None,
        learning_rate=None,
    ):
        self.output_dir = output_dir
        self.num_train_epochs = num_train_epochs
        self.max_length = max_length
        self.learning_rate = learning_rate


class _KwargsConfig:
    """A config that takes anything."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class TestTheLengthKeyword:
    def test_the_old_name_is_used_on_the_old_versions(self):
        assert _length_keyword(_OldStyleConfig) == "max_seq_length"

    def test_the_new_name_is_used_on_the_new_versions(self):
        assert _length_keyword(_NewStyleConfig) == "max_length"

    def test_an_unknown_config_falls_back_to_the_new_name(self):
        class _Odd:
            def __init__(self, **kwargs):
                pass

        assert _length_keyword(_Odd) == "max_length"


class TestTheKeywordFilter:
    def test_the_arguments_the_class_accepts_are_kept(self):
        kept = _filter_config_kwargs(
            _OldStyleConfig,
            {"output_dir": "/tmp/x", "max_seq_length": 2048},
        )
        assert kept == {"output_dir": "/tmp/x", "max_seq_length": 2048}

    def test_an_argument_the_class_does_not_know_is_dropped(self):
        kept = _filter_config_kwargs(
            _NewStyleConfig,
            {"output_dir": "/tmp/x", "max_seq_length": 2048},
        )
        assert kept == {"output_dir": "/tmp/x"}
        assert "max_seq_length" not in kept

    def test_a_config_with_kwargs_takes_everything(self):
        wanted = {"anything": 1, "else": 2}
        assert _filter_config_kwargs(_KwargsConfig, wanted) == wanted


class TestTheDtypeKeyword:
    def test_the_layer_picks_a_name_that_this_install_accepts(self, tiny_base):
        """The detected keyword has to be accepted by this install.

        Otherwise the layer would silently fall back to the default dtype,
        which on a training box means the wrong precision and a much
        larger memory footprint.
        """
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers")

        from transformers import AutoModelForCausalLM

        from nl2mp.training import compat

        key = compat._dtype_keyword()
        assert key in ("dtype", "torch_dtype")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                tiny_base, **{key: torch.float32}
            )
        except TypeError as error:  # pragma: no cover - only on a mismatch
            pytest.fail(
                f"transformers does not accept {key!r}, which the "
                f"compatibility layer detected: {error}"
            )
        assert next(model.parameters()).dtype == torch.float32


if __name__ == "__main__":
    pytest.main([__file__])
