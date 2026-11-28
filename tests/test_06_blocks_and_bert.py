import os
import pytest
import torch
from drm.models.gpt import GPT, GPTConfig
from drm.models.load_bert import BertMLM, BertConfig, from_hf_bert


@pytest.mark.unit
@pytest.mark.parametrize("prenorm", [True, False])
def test_block_stack_shape_loss_and_gradient(prenorm):
    model = GPT(GPTConfig(vocab_size=29, context_length=16, d_model=24, n_heads=3,
                          n_layers=3, prenorm=prenorm))
    x, y = torch.randint(29, (2, 9)), torch.randint(29, (2, 9))
    assert model(x).shape == (2, 9, 29)
    loss = model.loss(x, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.unit
def test_bert_right_context_and_padding_mask():
    torch.manual_seed(19)
    model = BertMLM(BertConfig(vocab_size=31, hidden_size=24, num_hidden_layers=2,
        num_attention_heads=3, intermediate_size=48, hidden_dropout_prob=0,
        attention_probs_dropout_prob=0)).eval()
    x = torch.tensor([[1, 2, 3, 4, 5]])
    changed = x.clone(); changed[:, 4] = 17
    mask = torch.tensor([[1, 1, 1, 1, 0]])
    torch.testing.assert_close(model(x, attention_mask=mask)[:, :4],
                               model(changed, attention_mask=mask)[:, :4], atol=0, rtol=0)
    assert not torch.equal(model(x)[:, 1], model(changed)[:, 1])


@pytest.mark.fidelity
def test_bert_mini_published_checkpoint_parity():
    path = os.environ.get("DRM_BERT_CHECKPOINT")
    if not path:
        pytest.skip("set DRM_BERT_CHECKPOINT to an acquired local BERT-Mini MLM checkpoint")
    transformers = pytest.importorskip("transformers")
    reference = transformers.BertForMaskedLM.from_pretrained(path, local_files_only=True,
                                                            attn_implementation="eager").eval()
    ours = from_hf_bert(reference)
    tokens = torch.tensor([[101, 2023, 2003, 103, 102, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
    with torch.no_grad():
        expected = reference(tokens, attention_mask=mask).logits
        actual = ours(tokens, attention_mask=mask)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


@pytest.mark.fidelity
def test_bert_random_reference_architecture_parity_offline():
    """Independent library check; not advertised as published-weight validation."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(123)
    config = transformers.BertConfig(vocab_size=37, hidden_size=24, num_hidden_layers=2,
        num_attention_heads=3, intermediate_size=48, max_position_embeddings=32,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0)
    config._attn_implementation = "eager"
    reference = transformers.BertForMaskedLM(config).eval()
    ours = from_hf_bert(reference)
    tokens = torch.randint(37, (2, 11))
    mask = torch.tensor([[1] * 9 + [0] * 2, [1] * 11])
    segments = torch.tensor([[0] * 5 + [1] * 6, [0] * 11])
    with torch.no_grad():
        expected = reference(tokens, attention_mask=mask, token_type_ids=segments).logits
        actual = ours(tokens, attention_mask=mask, token_type_ids=segments)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
