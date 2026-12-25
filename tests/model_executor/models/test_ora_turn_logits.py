# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU regression tests for one direct_action_v1 assistant turn."""

import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcRequestState

from vllm_omni.model_executor.models.ora import turn_logits
from vllm_omni.model_executor.models.ora.action_logits import ACTION_TURN_ARG, OraActionLogitsProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_EOS, _END, _THINK = 248044, 248046, 248068
_LOW, _HIGH = 248077, 252172
_DONE, _MASK, _VOCAB = 252173, 252174, 252175


def _vocab():
    return {
        "<think>": _THINK,
        "<|im_end|>": _END,
        "<|robot_task_done|>": _DONE,
        "<|action_mask|>": _MASK,
        **{f"<|action_{i}|>": _LOW + i for i in range(4096)},
    }


@dataclass
class _Buffer:
    gpu: torch.Tensor


@dataclass
class _ModelConfig:
    model: str
    revision: str | None = None
    masked_token_ids: list[int] | None = None


@dataclass
class _Config:
    model_config: _ModelConfig
    speculative_config: object | None = None


def _params(**changes) -> SamplingParams:
    defaults = dict(
        extra_args={"ora_mode": "robot_turn"},
        temperature=0,
        max_tokens=512,
        ignore_eos=True,
        stop_token_ids=[_END, _DONE],
    )
    return SamplingParams(**(defaults | changes))


@pytest.fixture
def runner(monkeypatch, tmp_path):
    def buf(*shape):
        return _Buffer(gpu=torch.zeros(*shape, dtype=torch.int32))

    state = LogitsProcRequestState(
        device=torch.device("cpu"),
        max_num_reqs=4,
        vocab_size=_VOCAB,
        all_token_ids=buf(4, 20),
        prompt_len=buf(4),
        prefill_len=buf(4),
        total_len=buf(4),
    )
    monkeypatch.setattr(turn_logits, "_stage_vocab", lambda config: _vocab())
    (tmp_path / "action_config.json").write_text(
        json.dumps(
            {
                "action_tokenizer": {"expected_n_tokens": 5},
                "token_layout": {"action_token_offset": _LOW, "action_token_count": 4096},
            }
        )
    )
    config = _Config(_ModelConfig(str(tmp_path)))
    proc = turn_logits.OraTurnLogitsProcessor(config, state)
    return proc, state


def _context(state, *order):
    slots = torch.tensor(order, dtype=torch.int32)
    pos = state.total_len.gpu[slots] - 1
    return LogitsContext(
        expanded_idx_mapping=slots,
        idx_mapping=slots,
        idx_mapping_np=np.asarray(order, dtype=np.int32),
        expanded_local_pos=torch.zeros_like(slots),
        input_ids=state.all_token_ids.gpu[slots, pos],
        pos=pos,
        seq_lens_upper_bound_np=pos.numpy() + 1,
    )


def test_five_codes_then_only_turn_delimiter(runner):
    proc, state = runner
    assert proc.add_request(0, _params(max_tokens=6))
    state.prompt_len.gpu[0] = state.prefill_len.gpu[0] = state.total_len.gpu[0] = 3
    state.all_token_ids.gpu[0, :3] = _THINK
    proc.apply_staged_writes()

    for i, target in enumerate([_LOW, _HIGH, _LOW + 1, _HIGH - 1, _LOW, _END]):
        scores = torch.zeros(1, _VOCAB)
        scores[0, [23, _MASK]] = 10
        scores[0, target] = 2
        if i:
            scores[0, [_THINK, _DONE]] = 8
        if i == 5:
            scores[0, _LOW] = 9
        expected = torch.full_like(scores, -torch.inf)
        if i == 0:
            expected[0, [_THINK, _DONE]] = scores[0, [_THINK, _DONE]]
        if i < 5:
            expected[0, _LOW : _HIGH + 1] = scores[0, _LOW : _HIGH + 1]
        else:
            expected[0, _END] = scores[0, _END]
        out = proc.apply(scores, _context(state, 0))
        assert torch.equal(out, expected)
        assert out.argmax() == target
        state.all_token_ids.gpu[0, 3 + i] = target
        state.total_len.gpu[0] += 1


@pytest.mark.parametrize("count", range(1, 6))
def test_resume_at_each_action_boundary(runner, count):
    proc, state = runner
    assert proc.add_request(0, _params(max_tokens=6))
    # After preemption, prefill includes the generated codes. The prompt does not.
    state.prompt_len.gpu[0] = 2
    state.prefill_len.gpu[0] = state.total_len.gpu[0] = 2 + count
    state.all_token_ids.gpu[0, :2] = _THINK
    state.all_token_ids.gpu[0, 2 : 2 + count] = _HIGH

    scores = torch.arange(_VOCAB, dtype=torch.float32).unsqueeze(0)
    expected = torch.full_like(scores, -torch.inf)
    if count < 5:
        expected[0, _LOW:_DONE] = scores[0, _LOW:_DONE]
    else:
        expected[0, _END] = scores[0, _END]
    assert torch.equal(proc.apply(scores, _context(state, 0)), expected)


def test_reorder_resume_and_slot_reuse(runner):
    proc, state = runner
    ordinary = _params(extra_args=None, ignore_eos=False)
    assert proc.add_request(0, ordinary) is False
    for slot in (1, 2, 3):
        assert proc.add_request(slot, _params())
    state.prompt_len.gpu[:] = torch.tensor([2, 4, 6, 3])
    state.total_len.gpu[:] = torch.tensor([3, 6, 7, 3])
    state.prefill_len.gpu.copy_(state.total_len.gpu)
    state.all_token_ids.gpu[1, 4:6] = torch.tensor([_THINK, 17])
    state.all_token_ids.gpu[2, 6] = _HIGH

    scores = torch.arange(_VOCAB, dtype=torch.float32).repeat(4, 1)
    scores[:, _THINK] = -torch.inf
    before = scores.clone()
    out = proc.apply(scores, _context(state, 2, 0, 3, 1))
    assert torch.equal(out[1], before[1])
    assert torch.equal(out[0, _LOW:_DONE], before[0, _LOW:_DONE])
    assert torch.isfinite(out[0]).sum() == 4096
    assert out[2, _THINK] == -torch.inf
    assert out[2].argmax() == _DONE
    assert torch.equal(out[3, :_LOW], before[3, :_LOW])
    assert out[3, _EOS].isfinite() and out[3, _END].isfinite()
    assert out[3, _DONE] == before[3, _DONE]
    assert out[3, _LOW:_DONE].isneginf().all() and out[3, _MASK].isneginf()

    assert proc.add_request(1, ordinary) is False
    assert proc.add_request(0, _params())
    state.total_len.gpu[0] = state.prompt_len.gpu[0]
    reused = proc.apply(torch.ones(2, _VOCAB), _context(state, 0, 1))
    assert reused[0].isfinite().sum() == 4098
    assert reused[1].isfinite().all()


@pytest.mark.parametrize(
    "changes",
    [
        {"extra_args": {"ora_mode": "typo"}},
        {"extra_args": {"ora_mode": "robot_turn", ACTION_TURN_ARG: True}},
        {"min_tokens": 1},
        {"temperature": 1},
        {"max_tokens": 5},
        {"max_tokens": 513},
        {"trace_decode_token_ids": [7] * 6},
        {"ignore_eos": False},
        {"stop_token_ids": [_EOS, _DONE]},
        {"stop_token_ids": [_END]},
        {"stop_token_ids": [_END, _DONE, _LOW]},
        {"thinking_token_budget": 3},
        {"allowed_token_ids": [1]},
        {"structured_outputs": StructuredOutputsParams(choice=["done"])},
        {"stop": ["stop"]},
    ],
)
def test_conflicting_params_rejected_at_admission(changes):
    params = _params(**changes)
    with pytest.raises(ValueError, match="Ora|ora_mode"):
        turn_logits.OraTurnLogitsProcessor.validate_params(params)


@pytest.mark.parametrize("token", ["<|action_12|>", "<|action_mask|>", "<think>"])
def test_mismatched_tokenizer_is_rejected(token):
    vocab = _vocab()
    vocab[token] = _DONE
    with pytest.raises(ValueError, match="direct_action"):
        turn_logits.OraTurnTokens.from_vocab(vocab, _VOCAB)


@pytest.mark.parametrize("speculative,masked", [(object(), None), (None, [_END]), (None, [_LOW])])
def test_incompatible_model_rejected_before_scheduling(runner, speculative, masked, tmp_path):
    _, state = runner
    config = _Config(_ModelConfig(str(tmp_path), masked_token_ids=masked), speculative_config=speculative)
    with pytest.raises(ValueError):
        turn_logits.OraTurnLogitsProcessor(config, state)


def test_turn_terminator_must_match_admission_contract():
    vocab = _vocab()
    vocab["<|im_end|>"] = _EOS
    with pytest.raises(ValueError):
        turn_logits.OraTurnTokens.from_vocab(vocab, _VOCAB)


def test_ordinary_request_bypasses_ora_validation():
    turn_logits.OraTurnLogitsProcessor.validate_params(_params(extra_args=None, stop_token_ids=[], max_tokens=1024))


def test_stage_tokenizer_must_agree_with_action_config(runner, tmp_path):
    _, state = runner
    path = tmp_path / "action_config.json"
    cfg = json.loads(path.read_text())
    cfg["token_layout"]["action_token_offset"] += 1
    path.write_text(json.dumps(cfg))
    config = _Config(_ModelConfig(str(tmp_path)))
    with pytest.raises(ValueError, match="disagree"):
        turn_logits.OraTurnLogitsProcessor(config, state)


@pytest.mark.parametrize("reverse", [False, True])
def test_action_only_and_think_or_act_share_a_batch(runner, tmp_path, reverse):
    turn, state = runner
    config = _Config(_ModelConfig(str(tmp_path)))
    fixed = OraActionLogitsProcessor(config, state)
    processors = [fixed, turn] if not reverse else [turn, fixed]
    for proc in processors:
        for slot, p in enumerate(
            (_params(extra_args={ACTION_TURN_ARG: True}, max_tokens=5), _params(), _params(extra_args=None))
        ):
            proc.validate_params(p)
            proc.add_request(slot, p)
        proc.apply_staged_writes()

    state.prompt_len.gpu[:3] = 2
    state.total_len.gpu[:3] = 2
    state.prefill_len.gpu[:3] = 2
    for i in range(5):
        scores = torch.zeros(3, _VOCAB)
        scores[:, [_THINK, _END, _MASK, _LOW + i]] = torch.tensor([5.0, 4.0, 8.0, 3.0])
        for proc in processors:
            scores = proc.apply(scores, _context(state, 1, 2, 0))
        assert scores.argmax(dim=1).tolist() == [_THINK, _MASK, _LOW + i]
        state.all_token_ids.gpu[0, 2 + i] = _LOW + i
        state.total_len.gpu[0] += 1
    # Slot 0 was a fixed five-token request and now starts a think-or-act request.
    for proc in processors:
        proc.add_request(0, _params())
        proc.apply_staged_writes()
    state.total_len.gpu[0] = 2
    scores = torch.zeros(1, _VOCAB)
    scores[:, _DONE] = 9
    for proc in processors:
        scores = proc.apply(scores, _context(state, 0))
    assert scores.argmax() == _DONE


@pytest.fixture(scope="module")
def tokens():
    return turn_logits.OraTurnTokens.from_vocab(_vocab(), _VOCAB)


@pytest.mark.parametrize(
    ("ids", "kind"),
    [
        ([_DONE], "done"),
        ([_THINK, _EOS, _DONE], "done"),
        ([_THINK, _END], "text"),
        ([_THINK] + [0] * 510 + [_END], "text"),
        ([_LOW, _HIGH, _LOW, _HIGH, _LOW, _END], "action"),
    ],
)
def test_host_distinguishes_prefix_from_complete_turn(tokens, ids, kind):
    for i in range(len(ids)):
        assert tokens.validate_turn(ids[:i], finish_reason=None, max_tokens=512) is None
    assert tokens.validate_turn(ids, finish_reason="stop", max_tokens=512) == kind
    with pytest.raises(ValueError):
        tokens.validate_turn(ids, finish_reason=None, max_tokens=512)


@pytest.mark.parametrize(
    "ids",
    [
        [_END],
        [_MASK],
        [11],
        [_THINK, _MASK],
        [_THINK, _LOW],
        [_LOW, _THINK],
        [_LOW, _DONE],
        [_HIGH, _MASK],
        [_LOW] * 6,
        [_LOW, _THINK, _LOW],
        [_THINK, _END, 0],
        [_THINK, _DONE, 0],
        [_THINK, -1],
        [_THINK, True],
        [_THINK, 1.0],
    ],
)
def test_invalid_restored_prefix(tokens, ids):
    with pytest.raises(ValueError):
        tokens.validate_turn(ids, finish_reason=None, max_tokens=512)


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        ([], "stop"),
        ([_END], "stop"),
        ([_LOW] * 5, "stop"),
        ([_LOW] * 4 + [_END], "stop"),
        ([_LOW] * 5 + [_DONE], "stop"),
        ([_THINK, _LOW, _END], "stop"),
        ([_THINK, _END, 0, _DONE], "stop"),
        ([_THINK, _DONE], "length"),
        ([_LOW] * 5 + [_END], "abort"),
        ([_THINK] + [0] * 511 + [_END], "stop"),
    ],
)
def test_invalid_completion(tokens, ids, reason):
    with pytest.raises(ValueError):
        tokens.validate_turn(ids, finish_reason=reason, max_tokens=512)


def test_prefix_must_leave_room_for_a_stop_token(tokens):
    with pytest.raises(ValueError, match="budget"):
        tokens.validate_turn([_THINK] + [0] * 5, finish_reason=None, max_tokens=6)
    assert tokens.validate_turn([_THINK] + [0] * 4 + [_END], finish_reason="stop", max_tokens=6) == "text"


@pytest.mark.parametrize("limit", [None, 6.5])
def test_both_boundaries_require_an_integer_token_budget(tokens, limit):
    params = _params(max_tokens=limit)
    with pytest.raises(ValueError, match="Ora"):
        turn_logits.OraTurnLogitsProcessor.validate_params(params)
    with pytest.raises(ValueError, match="Ora"):
        tokens.validate_turn([], finish_reason=None, max_tokens=limit)
