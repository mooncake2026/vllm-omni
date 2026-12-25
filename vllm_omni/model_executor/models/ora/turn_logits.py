# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Constrain one greedy Ora robot turn with vLLM's Model Runner V2.

For a think-or-act request pass extra_args={"ora_mode": "robot_turn"}
instead of the action-only flag ora_action_turn. Set ignore_eos=True
and explicitly stop on <|im_end|> and <|robot_task_done|>. The model's
configured EOS is a different token. A complete action consists of five
FSQ IDs. The forced im_end that closes its request is not an FSQ ID.

The streaming reference appends the turn delimiter outside action sampling.
See amazon-far/Ora's ora/inference/trtllm/turn_protocol.py and
ora/inference/streaming/trt_backend.py (direct_action_v1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

from .action_logits import ACTION_TURN_ARG, ACTION_TURN_TOKENS, action_token_window

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


_NUM_CODES = 4096
_MAX_TEXT_TOKENS = 512
_IM_END = 248046
_TASK_DONE = 252173


def _validate_budget(max_tokens: int | None) -> None:
    if type(max_tokens) is not int or not ACTION_TURN_TOKENS + 1 <= max_tokens <= _MAX_TEXT_TOKENS:
        raise ValueError("Ora requires an integer max_tokens from 6 to 512")


@dataclass(frozen=True)
class OraTurnTokens:
    """Tokenizer layout and host-side validation for one direct_action_v1 turn."""

    think: int
    end: int
    first_action: int
    done: int
    mask: int

    @classmethod
    def from_vocab(cls, vocab: dict[str, int], vocab_size: int) -> OraTurnTokens:
        """Check the contiguous action suffix once, against the stage tokenizer."""
        try:
            tokens = cls(
                vocab["<think>"],
                vocab["<|im_end|>"],
                vocab["<|action_0|>"],
                vocab["<|robot_task_done|>"],
                vocab["<|action_mask|>"],
            )
        except KeyError as exc:
            raise ValueError(f"Ora tokenizer lacks {exc.args[0]}") from exc
        if (
            not 0 <= tokens.think < tokens.first_action
            or tokens.end != _IM_END
            or tokens.done != _TASK_DONE
            or tokens.think == tokens.end
            or tokens.done != tokens.first_action + _NUM_CODES
            or tokens.mask != tokens.done + 1
            or vocab_size != tokens.mask + 1
            or any(vocab.get(f"<|action_{i}|>") != tokens.first_action + i for i in range(_NUM_CODES))
        ):
            raise ValueError("Expected Ora direct_action_v1 with 4096 contiguous action IDs and two controls")
        return tokens

    def validate_turn(
        self, token_ids: Sequence[int], *, finish_reason: str | None, max_tokens: int
    ) -> Literal["action", "text", "done"] | None:
        """Check cumulative output IDs on the host, including the stop token.

        Pass the request budget and finish_reason=None for a prefix. Return None only
        when generation can continue. For a completed action, pass the five
        IDs before the final delimiter to OraPolicyIO.decode_actions.
        """
        _validate_budget(max_tokens)
        if finish_reason not in (None, "stop") or len(token_ids) > max_tokens:
            raise ValueError("Ora turn was truncated or aborted")
        finished = finish_reason == "stop"
        if not finished and len(token_ids) == max_tokens:
            raise ValueError("Ora prefix has exhausted its token budget")
        if any(type(token) is not int for token in token_ids):
            raise ValueError("Ora token IDs must be integers")
        if not token_ids and not finished:
            return None
        if finished and (not token_ids or token_ids[-1] not in (self.end, self.done)):
            raise ValueError("Ora turn lacks a stop token")
        body = token_ids[:-1] if finished else token_ids
        if not body and token_ids[-1] == self.done:
            return "done"
        if body and body[0] == self.think:
            if any(not 0 <= token < self.first_action or token == self.end for token in body):
                raise ValueError("Invalid Ora text prefix")
            if not finished:
                return None
            return "done" if token_ids[-1] == self.done else "text"
        if len(body) > ACTION_TURN_TOKENS or any(not self.first_action <= token < self.done for token in body):
            raise ValueError("Invalid Ora action prefix")
        if not finished:
            return None
        if len(body) != ACTION_TURN_TOKENS or token_ids[-1] != self.end:
            raise ValueError("Ora action requires five codes followed by im_end")
        return "action"


def _stage_vocab(config: VllmConfig) -> dict[str, int]:
    from vllm.tokenizers import cached_tokenizer_from_config

    tokenizer = cached_tokenizer_from_config(config.model_config)
    if tokenizer is None:
        raise ValueError("Ora turn constraints require an initialized stage tokenizer")
    vocab = tokenizer.get_vocab()
    for marker in ("<think>", "<|im_end|>", "<|robot_task_done|>"):
        if tokenizer.encode(marker, add_special_tokens=False) != [vocab.get(marker)]:
            raise ValueError(f"Ora requires a single control token for {marker}")
    return vocab


class OraTurnLogitsProcessor(LogitsProcessor):
    """Constrain the Ora-BF16 direct_action_v1 vocabulary on a non-speculative stage.

    Route from the original prompt boundary in committed history. A resumed
    prefill can include partial output. Only resume a live prefix generated
    under these constraints. Use OraTurnTokens.validate_turn on the host
    before importing a prefix or dispatching an output to the decoder.

    Frontend validation uses fixed stop IDs before the stage tokenizer is
    available. The processor checks them again at startup.
    """

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState) -> None:
        if vllm_config.speculative_config is not None:
            raise ValueError("Ora turn constraints require non-speculative decoding")
        self._tokens = OraTurnTokens.from_vocab(_stage_vocab(vllm_config), req_states.vocab_size)
        cfg = vllm_config.model_config
        if action_token_window(cfg.model, cfg.revision) != (self._tokens.first_action, self._tokens.done):
            raise ValueError("Ora checkpoint and stage tokenizer disagree on the action token window")
        if any(token != self._tokens.mask for token in vllm_config.model_config.masked_token_ids or ()):
            raise ValueError("masked_token_ids would exclude valid Ora turn tokens")
        self._state = req_states
        self._host = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device="cpu")
        self._enabled = torch.zeros_like(self._host, device=req_states.device)
        self._dirty = False

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        p = sampling_params
        mode = (p.extra_args or {}).get("ora_mode")
        if mode is None:
            return
        if (p.extra_args or {}).get(ACTION_TURN_ARG):
            raise ValueError("Select either a fixed Ora action or a think-or-act turn")
        if mode != "robot_turn":
            raise ValueError("ora_mode must be 'robot_turn'")
        if p.temperature != 0 or p.n != 1 or p.min_tokens or not p.ignore_eos:
            raise ValueError("Ora requires greedy sampling, n=1, min_tokens=0 and ignore_eos=True")
        if set(p.stop_token_ids or []) != {_IM_END, _TASK_DONE}:
            raise ValueError("Ora requires exactly im_end and robot_task_done as explicit token stops")
        _validate_budget(p.max_tokens)
        if (
            p.repetition_penalty != 1
            or p.presence_penalty
            or p.frequency_penalty
            or p.logit_bias
            or p.allowed_token_ids is not None
            or p.bad_words
            or p.stop
            or p.structured_outputs is not None
            or p.thinking_token_budget is not None
            or p.repetition_detection is not None
            or p.trace_decode_token_ids is not None
            or p.watermarking
        ):
            raise ValueError("Additional sampling constraints conflict with the Ora turn grammar")

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.validate_params(sampling_params)
        enabled = (sampling_params.extra_args or {}).get("ora_mode") == "robot_turn"
        self._host[req_idx] = enabled
        self._dirty = True
        return enabled

    def apply_staged_writes(self) -> None:
        if self._dirty:
            self._enabled.copy_(self._host)
            self._dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        self.apply_staged_writes()
        if logits.shape[1] != self._state.vocab_size:
            raise ValueError("Ora logit width must match the unpadded vocabulary")
        ids = self._tokens
        slots = ctx.expanded_idx_mapping.long()
        active = self._enabled[slots]
        prompt = self._state.prompt_len.gpu[slots].long()
        count = self._state.total_len.gpu[slots] - prompt
        first = self._state.all_token_ids.gpu[slots, torch.where(active & (count > 0), prompt, 0)]
        start = active & (count == 0)
        text = active & (count > 0) & (first == ids.think)
        action = active & (count > 0) & (count < ACTION_TURN_TOKENS) & (first >= ids.first_action) & (first < ids.done)
        close = active & ~(start | text | action)

        # Save these two columns before masking the text range in place.
        think_score = logits[:, ids.think].clone()
        end_score = logits[:, ids.end].clone()
        neg_inf = float("-inf")
        logits[:, : ids.first_action].masked_fill_((active & ~text)[:, None], neg_inf)
        logits[:, ids.think] = torch.where(start, think_score, logits[:, ids.think])
        logits[:, ids.end] = torch.where(close, end_score, logits[:, ids.end])
        logits[:, ids.first_action : ids.done].masked_fill_((active & ~(start | action))[:, None], neg_inf)
        logits[:, ids.done].masked_fill_(active & ~(start | text), neg_inf)
        logits[:, ids.mask].masked_fill_(active, neg_inf)
        return logits
