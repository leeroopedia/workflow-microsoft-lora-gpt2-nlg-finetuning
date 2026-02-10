#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""Beam search generation for GPT-2 with length/repetition penalty.

Implements beam search decoding with configurable beam width, length penalty,
repetition penalty, and n-gram blocking.
"""
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _reorder_cache(past: Tuple, beam_idx: Tensor) -> Tuple[Tensor]:
    """Reorder KV cache according to beam indices."""
    return tuple(
        layer_past.index_select(1, beam_idx).contiguous().detach() for layer_past in past
    )


def _calc_banned_ngram_tokens(
    prev_input_ids: Tensor,
    num_hypos: int,
    no_repeat_ngram_size: int,
    cur_len: int,
) -> List[List[int]]:
    """Calculate banned n-gram tokens to prevent repetition.

    Based on fairseq's no_repeat_ngram implementation for beam search.
    """
    if cur_len + 1 < no_repeat_ngram_size:
        return [[] for _ in range(num_hypos)]

    generated_ngrams = [{} for _ in range(num_hypos)]
    for idx in range(num_hypos):
        gen_tokens = prev_input_ids[idx].tolist()
        generated_ngram = generated_ngrams[idx]
        for ngram in zip(*[gen_tokens[i:] for i in range(no_repeat_ngram_size)]):
            prev_ngram_tuple = tuple(ngram[:-1])
            generated_ngram[prev_ngram_tuple] = generated_ngram.get(
                prev_ngram_tuple, []
            ) + [ngram[-1]]

    def _get_generated_ngrams(hypo_idx):
        start_idx = cur_len + 1 - no_repeat_ngram_size
        ngram_idx = tuple(prev_input_ids[hypo_idx, start_idx:cur_len].tolist())
        return generated_ngrams[hypo_idx].get(ngram_idx, [])

    return [_get_generated_ngrams(hypo_idx) for hypo_idx in range(num_hypos)]


def _postprocess_next_token_scores(
    scores: Tensor,
    history: Optional[Tensor],
    cur_len: int,
    batch_size: int,
    num_beams: int,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 4,
    min_length: int = 0,
    eos_token_id: Optional[List[int]] = None,
) -> Tensor:
    """Apply penalties and constraints to next-token scores."""
    # Set eos token prob to zero if min_length is not reached
    if eos_token_id is not None and cur_len < min_length:
        for eos in eos_token_id:
            scores[:, eos] = -float("inf")

    if no_repeat_ngram_size > 0 and history is not None:
        num_batch_hypotheses = batch_size * num_beams
        banned_batch_tokens = _calc_banned_ngram_tokens(
            history, num_batch_hypotheses, no_repeat_ngram_size, cur_len
        )
        for i, banned_tokens in enumerate(banned_batch_tokens):
            scores[i, banned_tokens] = -float("inf")

    return scores


def _add_beam_candidate(
    best_score: Dict[int, float],
    best_sequence: Tensor,
    batch_size: int,
    num_beams: int,
    beam_scores: Tensor,
    history: Tensor,
    length_penalty: float = 1.0,
    eos_token_id: Optional[List[int]] = None,
) -> None:
    """Add completed beam candidates to the best sequences."""
    last_tokens = history[:, -1]
    for _i in range(batch_size * num_beams):
        if eos_token_id is None or last_tokens[_i] in eos_token_id:
            cur_len = history.shape[-1]
            _score = beam_scores.view(-1)[_i] / cur_len**length_penalty

            batch_id = _i // num_beams
            if batch_id not in best_score or best_score[batch_id] < _score:
                best_score[batch_id] = _score
                best_sequence[batch_id][:cur_len] = history[_i]

            beam_scores.view(-1)[_i] = -float("inf")


def beam_search(model, data_iter, args) -> None:
    """Run beam search generation on a dataset.

    Args:
        model: GPT-2 language model.
        data_iter: DataLoader for the test set.
        args: Parsed arguments with beam search parameters.
    """
    from ..training.distributed import distributed_gather, distributed_sync

    model.eval()

    all_predictions = {}
    with torch.no_grad():
        for idx, data in enumerate(data_iter):
            data = {key: value for key, value in data.items()}

            _id = data["id"].to(args.device)
            _query = data["query"].to(args.device)
            _query_len = data["query_len"].to(args.device)

            batch_size = _id.size(0)
            num_beams = args.beam
            length_penalty = args.length_penalty

            _batch = torch.arange(0, _id.size(0), device=args.device, dtype=torch.long)

            past = None
            len_past = None

            _query = _query.repeat(1, num_beams).view(batch_size * num_beams, -1)
            _query_len = _query_len.unsqueeze(-1).repeat(1, num_beams).view(-1)
            _bbatch = _batch.unsqueeze(-1).repeat(1, num_beams).view(-1)

            beam_scores = torch.zeros(
                (batch_size, num_beams), dtype=torch.float, device=_query.device
            )
            best_sequence = torch.zeros(
                (batch_size, args.eval_len), dtype=torch.long, device=_query.device
            )
            best_score: Dict[int, float] = {}
            history = None

            with torch.no_grad():
                for i in range(args.eval_len):
                    if i == 0:
                        logits, past = model(_query)
                        logits = logits[_bbatch, (_query_len - 1).long(), :]
                    else:
                        logits, past = model(token_id, past=past, len_past=len_past)
                        logits = logits[:, -1, :]

                    logits = _postprocess_next_token_scores(
                        logits,
                        history,
                        i,
                        batch_size,
                        num_beams,
                        repetition_penalty=args.repetition_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        min_length=args.min_length,
                        eos_token_id=args.eos_token_id,
                    )

                    softmax_probs = F.softmax(logits, dim=-1)
                    vocab_size = softmax_probs.shape[-1]
                    _logprob = torch.log(softmax_probs)

                    if i == 0:
                        next_scores = _logprob.view(batch_size, num_beams, -1)[:, 0, :]
                    else:
                        next_scores = beam_scores.unsqueeze(-1) + _logprob.view(
                            batch_size, num_beams, -1
                        )
                        next_scores = next_scores.view(batch_size, -1)

                    next_scores, next_tokens = torch.topk(
                        next_scores, num_beams, dim=1, largest=True, sorted=True
                    )

                    beam_id = (next_tokens // vocab_size).view(-1)
                    token_id = (next_tokens % vocab_size).view(-1).unsqueeze(-1)

                    beam_idx = beam_id.view(batch_size, num_beams) + (
                        _batch * num_beams
                    ).unsqueeze(-1)
                    past = _reorder_cache(past, beam_idx.view(-1))
                    beam_scores = next_scores
                    len_past = (_query_len + i).long()

                    if history is None:
                        history = token_id.detach()
                    else:
                        history = torch.cat(
                            (history[beam_idx.view(-1)], token_id.detach()), dim=1
                        ).detach()

                    _add_beam_candidate(
                        best_score,
                        best_sequence,
                        batch_size,
                        num_beams,
                        beam_scores,
                        history,
                        length_penalty=length_penalty,
                        eos_token_id=args.eos_token_id,
                    )

                _add_beam_candidate(
                    best_score,
                    best_sequence,
                    batch_size,
                    num_beams,
                    beam_scores,
                    history,
                    length_penalty=length_penalty,
                )

            with torch.no_grad():
                _id = distributed_gather(args, _id)
                output = distributed_gather(args, best_sequence)
                distributed_sync(args)

            if args.rank == 0:
                _id = _id.view(-1).cpu()
                output = output.view(-1, output.shape[-1]).cpu()

                for _b in range(_id.shape[-1]):
                    _i = int(_id[_b].item())
                    all_predictions[_i] = {
                        "id": _i,
                        "predict": output[_b].tolist(),
                    }

                if idx % 10 == 0:
                    print("inference samples", idx)

    if args.rank == 0:
        pred_file = os.path.join(args.work_dir, args.output_file)
        print("saving prediction file", pred_file)
        with open(pred_file, "w") as writer:
            for _i in all_predictions:
                writer.write(json.dumps(all_predictions[_i]) + "\n")
