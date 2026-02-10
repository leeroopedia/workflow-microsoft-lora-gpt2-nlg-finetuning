#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""BPE detokenization and reference formatting for evaluation.

Decodes beam search outputs (token IDs) back to human-readable text and
formats reference texts for comparison with evaluation scripts.
"""
import json
import os
import re
from typing import Dict, List, Optional

from ..data.encoder import Encoder, get_encoder


def standard_tokenize(sent: str) -> str:
    """Simple whitespace-based tokenization that splits on non-word characters."""
    sent = " ".join(re.split(r"(\W)", sent))
    sent = sent.split()
    sent = " ".join(sent)
    return sent


def post_process(sent: str, is_tokenize: bool, is_lower: bool) -> str:
    """Apply optional lowercasing and tokenization to a sentence."""
    if is_lower:
        sent = sent.lower()
    if is_tokenize:
        sent = standard_tokenize(sent)
    return sent


def decode_predictions(
    vocab_dir: str,
    sample_file: str,
    input_file: str,
    output_ref_file: str,
    output_pred_file: str,
    ref_type: str = "e2e",
    ref_num: int = 4,
    tokenize: bool = False,
    lower: bool = False,
    filter_type: str = "all",
    ref_unique_file: Optional[str] = None,
) -> None:
    """Decode beam search outputs and format references for evaluation.

    Args:
        vocab_dir: Path to directory containing encoder.json and vocab.bpe.
        sample_file: Path to beam search output JSONL (token IDs).
        input_file: Path to original JSONL data (for reference texts).
        output_ref_file: Path for output reference file(s).
        output_pred_file: Path for output prediction file.
        ref_type: Dataset format ('e2e', 'webnlg', or 'dart').
        ref_num: Number of references per input.
        tokenize: Whether to tokenize output text.
        lower: Whether to lowercase output text.
        filter_type: Filter for WebNLG categories ('all', 'seen', 'unseen').
        ref_unique_file: Optional file mapping line IDs for reference grouping.
    """
    enc = get_encoder(vocab_dir)

    ref_unique = None
    if ref_unique_file is not None:
        ref_unique = []
        with open(ref_unique_file, "r") as f:
            for line in f:
                ref_unique.append(int(line.strip()))

    with (
        open(sample_file, "r") as sample_reader,
        open(input_file, "r", encoding="utf8") as input_reader,
        open(output_pred_file, "w", encoding="utf8") as pred_writer,
    ):
        refer_dict: Dict = {}
        context_list: List = []
        line_id = 0

        for line in input_reader:
            items = json.loads(line.strip())
            context = items["context"]
            completion = items["completion"]
            context_list.append(context)

            keep = False
            if filter_type == "all":
                keep = True
            if filter_type == "seen" and items.get("cate", False):
                keep = True
            if filter_type == "unseen" and not items.get("cate", True):
                keep = True

            _key = ref_unique[line_id] if ref_unique is not None else context

            if keep:
                if _key not in refer_dict:
                    refer_dict[_key] = {"references": []}
                refer_dict[_key]["references"].append(
                    completion.split("<|endoftext|>")[0].split("\n\n")[0].strip()
                )

            line_id += 1

        for line in sample_reader:
            items = json.loads(line.strip())
            _id = items["id"]
            _pred_tokens = items["predict"]

            _key = ref_unique[_id] if ref_unique is not None else context_list[_id]

            if _key in refer_dict:
                refer_dict[_key]["sample"] = (
                    enc.decode(_pred_tokens)
                    .split("<|endoftext|>")[0]
                    .split("\n\n")[0]
                    .strip()
                )

        references = [refer_dict[s]["references"] for s in refer_dict]
        hypothesis = [refer_dict[s]["sample"] for s in refer_dict]

        if ref_type == "e2e":
            with open(output_ref_file, "w", encoding="utf8") as ref_writer:
                for ref, hyp in zip(references, hypothesis):
                    for r in ref:
                        ref_writer.write(post_process(r, tokenize, lower) + "\n")
                    ref_writer.write("\n")
                    pred_writer.write(post_process(hyp, tokenize, lower) + "\n")

        elif ref_type in ["webnlg", "dart"]:
            if not os.path.exists(output_ref_file):
                os.makedirs(output_ref_file)

            reference_writers = [
                open(
                    os.path.join(output_ref_file, f"reference{fid}"),
                    "w",
                    encoding="utf8",
                )
                for fid in range(ref_num)
            ]

            for ref, hyp in zip(references, hypothesis):
                for fid in range(ref_num):
                    if len(ref) > fid:
                        reference_writers[fid].write(
                            post_process(ref[fid], tokenize, lower) + "\n"
                        )
                    else:
                        reference_writers[fid].write(
                            post_process(ref[0], tokenize, lower) + "\n"
                        )
                pred_writer.write(post_process(hyp, tokenize, lower) + "\n")

            for writer in reference_writers:
                writer.close()
