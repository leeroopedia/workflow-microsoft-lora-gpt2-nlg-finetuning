#  ------------------------------------------------------------------------------------------
#  Evaluation script adapted from the 2nd WebNLG Challenge organizers.
#  Original author: thiagocastroferreira
#  ------------------------------------------------------------------------------------------
"""NLG evaluation metrics: BLEU, METEOR, TER, chrF++, BERT-Score, BLEURT.

This module provides evaluation functions for natural language generation tasks,
supporting multiple reference texts per input. Note that some metrics require
external dependencies (Perl for multi-bleu, Java for METEOR).
"""
import argparse
import codecs
import copy
import logging
import os
import re
import subprocess
from typing import Dict, List, Optional, Tuple

import nltk

BLEU_PATH = "metrics/multi-bleu-detok.perl"
METEOR_PATH = "metrics/meteor-1.5/meteor-1.5.jar"


def parse(
    refs_path: str, hyps_path: str, num_refs: int, lng: str = "en"
) -> Tuple[List, List, List, List]:
    """Parse reference and hypothesis files.

    Args:
        refs_path: Path to reference file(s).
        hyps_path: Path to hypothesis file.
        num_refs: Number of reference files.
        lng: Language code.

    Returns:
        Tuple of (references, references_tok, hypothesis, hypothesis_tok).
    """
    references = []
    for i in range(num_refs):
        fname = refs_path + str(i) if num_refs > 1 else refs_path
        with codecs.open(fname, "r", "utf-8") as f:
            texts = f.read().split("\n")
            for j, text in enumerate(texts):
                if len(references) <= j:
                    references.append([text])
                else:
                    references[j].append(text)

    references_tok = copy.copy(references)
    for i, refs in enumerate(references_tok):
        references_tok[i] = [" ".join(nltk.word_tokenize(ref)) for ref in refs]

    with codecs.open(hyps_path, "r", "utf-8") as f:
        hypothesis = f.read().split("\n")

    hypothesis_tok = [" ".join(nltk.word_tokenize(hyp)) for hyp in hypothesis]

    return references, references_tok, hypothesis, hypothesis_tok


def bleu_score(refs_path: str, hyps_path: str, num_refs: int) -> float:
    """Compute BLEU score using multi-bleu-detok.perl."""
    ref_files = []
    for i in range(num_refs):
        if num_refs == 1:
            ref_files.append(refs_path)
        else:
            ref_files.append(refs_path + str(i))

    command = "perl {0} {1} < {2}".format(BLEU_PATH, " ".join(ref_files), hyps_path)
    try:
        result = subprocess.check_output(command, shell=True)
        bleu = float(re.findall(r"BLEU = (.+?),", str(result))[0])
    except Exception:
        logging.error("Error computing BLEU. Ensure Perl is installed.")
        bleu = -1
    return bleu


def bleu_nltk(references: List, hypothesis: List) -> float:
    """Compute BLEU score using NLTK's corpus_bleu."""
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

    references_, hypothesis_ = [], []
    for i, refs in enumerate(references):
        refs_ = [ref for ref in refs if ref.strip() != ""]
        if len(refs_) > 0:
            references_.append([ref.split() for ref in refs_])
            hypothesis_.append(hypothesis[i].split())

    chencherry = SmoothingFunction()
    return corpus_bleu(references_, hypothesis_, smoothing_function=chencherry.method3)


def ter_score(references: List, hypothesis: List, num_refs: int) -> float:
    """Compute Translation Edit Rate (TER)."""
    import pyter

    ter_scores = []
    for hyp, refs in zip(hypothesis, references):
        candidates = []
        for ref in refs[:num_refs]:
            if len(ref) == 0:
                candidates.append(1)
            else:
                try:
                    candidates.append(pyter.ter(hyp.split(), ref.split()))
                except Exception:
                    candidates.append(1)
        ter_scores.append(min(candidates))

    return sum(ter_scores) / len(ter_scores)


def meteor_score(
    references: List, hypothesis: List, num_refs: int, lng: str = "en"
) -> float:
    """Compute METEOR score (requires Java and meteor-1.5.jar)."""
    hyps_tmp, refs_tmp = "hypothesis_meteor", "reference_meteor"

    with codecs.open(hyps_tmp, "w", "utf-8") as f:
        f.write("\n".join(hypothesis))

    linear_references = []
    for refs in references:
        for i in range(num_refs):
            linear_references.append(refs[i])

    with codecs.open(refs_tmp, "w", "utf-8") as f:
        f.write("\n".join(linear_references))

    try:
        command = "java -Xmx2G -jar {0} ".format(METEOR_PATH)
        command += "{0} {1} -l {2} -norm -r {3}".format(hyps_tmp, refs_tmp, lng, num_refs)
        result = subprocess.check_output(command, shell=True)
        meteor = float(result.split(b"\n")[-2].split()[-1])
    except Exception:
        logging.error("Error computing METEOR. Ensure Java is installed.")
        meteor = -1

    for f in [hyps_tmp, refs_tmp]:
        try:
            os.remove(f)
        except OSError:
            pass

    return meteor


def run(
    refs_path: str,
    hyps_path: str,
    num_refs: int,
    lng: str = "en",
    metrics: str = "bleu,meteor,ter",
    ncorder: int = 6,
    nworder: int = 2,
    beta: float = 2.0,
) -> Dict[str, float]:
    """Run evaluation with specified metrics.

    Args:
        refs_path: Path to reference file(s).
        hyps_path: Path to hypothesis file.
        num_refs: Number of references.
        lng: Language code.
        metrics: Comma-separated metric names.
        ncorder: chrF character n-gram order.
        nworder: chrF word n-gram order.
        beta: chrF beta parameter.

    Returns:
        Dictionary of metric name -> score.
    """
    metrics_list = metrics.lower().split(",")
    references, references_tok, hypothesis, hypothesis_tok = parse(
        refs_path, hyps_path, num_refs, lng
    )

    result: Dict[str, float] = {}

    if "bleu" in metrics_list:
        result["bleu"] = bleu_score(refs_path, hyps_path, num_refs)
        result["bleu_nltk"] = bleu_nltk(references_tok, hypothesis_tok)

    if "meteor" in metrics_list:
        result["meteor"] = meteor_score(references_tok, hypothesis_tok, num_refs, lng=lng)

    if "ter" in metrics_list:
        result["ter"] = ter_score(references_tok, hypothesis_tok, num_refs)

    return result
