"""A direct, independently pretrained RoBERTa reader with exact source positions."""

import sys
from itertools import batched
from time import perf_counter

import numpy as np
import torch

from src.absence_decision import propose
from src.data import CACHE

from .absence_data import entries
from .absence_offer import save
from .common import write


class Reference:
    def __init__(self, threads=2):
        from tokenizers import ByteLevelBPETokenizer, processors
        from transformers import AutoModelForQuestionAnswering

        torch.set_num_threads(threads)
        root = CACHE / "roberta"
        t = ByteLevelBPETokenizer(str(root / "vocab.json"), str(root / "merges.txt"))._tokenizer
        t.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
        t.enable_truncation(max_length=512, strategy="only_second")
        self.tokens = t
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        ).eval()

    @torch.inference_mode()
    def batch(self, pairs):
        records = self.tokens.encode_batch(pairs)
        order = sorted(range(len(pairs)), key=lambda i: -len(records[i].ids))
        answers = [None] * len(pairs)
        seen = tokens = capped = 0
        while seen < len(order):
            n = len(records[order[seen]].ids)
            batch = order[seen : seen + min(128, max(1, 4096 // n))]
            seen += len(batch)
            tokens += n * len(batch)
            ids = np.ones((len(batch), n), dtype=np.int64)
            mask = np.zeros_like(ids, dtype=bool)
            left, right = np.zeros_like(ids), np.zeros_like(ids)
            for i, j in enumerate(batch):
                row = records[j]
                ids[i, : len(row.ids)] = row.ids
                s = pairs[j][1]
                for h, (v, (a, b)) in enumerate(zip(row.sequence_ids, row.offsets, strict=True)):
                    if v != 1:
                        continue
                    while a < b and s[a].isspace():
                        a += 1
                    while b > a and s[b - 1].isspace():
                        b -= 1
                    if a < b:
                        left[i, h], right[i, h] = a, b
                        mask[i, h] = True
                capped += int(right[i].max() < len(s.rstrip()))
            x = torch.from_numpy(ids)
            raw = self.model(input_ids=x, attention_mask=(x != 1).long())
            scores = torch.stack([raw.start_logits, raw.end_logits], dim=-1).numpy()
            v = propose(scores, mask, left, right)
            for i, j in enumerate(batch):
                answers[j] = v[i]
        return answers, tokens, capped


def run(net, mode, group):
    start = perf_counter()
    answers = []
    tokens = capped = 0
    for part in batched(entries(mode, group), 512):
        pairs = [(x.request().question, x.text) for x in part]
        batch, n, c = net.batch(pairs)
        answers.extend(batch)
        tokens += n
        capped += c
        if len(answers) % 2048 == 0:
            print(mode, group, len(answers), round(perf_counter() - start, 2), flush=True)
    stats = dict(
        mode=mode,
        split=group,
        n=len(answers),
        padded=tokens,
        capped=capped,
        seconds=perf_counter() - start,
    )
    save(mode, group, "roberta", answers)
    write(f"absence_{mode}_{group}_roberta_emit", [stats])
    print(stats, flush=True)


if __name__ == "__main__":
    net = Reference()
    for arg in sys.argv[1:]:
        for group in ("select", "test") if arg == "closed" else ("dev", "test"):
            run(net, arg, group)
