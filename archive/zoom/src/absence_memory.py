"""Question templates and sentence fields can be reused independently on this task."""

from collections import Counter

import torch

from .absence_basis import pattern
from .absence_live import Batch, batches, reply
from .fact_codec import RELATIONS, encode


class Templates:
    def __init__(self, encoder):
        self.encoder = encoder
        self.vectors = {}

    def fetch(self, questions, bill):
        keys = [pattern(q) for q in questions]
        unseen = list(dict.fromkeys(t for t in keys if t not in self.vectors))
        if unseen:
            v = self.encoder.queries(unseen)
            self.vectors.update(zip(unseen, v.unbind(), strict=True))
            bill["templates"] += len(unseen)
            bill["template_bytes"] += v.numel() * v.element_size()
        return torch.stack([self.vectors[t] for t in keys])


def source(item):
    return item.title, item.sentence


def codes(keys):
    return [encode(t, (s,)) for t, s in keys]


def collect(bill, idx):
    bill["sources"] += len(idx.length)
    bill["source_tokens"] += int(idx.length.sum())
    bill["padded"] += idx.ids.numel()


def extract(batch, y):
    import numpy as np

    return batch.decode(y, np.arange(len(y)))


class Single:
    """Fixed roles are known at query time and are absent from the model input."""

    def __init__(self, writer, choice):
        self.writer = writer
        self.choice = choice

    @torch.inference_mode()
    def __call__(self, questions):
        bill = Counter()
        which = {}
        for j, q in enumerate(questions):
            which.setdefault(source(q), []).append(j)
        keys = list(which)
        inputs = codes(keys)
        answers = [None] * len(questions)
        for part in batches(inputs, 4096):
            art = Batch.from_rows([inputs[i] for i in part])
            collect(bill, art)
            field = self.writer(art.ids, art.shape).permute(0, 2, 1, 3)
            group, role, slots = [], [], []
            for n, i in enumerate(part):
                for h in which[keys[i]]:
                    group.append(n)
                    role.append(RELATIONS.index(questions[h].property))
                    slots.append(h)
            values = field[group, role]
            proposals = art.decode(values, group)
            for i, v in zip(slots, proposals, strict=True):
                answers[i] = reply(v, questions[i].sentence, self.choice)
        return answers, [0] * len(answers), bill


class Bank:
    """Read each previously unseen source once, or explicitly charge for a fresh read."""

    def __init__(self, writer, choice, templates, save):
        if save and writer.inject is not None:
            raise ValueError("A joint writer cannot reuse source activations")
        self.writer = writer
        self.choice = choice
        self.templates = templates
        self.records = {} if save else None

    @torch.inference_mode()
    def build(self, keys, bill):
        if self.records is None:
            raise ValueError("No bank for this method")
        unseen = list(dict.fromkeys(k for k in keys if k not in self.records))
        rows = codes(unseen)
        for ids in batches(rows, 4096):
            batch = Batch.from_rows([rows[j] for j in ids])
            collect(bill, batch)
            intercept, body = self.writer.write(batch.ids, batch.shape)
            for h, j in enumerate(ids):
                n = len(rows[j].ids)
                feat = intercept[h, :n].clone(), body[h, :n].clone()
                self.records[unseen[j]] = rows[j], feat
                bill["bank_bytes"] += sum(a.numel() * a.element_size() for a in feat)
                bill["coordinate_bytes"] += sum(
                    a.nbytes
                    for a in (rows[j].ids, rows[j].shape, rows[j].line, rows[j].left, rows[j].right)
                )

    @torch.inference_mode()
    def __call__(self, questions):
        bill = Counter()
        keys = [source(q) for q in questions]
        vectors = self.templates.fetch(questions, bill)
        coeff = self.writer.question(vectors)
        if self.records is not None:
            self.build(keys, bill)
            rows = [self.records[k][0] for k in keys]
        else:
            rows = codes(keys)
        answers = [None] * len(keys)
        for ids in batches(rows, 4096):
            table = Batch.from_rows([rows[j] for j in ids])
            c = coeff[ids]
            if self.records is not None:
                saved = [self.records[keys[j]][1] for j in ids]
                parts = tuple(
                    torch.nn.utils.rnn.pad_sequence(items, batch_first=True)
                    for items in zip(*saved, strict=True)
                )
            else:
                collect(bill, table)
                parts = self.writer.write(
                    table.ids, table.shape, c if self.writer.inject is not None else None
                )
            values = self.writer.read(parts, c)
            guesses = extract(table, values)
            bill["read_tokens"] += int(table.length.sum())
            for j, v in zip(ids, guesses, strict=True):
                answers[j] = reply(v, questions[j].sentence, self.choice)
        return answers, [0] * len(answers), bill


class Original:
    def __init__(self, model, choice):
        self.model = model
        self.choice = choice

    def __call__(self, questions):
        offers, tokens, capped = self.model.batch([(q.question, q.sentence) for q in questions])
        results = [
            reply(r, q.sentence, self.choice) for r, q in zip(offers, questions, strict=True)
        ]
        return results, [3] * len(offers), Counter(padded=3 * tokens, capped=capped)
