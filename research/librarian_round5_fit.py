"""Round 5: three binary save decisions on the round4b cross-encoder.

related    -> logits[2] on (new, existing)          (recall logits[0] scored 0.51 AUC on gold, so it is not reused)
supersedes -> logits[1] on (new, existing), related pairs only
throwaway  -> logits[3] on the new exchange alone

keep       -> logits[0] on round4b recall pairs, pulled to the round4b model's own values
              (without it recall@1 on the round4b dev fell 0.765 -> 0.265)

Dev = private/selection-3way.jsonl. Thresholds = gold selection half.
Gold report half is read only by `report`, with frozen thresholds.
Weights and scores stay under the ignored private/ folder.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from librarian_units_data import HERE, lower_priority, tokenizer
import librarian_units_fit as fit

RUN = HERE / 'runs/librarian-round5-20261111'
PRIVATE = RUN / 'private'
BASE = HERE / 'runs/librarian-round4b-20261110/weights/selected'
TASKS = ('related', 'supersedes', 'throwaway')
LOGIT = {'related': 2, 'supersedes': 1, 'throwaway': 3}


def rows(name):
    return [json.loads(line) for line in open(PRIVATE / name, encoding='utf-8')]


def lang(r):
    return 'Korean' if r['language'].startswith('Korean') else 'English'


def text(r, side, prep):
    """prep 'r4b' = round4b 62-token preparation; 'full' = whole exchange, coding header kept."""
    if prep == 'r4b':
        return r['round4b_' + side]
    unit = r['new' if side == 'first' else 'existing']
    head = ''.join(f'{k}: {unit[f]}\n' for k, f in (('Files', 'path'), ('Symbols', 'symbol')) if unit.get(f))
    return head + r[side]


def inputs(r, task, prep):
    first = text(r, 'first', prep)
    return (first,) if task == 'throwaway' else (first, text(r, 'second', prep))


def examples(data, related_loss=True):
    out = []
    for r in data:
        lab = r['labels']
        out.append((r, 'throwaway', float(lab['throwaway'])))
        if related_loss:
            out.append((r, 'related', float(lab['related'])))
        if lab['related'] and lab['supersedes'] is not None:
            out.append((r, 'supersedes', float(lab['supersedes'])))
    return out


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or not y.any():
        return None
    from scipy.stats import rankdata
    ranks = rankdata(s)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def at(y, s, t):
    y, p = np.asarray(y, bool), np.asarray(s, float) >= t
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {'precision': float(pr), 'recall': float(rc), 'f1': float(2 * pr * rc / max(pr + rc, 1e-9)),
            'false_positive_rate': float(fp / max((~y).sum(), 1)), 'n': int(len(y)), 'positives': int(y.sum())}


def best_threshold(y, s):
    return max(sorted(set(np.round(s, 3))), key=lambda t: at(y, s, t)['f1'])


def score(net, tok, torch, data, prep, batch=16):
    """Raw logits per row: pair forward (5 logits) and single forward (logit 3)."""
    net.eval()
    out = {}
    with torch.no_grad():
        for kind, task in (('pair', 'supersedes'), ('single', 'throwaway')):
            order = sorted(range(len(data)), key=lambda i: len(text(data[i], 'first', prep)))
            values = [None] * len(data)
            for a in range(0, len(order), batch):
                idx = order[a:a + batch]
                enc = fit.batch_tensors([inputs(data[i], task, prep) for i in idx], tok, torch)
                for i, v in zip(idx, net(**enc).logits.numpy()):
                    values[i] = v.tolist()
            out[kind] = np.asarray(values)
    return out


def decisions(sc, four_way=False):
    """Scores per task. four_way maps the round4b softmax head (the old design)."""
    if four_way:
        z = sc['pair'][:, 1:5]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)  # newer_value, same_task, throwaway, unrelated
        return {'related': p[:, 0] + p[:, 1], 'supersedes': p[:, 0], 'throwaway': p[:, 2]}
    return {'related': sc['pair'][:, LOGIT['related']], 'supersedes': sc['pair'][:, 1], 'throwaway': sc['single'][:, 3]}


def metrics(data, dec, thresholds=None):
    result, used = {}, {}
    for task in TASKS:
        keep = [i for i, r in enumerate(data) if task != 'supersedes'
                or (r['labels']['related'] and r['labels']['supersedes'] is not None)]
        y = np.array([bool(data[i]['labels'][task]) for i in keep])
        s = dec[task][keep]
        used[task] = t = float(thresholds[task] if thresholds else best_threshold(y, s))
        groups = {'all': np.ones(len(keep), bool)}
        for key in ('English', 'Korean'):
            groups[key] = np.array([lang(data[i]) == key for i in keep])
        for src in sorted({data[i]['source'] for i in keep}):
            groups['source:' + src] = np.array([data[i]['source'] == src for i in keep])
        result[task] = {g: {'auc': auc(y[m], s[m]), **at(y[m], s[m], t)} for g, m in groups.items() if m.any()}
    return result, used


def dev_score(m):
    """Mean AUC over the three decisions and both languages."""
    vals = [m[t][g]['auc'] for t in TASKS for g in ('English', 'Korean')]
    return float(np.mean([v if v is not None else 0.5 for v in vals]))


def load(torch, path):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)


def setup(maxlen, threads=4):
    fit.require_gate()
    lower_priority()
    import torch
    torch.set_num_threads(threads)
    tok = tokenizer()
    tok.enable_truncation(maxlen)
    return torch, tok


def batch_tensors(pairs, tok, torch):
    enc = tok.encode_batch(pairs)
    return {'input_ids': torch.tensor([e.ids for e in enc]), 'attention_mask': torch.tensor([e.attention_mask for e in enc])}


fit.batch_tensors = batch_tensors  # round4b's version asserts <=128 tokens; maxlen is a knob here


def recall_groups(split):
    from librarian_round4b_fit import checked_data
    return [q for q in checked_data()[0] if q['split'] == split]


def recall_at_1(net, tok, torch, groups):
    net.eval()
    vals = []
    with torch.no_grad():
        for q in groups:
            ps = [(c['first'], c['second']) for c in q['candidates']]
            vals.append([v for a in range(0, len(ps), 16)
                         for v in net(**batch_tensors(ps[a:a + 16], tok, torch)).logits[:, 0].tolist()])
    return fit.recall_metrics(groups, vals)['all']['@1'], vals


def gold(half):
    return [r for r in rows('gold-3way.jsonl') if r['gold_half'] == half]


def baseline(args):
    torch, tok = setup(128)
    net = load(torch, BASE)
    data = gold('selection')
    sc = score(net, tok, torch, data, 'r4b')
    out = {}
    for name, four in (('four_way', True), ('raw_logits', False)):
        m, t = metrics(data, decisions(sc, four))
        out[name] = {'thresholds': t, 'metrics': m}
    (RUN / 'pilot-baseline.json').write_text(json.dumps(out, indent=1))
    show(out['four_way']['metrics'])


def show(m):
    for task in TASKS:
        print(task, {g: (round(v['auc'], 3) if v['auc'] is not None else None, round(v['f1'], 3))
                     for g, v in m[task].items() if not g.startswith('source:')}, flush=True)


def train(args):
    torch, tok = setup(args.maxlen)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    net = load(torch, BASE)
    for p in net.roberta.embeddings.parameters():
        p.requires_grad_(False)
    for layer in net.roberta.encoder.layer[:args.freeze]:
        for p in layer.parameters():
            p.requires_grad_(False)
    enc = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('classifier.')]
    head = [p for n, p in net.named_parameters() if n.startswith('classifier.')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': args.encoder_lr}, {'params': head, 'lr': args.head_lr}], weight_decay=.01)
    data, dev = rows('train-3way.jsonl'), rows('selection-3way.jsonl')
    ex = examples(data)
    recall_dev = recall_groups('selection_dev')
    if args.keep_recall:
        groups = recall_groups('train')
        _, teacher = recall_at_1(net, tok, torch, groups)
        ex += [(c, 'keep', v) for q, vs in zip(groups, teacher) for c, v in zip(q['candidates'], vs)]
    weight = {}
    for task in TASKS:
        ys = [y for _, t, y in ex if t == task]
        if ys:
            weight[task] = min(5., (len(ys) - sum(ys)) / max(sum(ys), 1))
    steps = args.epochs * (len(ex) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / (.06 * steps)) * max(0., 1 - s / steps))
    folder = PRIVATE / 'weights' / args.name
    folder.mkdir(parents=True, exist_ok=True)
    log = {'args': vars(args), 'examples': {t: sum(1 for e in ex if e[1] == t) for t in TASKS},
           'pos_weight': weight, 'checks': [], 'best': None}
    every = max(1, (len(ex) // args.batch) // 2)
    step, began, losses = 0, time.monotonic(), []
    for epoch in range(args.epochs):
        random.shuffle(ex)
        # batches hold one task each so pair and single inputs are not padded together
        by = {t: [e for e in ex if e[1] == t] for t in TASKS + ('keep',)}
        batches = [b[a:a + args.batch] for b in by.values() for a in range(0, len(b), args.batch)]
        random.shuffle(batches)
        for b in batches:
            net.train()
            task = b[0][1]
            y = torch.tensor([v for _, _, v in b])
            if task == 'keep':
                pairs = [(r['first'], r['second']) for r, _, _ in b]
                loss = torch.nn.functional.mse_loss(net(**batch_tensors(pairs, tok, torch)).logits[:, 0], y)
            else:
                logits = net(**batch_tensors([inputs(r, task, args.prep) for r, _, _ in b], tok, torch)).logits[:, LOGIT[task]]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(weight[task]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc + head, 1.)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(float(loss)); step += 1
            if step % every == 0 or step == len(batches) * args.epochs:
                m, _ = metrics(dev, decisions(score(net, tok, torch, dev, args.prep)))
                r1 = recall_at_1(net, tok, torch, recall_dev)[0]
                # selection: mean of the six save AUCs and recall@1, so a save gain cannot buy a recall loss
                check = {'step': step, 'epoch': epoch + 1, 'loss': float(np.mean(losses[-every:])),
                         'save_auc': dev_score(m), 'recall_at_1': r1, 'dev_score': (6 * dev_score(m) + r1) / 7,
                         'minutes': (time.monotonic() - began) / 60}
                log['checks'].append(check)
                print(check, flush=True)
                if not log['best'] or check['dev_score'] > log['best']['dev_score']:
                    log['best'] = check
                    net.save_pretrained(folder)
                (RUN / f'train-{args.name}.json').write_text(json.dumps(log, indent=1))
            if args.steps and step >= args.steps:
                return
    net = load(torch, folder)
    data = gold('selection')
    m, t = metrics(data, decisions(score(net, tok, torch, data, args.prep)))
    log['gold_selection'] = {'thresholds': t, 'metrics': m}
    (RUN / f'train-{args.name}.json').write_text(json.dumps(log, indent=1))
    show(m)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('baseline')
    t = sub.add_parser('train')
    t.add_argument('--name', required=True)
    t.add_argument('--prep', choices=('r4b', 'full'), default='r4b')
    t.add_argument('--maxlen', type=int, default=128)
    t.add_argument('--epochs', type=int, default=3)
    t.add_argument('--batch', type=int, default=8)
    t.add_argument('--freeze', type=int, default=9)
    t.add_argument('--encoder-lr', type=float, default=1e-5)
    t.add_argument('--head-lr', type=float, default=5e-5)
    t.add_argument('--seed', type=int, default=5)
    t.add_argument('--keep-recall', action='store_true')
    t.add_argument('--steps', type=int, default=0, help='stop early (smoke test)')
    args = ap.parse_args()
    {'baseline': baseline, 'train': train}[args.cmd](args)


if __name__ == '__main__':
    main()
