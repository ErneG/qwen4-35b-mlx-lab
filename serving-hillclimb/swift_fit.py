"""Train independent attention adapters on the verified Swift MLX model."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from swift_draft import DEST, HERE, REV, guard, mx, require, swift_target
from swift_examples import examples

import mlx.nn as nn
import mlx.optimizers as optim
from jinja2 import Environment
from tokenizers import Tokenizer

sys.path.insert(0, str(HERE.parent / "think-eff"))
import te

RANK = 8
LR = 0.0001


def batches():
    folder = DEST / "tokenizer-compat"
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = Environment().from_string((folder / "chat_template.jinja").read_text()
                                         .replace("{%- generation -%}", "").replace("{%- endgeneration -%}", ""))
    def encode(example):
        prompt, answer = example.render(template)
        ids, labels = [tok.encode(text, add_special_tokens=False).ids for text in (prompt, answer)]
        require(len(ids)+len(labels) <= 2048 and labels[-1] == tok.token_to_id("<|im_end|>"), "Bad sequence")
        return mx.array([ids + labels[:-1]]), mx.array(labels)
    return {key: [encode(ex) for ex in group] for key, group in examples().items()}


def probs(model, x, labels):
    scores = model(x).logits[0, -len(labels):].astype(mx.float32)
    return scores - mx.logsumexp(scores, axis=-1, keepdims=True)


def objective(model, x, labels):
    return -mx.take_along_axis(probs(model, x, labels), labels[:, None], axis=-1).mean()


def evaluate(lm, rows, base=None):
    total = nll = kl = 0
    teacher = []
    for i, (x, y) in enumerate(rows):
        lp = probs(lm, x, y)
        nll -= mx.take_along_axis(lp, y[:, None], axis=-1).sum().item()
        total += len(y)
        if base is None:
            teacher.append(lp)
        else:
            kl += (mx.exp(base[i]) * (base[i] - lp)).sum().item()
    require(math.isfinite(nll + kl), "Nonfinite metric")
    return dict(nll=nll/total, kl=kl/total, tokens=total), teacher


def main(out):
    guard(True)
    out.mkdir(exist_ok=False, parents=True)
    data = batches()
    lm = swift_target()
    report = dict(revision=REV, rank=RANK, lr=LR, scale=2, seed=681,
                  data_sha256=hashlib.sha256(repr(examples()).encode()).hexdigest(), runs={})
    te.LK.train_mode(True)
    try:
        for name, group in data.items():
            guard()
            train, test = group[:-4], group[-4:]
            control, teacher = evaluate(lm, test)
            wrapped = te.wrap(lm, RANK, 2.0, 681)
            require(len(wrapped) == 130, "Expected attention modules only")
            try:
                optimizer = optim.Adam(learning_rate=LR)
                grad = nn.value_and_grad(lm, objective)
                for step, (x, y) in enumerate(train):
                    guard()
                    start = time.monotonic()
                    loss, grads = grad(lm, x, y)
                    optimizer.update(lm, grads)
                    mx.eval(loss, lm.trainable_parameters(), optimizer.state)
                    require(math.isfinite(loss.item()), "Nonfinite loss")
                    print(name, step+1, round(loss.item(), 4), round(time.monotonic()-start, 2), flush=True)
                candidate, _ = evaluate(lm, test, teacher)
                te.LK.save_adapter(wrapped, out/name, RANK, {"swift_revision": REV, "task": name})
                digest = hashlib.sha256((out/name/"adapter_model.safetensors").read_bytes()).hexdigest()
                report["runs"][name] = dict(train=len(train), validation=len(test), before=control,
                                            after=candidate, sha256=digest)
                print(name, report["runs"][name], flush=True)
                (out/"training.json").write_text(json.dumps(report, indent=2)+"\n")
            finally:
                te.LK.unwrap(wrapped)
            restored, _ = evaluate(lm, test, teacher)
            require(abs(restored["kl"]) < 1e-6, "Base restore failed")
            del teacher, wrapped, grad, optimizer, grads
            mx.clear_cache()
    finally:
        te.LK.train_mode(False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
