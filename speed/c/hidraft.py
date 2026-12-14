"""Target-guided DFlash2 replay. Only committed target tokens advance the trace."""
import argparse
import json
import random
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

from batch_verify import fingerprint, guard, load_model, require
from draft_trace import BASE, DRAFT_DIGEST, digest
from work_quality import panel

BUDGET = 2047
PAGE = 64
LOCAL = 512
QUERIES = 8
BLOCK = 8
FAR_PAGES = (BUDGET-LOCAL)//PAGE
RECENT = BUDGET-FAR_PAGES*PAGE


def layout(length, selected):
    """Fill unused slots with the latest tokens. Preserve chronological page order."""
    require(length >= 0, "Invalid prefix length")
    if length <= BUDGET:
        require(not selected, "Unexpected pages for short prefix")
        return list(range(length))
    start = length - RECENT
    require(len(selected)==FAR_PAGES and len(set(selected))==FAR_PAGES and
            all(type(p) is int and 0 <= p < start//PAGE for p in selected), "Invalid page selection")
    return [i for p in sorted(selected) for i in range(p*PAGE, (p+1)*PAGE)] + list(range(start,length))


def score(mx, q, k, scale):
    # Reconstruct the dense target QK scores, including the causal mask on every query.
    # This layer can use sparse attention in its own forward. Never change its mask.
    _, heads, depth, width = q.shape
    _, groups, length, _ = k.shape
    require(depth == QUERIES and heads % groups == 0, "Invalid scoring geometry")
    query = q.reshape(1,groups,-1,width).astype(mx.float32)
    logits = (query @ k.astype(mx.float32).swapaxes(-1,-2)) * scale
    logits = logits.reshape(heads,depth,length)
    causal = mx.arange(length)[None,:] <= mx.array(query_positions(length))[:,None]
    mass = mx.softmax(mx.where(causal,logits,-float("inf")), axis=-1, precise=True).sum(axis=(0,1))
    available = (length-RECENT)//PAGE
    values = mass[:available*PAGE].reshape(available,PAGE).sum(axis=1)
    # A stable ordering also makes zero-score ties reproducible.
    return mx.argsort(-values)[:FAR_PAGES]


def query_positions(length):
    require(length >= QUERIES, "Insufficient target context")
    return list(range(length-QUERIES, length))


def check_prefix(length, bank_length, key_length):
    require(length == bank_length == key_length and length > BUDGET, "Trace alignment error")


def load_draft(lm):
    import mlx.core as mx
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    require(digest(BASE/"model.safetensors")==DRAFT_DIGEST, "Expected original DFlash2")
    # As in speed/b/mlx_probe.py, the installed config rejects causal blocks but
    # the shared attention class implements them. Restore before constructing layers.
    params = json.loads((BASE/"config.json").read_text())
    require(params["is_causal"] is True, "Expected causal draft")
    config = DFlash2Config.from_dict(dict(params,is_causal=False))
    config.is_causal = True
    draft = DFlash2DraftModel(config)
    weights = draft.sanitize(mx.load(str(BASE/"model.safetensors")))
    require(len(weights)==81, "Incomplete DFlash2 weights")
    draft.load_weights(list(weights.items()),strict=True)
    require(draft.config.block_size==BLOCK and draft.config.sliding_window==BUDGET+1
            and len(draft.layers)==5 and all(l.self_attn.is_sliding and l.self_attn.is_causal for l in draft.layers),
            "Wrong draft geometry")
    draft.eval()
    draft.bind(lm)
    return draft


def make_bank(mx, draft, hidden):
    context = draft.hidden_norm(draft.fc(hidden))
    pairs = draft._project_context_kv(context)
    if pairs is None:
        pairs = [layer.self_attn._project_kv(context) for layer in draft.layers]
    return mx.concatenate([t for kv in pairs for t in kv], axis=-1)


def propose(mx, draft, bank, token, offset=0):
    """Pass the selected unrotated KV rows into the original draft layers."""
    anchor = mx.array([token], dtype=mx.int32)
    masks = mx.full((1,BLOCK-1), int(draft.config.mask_token_id),dtype=mx.int32)
    x = draft._embed_input_tokens(mx.concatenate([anchor[:,None],masks],axis=1))
    cache = draft.make_cache()
    chunks = mx.split(bank, 2*len(cache),axis=-1)
    for i, layer in enumerate(draft.layers):
        cache[i].offset = offset
        # The layer reads only the length of x_ctx when projected_context is set.
        x = layer(x, bank, draft.rope, cache[i], tuple(chunks[2*i:2*i+2]))
    x = draft.norm(x)[:,1:]
    return draft.candidate_selector.select(x, draft._logits(x), anchor, None).astype(mx.int32)


def accepted(proposals, actual):
    for i, (a,b) in enumerate(zip(proposals,actual)):
        if a != b:
            return i
    return min(len(proposals),len(actual))


def replay(emitted, proposals):
    """Compare only after drafting. Skip positions consumed by a prior round."""
    require(len(emitted) == len(proposals) >= BLOCK, "Incomplete trace")
    kept, rounds = [], []
    cursor = 0
    for i, proposal in enumerate(proposals):
        require(len(proposal) == BLOCK-1, "Wrong proposal length")
        n = accepted(proposal, emitted[i+1:i+BLOCK])
        if i+BLOCK <= len(emitted):
            kept.append(n)
        if i == cursor:
            rounds.append(n+1)
            cursor += n+1
    require(cursor == len(emitted), "Uncommitted trace")
    return kept, rounds


def retrieval(tok, offset, records):
    _, prompt, expected = next(row for row in panel(offset) if row[0]=="cold")
    doc, question = prompt.rsplit("\n", 1)
    rng = random.Random(4632+offset)
    rows = doc.splitlines()
    require(len(rows)==400 and records>=400,"Unexpected retrieval set")
    rows.extend(f"Record {i} has code {rng.randrange(100000,1000000)}." for i in range(400,records))
    text = tok.apply_chat_template([dict(role="user",content="\n".join([*rows,question]))],
                                   tokenize=False,add_generation_prompt=True,reasoning_effort="low")
    encode = lambda x: tok.encode(x,add_special_tokens=False)
    ids = encode(text)
    spans = []
    for i in (17,205,390):
        begin = text.index(rows[i])
        first = len(encode(text[:begin]))
        last = len(encode(text[:begin+len(rows[i])]+"\n"))
        require(ids[first:last]==encode(rows[i]+"\n"), "Unstable record boundary")
        spans.append(set(range(first,last)))
    return ids,expected,spans


def run_case(mx, lm, tok, draft, ids, expected, spans, limit, host, chunk_size, full_control):
    from mlx_vlm.speculative.utils import speculative_hidden_state
    from bench import guard as memory_check, engine
    layers = [i for i,l in enumerate(lm.model.layers) if not l.is_linear]
    layer_id = layers[(len(layers)-1)//2]
    op = lm.model.layers[layer_id].self_attn
    original = type(op)._prepare_projected_qkv
    cache = lm.make_cache()
    query = keys = None
    def capture(obj, *args, **kwargs):
        nonlocal query, keys
        result = original(obj,*args,**kwargs)
        if obj is op:
            q, keys = result[:2]
            query = q[:,:,-QUERIES:] if query is None else mx.concatenate(
                [query,q[:,:,-QUERIES:]],axis=2)[:,:,-QUERIES:]
        return result

    layer_ids = list(draft.config.target_layer_ids)
    def forward(tokens):
        with patch.object(type(op), "_prepare_projected_qkv", capture):
            out = lm(mx.array([tokens]), cache=cache, capture_layer_ids=layer_ids, logits_to_keep=1)
        features = speculative_hidden_state("dflash",out)
        bonus = mx.argmax(out.logits[:,-1],axis=-1)
        bank = make_bank(mx,draft,features)
        mx.eval(features, bonus, bank, query, keys, [c.state for c in cache])
        require(query is not None and keys.shape[2]==cache[layer_id].offset, "Missing target keys")
        return int(bonus.item()), features, bank

    blocks, hidden = [], []
    for i in range(0,len(ids),chunk_size):
        guard(host)
        memory_check()
        token, h, block = forward(ids[i:i+chunk_size])
        blocks.append(block)
        if full_control or i+chunk_size > len(ids)-BUDGET:
            hidden.append(h)
        if i % 2048 == 0:
            print("prefill",i+len(ids[i:i+chunk_size]),len(ids),flush=True)
    bank = mx.concatenate(blocks,axis=1)
    context = mx.concatenate(hidden,axis=1)
    if not full_control:
        context = context[:,-BUDGET:]
    mx.eval(bank,context)
    del blocks,hidden
    require(bank.shape[1]==keys.shape[2]==len(ids)>BUDGET, "Long context required")
    # Validate that projected KV reuse reproduces the installed sliding-window proposal.
    window_cache = draft.make_cache()
    for entry in window_cache:
        entry.offset = len(ids)-context.shape[1]
    native = draft.draft_block(token,context,window_cache,BLOCK,lambda x:mx.argmax(x,axis=-1))
    control = propose(mx,draft,bank[:,-BUDGET:],token, len(ids)-BUDGET)
    require(mx.array_equal(native,control).item(), "Window replay failed native proposal check")
    del context, window_cache
    print("prefilled",len(ids),"native proposal matched",flush=True)
    eos = set(json.loads((engine.D/"generation_config.json").read_text())["eos_token_id"])
    emitted, audit = [], []
    modes = ["window","compact","selected"]
    target_time = 0.
    hits = {m:[0]*len(spans) for m in modes}
    for step in range(limit):
        if token in eos:
            break
        if step%8==0:
            guard(host)
            memory_check()
        emitted.append(token)
        length = len(ids)+step
        check_prefix(length, bank.shape[1], keys.shape[2])
        row = {}
        # Score before observing any later token. Record proposals at identical prefixes.
        for mode in modes if step%2==0 else modes[::-1]:
            start = time.perf_counter()
            offset = length-BUDGET if mode=="window" else 0
            if mode=="selected":
                pages = score(mx,query,keys,op.scale).tolist()
                selected = layout(length,pages)
                view = mx.take(bank,mx.array(selected),axis=1)
            else:
                view = bank[:,-BUDGET:]
            proposed = propose(mx,draft,view,token,offset)[0].tolist()
            row[mode] = (proposed, (time.perf_counter()-start)*1000)
            positions = set(selected) if mode=="selected" else range(length-BUDGET,length)
            for j,span in enumerate(spans):
                hits[mode][j] += int(all(i in positions for i in span))
        audit.append(row)
        start = time.perf_counter()
        token, _, new = forward([token])
        bank = mx.concatenate([bank,new],axis=1)
        mx.eval(bank)
        target_time += time.perf_counter()-start
    guard(host)
    memory_check()
    stats = {}
    for mode in modes:
        kept, rounds = replay(emitted, [row[mode][0] for row in audit])
        costs = [row[mode][1] for row in audit[2:]]
        stats[mode] = dict(rounds=len(rounds), round_lengths=rounds,
                           record_hits=hits[mode], committed_per_round=statistics.mean(rounds),
                           same_prefix_mean=statistics.mean(kept),accepted=kept,
                           median_ms=statistics.median(costs),min_ms=min(costs),max_ms=max(costs))
    close, = tok.encode("</think>",add_special_tokens=False)
    answer = tok.decode(emitted[emitted.index(close)+1:]).strip() if close in emitted else ""
    return dict(prompt=fingerprint(ids),tokens=len(ids),output=fingerprint(emitted),emitted=len(emitted),
                correct=answer==expected and token in eos,stopped=token in eos,layer=layer_id,
                native_window_match=True,bank_bytes=bank.nbytes, target_and_bank_s=target_time,stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--limit",type=int,default=96)
    parser.add_argument("--records",type=int,nargs="+",default=[400])
    parser.add_argument("--chunk",type=int,choices=[256,512],default=256)
    parser.add_argument("--full-control",action="store_true",
                        help="Use all prompt features for the initial native check as in the first replay.")
    parser.add_argument("--stock",action="store_true")
    args = parser.parse_args()
    require(BLOCK*2<=args.limit<=256 and 1<=len(args.records)<=6 and
            all(400<=n<=4200 for n in args.records),"Bad limits")
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    data = dict(draft=DRAFT_DIGEST,window=BUDGET,page=PAGE,queries=QUERIES,local=LOCAL,
                recent=RECENT, far_pages=FAR_PAGES, chunk=args.chunk, records=args.records,
                full_control=args.full_control,
                limit=args.limit, release=False,cases=[])
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            mx.clear_cache()
            guard(host)
            draft = load_draft(lm)
            for offset,records in enumerate(args.records,5):
                ids,answer,spans = retrieval(tok,offset,records)
                result = run_case(mx,lm,tok,draft,ids,answer,spans,args.limit,host,
                                  args.chunk,args.full_control)
                result.update(records=records,offset=offset)
                data["cases"].append(result)
                print(offset,result["correct"],{k:v["rounds"] for k,v in result["stats"].items()},flush=True)
                mx.clear_cache()
            guard(host)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    main()
