"""Not part of the upstream change. FP8 weights + activations + KV cache, the recipe of
examples/quantization_kv_cache/llama3_fp8_kv_example.py, on one installed llm-compressor.
usage: ema_exp.py <tag> <model> <samples> <seq_len> <eval_windows>"""
import json, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import llmcompressor.observers.min_max as mm
from compressed_tensors.offload import update_offload_parameter
from llmcompressor import oneshot

tag, model_id, samples, seq_len, windows = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
dev = "cuda" if torch.cuda.is_available() else "cpu"
TYPE, SEED = os.environ.get("QTYPE", "float"), int(os.environ.get("SEED", "0"))
QMAX = {"float": 448, "int": 127.5}[TYPE]
RECIPE = """
quant_stage:
    quant_modifiers:
        QuantizationModifier:
            ignore: ["lm_head"]
            config_groups:
                group_0:
                    weights: {num_bits: 8, type: TYPE, strategy: WSTRAT, dynamic: false, symmetric: true}
                    input_activations: {num_bits: 8, type: TYPE, strategy: tensor, dynamic: false, symmetric: true}
                    targets: ["Linear"]
            kv_cache_scheme: {num_bits: 8, type: TYPE, strategy: tensor, dynamic: false, symmetric: true}
""".replace("TYPE", TYPE).replace("WSTRAT", {"float": "tensor", "int": "channel"}[TYPE])
owner, ranges = {}, {}
attach, update = mm.MinMaxObserver.attach, mm.MinMaxObserver.update_statistics_from_observed
def spy_attach(self, module):
    owner[id(self)] = (module, self.base_name, self)
    return attach(self, module)
def spy_update(self, x):  # the ranges the observer averages, before averaging
    ranges.setdefault(id(self), []).append(torch.stack((x.amin(), x.amax())).double().cpu())
    return update(self, x)
mm.MinMaxObserver.attach, mm.MinMaxObserver.update_statistics_from_observed = spy_attach, spy_update

@torch.no_grad()
def ppl(model, ids):
    model.to(dev)
    loss = n = 0
    for i in range(windows):
        w = ids[:, i * 512 : (i + 1) * 512].to(dev)
        logits = model(w).logits[0, :-1].float()
        loss += torch.nn.functional.cross_entropy(logits, w[0, 1:], reduction="sum").item()
        n += w.shape[1] - 1
    return math.exp(loss / n)

def controls(model, ids):
    # the scales must matter in this forward pass. The model may be offloaded, where an in-place
    # change of the attribute only changes a temporary copy.
    for bases in (("k", "v"), ("input",)):
        saved = []
        for m in model.modules():
            for b in bases:
                if getattr(m, f"{b}_scale", None) is not None:
                    old = getattr(m, f"{b}_scale").detach().clone()
                    saved.append((m, f"{b}_scale", old))
                    update_offload_parameter(m, f"{b}_scale", old * 0.05)
        broken = ppl(model, ids)
        for m, name, old in saved:
            update_offload_parameter(m, name, old)
        print(f"[{tag}] control, {'/'.join(bases)} scales x0.05 ({len(saved)}): ppl {broken:.4f}")
    print(f"[{tag}] restored: ppl {ppl(model, ids):.4f}")

def main():
    t = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids
    dense = ppl(model, ids)
    torch.manual_seed(SEED)  # same calibration order for main and fix
    oneshot(model=model, tokenizer=tok, dataset="perfectblend", splits=f"train[:{samples}]", recipe=RECIPE,
            max_seq_length=seq_len, num_calibration_samples=samples)
    names = {m: n for n, m in model.named_modules()}
    err = {"input": [], "k": [], "v": []}
    rows = []
    for key, hist in ranges.items():
        module, base, _ = owner[key]
        if base == "weight":  # observed once, not averaged
            continue
        ema = hist[0]
        for r in hist[1:]:
            ema = 0.99 * ema + 0.01 * r
        ref = ema.abs().max().item() / QMAX
        got = getattr(module, f"{base}_scale").item()
        err[base].append(got / ref - 1)
        rows.append((names.get(module), base, len(hist), hist[0].abs().max().item(), ref * QMAX, got * QMAX))
    print(f"[{tag}] {TYPE}8 seed={SEED} {model_id} {dev} samples={samples} seq_len={seq_len} observers={len(rows)} first ranges {sum(r[3] for r in rows):.6f}")
    for b, e in err.items():
        if e:
            e = torch.tensor(e, dtype=torch.double)
            print(f"[{tag}] {b:5} scales: n={len(e)} |error| median {100*e.abs().median():.2f}% max {100*e.abs().max():.2f}% "
                  f"too small by >1%: {(e < -.01).sum()} too large by >1%: {(e > .01).sum()}")
    q = ppl(model, ids)
    print(f"[{tag}] ppl bf16 {dense:.4f} quantized {q:.4f} (wikitext-2 test, {windows} windows of 512)")
    if SEED == 0:
        controls(model, ids)
    print(f"[{tag}] {time.time()-t:.0f} s")
    json.dump(rows, open(f"scales_{tag}.json", "w"))

if __name__ == "__main__":
    main()
