"""Counterfactual tests for the associative recall circuit (two-layer model)."""
import argparse
import json
from pathlib import Path
from contextlib import contextmanager
import torch
from src.data import AssociativeRecallDataset
from src.model import AssociativeRecallTransformer


@contextmanager
def hooked(module, fn, pre=False):
    handle = (module.register_forward_pre_hook(fn) if pre
              else module.register_forward_hook(fn))
    try:
        yield
    finally:
        handle.remove()


def head_slice(block, head):
    return slice(head * block.d_head, (head + 1) * block.d_head)


@torch.no_grad()
def analyze(model, tokens, targets):
    """Use paired counterfactuals: swap queried key with next key cyclically."""
    model.eval()
    b = torch.arange(len(tokens), device=tokens.device)
    keys = tokens[:, :-1:2]
    values = tokens[:, 1:-1:2]
    matched = (keys == tokens[:, -1:]).long().argmax(-1)
    other = (matched + 1) % keys.shape[1]
    alternative = values[b, other]
    corrupt = tokens.clone()
    corrupt[b, 2 * matched] = keys[b, other]
    corrupt[b, 2 * other] = keys[b, matched]
    assert torch.equal(corrupt[:, 1:-1:2], values)
    assert torch.equal(corrupt[:, -1], tokens[:, -1])
    assert torch.equal(values[b, matched], targets)
    assert (alternative != targets).all()
    value_pos = slice(1, -1, 2)
    key_pos = slice(0, -1, 2)
    result = {}
    def record(name, logits):
        logits = logits[:, -1]
        pred = logits.argmax(-1)
        result[name] = dict(clean_accuracy=(pred == targets).float().mean().item(),
                            swapped_accuracy=(pred == alternative).float().mean().item(),
                            margin=(logits[b, targets] - logits[b, alternative]).mean().item())
    cache = {}
    def capture(name):
        def hook(module, inputs, output):
            cache[name] = output.detach().clone()
        return hook
    def capture_input(name):
        def hook(module, inputs):
            cache[name] = inputs[0].detach().clone()
        return hook
    first, second = model.blocks
    with hooked(first, capture('residual')), hooked(first.W_o, capture_input('head_output'), pre=True), hooked(second.W_k, capture('keys')), hooked(second.W_v, capture('values')), hooked(second.W_q, capture('queries')), hooked(second.W_o, capture_input('second_heads'), pre=True):
        clean_logits = model(tokens)
    record('clean', clean_logits)
    record('swapped', model(corrupt))
    # Zero each head's weighted value output BEFORE W_o; shared bias stays intact.
    for layer, block in enumerate(model.blocks):
        for head in range(block.num_heads):
            def zero(module, inputs):
                z = inputs[0].clone()
                z[..., head_slice(block, head)] = 0
                return (z,)
            with hooked(block.W_o, zero, pre=True):
                record(f'zero_L{layer}_H{head}', model(tokens))
        def zero_all(module, inputs):
            return (torch.zeros_like(inputs[0]),)
        with hooked(block.W_o, zero_all, pre=True):
            record(f'zero_L{layer}_all', model(tokens))
    # Compare the hypothesized pair with the other two heads.
    if first.num_heads == 4:
        for group in [(1, 3), (0, 2)]:
            def zero_group(module, inputs):
                z = inputs[0].clone()
                for h in group:
                    z[..., head_slice(first, h)] = 0
                return (z,)
            with hooked(first.W_o, zero_group, pre=True):
                record('zero_L0_H'+ '_H'.join(map(str,group)), model(tokens))
    # Patch donor activations into counterfactual run, at fixed positions.
    def patch(module, donor, positions, features=slice(None), pre=False):
        def apply(z):
            z = z.clone()
            z[:, positions, features] = donor[:, positions, features]
            return z
        return hooked(module, (lambda m, a: (apply(a[0]),)) if pre
                      else (lambda m, a, o: apply(o)), pre)
    for name, pos in [('values', value_pos), ('keys', key_pos), ('query', slice(-1,None)), ('all', slice(None))]:
        with patch(first, cache['residual'], pos):
            record('patch_L0_residual_'+name, model(corrupt))
    for head in range(first.num_heads):
        with patch(first.W_o, cache['head_output'], value_pos, head_slice(first, head), pre=True):
            record(f'patch_L0_H{head}_values', model(corrupt))
    with patch(first.W_o, cache['head_output'], value_pos, pre=True):
        record('patch_L0_all_heads_values', model(corrupt))
    if first.num_heads == 4:
        for group in [(1, 3), (0, 2)]:
            def patch_group(module, inputs):
                z = inputs[0].clone()
                for h in group:
                    s = head_slice(first, h)
                    z[:, value_pos, s] = cache['head_output'][:, value_pos, s]
                return (z,)
            with hooked(first.W_o, patch_group, pre=True):
                record('patch_L0_H' + '_H'.join(map(str,group))+'_values', model(corrupt))
    # QK vs OV: patch only projected keys or values of L1, at value positions.
    with patch(second.W_k, cache['keys'], value_pos):
        record('patch_L1_K_values', model(corrupt))
    with patch(second.W_v, cache['values'], value_pos):
        record('patch_L1_V_values', model(corrupt))
    with patch(second.W_k, cache['keys'], value_pos), patch(second.W_v, cache['values'], value_pos):
        record('patch_L1_KV_values', model(corrupt))
    # Direct QK score difference; direct OV logit contribution (excludes MLP mediation).
    diagnostics = []
    for head in range(second.num_heads):
        s = head_slice(second, head)
        q = cache['queries'][:, -1, s]
        k = cache['keys'][:, value_pos, s]
        scores = (k * q[:, None]).sum(-1) / second.d_head**0.5
        # map weighted head output to residual, then unembed without biases
        write = cache['second_heads'][:, -1, s] @ second.W_o.weight[:, s].T
        direct = write @ model.lm_head.weight.T
        diagnostics.append(dict(head=head, qk_margin=(scores[b, matched]-scores[b, other]).mean().item(),
                                direct_ov_margin=(direct[b, targets]-direct[b, alternative]).mean().item()))
    # Sanity: transplant all L0 residuals, clean logits must be reproduced.
    with patch(first, cache['residual'], slice(None)):
        assert torch.allclose(model(corrupt), clean_logits, atol=1e-5, rtol=1e-5)
    return {'interventions': result, 'diagnostics': diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/model_2layers.pt')
    parser.add_argument('--n-examples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=200000)
    parser.add_argument('--n-keys', type=int, default=32)
    parser.add_argument('--n-values', type=int, default=32)
    parser.add_argument('--n-pairs', type=int, default=4)
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--num-heads', type=int, default=4)
    parser.add_argument('--output', default='results/circuit.json')
    args = parser.parse_args()
    if args.n_pairs < 2 or args.n_examples < 1:
        parser.error('Need at least two pairs and one example.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AssociativeRecallTransformer(args.n_keys+args.n_values, 2*args.n_pairs+1, args.d_model, args.num_heads, 2).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state.get('model_state_dict',state))
    ds = AssociativeRecallDataset(args.n_examples,args.n_keys,args.n_values,args.n_pairs,args.seed)
    x,y = zip(*(ds[i] for i in range(len(ds))))
    results = analyze(model, torch.stack(x).to(device), torch.stack(y).to(device))
    results['config'] = vars(args)
    results['torch_version'] = str(torch.__version__)
    path = Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
