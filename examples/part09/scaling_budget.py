"""Check the teaching arithmetic and exact whole-update Part 9 budgets."""
from math import log2


def ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def main():
    targets_per_update = 131_072
    anchor_params = 125_226_240
    anchor_updates = 763
    counts = [9_915_520, 18_129_152, 30_732_672, 45_695_488, 77_788_160, anchor_params]
    updates = [ceil_div(anchor_updates * n, anchor_params) for n in counts]
    warmups = [ceil_div(100 * n, anchor_params) for n in counts]
    totals = [u * targets_per_update for u in updates]
    assert updates == [61, 111, 188, 279, 474, 763]
    assert warmups == [8, 15, 25, 37, 63, 100]
    assert sum(totals[:-1]) == 145_883_136
    target = ceil_div(anchor_updates * 355_871_744, anchor_params) * targets_per_update
    assert target == 284_295_168
    print('ladder updates:', updates)
    print('ladder warmup updates:', warmups)
    print('ladder targets:', totals)
    print(f'new targets if the existing anchor is reused: {sum(totals[:-1]):,}')
    print(f'forecast target budget: {target:,}')

    # Hypothetical loss, using model size in units of one million parameters.
    # Four times as many parameters halves the loss above the floor here.
    loss = lambda millions: 1 + 4 / millions ** 0.5
    assert loss(4) == 3 and loss(16) == 2
    print(f'toy loss at 4M: {loss(4):.1f}; at 16M: {loss(16):.1f}')
    bits = -log2(0.5) - log2(0.25)
    assert bits == 3
    print(f'toy sequence: {bits:.0f} bits over 2 source bytes = {bits / 2:.1f} BPB')


if __name__ == '__main__':
    main()
