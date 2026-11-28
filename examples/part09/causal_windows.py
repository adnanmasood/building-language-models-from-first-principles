"""Print a tiny causal-mask example using the implementation in the chapter."""
from drm.models.attention_banded import banded_causal_mask


def allowed(mask, query):
    return mask[query].nonzero().flatten().tolist()


def main():
    length = 8
    query = 5
    dense = allowed(banded_causal_mask(length, length), query)
    local = allowed(banded_causal_mask(length, 3), query)
    assert dense == [0, 1, 2, 3, 4, 5]
    assert local == [3, 4, 5]
    print(f'query index: {query} (zero based)')
    print(f'dense causal keys: {dense}')
    print(f'local causal keys, window 3: {local}')


if __name__ == '__main__':
    main()
