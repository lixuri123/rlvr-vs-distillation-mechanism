"""Pass@K estimates, observed bins and exact zero-hit upper confidence bound."""
from math import comb

BINS = ((0,0),(1,4),(5,16),(17,64),(65,128),(129,256))


def bin_label(correct, n):
    if not 0 <= correct <= n <= 256 or n < 1:
        raise ValueError('expected 0 <= correct <= samples <= 256')
    for lo, hi in BINS:
        if lo <= correct <= min(hi,n):
            return f'[{lo}]' if lo == min(hi,n) else f'[{lo}-{min(hi,n)}]'
    raise AssertionError('unreachable')


def pass_at_k(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError('invalid count or K')
    return 1.0 - (comb(n-c,k) / comb(n,k) if n-c >= k else 0.0)


def zero_upper_bound(n, alpha=0.05):
    return 1.0 - alpha ** (1.0 / n)
