#!/usr/bin/env python3
"""GGUF tensor-type census via HTTP range requests (header only).
usage: python3 -I gguf_census.py <url-or-path> [...]"""
import collections
import re
import struct
import sys
import urllib.request

T = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
     12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
     20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
     29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4'}
BLK = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q4_0': (32, 18), 'Q4_1': (32, 20), 'Q5_0': (32, 22),
       'Q5_1': (32, 24), 'Q8_0': (32, 34), 'Q2_K': (256, 84), 'Q3_K': (256, 110), 'Q4_K': (256, 144),
       'Q5_K': (256, 176), 'Q6_K': (256, 210), 'IQ2_XXS': (256, 66), 'IQ2_XS': (256, 74), 'IQ3_XXS': (256, 98),
       'IQ1_S': (256, 50), 'IQ4_NL': (32, 18), 'IQ3_S': (256, 110), 'IQ2_S': (256, 82), 'IQ4_XS': (256, 136),
       'IQ1_M': (256, 56), 'MXFP4': (32, 17), 'TQ1_0': (256, 54), 'TQ2_0': (256, 66)}


class R:
    def __init__(s, src):
        s.src = src
        s.buf = b''
        s.pos = 0
        s.local = not src.startswith('http')
        if s.local:
            s.f = open(src, 'rb')

    def fill(s, n):
        while len(s.buf) - s.pos < n:
            off = len(s.buf)
            ln = 4 << 20
            if s.local:
                s.f.seek(off)
                d = s.f.read(ln)
            else:
                rq = urllib.request.Request(s.src, headers={'Range': f'bytes={off}-{off + ln - 1}'})
                d = urllib.request.urlopen(rq, timeout=60).read()
            if not d:
                raise EOFError
            s.buf += d

    def read(s, n):
        s.fill(n)
        d = s.buf[s.pos:s.pos + n]
        s.pos += n
        return d

    def u(s, f):
        return struct.unpack('<' + f, s.read(struct.calcsize(f)))[0]

    def str(s):
        return s.read(s.u('Q')).decode('utf8', 'replace')


def val(r, t):
    sz = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    if t in sz:
        return r.u(sz[t])
    if t == 8:
        return r.str()
    if t == 9:
        et = r.u('I')
        n = r.u('Q')
        return [val(r, et) for _ in range(n)]
    raise ValueError(t)


def census(src):
    r = R(src)
    assert r.read(4) == b'GGUF'
    r.u('I')
    nt = r.u('Q')
    nk = r.u('Q')
    kv = {}
    for _ in range(nk):
        k = r.str()
        t = r.u('I')
        v = val(r, t)
        kv[k] = v if not isinstance(v, list) else f'<array {len(v)}>'
    ts = []
    for _ in range(nt):
        n = r.str()
        nd = r.u('I')
        dims = [r.u('Q') for _ in range(nd)]
        ty = r.u('I')
        r.u('Q')
        ts.append((n, dims, T.get(ty, f'?{ty}')))
    return kv, ts


def cat(n):
    if n == 'token_embd.weight':
        return 'embed'
    if n == 'output.weight':
        return 'lm_head'
    if re.search(r'nextn|mtp', n):
        return 'mtp'
    if re.search(r'_exps|chexps', n):
        return 'experts'
    if re.search(r'_shexp', n):
        return 'shared_expert'
    if re.search(r'attn_|ssm_|linear_attn', n):
        return 'attn/ssm'
    if re.search(r'ffn_', n):
        return 'ffn'
    return 'other'


if __name__ == '__main__':
    for src in sys.argv[1:]:
        kv, ts = census(src)
        print('=====', src.rsplit('/', 1)[-1].split('?')[0])
        for k, v in kv.items():
            if re.search(r'general\.(architecture|name|file_type)|block_count|expert_count|expert_used|embedding_length'
                         r'|head_count|nextn|dflash|mtp|dspark|context_length|feed_forward_length|expert_feed', k):
                print(' ', k, v)
        agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
        for n, d, t in ts:
            ne = 1
            for x in d:
                ne *= x
            b, sz = BLK.get(t, (1, 0))
            a = agg[cat(n)][t]
            a[0] += 1
            a[1] += ne // b * sz
        tot = 0
        for c, m in sorted(agg.items()):
            print(f'  [{c}]', ', '.join(f'{t}:{v[0]}t/{v[1] / 1e6:.0f}MB'
                                        for t, v in sorted(m.items(), key=lambda x: -x[1][1])))
            tot += sum(v[1] for v in m.values())
        print('  total tensor MB', round(tot / 1e6))
