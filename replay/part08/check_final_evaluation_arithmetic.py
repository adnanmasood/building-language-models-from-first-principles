import math
# 1. Verify exact parameter-count gap from 2048 vs 1024 learned positions
params_p8, params_g2 = 125226240, 124439808
assert params_p8 - params_g2 == (2048 - 1024) * 768 == 786432
# 2. Verify hypothetical BPB and HellaSwag length-normalization worked examples
toy_bpb = ((60.0 * math.log(2)) / math.log(2)) / 50
assert abs(toy_bpb - 1.20) < 1e-12
assert (-24.0 > -30.0) and ((-30.0 / 20) > (-24.0 / 10))
# 3. Verify matched FineWeb (970 docs) and TinyStories (1278 docs) BPB
fw_bytes, ts_bytes = 4648929, 999513
fw_p8 = (3685793.5679787532 / math.log(2)) / fw_bytes
fw_g2 = (3176246.968744482 / math.log(2)) / fw_bytes
ts_p8 = (804884.8340083675 / math.log(2)) / ts_bytes
ts_g2 = (582467.0374752019 / math.log(2)) / ts_bytes
assert abs(fw_p8 - 1.1438066923077093) < 1e-12
assert abs(fw_g2 - 0.9856798738905813) < 1e-12
assert abs(ts_p8 - 1.1617691400818282) < 1e-12
assert abs(ts_g2 - 0.8407317428055061) < 1e-12
# 4. Verify zero-shot HellaSwag (10,042 validation rows) counts and margins
n_hs = 10042
acc_p8, norm_p8 = 2661 / n_hs, 2713 / n_hs
acc_g2, norm_g2 = 2904 / n_hs, 3127 / n_hs
assert abs(acc_p8 - 0.2649870543716391) < 1e-12
assert abs(norm_p8 - 0.27016530571599284) < 1e-12
assert abs(acc_g2 - 0.2891854212308305) < 1e-12
assert abs(norm_g2 - 0.31139215295757816) < 1e-12
print(f"FineWeb BPB gap (p8 - gpt2): {fw_p8 - fw_g2:+.4f} ({fw_p8:.4f} vs {fw_g2:.4f})")
print(f"TinyStories BPB gap (p8 - gpt2): {ts_p8 - ts_g2:+.4f} ({ts_p8:.4f} vs {ts_g2:.4f})")
print(f"HellaSwag raw gap: {2661 - 2904:+d} rows ({(acc_p8 - acc_g2) * 100:+.2f} pp)")
print(f"HellaSwag norm gap: {2713 - 3127:+d} rows ({(norm_p8 - norm_g2) * 100:+.2f} pp)")
