import math
# 1. Vocabulary random baseline and toy worked examples
vocab_size = 50257
random_nats = math.log(vocab_size)
assert abs(random_nats - 10.8249) < 1e-4
toy_losses = [6.0, 4.0, 5.0, 3.0]
toy_w3 = [sum(toy_losses[max(0, i - 2) : i + 1]) / min(i + 1, 3) for i in range(len(toy_losses))]
assert toy_w3 == [6.0, 5.0, 5.0, 4.0]
toy_bpb = (69.31471805599453 / math.log(2)) / 100
assert abs(toy_bpb - 1.0) < 1e-9
# 2. Verify fixed 32-document FineWeb monitoring BPB at steps 500 and 3500
source_bytes = 111361
bpb_500 = (125038.83659130603 / math.log(2)) / source_bytes
bpb_3500 = (84557.37940734522 / math.log(2)) / source_bytes
assert abs(bpb_500 - 1.6198930457593115) < 1e-12
assert abs(bpb_3500 - 1.0954509383136242) < 1e-12
# 3. Verify retained milestone target counts and active-update time conversion
targets_per_update = 131072
milestones = {step: step * targets_per_update for step in (763, 2289, 3815)}
assert milestones == {763: 100007936, 2289: 300023808, 3815: 500039680}
targets_per_param = milestones[3815] / 125226240
active_sec = 16298.049535535421
hours = int(active_sec // 3600)
minutes = int((active_sec % 3600) // 60)
seconds = active_sec % 60
assert (hours, minutes) == (4, 31) and abs(seconds - 38.0495) < 1e-3
print(f"ln(50257)={random_nats:.3f} nats, toy_w3={toy_w3}")
print(f"monitoring BPB: step 500={bpb_500:.4f}, step 3500={bpb_3500:.4f}")
print(f"500M targets/param={targets_per_param:.3f}, active update sum={hours}h {minutes}m {seconds:.1f}s")
