# Hypothetical teaching device only; NOT DGX Spark specs or measured traffic.
bandwidth_gb_s = 100.0
compute_peak_tflop_s = 100.0
intensity_flop_per_byte = 100.0
bandwidth_bytes_s = bandwidth_gb_s * 1e9
compute_peak_flop_s = compute_peak_tflop_s * 1e12
bandwidth_ceiling_flop_s = bandwidth_bytes_s * intensity_flop_per_byte
bandwidth_ceiling_tflop_s = bandwidth_ceiling_flop_s / 1e12
attainable_tflop_s = min(compute_peak_tflop_s, bandwidth_ceiling_tflop_s)
ridge_point_flop_per_byte = compute_peak_flop_s / bandwidth_bytes_s
assert bandwidth_ceiling_tflop_s == 10.0
assert attainable_tflop_s == 10.0
assert ridge_point_flop_per_byte == 1000.0
regime = "bandwidth-limited" if intensity_flop_per_byte < ridge_point_flop_per_byte else "compute-limited"
print(f"bandwidth ceiling at I={intensity_flop_per_byte:.0f}: {bandwidth_ceiling_tflop_s:.1f} TFLOP/s")
print(f"attainable bound: {attainable_tflop_s:.1f} TFLOP/s ({regime})")
print(f"ridge point: {ridge_point_flop_per_byte:.1f} FLOP/byte")
