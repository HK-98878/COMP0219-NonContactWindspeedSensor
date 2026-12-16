import time
from wind_model import load_config, angle_to_speed

config = load_config()

angle = 30
iterations = 10000

# Warm up
for _ in range(100):
    angle_to_speed(angle, config)

# Benchmark
start = time.perf_counter()

for _ in range(iterations):
    speed = angle_to_speed(angle, config)

end = time.perf_counter()

total_time = end - start
average_time = total_time / iterations

print(f"Wind speed: {speed:.3f} m/s")
print(f"Number of iterations: {iterations}")
print(f"Total time: {total_time:.6f} s")
print(f"Average latency: {average_time * 1000:.6f} ms")
print(f"Average latency: {average_time * 1e6:.3f} us")
print(f"Calculations per second: {1 / average_time:.0f}")