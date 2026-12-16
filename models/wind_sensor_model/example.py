from wind_model import load_config, angle_to_speed

config = load_config()

angles = [0, 5, 10, 20, 30, 45, 60]

for angle in angles:
    speed = angle_to_speed(angle, config)
    print(f"Angle: {angle:2d}° | Wind speed: {speed:.2f} m/s")