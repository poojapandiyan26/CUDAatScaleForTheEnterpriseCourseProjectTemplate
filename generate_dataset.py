#!/usr/bin/env python3
"""Generate a reproducible collection of binary PPM test images using Python's standard library."""
import argparse
import math
import os
import random


def generate_image(path, width, height, seed):
    rng = random.Random(seed)
    pixels = bytearray()
    phase = rng.random() * math.tau
    for y in range(height):
        for x in range(width):
            wave = 0.5 + 0.5 * math.sin(x * 0.035 + phase) * math.cos(y * 0.027 - phase)
            checker = ((x // 24) + (y // 24) + seed) % 2
            noise = rng.randrange(0, 24)
            red = max(0, min(255, int(40 + 170 * wave + noise)))
            green = max(0, min(255, int(35 + 150 * (1.0 - wave) + noise)))
            blue = max(0, min(255, int(45 + 150 * checker * wave + noise)))
            pixels.extend((red, green, blue))
    with open(path, "wb") as output:
        output.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        output.write(pixels)


def main():
    parser = argparse.ArgumentParser(description="Create sample PPM images for the CUDA project.")
    parser.add_argument("--output", default="data/input", help="Output directory (default: data/input)")
    parser.add_argument("--count", type=int, default=100, help="Number of images (default: 100)")
    parser.add_argument("--width", type=int, default=512, help="Image width (default: 512)")
    parser.add_argument("--height", type=int, default=512, help="Image height (default: 512)")
    args = parser.parse_args()
    if args.count < 1 or args.width < 1 or args.height < 1:
        parser.error("count, width, and height must be positive")
    os.makedirs(args.output, exist_ok=True)
    for index in range(args.count):
        filename = os.path.join(args.output, f"image_{index + 1:03d}.ppm")
        generate_image(filename, args.width, args.height, index + 1)
    print(f"Generated {args.count} PPM images ({args.width}x{args.height}) in {args.output}")


if __name__ == "__main__":
    main()
