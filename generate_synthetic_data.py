import os
import argparse
import numpy as np
from PIL import Image, ImageDraw

def generate_bdd100k_synthetic_image(seed_idx=0, width=512, height=512):
    """
    Generates a synthetic driving/ITS scene image relevant to the BDD100K dataset.
    Simulates real-world dashcam perception conditions including:
    - Road asphalt with perspective lane markings
    - Dynamic sky gradients (daytime, sunset, night)
    - Vehicles (cars/buses/trucks) with headlights/taillights
    - Traffic signs and signals
    - Roadside structures (buildings, street trees, poles)
    """
    rng = np.random.RandomState(seed_idx)
    img = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(img)

    # 1. Sky & Environment Lighting (Day, Sunset, Night variations)
    time_of_day = rng.choice(['day', 'sunset', 'night'])

    if time_of_day == 'day':
        sky_top = np.array([100, 160, 240])
        sky_bot = np.array([210, 230, 255])
        road_color = (60, 64, 72)
    elif time_of_day == 'sunset':
        sky_top = np.array([50, 30, 90])
        sky_bot = np.array([240, 130, 60])
        road_color = (50, 48, 55)
    else:  # night
        sky_top = np.array([10, 15, 30])
        sky_bot = np.array([30, 40, 65])
        road_color = (30, 32, 38)

    # Draw Sky Gradient
    horizon = int(height * 0.45 + rng.uniform(-20, 20))
    for y in range(horizon):
        t = y / max(1, horizon)
        c = (sky_top * (1 - t) + sky_bot * t).astype(np.uint8)
        draw.line([(0, y), (width, y)], fill=tuple(c))

    # 2. Road Asphalt Surface & Vanishing Point
    vp_x = int(width * 0.5 + rng.uniform(-30, 30))
    vp_y = horizon

    # Road polygon (trapezoid from horizon to bottom)
    road_left = int(width * 0.05)
    road_right = int(width * 0.95)
    draw.polygon([(vp_x - 30, vp_y), (vp_x + 30, vp_y), (road_right, height), (road_left, height)], fill=road_color)

    # Draw Lane Markings (White dashed lines & solid edge lines)
    lane_color = (240, 240, 240) if time_of_day != 'night' else (200, 200, 180)
    yellow_line = (240, 190, 40)

    # Left solid yellow line
    draw.line([(vp_x - 15, vp_y), (road_left + int(width * 0.1), height)], fill=yellow_line, width=max(2, width // 128))
    # Right solid white line
    draw.line([(vp_x + 15, vp_y), (road_right - int(width * 0.1), height)], fill=lane_color, width=max(2, width // 128))

    # Center dashed lane markings
    num_dashes = 7
    for d in range(num_dashes):
        t1 = d / num_dashes
        t2 = (d + 0.5) / num_dashes
        y1 = int(vp_y * (1 - t1) + height * t1)
        y2 = int(vp_y * (1 - t2) + height * t2)
        x1 = int(vp_x * (1 - t1) + (width * 0.5) * t1)
        x2 = int(vp_x * (1 - t2) + (width * 0.5) * t2)
        draw.line([(x1, y1), (x2, y2)], fill=lane_color, width=max(2, width // 160))

    # 3. Roadside Buildings & Trees
    num_buildings = rng.randint(3, 7)
    for b in range(num_buildings):
        bx = rng.randint(0, width)
        bw = rng.randint(width // 16, width // 6)
        bh = rng.randint(height // 6, height // 3)
        by = vp_y - bh
        b_color = (rng.randint(80, 140), rng.randint(80, 140), rng.randint(90, 150))
        draw.rectangle([bx, by, bx + bw, vp_y], fill=b_color)
        # Windows
        for wy in range(by + 10, vp_y - 10, 15):
            for wx in range(bx + 5, bx + bw - 10, 12):
                win_col = (255, 230, 150) if (time_of_day == 'night' and rng.rand() > 0.4) else (50, 50, 60)
                draw.rectangle([wx, wy, wx + 6, wy + 8], fill=win_col)

    # 4. BDD100K Objects: Vehicles (Cars, Trucks, Buses)
    num_vehicles = rng.randint(2, 6)
    for v in range(num_vehicles):
        v_scale = rng.uniform(0.3, 1.0)
        v_w = int((width // 6) * v_scale)
        v_h = int((height // 8) * v_scale)

        # Place vehicle on road
        v_x = int(vp_x + rng.uniform(-width * 0.3, width * 0.3) - v_w // 2)
        v_y = int(vp_y + rng.uniform(20, height - vp_y - v_h - 10))
        v_x = max(10, min(width - v_w - 10, v_x))

        v_body_col = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
        # Car body rectangle
        draw.rectangle([v_x, v_y + v_h // 3, v_x + v_w, v_y + v_h], fill=v_body_col, outline=(20, 20, 20))
        # Car cabin
        draw.rectangle([v_x + v_w // 5, v_y, v_x + 4 * v_w // 5, v_y + v_h // 3], fill=(40, 50, 60), outline=(20, 20, 20))

        # Taillights (Red)
        draw.ellipse([v_x + 2, v_y + v_h - 10, v_x + max(6, v_w // 5), v_y + v_h - 2], fill=(240, 30, 30))
        draw.ellipse([v_x + v_w - max(6, v_w // 5), v_y + v_h - 10, v_x + v_w - 2, v_y + v_h - 2], fill=(240, 30, 30))

    # 5. Traffic Signs & Traffic Lights
    # Traffic Sign
    sign_x = int(width * 0.85)
    sign_y = int(vp_y - rng.uniform(30, 80))
    draw.line([(sign_x, sign_y), (sign_x, sign_y + 60)], fill=(120, 120, 120), width=3)
    draw.polygon([(sign_x - 15, sign_y), (sign_x + 15, sign_y), (sign_x, sign_y - 25)], fill=(220, 40, 40))  # Yield sign

    # Traffic Light
    tl_x = int(width * 0.15)
    tl_y = int(vp_y - rng.uniform(40, 90))
    draw.rectangle([tl_x - 8, tl_y - 25, tl_x + 8, tl_y + 25], fill=(30, 30, 30))
    draw.ellipse([tl_x - 5, tl_y - 20, tl_x + 5, tl_y - 10], fill=(255, 50, 50))  # Red light
    draw.ellipse([tl_x - 5, tl_y - 5, tl_x + 5, tl_y + 5], fill=(40, 40, 40))
    draw.ellipse([tl_x - 5, tl_y + 10, tl_x + 5, tl_y + 20], fill=(40, 40, 40))

    # Add subtle high-frequency texture noise for realistic compression testing
    img_np = np.array(img).astype(np.float32)
    noise = rng.normal(0, 4.0, size=img_np.shape)
    img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(img_np)

def generate_synthetic_dataset(output_dir, num_images=30, image_size=512, width=None, height=None):
    """
    Generates synthetic driving images relevant to BDD100K benchmark dataset.
    """
    w = width if width is not None else image_size
    h = height if height is not None else image_size
    print(f"Generating synthetic BDD100K-relevant driving images in {output_dir} ({num_images} images, {w}x{h})...")
    os.makedirs(output_dir, exist_ok=True)
    
    for idx in range(num_images):
        img = generate_bdd100k_synthetic_image(seed_idx=idx, width=w, height=h)
        filename = os.path.join(output_dir, f"sample_{idx:03d}.png")
        img.save(filename)
        
    print(f"Successfully generated {num_images} synthetic BDD100K-relevant driving images in {output_dir}.")

def generate_all_synthetic_benchmarks(base_data_dir='data'):
    """
    Generates synthetic datasets for BDD100K, Kodak, and CLIC relevant driving benchmarks.
    """
    # 1. BDD100K splits (train, val, test)
    generate_synthetic_dataset(os.path.join(base_data_dir, 'bdd100k', 'train'), num_images=50, image_size=512)
    generate_synthetic_dataset(os.path.join(base_data_dir, 'bdd100k', 'val'), num_images=20, image_size=512)
    generate_synthetic_dataset(os.path.join(base_data_dir, 'bdd100k', 'test'), num_images=20, image_size=512)

    # 2. Kodak synthetic driving test dataset (24 images, 768x512)
    generate_synthetic_dataset(os.path.join(base_data_dir, 'kodak'), num_images=24, width=768, height=512)

    # 3. CLIC synthetic driving test dataset (40 images, 768x768)
    generate_synthetic_dataset(os.path.join(base_data_dir, 'clic'), num_images=40, width=768, height=768)

    # 4. General synthetic folder
    generate_synthetic_dataset(os.path.join(base_data_dir, 'synthetic'), num_images=30, image_size=512)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="BDD100K-Relevant Synthetic Driving Dataset Generator")
    parser.add_argument('--output_dir', type=str, default='data/synthetic', help='Output directory path')
    parser.add_argument('--num_images', type=int, default=30, help='Number of synthetic images')
    parser.add_argument('--image_size', type=int, default=512, help='Image resolution')
    parser.add_argument('--generate_all', action='store_true', help='Generate all benchmark splits (BDD100K, Kodak, CLIC)')
    args = parser.parse_args()

    if args.generate_all:
        generate_all_synthetic_benchmarks()
    else:
        generate_synthetic_dataset(args.output_dir, args.num_images, args.image_size)

