"""Render the Posta and Kariakoo weekday commute simulation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 1080, 1920
FPS, DURATION = 30, 34
FRAME_SIZE = (WIDTH, HEIGHT)
DEFAULT_OUTPUT = Path("Dar_es_Salaam_Rush_Hour_Posta_Kariakoo.mp4")
START, END = 335, 1320  # Minutes after midnight in East Africa Time.
SAMPLE_SIZE, SEED = 1800, 1214
ROUTE_SAMPLES = 384

# Coordinates are (longitude, latitude) in WGS 84.
ORIGINS = {
    "Magomeni": (39.2596, -6.8108),
    "Jangwani": (39.2729, -6.8140),
    "Ilala": (39.2615, -6.8273),
    "Buguruni": (39.2458, -6.8310),
    "Mchikichini": (39.2645, -6.8175),
    "Upanga West": (39.2712, -6.8022),
    "Upanga East": (39.2812, -6.8021),
    "Kinondoni": (39.2670, -6.7831),
    "Mwananyamala": (39.2570, -6.7789),
    "Msimbazi": (39.2544, -6.8208),
    "Vingunguti": (39.2342, -6.8428),
    "Kurasini": (39.2839, -6.8560),
}
DESTINATIONS = {"Posta": (39.28815, -6.81480), "Kariakoo": (39.27493, -6.81967)}
ORIGIN_WEIGHTS = np.array([11, 6, 13, 13, 10, 9, 6, 9, 7, 7, 6, 3])
DESTINATION_WEIGHTS = [.53, .47]  # In the same order as DESTINATIONS.
WORLD_SIZE = 256 * 2**16
SCREEN_CENTER = np.array([493., 963.])
PROJECTION = np.array([[.970, -.242], [.177, .662]]) * .49
BLUE, GOLD, WHITE = (83, 158, 255), (255, 191, 84), (226, 243, 255)
MUTED = (153, 178, 205)
PALETTES = {
    "home": [(20, 51, 107), (29, 85, 167), (50, 122, 219), (98, 169, 255)],
    "work": [(101, 54, 19), (165, 87, 24), (231, 154, 47), (255, 221, 131)],
}
FONT_URLS = {
    "display": "barlowcondensed/BarlowCondensed-Bold.ttf",
    "inter": "inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "mono": "ibmplexmono/IBMPlexMono-Regular.ttf",
}
FONT_ROOT = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
HEX = np.column_stack((np.cos(np.arange(6)*math.pi/3), np.sin(np.arange(6)*math.pi/3)))


def mercator(lon, lat):
    """Convert WGS 84 degrees to global Web Mercator tile pixels at zoom 16."""
    x = (lon + 180) / 360 * WORLD_SIZE
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * WORLD_SIZE
    return x, y


MAP_CENTER = np.array(mercator(39.2740, -6.8135))


def project(coords):
    return (np.array(mercator(*coords)) - MAP_CENTER) @ PROJECTION.T + SCREEN_CENTER


def download(url):
    request = Request(url, headers={"User-Agent": "DarCommuteAnimation/1.0"})
    with urlopen(request, timeout=18) as response:
        return response.read()


def get_cached(path, urls, decode):
    """Validate downloaded data before adding it to the local cache."""
    if path.exists():
        return decode(path.read_bytes())
    for url in urls:
        try:
            raw = download(url)
            result = decode(raw)
        except (HTTPError, URLError, TimeoutError, ValueError, OSError, KeyError, IndexError) as exc:
            last_error = exc
            time.sleep(.35)
        else:
            path.write_bytes(raw)
            return result
    raise RuntimeError(f"Could not retrieve {path.name}: {last_error}") from last_error


def tile_image(raw):
    with Image.open(BytesIO(raw)) as tile:
        if tile.size != (256, 256):
            raise ValueError(f"Unexpected tile dimensions: {tile.size}")
        return tile.convert("RGB")


def stops():
    for origin_name, origin in ORIGINS.items():
        for district, destination in DESTINATIONS.items():
            yield origin_name, district, origin, destination


def load_route(cache_dir, origin_name, district, start, end, returning):
    # The coordinate pair is part of the cache key so moving a stop fetches a new route.
    coordinates = ";".join(f"{lon:.6f},{lat:.6f}" for lon, lat in (start, end))
    suffix = coordinates.replace(",", "_").replace(";", "__")
    direction = "return" if returning else "outbound"
    filename = f"{direction}-{origin_name}-{district}-{suffix}.json"
    query = "?overview=full&geometries=geojson&alternatives=false"
    urls = [
        f"https://routing.openstreetmap.de/routed-car/route/v1/driving/{coordinates}{query}",
        f"https://router.project-osrm.org/route/v1/driving/{coordinates}{query}",
    ]

    def decode(raw):
        route = json.loads(raw)["routes"][0]["geometry"]["coordinates"]
        if len(route) < 2:
            raise ValueError("OSRM did not return a line")
        return route

    points = np.array([project(p) for p in get_cached(cache_dir / filename, urls, decode)])
    distance = np.insert(np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)), 0, 0)
    ticks = np.linspace(0, distance[-1], ROUTE_SAMPLES)
    return np.column_stack([np.interp(ticks, distance, points[:, axis]) for axis in (0, 1)])


def load_routes(cache_dir):
    groups = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep routing concurrency low on the public demonstration servers.
    def fetch(job):
        returning, (name, district, origin, destination) = job
        start, end = (destination, origin) if returning else (origin, destination)
        return load_route(cache_dir, name, district, start, end, returning)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for returning in (False, True):
            groups.append(np.array(list(pool.map(fetch, ((returning, stop) for stop in stops())))))
    return tuple(groups)


def project_tiles(cache_dir, prefix, zoom, service):
    inv = np.linalg.inv(PROJECTION)
    corners = np.array([
        MAP_CENTER + inv @ (np.array([x, y]) - SCREEN_CENTER)
        for x in (0, WIDTH) for y in (0, HEIGHT)
    ])
    tile_size = WORLD_SIZE // 2**zoom
    min_x, min_y = np.floor(corners.min(axis=0) / tile_size).astype(int)
    max_x, max_y = np.floor(corners.max(axis=0) / tile_size).astype(int)
    pairs = [(x, y) for x in range(min_x, max_x + 1) for y in range(min_y, max_y + 1)]
    mosaic = Image.new("RGB", ((max_x-min_x+1)*tile_size, (max_y-min_y+1)*tile_size))

    def load(pair):
        x, y = pair
        urls = [
            f"https://{host}/ArcGIS/rest/services/{service}/MapServer/tile/{zoom}/{y}/{x}"
            for host in ("server.arcgisonline.com", "services.arcgisonline.com")
        ]
        return get_cached(cache_dir / f"{prefix}_{zoom}_{x}_{y}.tile", urls, tile_image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for (x, y), tile in zip(pairs, pool.map(load, pairs)):
            if tile_size != 256:
                tile = tile.resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            mosaic.paste(tile, ((x-min_x)*tile_size, (y-min_y)*tile_size))

    offset = MAP_CENTER - inv @ SCREEN_CENTER - np.array([min_x, min_y])*tile_size
    return mosaic.transform(FRAME_SIZE, Image.Transform.AFFINE, (
        inv[0, 0], inv[0, 1], offset[0], inv[1, 0], inv[1, 1], offset[1]
    ), Image.Resampling.BICUBIC)


@cache
def vignette():
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    focus = np.exp(-(((xx-565)/860)**2 + ((yy-1010)/670)**2))
    visible = np.interp(yy, [0, 210, 420, 540, 1440, 1510, 1680, 1919],
                        [0, .04, .3, 1, 1, .62, .04, 0])
    return (focus*.43 + .57) * visible


def map_background(cache_dir, rng, paths):
    cache_dir.mkdir(parents=True, exist_ok=True)
    satellite = np.asarray(project_tiles(cache_dir, "sat", 16, "World_Imagery"), dtype=np.float32)
    street_service = "Canvas/World_Dark_Gray_Base"
    streets = np.asarray(project_tiles(cache_dir, "streets", 15, street_service), dtype=np.float32).mean(axis=2)
    terrain = satellite @ np.array([.299, .587, .114])
    highlights = np.clip((terrain-21)/174, 0, 1)**.85
    rgb = np.stack((12+59*highlights, 27+71*highlights, 48+85*highlights), axis=-1)
    rgb += np.clip(streets-74, 0, 85)[..., None]*np.array([.34, .44, .54])
    rgb += np.clip(highlights*1.6, 0, 1)[..., None]*np.array([.5, 2, 4])
    midnight = np.array([7, 15, 28])
    rgb = midnight + (rgb-midnight)*vignette()[..., None]
    rgb += rng.normal(0, .51, (HEIGHT, WIDTH, 1))
    base = Image.fromarray(np.uint8(rgb.clip(0, 255))).convert("RGBA")

    layer = Image.new("RGBA", FRAME_SIZE)
    draw = ImageDraw.Draw(layer)
    for coords in np.concatenate(paths):
        polyline = [tuple(p) for p in coords]
        draw.line(polyline, fill=(78, 139, 196, 60), width=5, joint="curve")
        draw.line(polyline, fill=(151, 194, 222, 115), width=2, joint="curve")
    layer.putalpha(Image.fromarray(np.uint8(np.asarray(layer.getchannel("A"))*vignette())))
    return Image.alpha_composite(Image.alpha_composite(base, layer.filter(ImageFilter.GaussianBlur(5))),
                                 layer).convert("RGB")


def make_population(rng, outbound):
    origin_id = rng.choice(len(ORIGINS), SAMPLE_SIZE, p=ORIGIN_WEIGHTS/ORIGIN_WEIGHTS.sum())
    dest_id = rng.choice(len(DESTINATIONS), SAMPLE_SIZE, p=DESTINATION_WEIGHTS)
    home_offsets = np.array([
        [0, 0], [29, 12], [-29, -12], [-22, 17], [22, -16], [-48, 4], [48, -3], [4, 29], [-4, -29]
    ])
    work_offsets = np.array([
        [0, 0], [-29, 8], [29, -8], [-25, -13], [25, 15], [-49, -2], [49, 1],
        [-13, 29], [13, -29], [0, 21], [0, -20], [-44, 17], [44, -17], [-38, -22], [38, 22],
        [-60, -15], [60, 14]
    ])
    homes = np.concatenate([project(coords)+home_offsets for coords in ORIGINS.values()])
    workplaces = np.concatenate([project(coords)+work_offsets for coords in DESTINATIONS.values()])
    home_weights = [.29, .12, .12, .10, .10, .055, .055, .08, .08]
    work_weights = np.array([30, 12, 13, 12, 11, 9, 8, 7, 8, 9, 9, 6, 6, 5, 5, 4, 4])
    home_cells = origin_id*len(home_offsets) + rng.choice(len(home_offsets), SAMPLE_SIZE, p=home_weights)
    work_cells = dest_id*len(work_offsets) + rng.choice(len(work_offsets), SAMPLE_SIZE,
                                                      p=work_weights/work_weights.sum())
    route_ids = origin_id*len(DESTINATIONS) + dest_id
    lengths = np.linalg.norm(np.diff(outbound, axis=1), axis=2).sum(axis=1)
    travel = np.clip(16 + lengths[route_ids]*.051 + rng.normal(0, 10, SAMPLE_SIZE), 12, 83)
    depart = np.clip(rng.normal(np.where(dest_id == 0, 458, 430), 40), 327, 577)
    leave = np.clip(rng.normal(np.where(dest_id == 0, 1045, 1082), 48), 899, 1220)
    leave[:102] = rng.uniform(680, 929, 102)
    depart[102:270] = rng.uniform(530, 810, 168)
    leave[102:190] += 47
    return homes, workplaces, home_cells, work_cells, route_ids, depart, travel, leave


def weekday_minute(seconds):
    return np.interp(seconds, [0, 2, 11, 15.5, 18, 27, 32, DURATION-1/FPS],
                     [START, 359, 560, 705, 920, 1145, 1280, END])


def stage(minute):
    for end, name in (
        (395, "BEFORE THE MORNING COMMUTE"), (591, "MORNING TRIPS INTO THE CITY CENTRE"),
        (930, "MIDDAY IN POSTA & KARIAKOO"), (1205, "EVENING TRIPS HOME"),
    ):
        if minute < end:
            return name
    return "AFTER THE EVENING COMMUTE"


def percentages(counts):
    raw = np.array(counts, dtype=float)*100/sum(counts)
    shares = np.floor(raw).astype(int)
    shares[np.argsort(-(raw-shares), kind="stable")[:100-shares.sum()]] += 1
    return shares


class Renderer:
    def __init__(self, cache_dir, base, routes, population):
        self.base = base
        self.routes = routes
        self.population = population
        self.fonts = {}
        font_dir = cache_dir / "fonts"
        font_dir.mkdir(parents=True, exist_ok=True)
        for name, remote in FONT_URLS.items():
            target = font_dir / f"{name}.ttf"
            get_cached(target, [FONT_ROOT + remote],
                       lambda raw: ImageFont.truetype(BytesIO(raw), 20))
            self.fonts[name] = target

    @cache
    def font(self, kind, size):
        face = "inter" if kind in ("bold", "regular") else kind
        font = ImageFont.truetype(str(self.fonts[face]), size)
        if kind == "bold":
            font.set_variation_by_name("Bold")
        return font

    def label(self, draw, xy, value, size, color=WHITE, kind="bold", anchor="lt", stroke=0):
        draw.text(xy, value, fill=color, font=self.font(kind, size), anchor=anchor,
                  stroke_width=stroke, stroke_fill=(9, 16, 29))

    def district(self, draw, name, x, y, target):
        draw.line([(x+16, y+74), (x+16, y+106), tuple(target)], width=2, fill=(239, 185, 91))
        tx, ty = target
        draw.ellipse((tx-4, ty-4, tx+4, ty+4), fill=GOLD)
        width = 222 if name == "KARIAKOO" else 161
        draw.rounded_rectangle((x, y, x+width, y+71), radius=10, fill=(10, 19, 31),
                               outline=(131, 101, 59), width=2)
        draw.rounded_rectangle((x+12, y+18, x+16, y+52), radius=2, fill=GOLD)
        self.label(draw, (x+27, y+16), name, 37, kind="display")

    def hud(self, draw, minute, shares):
        self.label(draw, (84, 152), "WEEKDAY SIMULATION", 21, (195, 224, 247))
        self.label(draw, (65, 197), "DAR ES SALAAM", 97, kind="display")
        self.label(draw, (72, 294), "RUSH HOUR  /  POSTA & KARIAKOO", 24, (192, 210, 230))
        hour, minute_of_hour = divmod(round(minute), 60)
        self.label(draw, (1009, 141), f"{hour:02d}:{minute_of_hour:02d}", 74, kind="display", anchor="rt")
        self.label(draw, (1005, 227), "EAT", 20, MUTED, "mono", "rt")

        begin = 72
        for x, color, share, name in zip((72, 417, 756), (BLUE, WHITE, GOLD), shares,
                                         ("AT HOME", "IN TRANSIT", "AT DESTINATION")):
            end = begin + share*935/100
            if end > begin:
                draw.rectangle((begin, 350, end, 359), fill=color)
            begin = end
            self.label(draw, (x, 382), f"{share}%", 51, color, "display")
            self.label(draw, (x, 443), name, 21, MUTED)

        draw.line((72, 1508, 1007, 1508), fill=(72, 97, 126), width=2)
        self.label(draw, (72, 1542), stage(minute), 29, kind="display")
        fraction = (minute-START)/(END-START)
        draw.rounded_rectangle((72, 1596, 1007, 1600), radius=2, fill=(34, 55, 79))
        draw.rounded_rectangle((72, 1596, max(76, 72+935*fraction), 1600), radius=2, fill=(171, 190, 209))
        self.label(draw, (72, 1621), "05:35", 19, MUTED, "mono")
        self.label(draw, (1007, 1621), "22:00", 19, MUTED, "mono", "rt")
        self.label(draw, (72, 1685), "Percentages show simulated travelers in the two-district scenario.",
                   21, (203, 219, 235), "regular")
        self.label(draw, (72, 1719), "Imagery: Esri, Vantor, Earthstar Geographics and the GIS User Community",
                   16, MUTED, "regular")
        self.label(draw, (72, 1745), "Streets: Esri, HERE, Garmin and OpenStreetMap contributors  •  Routing: OSRM",
                   16, MUTED, "regular")

    def frame(self, seconds):
        homes, workplaces, home_cells, work_cells, route_ids, depart, travel, leave = self.population
        minute = weekday_minute(seconds)
        arrival = depart + travel
        home_again = leave + travel*1.16
        inbound = (minute >= depart) & (minute < arrival)
        outbound = (minute >= leave) & (minute < home_again)
        moving = inbound | outbound
        at_work = (minute >= arrival) & (minute < leave)
        at_home = (minute < depart) | (minute >= home_again)
        progress = np.clip(np.where(inbound, (minute-depart)/travel, (minute-leave)/(travel*1.16)), 0, 1)
        shares = percentages([np.count_nonzero(flag) for flag in (at_home, moving, at_work)])

        im = self.base.copy()
        draw = ImageDraw.Draw(im)
        paint_traffic(draw, self.routes, route_ids, progress, moving, inbound)
        home_counts = np.bincount(home_cells[at_home], minlength=len(homes))
        work_counts = np.bincount(work_cells[at_work], minlength=len(workplaces))
        stacks = [
            (x, y, count, mode)
            for centers, counts, mode in ((homes, home_counts, "home"), (workplaces, work_counts, "work"))
            for (x, y), count in zip(centers, counts)
            if count >= 2 and -30 < x < WIDTH+30 and 480 < y < 1497
        ]
        for x, y, count, mode in sorted(stacks, key=lambda item: item[1]):
            paint_stack(draw, x, y, count, mode)

        for name, coords, offset in (
            ("MAGOMENI", ORIGINS["Magomeni"], (5, -27)),
            ("UPANGA", ORIGINS["Upanga West"], (30, -20)),
            ("ILALA", ORIGINS["Ilala"], (-30, 52)),
            ("KIVUKONI CHANNEL", (39.2955, -6.8254), (0, 0)),
            ("KIGAMBONI", (39.309, -6.8247), (0, 0)),
            ("KURASINI", ORIGINS["Kurasini"], (15, -42)),
            ("KINONDONI", ORIGINS["Kinondoni"], (12, -17)),
            ("BUGURUNI", ORIGINS["Buguruni"], (15, 34)),
        ):
            x, y = project(coords) + offset
            if 65 < x < WIDTH-85 and 482 < y < 1460:
                self.label(draw, (x, y), name, 19, (176, 200, 221), "bold", "mm", 3)

        self.district(draw, "KARIAKOO", 335, 823, project(DESTINATIONS["Kariakoo"])+[-47, -3])
        self.district(draw, "POSTA", 748, 747, project(DESTINATIONS["Posta"])+[48, 3])
        draw.rounded_rectangle((70, 140, 342, 181), radius=7, fill=(25, 43, 64),
                               outline=(52, 77, 103), width=1)
        self.hud(draw, minute, shares)
        return im


def paint_stack(draw, x, y, count, mode):
    dark, side, face, edge = PALETTES[mode]
    amount = count / 6
    plates = math.ceil(amount)
    step = 5.35 if mode == "work" else 4.6
    radius = (18 if mode == "work" else 15)*min(1, .52+amount*.25)
    for layer in range(plates):
        r = radius*(1-.29*layer/max(1, plates-1))
        pts = HEX*np.array([r, r*.47]) + [x, y-layer*step]
        a, b, c, d, e, f = [tuple(p) for p in pts]
        A, B, C, D, _, F = [tuple(p) for p in pts+[0, 3.8]]
        draw.polygon([f, a, b, B, A, F], fill=side)
        draw.polygon([b, c, d, D, C, B], fill=dark)
        draw.polygon([a, b, c, d, e, f], fill=face)
        draw.line([d, e, f, a], fill=edge)
    if amount >= 1:
        draw.line([a, b, c, d], fill=edge)


def paint_traffic(draw, routes, route_ids, progress, moving, inbound):
    towards_work, towards_home = routes
    visible = np.flatnonzero(moving & (np.arange(len(route_ids)) % 2 == 0))
    i = np.rint(progress[visible]*(ROUTE_SAMPLES-1)).astype(int)
    tail = np.maximum(i-4, 0)
    ids = route_ids[visible]
    direction = inbound[visible, None]
    head_points = np.where(direction, towards_work[ids, i], towards_home[ids, i])
    tail_points = np.where(direction, towards_work[ids, tail], towards_home[ids, tail])
    for index, ((x, y), (a, b)) in enumerate(zip(head_points, tail_points)):
        if -10 < x < WIDTH+10 and 465 < y < 1500:
            draw.line(((a, b), (x, y)), fill=(71, 110, 148), width=3)
            draw.line((((a+x)/2, (b+y)/2), (x, y)), fill=(196, 216, 233), width=2)
            draw.ellipse((x-2.1, y-2.1, x+2.1, y+2.1), fill=(245, 252, 255))
            if index % 4 == 0:
                draw.ellipse((x-4, y-4, x+4, y+4), outline=(112, 154, 193))


def make_music(path):
    rate = 44100
    t = np.arange(rate*DURATION)/rate
    track = np.zeros((len(t), 2))
    chords = [(55., 82.41, 130.81), (43.65, 65.41, 110.), (48.99, 73.42, 123.47), (41.20, 61.74, 98.)]
    for k, chord in enumerate(chords):
        envelope = np.maximum(0, np.cos(np.clip((t-k*8.5-4.25)/5.75, -1, 1)*np.pi/2))**1.6
        for i, hz in enumerate(chord):
            for channel in range(2):
                tone = np.sin(2*np.pi*t*hz*(1+(channel-.5)*.0018))+.25*np.sin(4*np.pi*t*hz)
                track[:, channel] += tone*envelope*(.019-.003*i)
    beat_t = np.arange(int(rate*.32))/rate
    beat = .072*np.sin(2*np.pi*(54*beat_t+1.45*(1-np.exp(-beat_t*24))))*np.exp(-beat_t*17)
    beat *= 1-np.exp(-beat_t*260)
    tick_t = np.arange(int(rate*.085))/rate
    noise = np.random.default_rng(827).standard_normal(len(tick_t))
    tick = .025*np.diff(noise, prepend=0)*np.exp(-tick_t*54)*np.sin(np.pi*np.minimum(1, tick_t/.082))
    for i, when in enumerate(np.arange(1.27, DURATION-.65, .62)):
        start = int(when*rate)
        track[start:start+len(beat)] += beat[:, None]*(1 if i % 4 == 0 else .54)
        start += int(.31*rate)
        track[start:start+len(tick)] += tick[:, None]*[.8, 1]
    track *= np.minimum(1, np.minimum(t/1.35, (DURATION-t)/2.15))[:, None]
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes((track.clip(-1, 1)*32767).astype("<i2").tobytes())


def render_video(ffmpeg, renderer, output, score):
    # Write beside the final file, so failed renders leave a previously completed reel intact.
    temporary = output.with_name(output.stem + ".rendering.mp4")
    command = [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
        "-i", str(score), "-c:v", "libx264", "-threads", "5", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "144k", "-movflags", "+faststart",
        "-shortest", str(temporary),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame_number in range(FPS*DURATION):
                if frame_number % (4*FPS) == 0:
                    print(f"Rendering {frame_number//FPS}/{DURATION} s", flush=True)
                encoder.stdin.write(renderer.frame(frame_number/FPS).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the reel")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="write preview PNGs instead of the MP4")
    parser.add_argument("--cache", type=Path, default=Path(".commute-cache"), help="asset cache directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output MP4 path")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not args.preview and not ffmpeg:
        parser.error("FFmpeg was not found on PATH")
    if not args.preview and args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")

    print("Loading OpenStreetMap routes", flush=True)
    paths = load_routes(args.cache / "routes")
    rng = np.random.default_rng(SEED)
    print("Building the Dar es Salaam map", flush=True)
    base = map_background(args.cache / "tiles", rng, paths)
    renderer = Renderer(args.cache, base, paths, make_population(rng, paths[0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.preview:
        for name, seconds in (("dawn", 1.5), ("morning", 7.8), ("midday", 14.8), ("evening", 23.6)):
            path = args.output.with_name(f"{args.output.stem}_{name}.png")
            renderer.frame(seconds).resize((540, 960), Image.Resampling.LANCZOS).save(path)
            print(path)
        return

    score = args.cache / "score.wav"
    make_music(score)
    render_video(ffmpeg, renderer, args.output, score)
    print(args.output)


if __name__ == "__main__":
    main()
