"""A log-log dot plot as an SVG string: one marker per point (circle for a GPU code, square for a CPU code, hollow when the point is marked hollow, in the point's own colour if it has one, brick red when emphasised, grey otherwise), a label beside each marker placed clear of the others, points closer than a marker joined under one label, an optional dashed line joining a front of points, a bold title and a legend row under the x-axis label. Each axis spans the data with an empty margin of at least three quarters of a decade on both sides, so no marker sits on an axis line. Axes, ticks, text and lines are black."""
import math

BRICK = "#b5523b"
DENG_BLUE = "#2F5BFF"
GREY = "#8c8c8c"
INK = "#000000"
TOP = 44
BOTTOM = 70
LEGEND_GAP = 18
LEFT = 70
RIGHT = 28
CHARACTER_WIDTH = 6.1
LINE = 12


def padded_range(values):
    low = math.log10(min(values))
    high = math.log10(max(values))
    pad = max(0.12 * (high - low), 0.75)
    return low - pad, high + pad


def power_label(x, y, power, anchor):
    base_end = x - 1 if anchor == "middle" else x - 9
    return f'<text x="{base_end:.1f}" y="{y:.1f}" text-anchor="end" fill="{INK}">10</text><text x="{base_end + 1:.1f}" y="{y - 5:.1f}" text-anchor="start" font-size="8" fill="{INK}">{power}</text>'


def axes(shapes, width, height, x_range, y_range, x_name, y_name):
    plot_width = width - LEFT - RIGHT
    plot_height = height - TOP - BOTTOM
    bottom = TOP + plot_height
    shapes.append(f'<line x1="{LEFT}" y1="{bottom}" x2="{LEFT + plot_width}" y2="{bottom}" stroke="{INK}" stroke-width="0.8"/>')
    shapes.append(f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{bottom}" stroke="{INK}" stroke-width="0.8"/>')
    for power in range(math.ceil(x_range[0]), math.floor(x_range[1]) + 1):
        px = LEFT + (power - x_range[0]) / (x_range[1] - x_range[0]) * plot_width
        shapes.append(f'<line x1="{px:.1f}" y1="{bottom}" x2="{px:.1f}" y2="{bottom + 4}" stroke="{INK}" stroke-width="0.8"/>')
        shapes.append(power_label(px, bottom + 17, power, "middle"))
    for power in range(math.ceil(y_range[0]), math.floor(y_range[1]) + 1):
        py = TOP + (y_range[1] - power) / (y_range[1] - y_range[0]) * plot_height
        shapes.append(f'<line x1="{LEFT - 4}" y1="{py:.1f}" x2="{LEFT}" y2="{py:.1f}" stroke="{INK}" stroke-width="0.8"/>')
        shapes.append(power_label(LEFT - 7, py + 4, power, "end"))
    shapes.append(f'<text x="{LEFT + plot_width / 2:.1f}" y="{bottom + 36}" text-anchor="middle" fill="{INK}">{x_name}</text>')
    shapes.append(f'<text transform="translate(14,{TOP + plot_height / 2:.1f}) rotate(-90)" text-anchor="middle" fill="{INK}">{y_name}</text>')


def colour_of(point):
    if point.get("colour"):
        return point["colour"]
    return BRICK if point.get("emphasised") else GREY


def look(point):
    return (point["device"], colour_of(point), point.get("hollow", False))


def merge(points):
    groups = []
    for point in sorted(points, key=lambda p: (p["py"], p["px"])):
        joined = False
        for group in groups:
            if look(group["members"][0]) == look(point) and abs(group["px"] - point["px"]) < 7 and abs(group["py"] - point["py"]) < 7:
                group["members"].append(point)
                joined = True
                break
        if not joined:
            group = {
                "px": point["px"],
                "py": point["py"],
                "members": [point],
            }
            groups.append(group)
    return groups


def marker(group):
    first = group["members"][0]
    colour = colour_of(first)
    fill = "none" if first.get("hollow") else colour
    if first["device"] == "GPU":
        return f'<circle cx="{group["px"]:.1f}" cy="{group["py"]:.1f}" r="4.5" fill="{fill}" stroke="{colour}" stroke-width="1.5"/>'
    return f'<rect x="{group["px"] - 4.2:.1f}" y="{group["py"] - 4.2:.1f}" width="8.4" height="8.4" fill="{fill}" stroke="{colour}" stroke-width="1.5"/>'


def overlaps(box, obstacles):
    left, top, width, height = box
    for other_left, other_top, other_width, other_height in obstacles:
        if left < other_left + other_width and other_left < left + width and top < other_top + other_height and other_top < top + height:
            return True
    return False


def label_place(group, width, bounds, obstacles):
    candidates = []
    for shift in (0, 12, -12, 24, -24, 36, -36):
        candidates.append((group["px"] + 11, group["py"] - 6 + shift))
        candidates.append((group["px"] - 11 - width, group["py"] - 6 + shift))
        candidates.append((group["px"] - width / 2, group["py"] - 23 + shift))
        candidates.append((group["px"] - width / 2, group["py"] + 11 + shift))
    low_x, high_x, low_y, high_y = bounds
    for left, top in candidates:
        if left < low_x or left + width > high_x or top < low_y or top + LINE > high_y:
            continue
        if not overlaps((left, top, width, LINE), obstacles):
            return left, top
    return candidates[0]


def label(group, bounds, obstacles):
    first = group["members"][0]
    names = []
    for member in group["members"]:
        names.append(member["label"] if len(group["members"]) == 1 else member["method"])
    text = " = ".join(names)
    width = len(text) * CHARACTER_WIDTH
    left, top = label_place(group, width, bounds, obstacles)
    obstacles.append((left, top, width, LINE))
    shapes = []
    centre = top + LINE / 2
    if abs(centre - group["py"]) > 8:
        edge_x = min(max(group["px"], left), left + width)
        edge_y = top + LINE if centre < group["py"] else top
        shapes.append(f'<line x1="{group["px"]:.1f}" y1="{group["py"]:.1f}" x2="{edge_x:.1f}" y2="{edge_y:.1f}" stroke="{INK}" stroke-width="0.6"/>')
    colour = INK if colour_of(first) == GREY else colour_of(first)
    shapes.append(f'<text x="{left:.1f}" y="{top + 10:.1f}" fill="#ffffff" stroke="#ffffff" stroke-width="3">{text}</text>')
    shapes.append(f'<text x="{left:.1f}" y="{top + 10:.1f}" fill="{colour}">{text}</text>')
    return shapes


def legend_symbol(entry, x, y):
    colour = entry.get("colour", GREY)
    fill = "none" if entry.get("hollow") else colour
    if entry["shape"] == "circle":
        return f'<circle cx="{x + 7:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" stroke="{colour}" stroke-width="1.5"/>'
    if entry["shape"] == "square":
        return f'<rect x="{x + 2.8:.1f}" y="{y - 4.2:.1f}" width="8.4" height="8.4" fill="{fill}" stroke="{colour}" stroke-width="1.5"/>'
    line = f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 28:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="1.2" stroke-dasharray="4 3"/>'
    if entry["shape"] == "front":
        return line + f'<circle cx="{x + 14:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" stroke="{colour}" stroke-width="1.5"/>'
    return line


def symbol_width(entry):
    return 28 if entry["shape"] in ("front", "dash") else 14


def legend_row(entries, width, y):
    widths = []
    for entry in entries:
        widths.append(symbol_width(entry) + 6 + len(entry["label"]) * CHARACTER_WIDTH)
    total = sum(widths) + LEGEND_GAP * (len(entries) - 1)
    x = (width - total) / 2
    shapes = []
    for entry, size in zip(entries, widths):
        shapes.append(legend_symbol(entry, x, y))
        shapes.append(f'<text x="{x + symbol_width(entry) + 6:.1f}" y="{y + 4:.1f}" fill="{INK}">{entry["label"]}</text>')
        x += size + LEGEND_GAP
    return shapes


def draw(points, x_name, y_name, legend, front=(), width=696, height=510, title="", front_colour=DENG_BLUE):
    """points: dicts with method, label, device ("GPU" or "CPU"), x, y (both positive) and optional emphasised and hollow. legend: dicts with shape ("circle", "square" or "dash"), label and optional colour and hollow, drawn in one row under the x-axis label. front: indices into points, in order along the front, joined by a dashed line of front_colour."""
    xs = []
    ys = []
    for point in points:
        xs.append(point["x"])
        ys.append(point["y"])
    x_range = padded_range(xs)
    y_range = padded_range(ys)
    plot_width = width - LEFT - RIGHT
    plot_height = height - TOP - BOTTOM
    placed = []
    for point in points:
        moved = dict(point)
        moved["px"] = LEFT + (math.log10(point["x"]) - x_range[0]) / (x_range[1] - x_range[0]) * plot_width
        moved["py"] = TOP + (y_range[1] - math.log10(point["y"])) / (y_range[1] - y_range[0]) * plot_height
        placed.append(moved)
    shapes = [f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>']
    axes(shapes, width, height, x_range, y_range, x_name, y_name)
    if title:
        shapes.append(f'<text x="{width / 2:.1f}" y="22" text-anchor="middle" font-size="13" font-weight="bold" fill="{INK}">{title}</text>')
    shapes += legend_row(legend, width, height - 12)
    corners = []
    for index in front:
        corners.append((placed[index]["px"], placed[index]["py"]))
    obstacles = []
    if len(corners) > 1:
        steps = []
        for x, y in corners:
            steps.append(f"{x:.1f},{y:.1f}")
        shapes.append(f'<polyline points="{" ".join(steps)}" fill="none" stroke="{front_colour}" stroke-width="1.2" stroke-dasharray="4 3"/>')
        for (x1, y1), (x2, y2) in zip(corners, corners[1:]):
            samples = max(1, int(math.hypot(x2 - x1, y2 - y1) / 5))
            for step in range(samples + 1):
                share = step / samples
                obstacles.append((x1 + (x2 - x1) * share - 2, y1 + (y2 - y1) * share - 2, 4, 4))
    groups = merge(placed)
    for group in groups:
        shapes.append(marker(group))
        obstacles.append((group["px"] - 9, group["py"] - 9, 18, 18))
    bounds = (LEFT + 4, width - 4, TOP - 6, TOP + plot_height - 4)
    for group in groups:
        shapes += label(group, bounds, obstacles)
    body = "".join(shapes)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="11">{body}</svg>'
