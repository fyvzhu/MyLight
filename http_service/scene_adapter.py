"""Translate a self-contained SUMO network into the native Tls input format."""
import json
import math
from collections import defaultdict
from pathlib import Path
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree as XML


MAPS = Path(__file__).resolve().parents[1] / "maps"
# Each entry is a complete controller set. Shenzhen's 29-controller experiment
# deliberately has no entry, even though its network is identical to the 55's.
NATIVE = (
    ("grid_network_4_4", "grid_network_4_4.net.xml", "resco", None),
    ("arterial_network_4_4", "arterial_network_4_4.net.xml", "resco", None),
    ("grid_network_5_5", "grid_network_5_5.net.xml", "ma2c", "grid_network_5_5.add.xml"),
    ("shenzhen_network_55", "osm.net.xml", "gesa", "e2detectors.add.xml"),
)


def _matches(native, parsed):
    if not isinstance(native, dict) or native.keys() != parsed.keys():
        return False
    # Native metadata includes training order, positional encoding and,
    # for the 5x5 grid, a padded directional neighbor list.
    metadata = {"phase_type", "phase_type_vec", "tls_position_vec", "phase_lane_state", "neighbor_list"}
    for key, item in parsed.items():
        stored = native[key]
        if not isinstance(stored, dict) or not item.keys() <= stored.keys():
            return False
        if any(stored[field] != item[field] for field in item.keys() - metadata):
            return False
        # Dict equality ignores insertion order, but Tls iterates these keys.
        if list(stored["lane_links"]) != item["incoming_lane_list"]:
            return False
        bits = stored["phase_type_vec"]
        if not isinstance(bits, list) or not 1 <= len(bits) <= 6 or any(b not in (0, 1) for b in bits):
            return False
    return True


def _native_config(network, parsed):
    """Reuse training metadata only for byte-identical networks and checked mappings."""
    for name, filename, dataset, detector in NATIVE:
        folder = MAPS / name
        reference = folder / filename
        config_path = folder / f"{name}_config.json"
        if not reference.is_file() or not config_path.is_file():
            continue
        if reference.stat().st_size != network.stat().st_size or reference.read_bytes() != network.read_bytes():
            continue
        try:
            native = json.loads(config_path.read_bytes())
        except ValueError:
            continue
        if not _matches(native, parsed):
            continue
        detectors = []
        if detector:
            source = folder / detector
            if not source.is_file():
                continue
            lanes = {d.get("id"): d.get("lane") for d in XML.parse(source).findall("laneAreaDetector")}
            if any(lanes.get(lane) != lane for light in native.values() for lane in light["incoming_lane_list"]):
                continue
            detectors.append(source)
        for key, item in native.items():
            if item.get("neighbor_list") is None:
                item["neighbor_list"] = parsed[key]["neighbor_list"]
        return native, dataset, detectors
    return parsed, "resco", []


def _controller(logic, connections, lanes, ordinal):
    # Stable sorting preserves the order of connections sharing one signal.
    # Tls then groups movements by incoming lane, which can reorder signals.
    links = defaultdict(list)
    indices = defaultdict(list)
    for index, incoming, outgoing in sorted(connections, key=lambda c: c[0]):
        links[incoming].append(outgoing)
        indices[incoming].append(index)
    order = [index for group in indices.values() for index in group]
    states = [p.attrib["state"] for p in logic.findall("phase")]
    if not states or min(order) < 0 or max(order) >= len(states[0]):
        raise ValueError("Invalid traffic light link index")
    actions, valid = [], []
    seen = set()
    for state in states:
        if len(state) != len(states[0]) or set(state) - set("ryYgGsuOo"):
            raise ValueError("Invalid traffic light phase")
        if set("yYu").intersection(state):
            continue
        expanded = "".join(state[i] for i in order)
        if expanded not in seen and set("gG").intersection(expanded):
            seen.add(expanded)
            actions.append(state)
            valid.append(expanded)
    if not actions:
        raise ValueError("No usable green phase")

    incoming = list(links)
    outgoing = list(dict.fromkeys(lane for group in links.values() for lane in group))
    lengths, speeds = {}, {}
    for lane in incoming + outgoing:
        length = float(lanes[lane]["length"])
        speed = float(lanes[lane]["speed"])
        if not (0 < length < math.inf and 0 < speed < math.inf):
            raise ValueError("Invalid controlled lane attributes")
        lengths[lane], speeds[lane] = length, speed
    return {
        "incoming_lane_list": incoming, "outgoing_lane_list": outgoing,
        "incoming_detector_list": incoming.copy(), "outgoing_detector_list": outgoing.copy(),
        "lane_links": dict(links), "num_links_lane": [len(group) for group in links.values()],
        "action_space": actions, "valid_phase_list": valid, "phase_lane_state": None,
        "phase_type": f"{len(actions)}.",
        # Tls allocates six bits of its 55 features to the controller ordinal.
        "phase_type_vec": [int(bit) for bit in format(ordinal, "06b")],
        "tls_position_vec": [None, None],
        "lane_length_dict": lengths, "lane_max_speed_dict": speeds,
    }


def _parse(root):
    if root.tag != "net" or any(node.tag.split("}")[-1] == "include" for node in root.iter()):
        raise ValueError("Expected a self-contained network")
    lanes, lookup = {}, {}
    for edge in root.findall("edge"):
        for lane in edge.findall("lane"):
            lane_id = lane.attrib["id"]
            key = edge.attrib["id"], lane.attrib["index"]
            if lane_id in lanes or key in lookup:
                raise ValueError("Duplicate lane")
            lanes[lane_id] = lane.attrib
            lookup[key] = lane_id
    # SUMO activates the last loaded program of each controller.
    programs = {light.attrib["id"]: light for light in root.findall("tlLogic")}
    connections = defaultdict(list)
    for node in root.findall("connection"):
        c = node.attrib
        if "tl" in c:
            incoming = lookup[c["from"], c["fromLane"]]
            outgoing = lookup[c["to"], c["toLane"]]
            connections[c["tl"]].append((int(c["linkIndex"]), incoming, outgoing))
    if not programs or programs.keys() != connections.keys():
        raise ValueError("Missing traffic lights or controlled connections")
    parsed = {}
    phase_types = {}
    upstream = defaultdict(set)
    downstream = defaultdict(set)
    for ordinal, key in enumerate(sorted(programs)):
        light = _controller(programs[key], connections[key], lanes, ordinal)
        if len(programs) > 64:
            # The native six-bit feature represents phase type. On large
            # networks share it across identical movement/phase layouts, as
            # in the native type-based builders. Never truncate an index.
            layout = (tuple(light["num_links_lane"]), tuple(light["valid_phase_list"]))
            code = phase_types.setdefault(layout, len(phase_types))
            light["phase_type_vec"] = [int(bit) for bit in format(code, "06b")]
        parsed[key] = light
        for lane in light["incoming_lane_list"]:
            downstream[lane].add(key)
        for lane in light["outgoing_lane_list"]:
            upstream[lane].add(key)
    for key, light in parsed.items():
        neighbors = set()
        for lane in light["incoming_lane_list"]:
            neighbors.update(upstream[lane])
        for lane in light["outgoing_lane_list"]:
            neighbors.update(downstream[lane])
        light["neighbor_list"] = sorted(neighbors - {key})
    return parsed


def parse_scene(network: Path) -> tuple[dict, str, list[Path]]:
    """Return controller configs, observation mode and trusted detector sources."""
    try:
        root = XML.parse(network, forbid_dtd=True).getroot()
        parsed = _parse(root)
    except (ParseError, LookupError) as exc:
        raise ValueError("Malformed SUMO network") from exc
    return _native_config(network, parsed)
