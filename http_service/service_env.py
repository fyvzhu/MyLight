"""Per-job SUMO environment adapter. The original map generators are bypassed."""
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from defusedxml import ElementTree as SafeET
from loguru import logger
from sumolib import checkBinary

from env.matsc import MATSC_Env
from env.tls import Tls
from training_scenarios import apply_schema
from .tls_exporter import Recorder, write_config

NEW_CLASSES = {"container", "cable_car", "subway", "aircraft", "wheelchair", "scooter", "drone"}


def validate_input(path, root_tag):
    try:
        root = SafeET.parse(path, forbid_dtd=True).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Malformed {root_tag} XML") from exc
    if root.tag != root_tag:
        raise ValueError(f"Expected {root_tag} XML")
    for element in root.iter():
        if root_tag == "additional" and element.tag not in {"additional", "busStop", "access", "param"}:
            raise ValueError("Only bus stops are supported in the stops attachment")
        tag = element.tag.rsplit("}", 1)[-1]
        keys = [key.rsplit("}", 1)[-1].lower() for key in element.attrib]
        if tag == "param":
            keys.extend(re.split(r"[.:_-]", element.get("key", "").lower()))
        if (tag in {"include", "timedEvent", "rerouter", "calibrator", "vaporizer"}
                or any(key in {"href", "dest", "src"} or key.endswith(("file", "output"))
                       for key in keys)):
            raise ValueError("External resources and output directives are not allowed")
    return root


def validate_demand(scene):
    validate_input(scene / "traffic.rou.xml", "routes")
    if (scene / "stops.add.xml").exists():
        validate_input(scene / "stops.add.xml", "additional")


def prepare_network(source: Path, destination: Path) -> Path:
    root = validate_input(source, "net")
    changed = False
    for element in root.iter():
        if NEW_CLASSES.intersection(element.get("allow", "").split()):
            raise ValueError("Network requires vehicle classes unsupported by SUMO 1.16")
        denied = element.get("disallow", "").split()
        if NEW_CLASSES.intersection(denied):
            remaining = [name for name in denied if name not in NEW_CLASSES]
            if remaining:
                element.set("disallow", " ".join(remaining))
            else:
                del element.attrib["disallow"]
            changed = True
    if not changed:
        return source
    logger.info("SUMO 1.16 仿真副本已过滤旧版本不存在的禁行车型名")
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return destination


class ServiceEnvironment(MATSC_Env):
    def __init__(self, run, scene, spec, schema=None):
        from .scene_adapter import parse_scene

        self.spec = spec
        self.scene = scene
        self.recorder = None
        run.simulation.mkdir(parents=True, exist_ok=True)
        self.network = prepare_network(scene / "network.net.xml", run.simulation / "compatible.net.xml")
        self.configs, self.dataset, detectors = parse_scene(scene / "network.net.xml")
        self.extras = []
        if (scene / "stops.add.xml").exists():
            self.extras.append(scene / "stops.add.xml")
        for detector in detectors:
            tree = ET.parse(detector)
            for node in tree.iter():
                if "file" in node.attrib:
                    node.set("file", os.devnull)
            target = run.simulation / detector.name
            tree.write(target, encoding="utf-8")
            self.extras.append(target)
        super().__init__(0, run, test=True, network="external", schema=schema)
        self.max_test_step = spec["end"] - spec["begin"]
        self.simulation_path.mkdir(parents=True, exist_ok=True)

    def initialization(self):
        self._phase_features = None
        self._attribute_features = {}
        self.config_data = self.configs
        self.tls_map_dataset = self.dataset
        self.tls_list = self.rl_tls_list = list(self.configs)
        self.non_rl_tls_list = []
        for key, data in self.configs.items():
            signal = Tls(key, data, self.simulator)
            self.tls_dict[key] = signal
            self.neighbor_dict[key] = signal.neighbor_list
            self.incoming_lane_dict[key] = signal.incoming_lane_list
            self.outgoing_lane_dict[key] = signal.outgoing_lane_list
            if self.representation_schema and (signal.int_attr_vec.shape != (55,)
                                               or not np.isfinite(signal.int_attr_vec).all()
                                               or len(signal.phase_movement_dict) != signal.action_space_n):
                raise ValueError(f"Incompatible intersection representation: {key}")
        incoming = {lane for lanes in self.incoming_lane_dict.values() for lane in lanes}
        self.outgoing_lane_state_dict = {lane: int(lane in incoming)
                                         for lanes in self.outgoing_lane_dict.values() for lane in lanes}
        self.tls_agent_space = self.tls_all_agent_space = len(self.tls_list)
        movements = max(len(signal.traffic_movement_list) for signal in self.tls_dict.values())
        phases = max(signal.action_space_n for signal in self.tls_dict.values())
        logger.info("场景控制器={} 最大Movement={} 最大相位={} 观测方式={}",
                    self.tls_agent_space, movements, phases, self.dataset)
        if self.representation_schema:
            movements, phases = apply_schema(movements, phases, self.representation_schema)
        self.tls_max_movement_dim = movements
        self.tls_max_phase_dim = phases
        self.tls_movement_feat_dim = 8
        self.tls_obs_space = [movements, 8]
        self.tls_int_attr_space = 55

    def set_world(self, seed, write_unfinished=False):
        self._phase_features = None
        self._attribute_features.clear()
        write_config(self.sumo_file_path, self.network, self.scene / "traffic.rou.xml",
                     self.extras, self.spec["begin"], self.spec["end"], seed)
        self.simulator.start([checkBinary("sumo"), "-c", self.sumo_file_path,
                              "--tripinfo-output", self.trip_file_path,
                              "--tripinfo-output.write-unfinished", str(write_unfinished),
                              "--time-to-teleport", str(self.sumo_teleport_time),
                              "--no-step-log", "--no-warnings", "--xml-validation", "never",
                              "--xml-validation.net", "never", "--xml-validation.routes", "never"])
        lights = set(self.simulator.trafficlight.getIDList())
        if lights != set(self.tls_list):
            raise ValueError("Mismatch between loaded and configured lights")
        self.recorder = Recorder(self.tls_list) if seed == self.spec["replay_seed"] else None

    def step_a_sumo_step(self):
        super().step_a_sumo_step()
        if self.recorder:
            self.recorder.sample(self.simulator.trafficlight)

    def step(self, action_dict):
        remaining = self.max_test_step - self.sumo_step
        if remaining >= self.sumo_steps_green_phase:
            return super().step(action_dict)

        # The terminal fragment can end during yellow. No next decision needs a green observation.
        changed = {key for key, action in action_dict.items()
                   if self.pre_actions_dict[key] is not None and self.pre_actions_dict[key] != action}
        for index in range(remaining):
            for key, action in action_dict.items():
                if index == 0 and key in changed:
                    self.tls_dict[key].set_yellow_phase(self.pre_actions_dict[key], self.sumo_steps_yellow_phase)
                elif (index == 0 and key not in changed) or (index == self.sumo_steps_yellow_phase and key in changed):
                    self.tls_dict[key].set_green_phase(action, self.sumo_steps_green_phase - index)
            self.step_a_sumo_step()
        rewards = self.calculate_reward()
        return {}, rewards, self.check_terminal(), [np.mean(list(rewards.values())), len(changed) / len(action_dict)]
