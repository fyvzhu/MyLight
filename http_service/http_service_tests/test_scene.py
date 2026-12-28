import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from env.tls import Tls
from http_service.scene_adapter import parse_scene


MAPS = Path(__file__).resolve().parents[2] / "maps"
NETWORK = """<net>
    <edge id="east_in"><lane id="east_in_0" index="0" length="77.2" speed="11.3"/></edge>
    <edge id="west"><lane id="west_0" index="0" length="54" speed="10"/></edge>
    <edge id="road"><lane id="road_0" index="0" length="99" speed="12"/>
        <lane id="road_1" index="1" length="99" speed="13"/></edge>
    <edge id="end"><lane id="end_0" index="0" length="40" speed="10"/></edge>
    <tlLogic id="A" programID="0">
        <phase duration="2" state="rrr"/><phase duration="20" state="Ggr"/>
        <phase duration="3" state="Gyr"/><phase duration="20" state="rrG"/>
        <phase duration="5" state="Ggr"/>
    </tlLogic>
    <tlLogic id="B"><phase duration="10" state="G"/></tlLogic>
    <connection tl="A" linkIndex="2" from="east_in" fromLane="0" to="end" toLane="0"/>
    <connection tl="A" linkIndex="0" from="east_in" fromLane="0" to="road" toLane="1"/>
    <connection tl="A" linkIndex="1" from="west" fromLane="0" to="road" toLane="1"/>
    <connection tl="A" linkIndex="0" from="east_in" fromLane="0" to="road" toLane="0"/>
    <connection tl="B" linkIndex="0" from="road" fromLane="0" to="end" toLane="0"/>
</net>"""


class SceneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.network = Path(temp.name) / "network.net.xml"

    def test_signal_order_and_grouped_movement_order_are_distinct(self):
        self.network.write_text(NETWORK)
        config, dataset, detectors = parse_scene(self.network)
        self.assertEqual((dataset, detectors), ("resco", []))
        self.assertEqual(set(config), {"A", "B"})
        a = Tls("A", config["A"], None)
        self.assertEqual(a.action_space, ["Ggr", "rrG"])
        self.assertEqual(a.traffic_movement_list, [
            ("east_in_0", "road_1"), ("east_in_0", "road_0"),
            ("east_in_0", "end_0"), ("west_0", "road_1")])
        self.assertEqual(a.valid_phase_list, ["GGrg", "rrGr"])
        self.assertEqual(a.phase_movement_dict["GGrg"], [1, 1, 0, 0.5])
        self.assertEqual(a.num_links_lane, [3, 1])
        self.assertEqual(a.neighbor_list, ["B"])
        self.assertEqual(a.lane_length_dict["east_in_0"], 77.2)
        self.assertEqual(a.lane_max_speed_dict["road_1"], 13)
        self.assertEqual(len(a.int_attr_vec), 55)

    def test_incompatible_networks_fail_before_starting_sumo(self):
        for bad in ("<net/>", "<net>", "<!DOCTYPE net>" + NETWORK,
                    NETWORK.replace("<net>", '<net><include href="x"/>'),
                    NETWORK.replace('linkIndex="1"', 'linkIndex="-1"'),
                    NETWORK.replace('state="rrG"', 'state="RrG"'),
                    NETWORK.replace('state="rrG"', 'state="rrGG"'),
                    NETWORK.replace('state="G"', 'state="y"'),
                    NETWORK.replace('toLane="1"', 'toLane="9"'),
                    NETWORK.replace('speed="11.3"', 'speed="nan"')):
            with self.subTest(bad=bad):
                self.network.write_text(bad)
                with self.assertRaises(ValueError):
                    parse_scene(self.network)

    def test_only_matching_network_gets_trusted_detectors(self):
        folder = MAPS / "grid_network_5_5"
        original = (folder / "grid_network_5_5.net.xml").read_bytes()
        self.network.write_bytes(original)
        config, dataset, detectors = parse_scene(self.network)
        self.assertEqual(len(config), 25)
        self.assertEqual(dataset, "ma2c")
        self.assertEqual(detectors, [folder / "grid_network_5_5.add.xml"])
        self.assertEqual(config["nt1"]["neighbor_list"], ["nt6", "nt2", None, None])
        self.network.write_bytes(original.replace(b'phase duration="30"', b'phase duration="31"', 1))
        _, dataset, detectors = parse_scene(self.network)
        self.assertEqual((dataset, detectors), ("resco", []))

    def test_stale_movement_order_disables_native_metadata(self):
        folder = MAPS / "grid_network_5_5"
        local = self.network.parent / folder.name
        local.mkdir()
        for filename in ("grid_network_5_5.net.xml", "grid_network_5_5.add.xml"):
            (local / filename).write_bytes((folder / filename).read_bytes())
        name = "grid_network_5_5_config.json"
        data = json.loads((folder / name).read_bytes())
        data["nt1"]["lane_links"] = dict(reversed(data["nt1"]["lane_links"].items()))
        (local / name).write_text(json.dumps(data))
        with patch("http_service.scene_adapter.MAPS", self.network.parent):
            config, dataset, detectors = parse_scene(local / "grid_network_5_5.net.xml")
        self.assertEqual((dataset, detectors), ("resco", []))
        self.assertEqual(next(iter(config["nt1"]["lane_links"])), "nt6_nt1_0")

    def test_shared_shenzhen_network_always_controls_all_lights(self):
        self.network.write_bytes((MAPS / "shenzhen_network_29/osm.net.xml").read_bytes())
        config, dataset, detectors = parse_scene(self.network)
        self.assertEqual(len(config), 55)
        self.assertEqual(dataset, "gesa")
        self.assertEqual(detectors, [MAPS / "shenzhen_network_55/e2detectors.add.xml"])

    def test_real_grouped_signals_keep_every_movement(self):
        config, _, _ = parse_scene(MAPS / "ingolstadt_network_21/ingolstadt_network_21.net.xml")
        light = Tls("243641585", config["243641585"], None)
        self.assertEqual(light.action_space, ["rGgG", "rGGr", "Grrr"])
        self.assertEqual(light.valid_phase_list, ["rrrrGgGGGG", "rrrrGGrrrr", "GGGGrrrrrr"])
        self.assertEqual(len(light.traffic_movement_list), 10)

    def test_grid_mixed_green_yellow_is_a_transition(self):
        config, dataset, detectors = parse_scene(MAPS / "grid_network_4_4/grid_network_4_4.net.xml")
        self.assertEqual((len(config), dataset, detectors), (16, "resco", []))
        self.assertEqual(len(config["A0"]["action_space"]), 8)
        self.assertTrue(all("y" not in p for p in config["A0"]["action_space"]))

    def test_large_external_network_encodes_phase_types_without_wrapping_ids(self):
        network = (MAPS.parents[1] / '项目联动/SUMO-Agent/tests/results/branch-matrix'
                   / 'gen/ng-place_area-full.net.xml')
        if not network.exists():
            self.skipTest('SUMO Agent campus fixture unavailable')
        config, _, _ = parse_scene(network)
        self.assertEqual(len(config), 324)
        types = {(tuple(v['num_links_lane']), tuple(v['valid_phase_list'])) for v in config.values()}
        encodings = {tuple(v['phase_type_vec']) for v in config.values()}
        self.assertEqual(len(types), len(encodings))
        self.assertTrue(all(len(bits) == 6 for bits in encodings))
