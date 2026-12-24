"""Record effective per-step light states, including the final partial interval."""
from xml.etree import ElementTree as ET


class Recorder:
    def __init__(self, lights):
        self.segments = {key: [] for key in lights}

    def sample(self, trafficlight):
        for key, segments in self.segments.items():
            state = trafficlight.getRedYellowGreenState(key)
            if segments and segments[-1][0] == state:
                segments[-1][1] += 1
            else:
                segments.append([state, 1])

    def export(self, path, duration, program):
        root = ET.Element("additional")
        for key, segments in self.segments.items():
            if sum(seconds for _, seconds in segments) != duration:
                raise ValueError(f"Incomplete signal recording for {key}")
            logic = ET.SubElement(root, "tlLogic", id=key, type="static", programID=program, offset="0")
            for state, seconds in segments:
                ET.SubElement(logic, "phase", state=state, duration=str(seconds))
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def write_config(path, network, routes, extras, begin, end, seed):
    root = ET.Element("configuration")
    inputs = ET.SubElement(root, "input")
    ET.SubElement(inputs, "net-file", value=str(network))
    ET.SubElement(inputs, "route-files", value=str(routes))
    if extras:
        ET.SubElement(inputs, "additional-files", value=",".join(map(str, extras)))
    window = ET.SubElement(root, "time")
    ET.SubElement(window, "begin", value=str(begin))
    ET.SubElement(window, "end", value=str(end))
    ET.SubElement(ET.SubElement(root, "random_number"), "seed", value=str(seed))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
