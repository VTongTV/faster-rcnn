"""parse a pascal voc xml annotation file into a dict.

returns {name, size, objects: [{name, bbox, difficult}]}.
"""
import xml.etree.ElementTree as ET


def parse_voc_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    name = root.findtext("filename")
    size_el = root.find("size")
    size = None
    if size_el is not None:
        size = {
            "width": int(size_el.findtext("width")),
            "height": int(size_el.findtext("height")),
            "depth": int(size_el.findtext("depth")),
        }
    objects = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        bbox = {
            "xmin": float(bnd.findtext("xmin")),
            "ymin": float(bnd.findtext("ymin")),
            "xmax": float(bnd.findtext("xmax")),
            "ymax": float(bnd.findtext("ymax")),
        }
        difficult_el = obj.find("difficult")
        difficult = int(difficult_el.text) if difficult_el is not None else 0
        objects.append({
            "name": obj.findtext("name"),
            "bbox": bbox,
            "difficult": difficult,
        })
    return {"filename": name, "size": size, "objects": objects}
