"""Extract the original 1.7B SDPO and SRPO vector paths from the archived Figure 4.
Optional provenance check. Use PyMuPDF 1.26.5 and the specific source PDF below.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import fitz

SOURCE = "c82d15969533c2a6144a6e80a9c63fa5c9a63ac30688efd7717a09f896830ca2"


def extract(source, destination):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Expected the archived cross_scale_full.pdf. Path indices and axes are file-specific.")
    with fitz.open(source) as doc:
        drawings = doc[0].get_drawings()
    records = []
    for metric, method, index, end in (
        ("validation", "sdpo", 113, 300), ("validation", "srpo", 115, 285),
        ("reward", "sdpo", 147, 300), ("reward", "srpo", 149, 288),
    ):
        validation = metric == "validation"
        left, bottom, span, stride = (54, .20, .42, 5) if validation else (375.75, .05, .73, 1)
        steps = list(range(stride, end + 1, stride))
        def coordinates(path_id):
            path = drawings[path_id]["items"]
            if not all(seg[0] == "l" for seg in path):
                raise ValueError("Expected a vector polyline")
            points = [path[0][1]] + [seg[2] for seg in path]
            values = []
            for x, y in points:
                step = (x - left) * 300 / 273.75
                if abs(step - round(step)) > .01:
                    raise ValueError("Unexpected training step")
                values.append((round(step), bottom + (349.5 - y) * span / 116.25))
            return values
        thin = coordinates(index)
        thick = coordinates(index + 1)
        # Both original SRPO smoothed paths extend horizontally to 300 after
        # the final observation. Remove just the duplicate right-edge vertex.
        if method == "srpo":
            if thick[-1] != (300, thick[-2][1]) or thick[-2][0] != end:
                raise ValueError("Unexpected SRPO tail")
            thick.pop()
        if [s for s, _ in thin] != steps or [s for s, _ in thick] != steps:
            raise ValueError("Inconsistent timestamps")
        for (s, raw), (_, smooth) in zip(thin, thick):
            records.append([metric, method, s, f"{raw:.11f}", f"{smooth:.11f}"])
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["metric", "method", "step", "digitized_unsmoothed", "digitized_ema"])
        writer.writerows(records)
    print(f"Extracted {len(records)} observed steps across four traces into {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pdf", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    extract(args.source_pdf, args.output_csv)
