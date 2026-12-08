#!/usr/bin/env python3
"""Convierte el historial de ubicaciones de Google Takeout (Timeline.json) a GPX, un archivo por año.

Uso:
    python3 timeline.py ~/Downloads/Takeout/Timeline/Timeline.json            # -> ~/indices/timeline/
    python3 timeline.py ~/Downloads/Takeout/Timeline/Timeline.json -o /mnt/nas/gps

Es el formato nuevo (desde 2025 el historial vive en el móvil): "semanticSegments" y "rawSignals",
con las coordenadas como texto "40.37°, -3.77°". Puntos que se sacan, todos con su hora:
  - timelinePath: el recorrido fino (la mayoría de los puntos).
  - activity: inicio y fin de cada desplazamiento.
  - visit: el sitio de la visita, a la hora de llegada y a la de salida.
  - rawSignals.position: lecturas en bruto del último mes, con altitud.
Los "timelineMemory" (resúmenes de viajes) no traen coordenadas y se ignoran.

Los GPX resultantes se importan en Dawarich (Imports -> GPX) o en cualquier otro visor.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

COORD = re.compile(r"(-?\d+(?:\.\d+)?)°?,\s*(-?\d+(?:\.\d+)?)°?")


def coordenadas(texto: str) -> tuple[float, float] | None:
    m = COORD.match(texto.strip())
    return (float(m[1]), float(m[2])) if m else None


def hora(texto: str) -> datetime:
    return datetime.fromisoformat(texto).astimezone(timezone.utc)


def puntos(datos: dict):
    """Genera (hora UTC, lat, lon, altitud o None, origen)."""
    for seg in datos.get("semanticSegments", []):
        for p in seg.get("timelinePath", []):
            if c := coordenadas(p["point"]):
                yield hora(p["time"]), *c, None, "path"
        if act := seg.get("activity"):
            for extremo, cuando in (("start", "startTime"), ("end", "endTime")):
                if (ll := act.get(extremo, {}).get("latLng")) and (c := coordenadas(ll)):
                    yield hora(seg[cuando]), *c, None, "activity"
        if visita := seg.get("visit"):
            ll = visita.get("topCandidate", {}).get("placeLocation", {}).get("latLng")
            if ll and (c := coordenadas(ll)):
                yield hora(seg["startTime"]), *c, None, "visit"
                yield hora(seg["endTime"]), *c, None, "visit"
    for señal in datos.get("rawSignals", []):
        if (pos := señal.get("position")) and (c := coordenadas(pos["LatLng"])):
            yield hora(pos["timestamp"]), *c, pos.get("altitudeMeters"), "raw"


def escribe_gpx(ruta: Path, nombre: str, lista: list) -> None:
    with ruta.open("w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<gpx version="1.1" creator="timeline.py" xmlns="http://www.topografix.com/GPX/1/1">\n'
                f"<trk><name>{escape(nombre)}</name><trkseg>\n")
        for t, lat, lon, alt, origen in lista:
            ele = f"<ele>{alt:.1f}</ele>" if alt is not None else ""
            f.write(f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}">{ele}'
                    f"<time>{t.strftime('%Y-%m-%dT%H:%M:%SZ')}</time><src>{origen}</src></trkpt>\n")
        f.write("</trkseg></trk>\n</gpx>\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timeline", type=Path, help="Timeline.json del Takeout")
    ap.add_argument("-o", "--salida", type=Path, default=Path.home() / "indices" / "timeline")
    args = ap.parse_args()

    datos = json.loads(args.timeline.read_text(encoding="utf-8"))
    # Mismo segundo y mismo sitio = mismo punto (las visitas y actividades se solapan en sus extremos).
    unicos = {}
    for p in puntos(datos):
        unicos.setdefault((p[0], round(p[1], 5), round(p[2], 5)), p)
    if not unicos:
        sys.exit("No hay puntos: ¿es el Timeline.json del formato nuevo?")

    por_año = defaultdict(list)
    for p in sorted(unicos.values()):
        por_año[p[0].year].append(p)

    args.salida.mkdir(parents=True, exist_ok=True)
    for año, lista in sorted(por_año.items()):
        ruta = args.salida / f"timeline_{año}.gpx"
        escribe_gpx(ruta, f"Google Timeline {año}", lista)
        print(f"{ruta}: {len(lista)} puntos ({lista[0][0]:%Y-%m-%d} -> {lista[-1][0]:%Y-%m-%d})")
    print(f"Total: {len(unicos)} puntos")


if __name__ == "__main__":
    main()
