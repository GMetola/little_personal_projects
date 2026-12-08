#!/usr/bin/env python3
"""Comprueba que la biblioteca del NAS (/mnt/fotos y /mnt/bilder) tiene todo lo que se decidió llevar y que está igual
que cuando se escribió. Solo lee: no mueve, no borra y no cambia nada (salvo escribir su informe).

Uso:
    python3 verifica_nas.py               # rápido: que cada archivo esté donde debe y nada sobre
    python3 verifica_nas.py --completo    # además lee cada archivo entero y compara su huella (lento por SMB)

Qué se espera en el NAS: cada fila de exporta_plan.csv cuyo último intento en exporta__log.csv acabó "ok", con lo que
hizo después marca_bilder.py (bilder_movidas.csv: movidas a bilder o con la fecha reescrita) y sin lo descartado con
Supr (descartadas_nas.csv). La huella esperada es la última registrada.

Además mira ~/Pictures:
  - archivos que no están en el índice (exif_local__Pictures.json): fotos nuevas que nunca se han llevado al NAS;
  - archivos del índice que ni están en el plan ni se copiaron a <trabajo>/descartadas/local.

Informe: ~/indices/verifica_nas.csv (tipo, ruta, detalle).
"""

import argparse
import json
import os
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from diferencias import INDICES, escribe_csv, lee_csv
from exif_lee import EXT_IMAGEN, EXT_VIDEO
from exporta import TRABAJO_POR_DEFECTO
from indexa import huella_completa

MEDIA = EXT_IMAGEN | EXT_VIDEO


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def recorre(raiz: Path, prefijo: str = "") -> dict[str, Path]:
    """Archivos multimedia bajo raiz (sin .xmp ni ocultos), por ruta relativa normalizada."""
    salida = {}
    for carpeta, dirs, archivos in os.walk(raiz):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for a in archivos:
            if a.startswith(".") or Path(a).suffix.lower() not in MEDIA:
                continue
            p = Path(carpeta, a)
            salida[nfc(prefijo + str(p.relative_to(raiz)))] = p
    return salida


def esperado(indices: Path) -> tuple[dict, list]:
    """{destino actual: {"origen", "huella"}} y la lista de lo que no llegó a exportarse."""
    plan = {nfc(r["destino"]): f"{r['lado']}:{r['ruta']}" for r in lee_csv(indices / "exporta_plan.csv")}
    ultimo = {}
    for r in lee_csv(indices / "exporta__log.csv"):
        ultimo[nfc(r["destino"])] = r
        plan.setdefault(nfc(r["destino"]), f"{r['lado']}:{r['ruta']}")
    hay, sin_exportar = {}, []
    for destino, origen in plan.items():
        r = ultimo.get(destino)
        if r and r["resultado"].startswith("ok"):
            hay[destino] = {"origen": origen, "huella": r["huella"]}
        else:
            sin_exportar.append((destino, r["resultado"] if r else "no está en el registro de exporta.py"))
    for r in lee_csv(indices / "bilder_movidas.csv"):
        antes, despues = nfc(r["antes"]), nfc(r["despues"])
        if r["resultado"].startswith("ok") and antes in hay:
            hay[despues] = dict(hay.pop(antes), huella=r["huella"] or hay[antes]["huella"])
    for r in lee_csv(indices / "descartadas_nas.csv"):
        hay.pop(nfc(r["destino"]), None)
    return hay, sin_exportar


def main():
    p = argparse.ArgumentParser(description="Comprueba que el NAS tiene todo lo exportado (solo lee).")
    p.add_argument("--completo", action="store_true", help="Comparar la huella de cada archivo (lee todo)")
    p.add_argument("--nas", default="/mnt/fotos")
    p.add_argument("--bilder", default="/mnt/bilder")
    p.add_argument("--local", default=str(Path.home() / "Pictures"))
    p.add_argument("--trabajo", default=TRABAJO_POR_DEFECTO)
    p.add_argument("-j", type=int, default=4, help="Archivos a la vez con --completo (por defecto 4)")
    args = p.parse_args()

    nas, bilder = Path(args.nas), Path(args.bilder)
    for d in (nas, bilder):
        if not os.path.ismount(d) or not any(d.iterdir()):
            sys.exit(f"Error: '{d}' no está montado o está vacío.")

    hay, sin_exportar = esperado(INDICES)
    print(f"Recorriendo {nas} y {bilder} ...")
    en_nas = recorre(nas) | recorre(bilder, "bilder/")
    minus = {k.lower(): k for k in en_nas}

    filas, faltan, presentes = [], [], {}
    for destino, info in hay.items():
        real = destino if destino in en_nas else minus.get(destino.lower())
        if real:
            presentes[destino] = (en_nas[real], info)
        else:
            faltan.append(destino)
            filas.append({"tipo": "falta en el NAS", "ruta": destino, "detalle": info["origen"]})
    conocidos = {d.lower() for d in hay}
    sobran = sorted(k for k in en_nas if k.lower() not in conocidos)
    filas += [{"tipo": "en el NAS sin registro", "ruta": k, "detalle": ""} for k in sobran]
    filas += [{"tipo": "no exportada", "ruta": d, "detalle": r} for d, r in sin_exportar]

    distintas = []
    if args.completo:
        con_huella = [(d, ruta, i["huella"]) for d, (ruta, i) in presentes.items() if i["huella"]]
        print(f"Comparando la huella de {len(con_huella)} archivos ...")

        def mira(t):
            d, ruta, h = t
            try:
                return d, huella_completa(str(ruta), ruta.stat().st_size) == h, ""
            except OSError as e:
                return d, False, str(e)

        with ThreadPoolExecutor(args.j) as ex:
            for n, (d, ok, err) in enumerate(ex.map(mira, con_huella), 1):
                if not ok:
                    distintas.append(d)
                    filas.append({"tipo": "huella distinta", "ruta": d, "detalle": err})
                if n % 500 == 0:
                    print(f"\r  {n}/{len(con_huella)}", end="", flush=True)
        print()

    # ~/Pictures: lo nuevo desde el índice y lo que no tiene destino
    nuevas, sin_destino = [], []
    ruta_indice = INDICES / "exif_local__Pictures.json"
    if Path(args.local).is_dir() and ruta_indice.exists():
        indice = json.loads(ruta_indice.read_text(encoding="utf-8"))
        en_indice = {nfc(a["ruta"]) for a in indice["archivos"]}
        nuevas = sorted(set(recorre(Path(args.local))) - en_indice)
        en_plan = {nfc(o.split(":", 1)[1]) for o in
                   [f"{r['lado']}:{r['ruta']}" for r in lee_csv(INDICES / "exporta_plan.csv")] if o.startswith("local:")}
        descartadas = set(recorre(Path(args.trabajo) / "descartadas" / "local"))
        sin_destino = sorted(en_indice - en_plan - descartadas)
        filas += [{"tipo": "nueva en ~/Pictures", "ruta": r, "detalle": f"no estaba al indexar ({indice['fecha']})"}
                  for r in nuevas]
        filas += [{"tipo": "local sin destino", "ruta": r, "detalle": "ni en el plan ni en descartadas/local"}
                  for r in sin_destino]

    salida = INDICES / "verifica_nas.csv"
    escribe_csv(salida, ["tipo", "ruta", "detalle"], filas)
    print(f"\nEsperados en el NAS: {len(hay)}   presentes: {len(presentes)}")
    print(f"  Faltan en el NAS:            {len(faltan)}")
    print(f"  En el NAS sin registro:      {len(sobran)}")
    print(f"  Nunca exportados (error):    {len(sin_exportar)}")
    if args.completo:
        print(f"  Huella distinta:             {len(distintas)}")
    print(f"  Nuevas en ~/Pictures:        {len(nuevas)}")
    print(f"  Locales sin destino:         {len(sin_destino)}")
    print(f"\nDetalle en '{salida}'.")


if __name__ == "__main__":
    main()
