#!/usr/bin/env python3
"""Compara dos o más índices creados con indexa.py.

Los archivos se emparejan por contenido (huella), no por nombre ni ruta, así que un
archivo movido o renombrado cuenta como presente. Muestra:

  1. Resumen por disco: cuántos archivos le faltan a cada uno respecto a los demás.
  2. Resumen por carpeta (al nivel indicado con --nivel): archivos que faltan en cada
     otro disco. Una carpeta con 0 faltantes está completamente copiada en ese disco.
  3. Un CSV con una fila por contenido distinto y su ruta en cada disco
     (por defecto solo los que no están en todos los discos; --todo para incluirlos todos).

Además marca como "¿versión distinta?" los archivos que faltan en otro disco cuando allí
hay un archivo con el mismo nombre que tampoco tiene pareja (típico de MP3 con etiquetas
retocadas).
"""

import argparse
import csv
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path, PurePath

from indexa import BASURA


def format_size(bytes_size: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def normaliza_nombre(nombre: str) -> str:
    """Minúsculas y sin tildes, para detectar el mismo archivo con contenido distinto."""
    nombre = unicodedata.normalize("NFKD", nombre.lower())
    return "".join(c for c in nombre if not unicodedata.combining(c))


def carpeta_de(ruta: str, nivel: int) -> str:
    partes = PurePath(ruta).parts[:-1]
    return "/".join(partes[:nivel]) if partes else "(raíz)"


def carga_indice(ruta: str) -> dict:
    with open(ruta, encoding="utf-8") as f:
        indice = json.load(f)
    # Thumbs.db y desktop.ini los regenera Windows: no cuentan como diferencias
    indice["archivos"] = [a for a in indice["archivos"]
                          if a.get("huella") and PurePath(a["ruta"]).name.lower() not in BASURA]
    return indice


def main():
    parser = argparse.ArgumentParser(description="Compara índices de distintos discos generados con indexa.py.")
    parser.add_argument("indices", nargs="+", help="Dos o más archivos de índice (.json)")
    parser.add_argument("-n", "--nivel", type=int, default=1, help="Profundidad de carpetas en el resumen (por defecto 1)")
    parser.add_argument("-o", "--csv", help="Ruta del CSV de detalle (por defecto comparacion_<discos>.csv junto al primer índice)")
    parser.add_argument("--todo", action="store_true", help="Incluir en el CSV también los archivos presentes en todos los discos")
    parser.add_argument("--solo-diferencias", action="store_true", help="En el resumen por carpeta, ocultar las carpetas sin faltantes")
    args = parser.parse_args()

    if len(args.indices) < 2:
        sys.exit("Error: hacen falta al menos dos índices.")

    indices = [carga_indice(r) for r in args.indices]
    tipos = {i["tipo_huella"] for i in indices}
    if len(tipos) > 1:
        sys.exit(f"Error: los índices usan huellas distintas ({', '.join(tipos)}). Genéralos todos con la misma opción.")

    # Etiqueta única para cada índice (disco, o disco/carpeta si se repite)
    etiquetas = [i["disco"] for i in indices]
    if len(set(etiquetas)) < len(etiquetas):
        etiquetas = [f"{i['disco']}/{Path(i['raiz']).name}" for i in indices]

    # huella -> etiqueta -> [rutas]
    por_huella: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    tamanos: dict[str, int] = {}
    for etq, ind in zip(etiquetas, indices):
        for a in ind["archivos"]:
            por_huella[a["huella"]][etq].append(a["ruta"])
            tamanos[a["huella"]] = a["tamano"]

    # etiqueta -> nombres normalizados de sus archivos que no están en todos los discos
    nombres_sin_pareja: dict[str, set[str]] = defaultdict(set)
    for rutas in por_huella.values():
        if len(rutas) < len(etiquetas):
            for etq, rs in rutas.items():
                nombres_sin_pareja[etq].update(normaliza_nombre(PurePath(r).name) for r in rs)

    # 1. Resumen por disco
    print("\n=== Resumen por disco ===\n")
    for etq, ind in zip(etiquetas, indices):
        huellas = {a["huella"] for a in ind["archivos"]}
        duplicados = len(ind["archivos"]) - len(huellas)
        print(f"{etq}  ({ind['raiz']}, indexado {ind['fecha']})")
        print(f"  {len(ind['archivos'])} archivos, {format_size(ind['tamano_total'])}, "
              f"{duplicados} duplicados dentro del propio disco")
        for otra in etiquetas:
            if otra == etq:
                continue
            faltan = [h for h in huellas if otra not in por_huella[h]]
            print(f"  Faltan en {otra}: {len(faltan)} archivos ({format_size(sum(tamanos[h] for h in faltan))})")
        print()

    # 2. Resumen por carpeta
    print(f"=== Resumen por carpeta (nivel {args.nivel}) ===")
    for etq, ind in zip(etiquetas, indices):
        otras = [o for o in etiquetas if o != etq]
        filas = defaultdict(lambda: {"total": 0, "tamano": 0, **{o: 0 for o in otras}, **{o + "_t": 0 for o in otras}})
        for a in ind["archivos"]:
            fila = filas[carpeta_de(a["ruta"], args.nivel)]
            fila["total"] += 1
            fila["tamano"] += a["tamano"]
            for o in otras:
                if o not in por_huella[a["huella"]]:
                    fila[o] += 1
                    fila[o + "_t"] += a["tamano"]

        print(f"\n--- {etq} ---")
        ancho = max([len(c) for c in filas] + [7])
        cabecera = f"{'Carpeta':<{ancho}}  {'Archivos':>8}  {'Tamaño':>10}" + "".join(f"  {'Faltan en ' + o:>26}" for o in otras)
        print(cabecera)
        print("-" * len(cabecera))
        for carpeta in sorted(filas, key=str.lower):
            fila = filas[carpeta]
            if args.solo_diferencias and not any(fila[o] for o in otras):
                continue
            celdas = "".join(f"  {('✔' if fila[o] == 0 else f'{fila[o]} ({format_size(fila[o + "_t"])})'):>26}" for o in otras)
            print(f"{carpeta:<{ancho}}  {fila['total']:>8}  {format_size(fila['tamano']):>10}{celdas}")

    # 3. CSV de detalle
    ruta_csv = Path(args.csv) if args.csv else Path(args.indices[0]).parent / f"comparacion_{'_vs_'.join(e.replace('/', '-') for e in etiquetas)}.csv"
    filas_csv = 0
    posibles_versiones = 0
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["nombre", "tamano", "estado"] + etiquetas + ["huella"])
        for h, rutas in sorted(por_huella.items(), key=lambda x: min(r for rs in x[1].values() for r in rs).lower()):
            falta_en = [e for e in etiquetas if e not in rutas]
            if not falta_en and not args.todo:
                continue
            nombre = PurePath(next(iter(rutas.values()))[0]).name
            if not falta_en:
                estado = "en todos"
            else:
                estado = "falta en " + ", ".join(falta_en)
                version = [e for e in falta_en if normaliza_nombre(nombre) in nombres_sin_pareja[e]]
                if version:
                    estado += f" (¿versión distinta en {', '.join(version)}?)"
                    posibles_versiones += 1
            writer.writerow([nombre, tamanos[h], estado] + [" | ".join(rutas.get(e, [])) for e in etiquetas] + [h])
            filas_csv += 1

    print(f"\nDetalle: {filas_csv} filas en '{ruta_csv}'")
    if posibles_versiones:
        print(f"  {posibles_versiones} de ellas tienen un archivo con el mismo nombre pero contenido distinto en otro disco")


if __name__ == "__main__":
    main()
