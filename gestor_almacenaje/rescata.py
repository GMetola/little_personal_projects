#!/usr/bin/env python3
"""Copia al disco maestro los archivos de otro disco cuyo contenido no está en el maestro.

Uso típico:
    python3 rescata.py ~/indices/SSD__Music.json ~/indices/Seagate__Music.json            # solo muestra el plan
    python3 rescata.py ~/indices/SSD__Music.json ~/indices/Seagate__Music.json --ejecutar # copia

Los archivos se copian a <raíz del maestro>/_rescatado/<disco>/<ruta original>, conservando
la ruta de origen para poder recolocarlos después con calma. Se copia una sola vez cada
contenido; si en el origen había varias copias, sus rutas quedan en el registro CSV.

Seguridad:
  - Nunca borra ni modifica nada en el disco de origen.
  - Nunca sobrescribe en el destino: si ya existe un archivo distinto con ese nombre, añade " (2)".
  - Tras copiar, compara el hash completo de origen y copia; si no coinciden, borra la copia.
  - Si un archivo del origen ha cambiado desde que se indexó, lo salta y avisa.
"""

import argparse
import csv
import fnmatch
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePath

from indexa import BASURA, huella_completa


def format_size(bytes_size: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def destino_libre(ruta: Path) -> Path:
    """Devuelve una ruta que no exista añadiendo ' (2)', ' (3)'... al nombre."""
    n = 2
    candidata = ruta
    while candidata.exists():
        candidata = ruta.with_name(f"{ruta.stem} ({n}){ruta.suffix}")
        n += 1
    return candidata


def debe_excluirse(ruta: str, patrones: list[str]) -> bool:
    """Comprueba si una ruta debe excluirse según los patrones.

    Los patrones pueden ser:
    - "Nombre" o "Nombre/*" → excluye archivos en Nombre/
    - "*.mp4" → excluye por extensión
    - "Carpeta/Subcarpeta/*" → excluye por ruta relativa
    """
    for patron in patrones:
        # Si el patrón es simple (sin wildcards), añade /* para que coincida con el directorio
        if '*' not in patron and '?' not in patron:
            # Intenta como directorio exacto primero
            if ruta.startswith(patron + "/") or ruta.startswith(patron + "\\"):
                return True
        else:
            # Usa fnmatch para patrones con comodines
            if fnmatch.fnmatch(ruta, patron) or fnmatch.fnmatch(ruta.replace("\\", "/"), patron):
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Copia al maestro los archivos que solo existen en otro disco.")
    parser.add_argument("maestro", help="Índice del disco maestro (.json)")
    parser.add_argument("origen", help="Índice del disco del que rescatar (.json)")
    parser.add_argument("--ejecutar", action="store_true", help="Copiar de verdad (sin esto solo se muestra el plan)")
    parser.add_argument("--destino", help="Carpeta destino (por defecto <raíz maestro>/_rescatado/<disco>)")
    parser.add_argument("--ignora", action="append", default=[], metavar="NOMBRE",
                        help=f"Nombre de archivo a no rescatar (se puede repetir). Siempre se ignoran: {', '.join(sorted(BASURA))}")
    parser.add_argument("--excluir", action="append", default=[], metavar="PATRÓN",
                        help="Patrón de ruta relativa a no rescatar, p. ej. 'Vision Artificial/Videos MOVA/*' o '*.mp4' (se puede repetir)")
    args = parser.parse_args()

    with open(args.maestro, encoding="utf-8") as f:
        maestro = json.load(f)
    with open(args.origen, encoding="utf-8") as f:
        origen = json.load(f)
    if maestro["tipo_huella"] != origen["tipo_huella"]:
        sys.exit("Error: los índices usan huellas distintas. Genéralos con la misma opción.")

    ignorados = BASURA | {n.lower() for n in args.ignora}
    en_maestro = {a["huella"] for a in maestro["archivos"] if a.get("huella")}

    # huella -> archivos del origen con ese contenido que faltan en el maestro
    faltan: dict[str, list[dict]] = defaultdict(list)
    ignorados_n = 0
    for a in origen["archivos"]:
        if not a.get("huella") or a["huella"] in en_maestro:
            continue
        if PurePath(a["ruta"]).name.lower() in ignorados or debe_excluirse(a["ruta"], args.excluir):
            ignorados_n += 1
            continue
        faltan[a["huella"]].append(a)

    raiz_origen = Path(origen["raiz"])
    destino = Path(args.destino).expanduser() if args.destino else Path(maestro["raiz"]) / "_rescatado" / origen["disco"]
    total = sum(v[0]["tamano"] for v in faltan.values())

    print(f"Maestro: {maestro['disco']}  {maestro['raiz']}  (indexado {maestro['fecha']})")
    print(f"Origen:  {origen['disco']}  {origen['raiz']}  (indexado {origen['fecha']})")
    print(f"Destino: {destino}\n")
    print(f"{len(faltan)} contenidos del origen no están en el maestro ({format_size(total)})")
    if ignorados_n:
        print(f"  ({ignorados_n} archivos ignorados o excluidos)")
    if not faltan:
        print("\nNada que rescatar: todo el contenido del origen ya está en el maestro.")
        return

    # Resumen por carpeta de primer nivel
    por_carpeta = defaultdict(lambda: [0, 0])
    for archivos in faltan.values():
        partes = PurePath(archivos[0]["ruta"]).parts
        clave = partes[0] if len(partes) > 1 else "(raíz)"
        por_carpeta[clave][0] += 1
        por_carpeta[clave][1] += archivos[0]["tamano"]
    print()
    for carpeta in sorted(por_carpeta, key=str.lower):
        n, t = por_carpeta[carpeta]
        print(f"  {n:6}  {format_size(t):>10}  {carpeta}")

    if not args.ejecutar:
        print("\nModo prueba: no se ha copiado nada. Añade --ejecutar para copiar.")
        return

    if not raiz_origen.is_dir():
        sys.exit(f"\nError: el disco de origen no está montado en '{raiz_origen}'.")
    destino.mkdir(parents=True, exist_ok=True)
    libre = shutil.disk_usage(destino).free
    if libre < total * 1.05:
        sys.exit(f"\nError: espacio insuficiente en destino ({format_size(libre)} libres, hacen falta {format_size(total)}).")

    registro = destino / f"rescate_{datetime.now():%Y%m%d_%H%M%S}.csv"
    cuenta = defaultdict(int)
    print(f"\nCopiando {len(faltan)} archivos ...")
    with open(registro, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["resultado", "origen", "copia", "otras_rutas_en_origen", "tamano", "huella"])
        for i, (h, archivos) in enumerate(sorted(faltan.items(), key=lambda x: x[1][0]["ruta"].lower()), 1):
            archivos.sort(key=lambda a: a["ruta"].lower())
            a = archivos[0]
            otras = " | ".join(x["ruta"] for x in archivos[1:])
            src = raiz_origen / a["ruta"]
            dst = destino / a["ruta"]
            try:
                st = src.stat()
                if st.st_size != a["tamano"] or int(st.st_mtime) != a["mtime"]:
                    resultado = "saltado: cambiado desde que se indexó"
                else:
                    hash_src = huella_completa(str(src), st.st_size)
                    if dst.exists() and huella_completa(str(dst), dst.stat().st_size) == hash_src:
                        resultado = "ya estaba copiado"
                    else:
                        dst = destino_libre(dst)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
                        if huella_completa(str(dst), dst.stat().st_size) == hash_src:
                            resultado = "copiado"
                        else:
                            dst.unlink()
                            resultado = "ERROR: la copia no coincide, borrada"
            except OSError as e:
                resultado = f"ERROR: {e}"
            cuenta[resultado.split(":")[0]] += 1
            writer.writerow([resultado, a["ruta"], os.path.relpath(dst, destino), otras, a["tamano"], h])
            if resultado.startswith(("ERROR", "saltado")):
                print(f"\n  {resultado}: {a['ruta']}")
            print(f"\r  {i}/{len(faltan)}", end="", flush=True)

    print("\n")
    for resultado, n in sorted(cuenta.items()):
        print(f"  {resultado}: {n}")
    print(f"\nRegistro guardado en '{registro}'")
    print("\nSiguiente paso: vuelve a indexar el maestro y compara de nuevo. Cuando no falte nada, el origen es prescindible:")
    print(f"  python3 indexa.py '{maestro['raiz']}' -d {maestro['disco']}")
    print(f"  python3 compara.py {args.maestro} {args.origen} --solo-diferencias")


if __name__ == "__main__":
    main()
