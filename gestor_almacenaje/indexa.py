#!/usr/bin/env python3
"""Genera un índice plano de todos los archivos de una carpeta (una "foto" del disco).

El índice guarda, por archivo: ruta relativa, tamaño, fecha de modificación y una
huella de contenido. Así se pueden comparar discos que no están conectados a la vez
(ver compara.py).

Huella rápida (por defecto): blake2b de tamaño + primeros, centrales y últimos 64 KB.
Es suficiente para distinguir archivos multimedia y lee muy poco de cada archivo.
Con --completo se calcula el hash del archivo entero.

Si ya existe un índice anterior con el mismo nombre, se reutilizan las huellas de los
archivos cuya ruta, tamaño y fecha no han cambiado, de modo que repetir es casi instantáneo.
"""

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

BLOQUE = 64 * 1024
VERSION_INDICE = 1
# Archivos que Windows regenera solo; no merece la pena rescatarlos ni tenerlos en cuenta
BASURA = {"thumbs.db", "desktop.ini"}
# Carpetas de sistema/cache de Windows que no merece la pena indexar
EXCLUIDAS_POR_DEFECTO = {
    "AppData/*",          # caches, temps, package cache
    "NTUSER.DAT*",              # archivos del registro
    "ntuser.dat*",              # archivos del registro (minúsculas)
    "System Volume Information/*",
    "$Recycle.Bin/*",
    "Saved Games/*",
    "venv/*",
    "envs_python/*",
    "git/*",
    "Datos de programa/*",
    "tensorflow_datasets/*",
    "wandb/*",
    ".git/*",
    ".venv/*",
    "__pycache__/*",
    "*RECYCLE*"
}


def huella_rapida(ruta: str, tamano: int) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(str(tamano).encode())
    with open(ruta, "rb") as f:
        if tamano <= 3 * BLOQUE:
            h.update(f.read())
        else:
            h.update(f.read(BLOQUE))
            f.seek(tamano // 2)
            h.update(f.read(BLOQUE))
            f.seek(-BLOQUE, os.SEEK_END)
            h.update(f.read(BLOQUE))
    return "r:" + h.hexdigest()


def huella_completa(ruta: str, tamano: int) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(ruta, "rb") as f:
        while bloque := f.read(1024 * 1024):
            h.update(bloque)
    return "c:" + h.hexdigest()


def recorre(raiz: Path, incluir_ocultos: bool, excluir: set[str] | None = None) -> list[dict]:
    """Devuelve la lista de archivos bajo raiz, sin seguir enlaces simbólicos.

    Args:
        raiz: Ruta raíz a recorrer
        incluir_ocultos: Si incluir archivos/carpetas ocultos
        excluir: Patrones de rutas a excluir (relativas a raiz), p. ej. "AppData/*", "*.tmp"
    """
    if excluir is None:
        excluir = set()

    def debe_excluirse(ruta_rel: str) -> bool:
        for patron in excluir:
            # Si el patrón es simple (sin wildcards), trata como prefijo de directorio
            if '*' not in patron and '?' not in patron:
                if ruta_rel.startswith(patron + "/") or ruta_rel.startswith(patron + "\\"):
                    return True
            else:
                # Usa fnmatch para patrones con comodines
                if fnmatch.fnmatch(ruta_rel, patron) or fnmatch.fnmatch(ruta_rel.replace("\\", "/"), patron):
                    return True
        return False

    archivos = []
    pendientes = [raiz]
    while pendientes:
        carpeta = pendientes.pop()
        try:
            entradas = list(os.scandir(carpeta))
        except (PermissionError, OSError) as e:
            print(f"  Aviso: no se puede leer '{carpeta}': {e}", file=sys.stderr)
            continue
        for entrada in entradas:
            if not incluir_ocultos and entrada.name.startswith("."):
                continue
            ruta_rel = os.path.relpath(entrada.path, raiz)
            if debe_excluirse(ruta_rel):
                continue
            try:
                if entrada.is_symlink():
                    continue
                if entrada.is_dir(follow_symlinks=False):
                    pendientes.append(Path(entrada.path))
                elif entrada.is_file(follow_symlinks=False):
                    st = entrada.stat(follow_symlinks=False)
                    archivos.append({
                        "ruta": ruta_rel,
                        "tamano": st.st_size,
                        "mtime": int(st.st_mtime),
                    })
            except (PermissionError, OSError):
                continue
    archivos.sort(key=lambda a: a["ruta"].lower())
    return archivos


def carga_cache(ruta_indice: Path, tipo_huella: str) -> dict:
    if not ruta_indice.exists():
        return {}
    try:
        with open(ruta_indice, encoding="utf-8") as f:
            anterior = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    prefijo = "c:" if tipo_huella == "completo" else "r:"
    return {
        (a["ruta"], a["tamano"], a["mtime"]): a["huella"]
        for a in anterior.get("archivos", [])
        if a.get("huella", "").startswith(prefijo)
    }


def main():
    parser = argparse.ArgumentParser(description="Crea un índice de archivos de una carpeta para compararla con otros discos.")
    parser.add_argument("ruta", help="Carpeta a indexar, p. ej. /media/oraculo3060/Seagate/Music")
    parser.add_argument("-d", "--disco", help="Nombre del disco (por defecto, el nombre del punto de montaje)")
    parser.add_argument("-o", "--salida", default=os.path.expanduser("~/indices"),
                        help="Carpeta donde guardar el índice (por defecto ~/indices)")
    parser.add_argument("--completo", action="store_true", help="Hash del archivo entero (lento en discos USB)")
    parser.add_argument("--ocultos", action="store_true", help="Incluir archivos y carpetas ocultos (.BackupManager, etc.)")
    parser.add_argument("--excluir", action="append", default=[], metavar="PATRÓN",
                        help="Patrón de ruta a excluir, p. ej. 'AppData/*' o '*.tmp' (se puede repetir; siempre se excluyen los patrones por defecto)")
    parser.add_argument("--incluir-todos", action="store_true",
                        help="No excluir las carpetas de sistema/cache por defecto (AppData, NTUSER.DAT, tensorflow_datasets, etc.)")
    parser.add_argument("-j", "--hilos", type=int, default=8, help="Hilos de lectura (usa 1-2 en discos mecánicos)")
    args = parser.parse_args()

    raiz = Path(args.ruta).expanduser().resolve()
    if not raiz.is_dir():
        sys.exit(f"Error: '{raiz}' no es un directorio.")

    disco = args.disco or (raiz.parts[3] if str(raiz).startswith("/media/") and len(raiz.parts) > 3 else "local")
    tipo_huella = "completo" if args.completo else "rapido"
    calcula = huella_completa if args.completo else huella_rapida

    # Construir conjunto de exclusiones
    excluir = set(args.excluir)
    if not args.incluir_todos:
        excluir |= EXCLUIDAS_POR_DEFECTO

    salida = Path(args.salida).expanduser()
    salida.mkdir(parents=True, exist_ok=True)
    ruta_indice = salida / f"{disco}__{raiz.name}.json"

    inicio = time.time()
    print(f"Recorriendo '{raiz}' ...")
    archivos = recorre(raiz, args.ocultos, excluir)
    print(f"  {len(archivos)} archivos encontrados en {time.time() - inicio:.1f} s")

    cache = carga_cache(ruta_indice, tipo_huella)
    por_calcular = []
    for a in archivos:
        h = cache.get((a["ruta"], a["tamano"], a["mtime"]))
        if h:
            a["huella"] = h
        else:
            por_calcular.append(a)
    if cache:
        print(f"  {len(archivos) - len(por_calcular)} huellas reutilizadas del índice anterior")

    def trabajo(a):
        try:
            a["huella"] = calcula(str(raiz / a["ruta"]), a["tamano"])
        except OSError as e:
            a["huella"] = ""
            a["error"] = str(e)

    if por_calcular:
        print(f"  Calculando {len(por_calcular)} huellas ({tipo_huella}) ...")
        with ThreadPoolExecutor(max_workers=args.hilos) as ex:
            for i, _ in enumerate(ex.map(trabajo, por_calcular), 1):
                if i % 500 == 0 or i == len(por_calcular):
                    print(f"\r    {i}/{len(por_calcular)}", end="", flush=True)
        print()

    indice = {
        "version": VERSION_INDICE,
        "disco": disco,
        "raiz": str(raiz),
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "tipo_huella": tipo_huella,
        "num_archivos": len(archivos),
        "tamano_total": sum(a["tamano"] for a in archivos),
        "archivos": archivos,
    }
    with open(ruta_indice, "w", encoding="utf-8") as f:
        json.dump(indice, f, ensure_ascii=False, indent=0)

    errores = sum(1 for a in archivos if a.get("error"))
    if errores:
        print(f"  Aviso: {errores} archivos no se pudieron leer")
    print(f"Índice guardado en '{ruta_indice}' ({time.time() - inicio:.1f} s)")


if __name__ == "__main__":
    main()
