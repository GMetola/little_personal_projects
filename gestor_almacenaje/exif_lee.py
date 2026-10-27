#!/usr/bin/env python3
"""Lee los metadatos (fecha, GPS, personas...) de todas las fotos y vídeos de una carpeta con exiftool.

No modifica nada. Guarda un índice en ~/indices/exif_<disco>__<carpeta>.json que usan después
takeout.py y exif_unifica.py, y enseña un resumen: cuántos archivos no tienen fecha, cuántos se
pueden fechar por el nombre (IMG-20140101-WA0001.jpg, 20170712_131309.jpg, PXL_..., capturas...) y
cuáles no tienen solución. Los problemáticos se apuntan en ~/indices/exif_revisar__<...>.csv.

Como indexa.py, reutiliza lo leído en la ejecución anterior para los archivos cuya ruta, tamaño y
fecha no han cambiado, así que repetir es rápido.

Necesita exiftool:  sudo apt install libimage-exiftool-perl

Las fechas de vídeo (QuickTime) se guardan en UTC dentro del archivo; se leen con -api QuickTimeUTC
para que salgan en hora local, igual que las de las fotos.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePath
from zoneinfo import ZoneInfo

from indexa import EXCLUIDAS_POR_DEFECTO, huella_rapida, recorre

VERSION_INDICE = 1
ZONA_POR_DEFECTO = "Europe/Madrid"

EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".gif", ".bmp", ".tif", ".tiff",
              ".dng", ".cr2", ".nef", ".arw"}
EXT_VIDEO = {".mp4", ".mov", ".3gp", ".m4v", ".avi", ".wmv", ".mts", ".m2ts", ".mkv", ".webm"}
# Tipos (FileType de exiftool) en los que exif_unifica.py sabe escribir
ESCRIBIBLE_IMAGEN = {"JPEG", "PNG", "TIFF", "HEIC", "HEIF", "WEBP", "DNG", "CR2", "NEF", "ARW"}
ESCRIBIBLE_VIDEO = {"MP4", "MOV", "3GP", "3G2", "M4V"}

ETIQUETAS = ["-DateTimeOriginal", "-CreationDate", "-CreateDate", "-OffsetTimeOriginal",
             "-GPSLatitude#", "-GPSLongitude#", "-Model", "-ImageWidth", "-ImageHeight",
             "-PersonInImage", "-HierarchicalSubject", "-Description", "-FileType", "-Error"]
# Por orden de preferencia, como hace Immich
ETIQUETAS_FECHA = ["DateTimeOriginal", "CreationDate", "CreateDate"]

# Fechas en el nombre del archivo. Las de los móviles Pixel (PXL_) están en UTC.
RE_WHATSAPP = re.compile(r"(?:IMG|VID|AUD|PTT|STK)-((?:19|20)\d{6})-WA\d+", re.I)
RE_FECHA_HORA = re.compile(
    r"(?<!\d)((?:19|20)\d\d)[-_.]?(\d\d)[-_.]?(\d\d)[ _T-]?(\d\d)[-_.:h ]?(\d\d)[-_.:m ]?(\d\d)(?:\d{3})?(?!\d)")
RE_FECHA = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_.]?(\d\d)[-_.]?(\d\d)(?!\d)")
# Móviles antiguos: DDMMYYYY + contador, p. ej. 01072012188.jpg
RE_DDMMYYYY = re.compile(r"^(\d\d)(\d\d)((?:19|20)\d\d)\d{3}$")
RE_PAPELERA = re.compile(r"^\.trashed-\d+-")


def fecha_de_nombre(nombre: str) -> tuple[str, str, bool] | None:
    """Devuelve (fecha 'YYYY-MM-DD HH:MM:SS', precisión 'segundo'|'dia', es_utc) o None.

    Las fechas solo con día (WhatsApp) llevan las 12:00 para no caer en el día anterior si se
    convierten de zona horaria.
    """
    base = RE_PAPELERA.sub("", PurePath(nombre).stem)
    hoy = datetime.now()

    def valida(*partes) -> datetime | None:
        try:
            dt = datetime(*map(int, partes))
        except ValueError:
            return None
        return dt if 1990 <= dt.year and dt <= hoy + timedelta(days=1) else None

    if m := RE_WHATSAPP.search(base):
        s = m.group(1)
        if dt := valida(s[:4], s[4:6], s[6:8], 12):
            return dt.strftime("%Y-%m-%d %H:%M:%S"), "dia", False
    if m := RE_FECHA_HORA.search(base):
        if dt := valida(*m.groups()):
            return dt.strftime("%Y-%m-%d %H:%M:%S"), "segundo", base.upper().startswith("PXL_")
    if m := RE_FECHA.search(base):
        if dt := valida(*m.groups(), 12):
            return dt.strftime("%Y-%m-%d %H:%M:%S"), "dia", False
    if m := RE_DDMMYYYY.match(base):
        if dt := valida(m.group(3), m.group(2), m.group(1), 12):
            return dt.strftime("%Y-%m-%d %H:%M:%S"), "dia", False
    return None


def lee_fecha_exif(valor) -> tuple[str, str | None] | None:
    """'2023:04:08 14:50:28+02:00' -> ('2023-04-08 14:50:28', '+02:00'). None si no es válida."""
    m = re.match(r"(\d{4}):(\d\d):(\d\d)[ T](\d\d):(\d\d):(\d\d)(?:\.\d+)?(Z|[+-]\d\d:\d\d)?", str(valor))
    if not m:
        return None
    try:
        dt = datetime(*map(int, m.groups()[:6]))
    except ValueError:
        return None
    if dt.year < 1971:   # 0000:00:00, 1904 y 1970 son "sin fecha" en cámaras y vídeos
        return None
    offset = "+00:00" if m.group(7) == "Z" else m.group(7)
    return dt.strftime("%Y-%m-%d %H:%M:%S"), offset


def a_datetime(fecha: str, offset: str | None = None, utc: bool = False, zona: str = ZONA_POR_DEFECTO) -> datetime:
    """Fecha del índice -> datetime con zona. Sin offset se supone la zona indicada."""
    dt = datetime.strptime(fecha, "%Y-%m-%d %H:%M:%S")
    if utc:
        return dt.replace(tzinfo=timezone.utc)
    if offset:
        signo = -1 if offset[0] == "-" else 1
        h, m = offset[1:].split(":")
        return dt.replace(tzinfo=timezone(signo * timedelta(hours=int(h), minutes=int(m))))
    return dt.replace(tzinfo=ZoneInfo(zona))


def cuadran(a: datetime, b: datetime, tolerancia: int = 120) -> bool:
    """True si dos fechas son la misma salvo zona horaria.

    Google guarda la fecha en UTC y el EXIF en hora local sin zona, así que una diferencia que sea un
    múltiplo de 15 minutos (y como mucho 14 h) no es un conflicto real. La tolerancia (segundos) cubre
    la duración de los vídeos, que algunos móviles fechan al acabar de grabar.
    """
    dif = abs((a - b).total_seconds())
    if dif > 14 * 3600 + tolerancia:
        return False
    resto = dif % 900
    return min(resto, 900 - resto) <= tolerancia


def cuadran_dia(dia: datetime, otra: datetime) -> bool:
    """Para fechas de nombre con solo día (WhatsApp): la foto no puede ser posterior a ese día,
    pero sí anterior (se recibió más tarde)."""
    return otra.date() <= dia.date() + timedelta(days=1)


def busca_exiftool(ruta: str | None) -> str:
    exe = ruta or shutil.which("exiftool")
    if not exe:
        sys.exit("Error: no encuentro exiftool. Instálalo con:  sudo apt install libimage-exiftool-perl")
    return exe


def ejecuta_exiftool(exiftool: str, argumentos: list[str], archivos: list[str], grupos: bool = True) -> list[dict]:
    """Lanza exiftool -json sobre una lista de archivos (pasada por stdin) y devuelve su salida."""
    orden = [exiftool, "-@", "-", "-json", *(["-G1"] if grupos else []), "-q", "-q", "-api", "QuickTimeUTC",
             "-charset", "filename=utf8", *argumentos]
    r = subprocess.run(orden, input="\n".join(archivos), capture_output=True, text=True)
    if not r.stdout.strip():
        return []
    return json.loads(r.stdout)


def sin_grupo(salida: dict) -> dict:
    """{'ExifIFD:DateTimeOriginal': x, 'Composite:GPSLatitude': y} -> {'DateTimeOriginal': x, 'GPSLatitude': y}

    Si una etiqueta sale en varios grupos se queda la primera, salvo GPS, que se toma del Composite
    (con signo; GPS:GPSLatitude va sin signo).
    """
    res = {}
    for clave, valor in salida.items():
        grupo, _, nombre = clave.rpartition(":")
        if nombre not in res or (grupo == "Composite" and nombre.startswith("GPS")):
            res[nombre] = valor
    return res


def como_lista(valor) -> list[str]:
    if valor in (None, ""):
        return []
    return [str(v) for v in valor] if isinstance(valor, list) else [str(valor)]


def resume_exif(salida: dict) -> dict:
    """Pasa la salida de exiftool de un archivo al formato del índice."""
    t = sin_grupo(salida)
    fecha = offset = fecha_tag = None
    for tag in ETIQUETAS_FECHA:
        if tag in t and (leida := lee_fecha_exif(t[tag])):
            (fecha, offset), fecha_tag = leida, tag
            break
    if fecha and not offset and (m := re.fullmatch(r"[+-]\d\d:\d\d", str(t.get("OffsetTimeOriginal", "")))):
        offset = m.group(0)
    gps = None
    lat, lon = t.get("GPSLatitude"), t.get("GPSLongitude")
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and (lat, lon) != (0, 0):
        gps = [round(lat, 7), round(lon, 7)]
    return {
        "tipo": t.get("FileType", ""),
        "fecha": fecha,
        "fecha_tag": fecha_tag,
        "offset": offset,
        "gps": gps,
        "modelo": str(t["Model"]) if t.get("Model") else None,
        "ancho": t.get("ImageWidth") if isinstance(t.get("ImageWidth"), int) else None,
        "alto": t.get("ImageHeight") if isinstance(t.get("ImageHeight"), int) else None,
        "personas": como_lista(t.get("PersonInImage")),
        "jerarquia": como_lista(t.get("HierarchicalSubject")),
        "descripcion": str(t["Description"]).strip() or None if t.get("Description") else None,
        "error": t.get("Error"),
    }


def escribible(entrada: dict) -> bool:
    return entrada.get("tipo") in ESCRIBIBLE_IMAGEN | ESCRIBIBLE_VIDEO


def es_video(entrada: dict) -> bool:
    return entrada.get("tipo") in ESCRIBIBLE_VIDEO or PurePath(entrada["ruta"]).suffix.lower() in EXT_VIDEO


def ruta_indice_exif(salida: Path, disco: str, raiz: Path) -> Path:
    return salida / f"exif_{disco}__{raiz.name}.json"


def carga_indice(ruta: str) -> dict:
    with open(Path(ruta).expanduser(), encoding="utf-8") as f:
        indice = json.load(f)
    if "archivos" not in indice or "raiz" not in indice:
        sys.exit(f"Error: '{ruta}' no es un índice de exif_lee.py.")
    return indice


def carga_cache(ruta_indice: Path) -> dict:
    if not ruta_indice.exists():
        return {}
    try:
        with open(ruta_indice, encoding="utf-8") as f:
            anterior = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return {(a["ruta"], a["tamano"], a["mtime"]): a for a in anterior.get("archivos", []) if not a.get("error")}


def lee_carpeta(raiz: Path, archivos: list[dict], exiftool: str, hilos: int) -> None:
    """Rellena en cada archivo los datos de exiftool y la huella rápida (los modifica en sitio)."""
    lote = 200
    # Las fotos con -fast (no lee hasta el final del JPEG: importa mucho por red); los vídeos sin él,
    # porque con -fast exiftool no llega a la cabecera 'moov' de muchos MP4 y no ve su fecha.
    for rapido, grupo in ((True, [a for a in archivos if not es_video(a)]),
                          (False, [a for a in archivos if es_video(a)])):
        for i in range(0, len(grupo), lote):
            trozo = grupo[i:i + lote]
            rutas = [str(raiz / a["ruta"]) for a in trozo]
            salida = {s["SourceFile"]: s for s in ejecuta_exiftool(exiftool, (["-fast"] if rapido else []) + ETIQUETAS, rutas)}
            for a, ruta in zip(trozo, rutas):
                a.update(resume_exif(salida.get(ruta, {"ExifTool:Error": "exiftool no devolvió nada"})))
            print(f"\r    {'fotos' if rapido else 'vídeos'}: {min(i + lote, len(grupo))}/{len(grupo)}", end="", flush=True)
        if grupo:
            print()

    def huella(a):
        try:
            a["huella"] = huella_rapida(str(raiz / a["ruta"]), a["tamano"])
        except OSError as e:
            a["huella"] = ""
            a["error"] = str(e)

    with ThreadPoolExecutor(max_workers=hilos) as ex:
        list(ex.map(huella, archivos))


def informe(indice: dict, ruta_csv: Path) -> None:
    archivos = indice["archivos"]
    con_fecha = [a for a in archivos if a.get("fecha")]
    sin_fecha = [a for a in archivos if not a.get("fecha") and not a.get("error")]
    por_nombre = [a for a in sin_fecha if a.get("fecha_nombre")]
    solo_dia = [a for a in por_nombre if a.get("nombre_precision") == "dia"]
    sin_solucion = [a for a in sin_fecha if not a.get("fecha_nombre")]
    errores = [a for a in archivos if a.get("error")]
    no_escribibles = [a for a in archivos if not escribible(a) and not a.get("error")]

    no_cuadran = []
    for a in con_fecha:
        if not a.get("fecha_nombre"):
            continue
        exif = a_datetime(a["fecha"], a.get("offset"))
        nombre = a_datetime(a["fecha_nombre"], utc=a.get("nombre_utc", False))
        ok = cuadran_dia(nombre, exif) if a["nombre_precision"] == "dia" else \
            cuadran(nombre, exif, 600 if es_video(a) else 120)
        if not ok:
            no_cuadran.append(a)

    print(f"\nFotos y vídeos: {len(archivos)}")
    print(f"  con fecha EXIF:                 {len(con_fecha):6}")
    print(f"  sin fecha EXIF:                 {len(sin_fecha):6}")
    print(f"    se puede sacar del nombre:    {len(por_nombre):6}  (de ellos {len(solo_dia)} solo con el día, p. ej. WhatsApp)")
    print(f"    sin solución por ahora:       {len(sin_solucion):6}  (quizá Google Fotos tenga su fecha)")
    print(f"  fecha EXIF y nombre no cuadran: {len(no_cuadran):6}")
    print(f"  con GPS:                        {sum(1 for a in archivos if a.get('gps')):6}")
    print(f"  formatos en los que no se escribe (BMP, AVI, GIF...): {len(no_escribibles)}")
    if errores:
        print(f"  ilegibles (vacíos o dañados):   {len(errores):6}")

    if sin_solucion:
        print("\nCarpetas con más archivos sin fecha y sin fecha en el nombre:")
        for carpeta, n in Counter(str(PurePath(a["ruta"]).parent) for a in sin_solucion).most_common(15):
            print(f"  {n:6}  {carpeta}")

    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["motivo", "ruta", "fecha_exif", "fecha_nombre", "tipo", "error"])
        for motivo, lista in (("sin fecha, sale del nombre", por_nombre), ("sin fecha", sin_solucion),
                              ("EXIF y nombre no cuadran", no_cuadran), ("ilegible", errores),
                              ("formato no escribible", no_escribibles)):
            for a in sorted(lista, key=lambda a: a["ruta"].lower()):
                w.writerow([motivo, a["ruta"], a.get("fecha") or "", a.get("fecha_nombre") or "", a.get("tipo", ""),
                            a.get("error") or ""])
    print(f"\nDetalle en '{ruta_csv}'")


def main():
    parser = argparse.ArgumentParser(description="Lee fecha, GPS y personas de las fotos y vídeos de una carpeta (sin modificar nada).")
    parser.add_argument("ruta", help="Carpeta de fotos, p. ej. /mnt/fotos/Pictures")
    parser.add_argument("-d", "--disco", help="Nombre del disco (por defecto, como en indexa.py)")
    parser.add_argument("-o", "--salida", default=os.path.expanduser("~/indices"),
                        help="Carpeta donde guardar el índice (por defecto ~/indices)")
    parser.add_argument("--exiftool", help="Ruta a exiftool si no está en el PATH")
    parser.add_argument("--ocultos", action="store_true", help="Incluir archivos y carpetas ocultos")
    parser.add_argument("--excluir", action="append", default=[], metavar="PATRÓN",
                        help="Patrón de ruta a excluir, p. ej. 'Iconos/*' (se puede repetir)")
    parser.add_argument("-j", "--hilos", type=int, default=4, help="Hilos para las huellas (1-2 en discos mecánicos)")
    args = parser.parse_args()

    raiz = Path(args.ruta).expanduser().resolve()
    if not raiz.is_dir():
        sys.exit(f"Error: '{raiz}' no es un directorio.")
    exiftool = busca_exiftool(args.exiftool)
    disco = args.disco or (raiz.parts[3] if str(raiz).startswith("/media/") and len(raiz.parts) > 3 else "local")
    salida = Path(args.salida).expanduser()
    salida.mkdir(parents=True, exist_ok=True)
    ruta_indice = ruta_indice_exif(salida, disco, raiz)

    inicio = time.time()
    print(f"Recorriendo '{raiz}' ...")
    archivos = [a for a in recorre(raiz, args.ocultos, set(args.excluir) | EXCLUIDAS_POR_DEFECTO)
                if PurePath(a["ruta"]).suffix.lower() in EXT_IMAGEN | EXT_VIDEO]
    print(f"  {len(archivos)} fotos y vídeos")

    cache = carga_cache(ruta_indice)
    por_leer = []
    for i, a in enumerate(archivos):
        if previo := cache.get((a["ruta"], a["tamano"], a["mtime"])):
            archivos[i] = previo
        else:
            por_leer.append(a)
    if cache:
        print(f"  {len(archivos) - len(por_leer)} reutilizados del índice anterior")
    if por_leer:
        print(f"  Leyendo {len(por_leer)} con exiftool ...")
        lee_carpeta(raiz, por_leer, exiftool, args.hilos)

    for a in archivos:
        n = fecha_de_nombre(a["ruta"])
        a["fecha_nombre"], a["nombre_precision"], a["nombre_utc"] = n if n else (None, None, False)

    indice = {
        "version": VERSION_INDICE,
        "disco": disco,
        "raiz": str(raiz),
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "num_archivos": len(archivos),
        "archivos": archivos,
    }
    with open(ruta_indice, "w", encoding="utf-8") as f:
        json.dump(indice, f, ensure_ascii=False, indent=0)
    print(f"Índice guardado en '{ruta_indice}' ({time.time() - inicio:.1f} s)")

    informe(indice, salida / f"exif_revisar__{disco}__{raiz.name}.csv")


if __name__ == "__main__":
    main()
