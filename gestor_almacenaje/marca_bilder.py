#!/usr/bin/env python3
"""Repasa en orden cronológico las fotos de la biblioteca del NAS y lleva a bilder las que marques.

Uso:
    python3 marca_bilder.py                         # repasar: pregunta desde qué fecha y abre el navegador
    python3 marca_bilder.py --aplicar               # enseña qué se movería
    python3 marca_bilder.py --aplicar --ejecutar    # lo mueve

Repasar (http://localhost:8765):
    → o Intro   siguiente                 ←   anterior
    S Sara   J Julia Salvador   R Sandra   E Estíbaliz   C M. Cecilia   (marca o desmarca; puede haber varias)
    Av Pág / Re Pág   primera foto de la carpeta siguiente / anterior
    F   escribir la fecha (AAAA-MM-DD HH:MM, o solo AAAA-MM-DD); las fotos sin fecha salen al final
    G   ir a una fecha          O   abrir con el visor del sistema (lo que el navegador no sabe enseñar)
    Los vídeos que el navegador no sabe reproducir (HEVC, 3gp, avi...) se le mandan convertidos con ffmpeg al vuelo.
    Supr   descartar la foto: pide confirmar (Intro = sí, cualquier otra tecla = no) y la saca de /mnt/fotos a
           <--trabajo>/descartadas/nas/ (con el hash comprobado), apuntándolo en ~/indices/descartadas_nas.csv
Cada marca se guarda al momento en ~/indices/bilder_marcas.csv: se puede cerrar y seguir otro día.

Aplicar: cada foto marcada se copia al NVMe, se le añaden las personas (PersonInImage y Personas|X) y la fecha
escrita, se copia a <--bilder>/AAAA/<subcarpetas>, se comprueba con el hash completo y se borra de <--nas> (con su
.xmp si lo tiene). Si solo se le ha escrito la fecha, se reescribe en su sitio. Registro en
~/indices/bilder_movidas.csv; lo ya movido se salta.
"""

import argparse
import functools
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePath
from urllib.parse import unquote

from diferencias import INDICES, escribe_csv, lee_csv
from exif_lee import (ETIQUETAS, EXT_VIDEO, ZONA_POR_DEFECTO, a_datetime, busca_exiftool, carga_indice,
                      ejecuta_exiftool, escribible, es_video, resume_exif)
from exif_unifica import asignaciones, comprueba, con_zona, escribe
from exporta import (RE_AÑO, TRABAJO_POR_DEFECTO, argumentos_xmp, copia_a_nas, escribe_xmp, lee_log, libre,
                     rehaz_exif, ruta_nas)
from indexa import huella_completa

INICIALES = {"s": "Sara", "j": "Julia Salvador", "r": "Sandra", "e": "Estíbaliz", "c": "M. Cecilia"}
PUERTO = 8765
COLUMNAS_MARCAS = ["destino", "personas", "fecha"]
COLUMNAS_DESCARTADAS = ["momento", "destino", "guardada_en", "huella"]
COLUMNAS_MOVIDAS = ["momento", "antes", "despues", "personas", "fecha", "resultado", "huella"]
RE_FECHA_USUARIO = re.compile(r"^(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d):(\d\d)(?::(\d\d))?)?$")
MIME_EXTRA = {".3gp": "video/3gpp", ".mov": "video/quicktime", ".heic": "image/heic", ".webp": "image/webp"}
# Lo que el navegador sabe reproducir; el resto (HEVC de los Pixel y iPhone, 3gp, avi...) se convierte al vuelo
NAVEGADOR_CONTENEDOR = {".mp4", ".m4v", ".mov", ".webm"}
NAVEGADOR_VIDEO = {"h264", "vp8", "vp9", "av1"}
NAVEGADOR_AUDIO = {"aac", "mp3", "opus", "vorbis", "flac"}
FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")


def fecha_usuario(texto: str) -> str | None:
    """'2014-05-03 18:20' -> '2014-05-03 18:20:00'; solo el día -> a las 12:00. None si no vale."""
    m = RE_FECHA_USUARIO.match(texto.strip())
    if not m:
        return None
    año, mes, dia, h, mi, s = m.groups()
    try:
        dt = datetime(int(año), int(mes), int(dia), int(h or 12), int(mi or 0), int(s or 0))
    except ValueError:
        return None
    return dt.strftime("%Y-%m-%d %H:%M:%S") if 1900 <= dt.year <= datetime.now().year else None


def carga_fotos(indices: Path, ruta_indice: str, ruta_takeout: str, movidas: set) -> list[dict]:
    """Lo que exporta.py llevó a la biblioteca (no a bilder), con su fecha final: [{d (destino), f, v (vídeo)}].
    Primero lo fechado en orden cronológico y al final lo que no tiene fecha."""
    locales = {a["ruta"]: a for a in carga_indice(ruta_indice)["archivos"]}
    with open(Path(ruta_takeout).expanduser(), encoding="utf-8") as f:
        google = {e["ruta"]: e for e in json.load(f)["solo_google"]}
    fotos = []
    for (lado, ruta), r in lee_log(indices / "exporta__log.csv").items():
        if r["destino"].startswith("bilder/") or r["destino"] in movidas:
            continue
        a = (locales if lado == "local" else google).get(ruta, {"ruta": ruta})
        escrito = json.loads(r["metadatos"] or "{}")
        fecha = escrito["fecha"][0] if "fecha" in escrito else a.get("fecha")
        fotos.append({"d": r["destino"], "f": fecha, "v": es_video(a)})
    fotos.sort(key=lambda x: (x["f"] is None, x["f"] or "", x["d"].lower()))
    return fotos


def pregunta_inicio(fotos: list[dict], estado: dict) -> int:
    ultima = estado.get("ultima")
    pos = next((i for i, x in enumerate(fotos) if x["d"] == ultima), None)
    sin_fecha = next((i for i, x in enumerate(fotos) if x["f"] is None), len(fotos))
    print(f"{len(fotos)} fotos y vídeos en la biblioteca ({len(fotos) - sin_fecha} sin fecha, al final).")
    if sin_fecha:
        print(f"Van del {fotos[0]['f'][:10]} al {fotos[sin_fecha - 1]['f'][:10]}.")
    por_defecto = f"donde lo dejaste ({fotos[pos]['f'] or 'sin fecha'})" if pos is not None else "el principio"
    while True:
        r = input(f"¿Desde qué fecha empiezo? (AAAA-MM-DD, 'sin' = las que no tienen fecha, "
                  f"Intro = {por_defecto}) > ").strip().lower()
        if not r:
            return pos or 0
        if r == "sin":
            return min(sin_fecha, len(fotos) - 1)
        if desde := fecha_usuario(r[:10]):
            desde = desde[:10]
            return next((i for i, x in enumerate(fotos) if x["f"] and x["f"] >= desde), sin_fecha)
        print("  No entiendo la fecha.")


@functools.cache
def necesita_conversion(ruta: Path) -> bool:
    """Si el navegador no sabría reproducir el vídeo tal cual."""
    if ruta.suffix.lower() not in NAVEGADOR_CONTENEDOR:
        return True
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "stream=codec_type,codec_name:stream_disposition=attached_pic",
                        "-of", "json", str(ruta)], capture_output=True, text=True)
    try:
        flujos = json.loads(r.stdout)["streams"]
    except (json.JSONDecodeError, KeyError):
        return False
    return any(f.get("codec_type") == "video" and not f.get("disposition", {}).get("attached_pic")
               and f.get("codec_name") not in NAVEGADOR_VIDEO
               or f.get("codec_type") == "audio" and f.get("codec_name") not in NAVEGADOR_AUDIO for f in flujos)


def descarta(origen: Path, nas: Path, destino: str, carpeta: Path) -> tuple[Path, str]:
    """Saca el archivo (y su .xmp) de la biblioteca a carpeta/<destino>: copia, comprueba con el hash completo y
    solo entonces borra del NAS. Devuelve (dónde ha quedado, huella)."""
    base = carpeta / destino
    nuevo, n = base, 2
    while nuevo.exists():
        nuevo = base.with_name(f"{base.stem} ({n}){base.suffix}")
        n += 1
    nuevo.parent.mkdir(parents=True, exist_ok=True)
    tamano = origen.stat().st_size
    if shutil.disk_usage(nuevo.parent).free < tamano + 2**30:
        raise OSError(f"poco espacio en '{nuevo.parent}'")
    copia_a_nas(origen, nuevo)
    h = huella_completa(str(origen), tamano)
    if huella_completa(str(nuevo), nuevo.stat().st_size) != h:
        nuevo.unlink()
        raise OSError("la copia no coincide con el original; no se ha borrado nada")
    xmp = Path(str(origen) + ".xmp")
    if xmp.exists():
        copia_a_nas(xmp, Path(str(nuevo) + ".xmp"))
        xmp.unlink()
    origen.unlink()
    quita_carpetas_vacias(origen.parent, nas)
    return nuevo, h


def sirve(args, indices: Path, nas: Path) -> None:
    ruta_marcas = indices / "bilder_marcas.csv"
    ruta_estado = indices / "bilder_marcas_estado.json"
    ruta_descartadas = indices / "descartadas_nas.csv"
    descartadas = lee_csv(ruta_descartadas)
    movidas = {r["antes"] for r in lee_csv(indices / "bilder_movidas.csv") if r["resultado"].startswith("ok")}
    movidas |= {r["destino"] for r in descartadas}
    fotos = carga_fotos(indices, args.indice, args.takeout_json, movidas)
    if not fotos:
        sys.exit("No hay fotos: ¿se ha ejecutado exporta.py?")
    marcas = {r["destino"]: r for r in lee_csv(ruta_marcas) if r["destino"] not in movidas}
    estado = json.loads(ruta_estado.read_text()) if ruta_estado.exists() else {}
    inicio = pregunta_inicio(fotos, estado)
    pagina = Path(__file__).with_name("marca_bilder.html").read_bytes()

    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def responde(self, codigo: int, cuerpo: bytes, tipo: str = "application/json") -> None:
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def json(self, datos, codigo: int = 200) -> None:
            self.responde(codigo, json.dumps(datos, ensure_ascii=False).encode())

        def do_GET(self):
            if self.path == "/":
                return self.responde(200, pagina, "text/html; charset=utf-8")
            if self.path == "/api/fotos":
                return self.json({"fotos": fotos, "inicio": inicio, "iniciales": INICIALES,
                                  "marcas": {d: {"personas": [p for p in m["personas"].split("|") if p],
                                                 "fecha": m["fecha"]} for d, m in marcas.items()}})
            if self.path.startswith("/f/"):
                return self.archivo(nas / unquote(self.path[3:]))
            self.responde(404, b"{}")

        def archivo(self, ruta: Path) -> None:
            """Sirve el archivo, por trozos si el navegador lo pide (los vídeos, para poder avanzar)."""
            if not ruta.resolve().is_relative_to(nas.resolve()) or not ruta.is_file():
                return self.responde(404, b"{}")
            if FFMPEG and FFPROBE and ruta.suffix.lower() in EXT_VIDEO and necesita_conversion(ruta):
                return self.convierte(ruta)
            tamano = ruta.stat().st_size
            tipo = MIME_EXTRA.get(ruta.suffix.lower()) or mimetypes.guess_type(ruta.name)[0] or "application/octet-stream"
            desde, hasta = 0, tamano - 1
            rango = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if rango and (rango[1] or rango[2]):
                if rango[1]:
                    desde, hasta = int(rango[1]), int(rango[2]) if rango[2] else tamano - 1
                else:
                    desde = tamano - int(rango[2])
                hasta = min(hasta, tamano - 1)
            self.send_response(206 if rango else 200)
            self.send_header("Content-Type", tipo)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(hasta - desde + 1))
            if rango:
                self.send_header("Content-Range", f"bytes {desde}-{hasta}/{tamano}")
            self.end_headers()
            try:
                with open(ruta, "rb") as f:
                    f.seek(desde)
                    falta = hasta - desde + 1
                    while falta > 0 and (trozo := f.read(min(1 << 20, falta))):
                        self.wfile.write(trozo)
                        falta -= len(trozo)
            except (BrokenPipeError, ConnectionResetError):
                pass  # el navegador ha pasado a otra foto

        def convierte(self, ruta: Path) -> None:
            """Lo pasa a H.264 (como mucho 1280 px) a la vez que se manda: se ve enseguida, pero no se puede avanzar
            más allá de lo ya convertido. Para verlo en calidad original, O."""
            proceso = subprocess.Popen(
                [FFMPEG, "-v", "error", "-i", str(ruta), "-map", "0:v:0", "-map", "0:a:0?",
                 "-vf", "scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                 "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.end_headers()
                while trozo := proceso.stdout.read1(1 << 16):
                    self.wfile.write(trozo)
            except (BrokenPipeError, ConnectionResetError):
                pass  # el navegador ha pasado a otra foto
            finally:
                proceso.kill()
                proceso.wait()

        def do_POST(self):
            datos = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/marca":
                destino = datos["destino"]
                personas = [p for p in datos.get("personas", []) if p in INICIALES.values()]
                fecha = ""
                if datos.get("fecha", "").strip():
                    if not (fecha := fecha_usuario(datos["fecha"])):
                        return self.json({"error": "Fecha no válida: AAAA-MM-DD HH:MM o AAAA-MM-DD"}, 400)
                if personas or fecha:
                    marcas[destino] = {"destino": destino, "personas": "|".join(personas), "fecha": fecha}
                else:
                    marcas.pop(destino, None)
                escribe_csv(ruta_marcas, COLUMNAS_MARCAS, list(marcas.values()))
                return self.json({"fecha": fecha, "total": len(marcas)})
            if self.path == "/api/descarta":
                destino = datos["destino"]
                origen = nas / destino
                if not origen.resolve().is_relative_to(nas.resolve()) or not origen.is_file():
                    return self.json({"error": "No encuentro el archivo"}, 404)
                try:
                    nuevo, h = descarta(origen, nas, destino, Path(args.trabajo) / "descartadas" / "nas")
                except OSError as e:
                    return self.json({"error": str(e)}, 500)
                descartadas.append({"momento": datetime.now().isoformat(timespec="seconds"), "destino": destino,
                                    "guardada_en": str(nuevo), "huella": h})
                escribe_csv(ruta_descartadas, COLUMNAS_DESCARTADAS, descartadas)
                if marcas.pop(destino, None):
                    escribe_csv(ruta_marcas, COLUMNAS_MARCAS, list(marcas.values()))
                return self.json({"guardada_en": str(nuevo), "marcadas": len(marcas)})
            if self.path == "/api/posicion":
                ruta_estado.write_text(json.dumps({"ultima": datos["destino"]}, ensure_ascii=False))
                return self.json({})
            if self.path == "/api/abrir":
                subprocess.Popen(["xdg-open", str(nas / datos["destino"])],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return self.json({})
            self.responde(404, b"{}")

    servidor = ThreadingHTTPServer(("127.0.0.1", args.puerto), Manejador)
    url = f"http://localhost:{args.puerto}/"
    print(f"\nAbierto en {url}  (Ctrl+C aquí para terminar; las marcas ya están guardadas)")
    webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print(f"\n{len(marcas)} marcadas. Para moverlas: python3 marca_bilder.py --aplicar")


def lee_uno(exiftool: str, ruta: Path) -> dict:
    leidos = ejecuta_exiftool(exiftool, ETIQUETAS, [str(ruta)])
    return resume_exif(leidos[0]) if leidos else {}


def destino_bilder(destino: str, año: str) -> str:
    """'2018/China/x.jpg' -> 'bilder/2018/China/x.jpg'; 'Fotos familia/x.jpg' -> 'bilder/1995/Fotos familia/x.jpg'.
    Sin fecha se queda con el año de su carpeta, y si tampoco hay, en 'sin fecha'."""
    partes = list(PurePath(destino).parts)
    if len(partes) > 1 and RE_AÑO.match(partes[0]):
        año = año or partes[0]
        partes = partes[1:]
    return str(PurePath("bilder", año or "sin fecha", *partes))


def quita_carpetas_vacias(carpeta: Path, raiz: Path) -> None:
    while carpeta != raiz and carpeta.is_relative_to(raiz):
        try:
            carpeta.rmdir()
        except OSError:
            return
        carpeta = carpeta.parent


def aplica(args, indices: Path, nas: Path, bilder: Path) -> None:
    exiftool = busca_exiftool(args.exiftool)
    ruta_movidas = indices / "bilder_movidas.csv"
    movidas = lee_csv(ruta_movidas)
    hechas = {r["antes"] for r in movidas if r["resultado"].startswith("ok")}
    marcas = [m for m in lee_csv(indices / "bilder_marcas.csv") if m["destino"] not in hechas]
    staging = Path(args.trabajo) / "staging_bilder"
    usados = set()
    print(f"{len(marcas)} marcadas por aplicar.\n")
    for m in marcas:
        origen = nas / m["destino"]
        xmp_origen = Path(str(origen) + ".xmp")
        personas = [p for p in m["personas"].split("|") if p]
        if not origen.exists():
            print(f"  NO ESTÁ: {m['destino']}")
            continue
        entrada = dict(lee_uno(exiftool, origen), ruta=m["destino"])
        actual = lee_uno(exiftool, xmp_origen) if xmp_origen.exists() else entrada
        final = {}
        if personas:
            nuevas = [p for p in personas if p not in actual.get("personas", [])]
            jerarquia = actual.get("jerarquia", []) + [f"Personas|{p}" for p in personas
                                                       if f"Personas|{p}" not in actual.get("jerarquia", [])]
            final["personas"] = (actual.get("personas", []) + nuevas, jerarquia)
        if m["fecha"]:
            final["fecha"] = con_zona(a_datetime(m["fecha"], zona=args.zona), None, args.zona)
        fecha = (final.get("fecha") or [actual.get("fecha") or entrada.get("fecha") or ""])[0]
        nuevo = libre(destino_bilder(m["destino"], fecha[:4]), usados, nas, bilder) \
            if personas else m["destino"]
        usados.add(nuevo.lower())
        print(f"  {m['destino']}  →  {nuevo if personas else '(en su sitio)'}   "
              f"{' | '.join(personas)}{'  ' + m['fecha'] if m['fecha'] else ''}")
        if not args.ejecutar:
            continue

        copia = staging / PurePath(nuevo).name
        xmp = Path(str(copia) + ".xmp")
        resultado, h = "ok", ""
        try:
            staging.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origen, copia)
            if xmp_origen.exists():
                shutil.copyfile(xmp_origen, xmp)
            cambios = [x for campo, valor in final.items() for x in asignaciones(entrada, campo, valor)]
            # Donde ya hay un .xmp (archivos que exiftool no puede escribir) se escribe en él; si no, en el archivo,
            # y si no queda bien, como en exporta.py: EXIF rehecho y, si ni así, un .xmp nuevo
            if xmp.exists():
                subprocess.run([exiftool, "-m", "-overwrite_original", "-charset", "filename=utf8",
                                *argumentos_xmp(cambios), str(xmp)], capture_output=True, text=True)
            elif escribible(entrada):
                escribe(exiftool, staging, {copia.name: cambios}, crudo=False)
                if not comprueba(final, lee_uno(exiftool, copia)):
                    rehaz_exif(exiftool, copia)
                    escribe(exiftool, staging, {copia.name: cambios}, crudo=False)
            if not xmp.exists() and not comprueba(final, lee_uno(exiftool, copia)):
                shutil.copyfile(origen, copia)
                escribe_xmp(exiftool, copia, cambios)
            if not comprueba(final, lee_uno(exiftool, xmp if xmp.exists() else copia)):
                resultado = "ERROR: los metadatos no han quedado bien"
            else:
                destino = ruta_nas(nuevo, nas, bilder)
                copia_a_nas(copia, destino)
                h = huella_completa(str(copia), copia.stat().st_size)
                if huella_completa(str(destino), destino.stat().st_size) != h:
                    resultado = "ERROR: la copia del NAS no coincide"
                    if destino != origen:
                        destino.unlink()
                else:
                    if xmp.exists():
                        copia_a_nas(xmp, Path(str(destino) + ".xmp"))
                        resultado = "ok (metadatos en .xmp)"
                    if destino != origen:
                        origen.unlink()
                        xmp_origen.unlink(missing_ok=True)
                        quita_carpetas_vacias(origen.parent, nas)
        except OSError as e:
            resultado = f"ERROR: {e}"
        for x in (copia, xmp):
            x.unlink(missing_ok=True)
        if not resultado.startswith("ok"):
            print(f"    {resultado}")
        movidas.append({"momento": datetime.now().isoformat(timespec="seconds"), "antes": m["destino"],
                        "despues": nuevo, "personas": m["personas"], "fecha": m["fecha"],
                        "resultado": resultado, "huella": h})
        escribe_csv(ruta_movidas, COLUMNAS_MOVIDAS, movidas)
    if not args.ejecutar:
        print("\nModo prueba: no se ha movido nada. Añade --ejecutar.")
    else:
        print(f"\nRegistro en '{ruta_movidas}'. Buen momento para un snapshot en TrueNAS.")


def main():
    parser = argparse.ArgumentParser(description="Repasa las fotos de la biblioteca y lleva a bilder las que marques.")
    parser.add_argument("--aplicar", action="store_true", help="Mover lo marcado (sin --ejecutar solo lo enseña)")
    parser.add_argument("--ejecutar", action="store_true", help="Con --aplicar: moverlo de verdad")
    parser.add_argument("--nas", default="/mnt/fotos", help="Raíz de la biblioteca en el NAS")
    parser.add_argument("--bilder", default="/mnt/bilder", help="Raíz de bilder en el NAS")
    parser.add_argument("--trabajo", default=TRABAJO_POR_DEFECTO, help="Carpeta de trabajo en el NVMe")
    parser.add_argument("--indice", default=str(INDICES / "exif_local__Pictures.json"), help="Índice de exif_lee.py")
    parser.add_argument("--takeout-json", default=str(INDICES / "takeout__local__Pictures.json"),
                        help="Resultado de takeout.py")
    parser.add_argument("--puerto", type=int, default=PUERTO)
    parser.add_argument("--exiftool", help="Ruta a exiftool si no está en el PATH")
    parser.add_argument("--zona", default=ZONA_POR_DEFECTO, help="Zona horaria de las fechas que escribas")
    parser.add_argument("-o", "--salida", default=str(INDICES), help="Carpeta de índices y registros")
    args = parser.parse_args()
    indices, nas = Path(args.salida).expanduser(), Path(args.nas)
    if args.aplicar:
        aplica(args, indices, nas, Path(args.bilder))
    else:
        sirve(args, indices, nas)


if __name__ == "__main__":
    main()
