#!/usr/bin/env python3
"""Decide los metadatos (fecha, GPS, personas, álbumes, descripción) de todo lo que se va a exportar al NAS.

Uso:
    python3 exif_unifica.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json
    python3 exif_unifica.py ... --decidir          # pregunta los conflictos
    python3 exif_unifica.py ... --decidir --auto   # sin preguntar: en los conflictos gana Google

No escribe en ninguna foto: enseña qué cambiaría (~/indices/exif_plan__<...>.csv) y guarda las respuestas a
los conflictos (~/indices/exif_decisiones__<...>.csv). Quien escribe es exporta.py, sobre una copia.

Entran las emparejadas (foto local + datos de Google), lo que solo está en local y lo que solo está en
Google (su foto del Takeout + su .json), salvo lo descartado en revisa.py.

Reglas:
  - Fecha. Si la foto tiene fecha EXIF y Google la confirma (salvo zona horaria: Google guarda UTC), no se
    toca. Si no coinciden, se pregunta (por defecto, Google). Sin fecha EXIF se toma la de Google o la del
    nombre; si las dos existen y no cuadran, se pregunta. Si cuadran se prefiere la del nombre cuando tiene
    hora, porque está en hora local exacta.
  - GPS. Se añade el de Google si la foto no tiene. Si los dos están a más de 1 km, se pregunta (los vídeos
    con GPS no se tocan).
  - Personas de Google: en XMP PersonInImage y como etiqueta "Personas|Nombre"; los álbumes como
    "Álbumes|Nombre" (Immich lee las dos como etiquetas). La descripción de Google solo si la foto no tiene.

Las preguntas van agrupadas por carpeta: se contesta una vez para toda la carpeta o archivo a archivo, y se
puede salir con [q] y seguir otro día.
"""

import argparse
import csv
import json
import math
import os
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path, PurePath
from zoneinfo import ZoneInfo

from exif_lee import (ESCRIBIBLE_VIDEO, ZONA_POR_DEFECTO, a_datetime, carga_indice, cuadran, cuadran_dia, es_video,
                      escribible)

DISTANCIA_MAX_KM = 1.0
CAMPOS = ("fecha", "gps", "personas", "descripcion")


# ---------- Valores y etiquetas ----------

def con_zona(dt: datetime, offset: str | None, zona: str) -> tuple[str, str]:
    """datetime con zona -> ('YYYY-MM-DD HH:MM:SS', '+HH:MM') en la zona del archivo (offset) o la indicada."""
    destino = a_datetime("2000-01-01 00:00:00", offset).tzinfo if offset else ZoneInfo(zona)
    local = dt.astimezone(destino)
    return local.strftime("%Y-%m-%d %H:%M:%S"), formato_offset(local)


def formato_offset(dt: datetime) -> str:
    minutos = int(dt.utcoffset().total_seconds() // 60)
    signo = "-" if minutos < 0 else "+"
    return f"{signo}{abs(minutos) // 60:02d}:{abs(minutos) % 60:02d}"


def distancia_km(a: list[float], b: list[float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def asignaciones(entrada: dict, campo: str, valor) -> list[tuple[str, object]]:
    """Etiquetas de exiftool (con grupo) y valores que hay que escribir para un campo."""
    video = entrada["tipo"] in ESCRIBIBLE_VIDEO
    if campo == "fecha":
        fecha, offset = valor
        exif = fecha[:10].replace("-", ":") + fecha[10:]
        if video:
            # QuickTime guarda UTC: con -api QuickTimeUTC y el offset exiftool hace la conversión
            res = [("QuickTime:CreateDate", exif + offset)]
            if entrada.get("fecha_tag") == "CreationDate":
                res.append(("Keys:CreationDate", exif + offset))
            return res
        res = [("EXIF:DateTimeOriginal", exif), ("EXIF:CreateDate", exif)]
        return res + ([("EXIF:OffsetTimeOriginal", offset)] if offset else [])
    if campo == "gps":
        lat, lon = valor
        if video:
            return [("UserData:GPSCoordinates", f"{lat}, {lon}")]
        # Las referencias N/S y E/W aceptan el número con signo
        return [("GPS:GPSLatitude", lat), ("GPS:GPSLatitudeRef", lat),
                ("GPS:GPSLongitude", lon), ("GPS:GPSLongitudeRef", lon)]
    if campo == "personas":
        personas, jerarquia = valor
        return [("XMP-iptcExt:PersonInImage", personas), ("XMP-lr:HierarchicalSubject", jerarquia)]
    # Los saltos de línea romperían el archivo de argumentos de exiftool
    return [("XMP-dc:Description", " ".join(str(valor).split()))]


def texto(campo: str, valor) -> str:
    if valor is None:
        return ""
    if campo == "fecha":
        return f"{valor[0]}{valor[1] or ''}"
    if campo == "gps":
        return f"{valor[0]:.5f}, {valor[1]:.5f}"
    if campo == "personas":
        return " | ".join(valor[0])
    return str(valor)


# ---------- Qué cambiar en cada archivo ----------

def propone(a: dict, g: dict | None, zona: str) -> tuple[dict, list[dict]]:
    """Devuelve (cambios automáticos {campo: (valor, origen)}, conflictos) de un archivo."""
    cambios, conflictos = {}, []
    video = es_video(a)
    tol = 600 if video else 120
    g = g or {}

    exif_dt = a_datetime(a["fecha"], a.get("offset"), zona=zona) if a.get("fecha") else None
    g_dt = a_datetime(g["fecha_utc"], utc=True) if g.get("fecha_utc") else None
    n_dt = a_datetime(a["fecha_nombre"], utc=a.get("nombre_utc", False), zona=zona) if a.get("fecha_nombre") else None
    solo_dia = a.get("nombre_precision") == "dia"
    if g.get("fecha_es_subida") and (exif_dt or n_dt):
        g_dt = None   # Google no sabía la fecha (puso la de subida): manda lo que dice el archivo

    def cuadra_nombre(otra: datetime) -> bool:
        return cuadran_dia(n_dt, otra) if solo_dia else cuadran(n_dt, otra, tol)

    v_g = con_zona(g_dt, a.get("offset"), zona) if g_dt else None
    if n_dt and (a.get("nombre_utc") or video):
        v_n = con_zona(n_dt, None, zona)
    else:
        v_n = (a["fecha_nombre"], None) if n_dt else None

    def conflicto(campo, opciones, defecto, detalle):
        conflictos.append({"ruta": a["ruta"], "campo": campo, "opciones": opciones, "defecto": defecto,
                           "detalle": detalle})

    detalle_fecha = (f"foto {a.get('fecha') or '—'} | Google {v_g[0] if v_g else '—'} | "
                     f"nombre {a.get('fecha_nombre') or '—'}{' (solo día)' if solo_dia else ''}")
    if exif_dt:
        if g_dt and not cuadran(g_dt, exif_dt, tol):
            dif = (g_dt - exif_dt) / timedelta(days=1)
            opciones = {"g": v_g, "l": None} | ({"n": v_n} if v_n else {})
            conflicto("fecha", opciones, "g", f"{detalle_fecha}   (Google {dif:+.1f} días)")
        elif not g_dt and n_dt and not cuadra_nombre(exif_dt):
            conflicto("fecha", {"l": None, "n": v_n}, "l", detalle_fecha)
    elif g_dt and n_dt:
        if cuadra_nombre(g_dt):
            cambios["fecha"] = (v_g, "Google") if solo_dia else (v_n, "nombre")
        elif solo_dia:
            # WhatsApp: la foto no puede ser posterior al día en que llegó; Google trae la fecha del archivo
            cambios["fecha"] = (v_n, "nombre (Google da una fecha posterior)")
        else:
            conflicto("fecha", {"g": v_g, "n": v_n}, "g", detalle_fecha)
    elif g_dt:
        cambios["fecha"] = (v_g, "Google (fecha de subida)" if g.get("fecha_es_subida") else "Google")
    elif n_dt:
        cambios["fecha"] = (v_n, "nombre")

    if g.get("gps"):
        if not a.get("gps"):
            cambios["gps"] = (g["gps"], "Google")
        elif not video and (d := distancia_km(a["gps"], g["gps"])) > DISTANCIA_MAX_KM:
            conflicto("gps", {"g": g["gps"], "l": None}, "g",
                      f"foto {texto('gps', a['gps'])} | Google {texto('gps', g['gps'])}   ({d:.1f} km)")

    # Personas y álbumes de Google van juntos en HierarchicalSubject (Immich lo lee como etiquetas)
    nuevas = [p for p in g.get("personas", []) if p not in a.get("personas", [])]
    jerarquia = [e for e in [f"Personas|{p}" for p in g.get("personas", [])] +
                 [f"Álbumes|{x}" for x in g.get("albumes", [])] if e not in a.get("jerarquia", [])]
    if nuevas or jerarquia:
        cambios["personas"] = ((a.get("personas", []) + nuevas, a.get("jerarquia", []) + jerarquia), "Google")

    if g.get("descripcion") and not a.get("descripcion"):
        cambios["descripcion"] = (g["descripcion"], "Google")
    return cambios, conflictos


# ---------- Preguntas ----------

NOMBRES_OPCION = {"g": "Google", "l": "dejar la de la foto", "n": "la del nombre"}


def carga_decisiones(ruta: Path) -> dict:
    if not ruta.exists():
        return {}
    with open(ruta, newline="", encoding="utf-8") as f:
        return {(r["ruta"], r["campo"]): r["eleccion"] for r in csv.DictReader(f)}


def guarda_decisiones(ruta: Path, nuevas: list[tuple[str, str, str]]) -> None:
    existe = ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not existe:
            w.writerow(["ruta", "campo", "eleccion"])
        w.writerows(nuevas)


def pregunta(conflictos: list[dict], decisiones: dict, ruta_decisiones: Path, raiz: Path, auto: bool) -> bool:
    """Pregunta los conflictos pendientes agrupados por carpeta. False si el usuario sale con [q]."""
    pendientes = [c for c in conflictos if (c["ruta"], c["campo"]) not in decisiones]
    if not pendientes:
        return True
    grupos = defaultdict(list)
    for c in pendientes:
        grupos[(str(PurePath(c["ruta"]).parent), c["campo"])].append(c)
    print(f"\n=== {len(pendientes)} conflictos en {len(grupos)} grupos "
          f"({'se aplica lo de por defecto' if auto else 'Intro = opción por defecto'}) ===")

    def anota(lista, eleccion=None):
        nuevas = []
        for c in lista:
            e = eleccion if eleccion in c["opciones"] else c["defecto"]
            decisiones[(c["ruta"], c["campo"])] = e
            nuevas.append((c["ruta"], c["campo"], e))
        guarda_decisiones(ruta_decisiones, nuevas)

    for i, ((carpeta, campo), lista) in enumerate(sorted(grupos.items(), key=lambda x: x[0][0].lower()), 1):
        letras = sorted({l for c in lista for l in c["opciones"]}, key="gln".index)
        print(f"\n[{i}/{len(grupos)}] {carpeta or '(raíz)'} — {campo}: {len(lista)} archivos")
        for c in lista[:5]:
            print(f"  {PurePath(c['ruta']).name}\n      {c['detalle']}")
        if len(lista) > 5:
            print(f"  ... y {len(lista) - 5} más ([u] para verlos uno a uno)")
        if auto:
            anota(lista)
            continue
        opciones = "  ".join(f"[{l}] {NOMBRES_OPCION[l]}" for l in letras)
        while True:
            r = input(f"  {opciones}  [u] uno a uno  [s] saltar  [q] salir > ").strip().lower()
            if r == "":
                anota(lista)
            elif r in letras:
                anota(lista, r)
            elif r == "s":
                pass
            elif r == "q":
                return False
            elif r == "u":
                for c in lista:
                    if not pregunta_uno(c, raiz, anota):
                        return False
            else:
                print("    Respuesta no válida.")
                continue
            break
    return True


def pregunta_uno(c: dict, raiz: Path, anota) -> bool:
    letras = list(c["opciones"])
    opciones = "  ".join(f"[{l}] {NOMBRES_OPCION[l]}{' (Intro)' if l == c['defecto'] else ''}" for l in letras)
    print(f"\n  {c['ruta']}\n      {c['detalle']}")
    while True:
        r = input(f"    {opciones}  [v] ver  [s] saltar  [q] salir > ").strip().lower()
        if r == "":
            anota([c])
        elif r in letras:
            anota([c], r)
        elif r == "v":
            subprocess.Popen(["xdg-open", str(c.get("abs") or raiz / c["ruta"])],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            continue
        elif r == "q":
            return False
        elif r != "s":
            print("    Respuesta no válida.")
            continue
        return True


# ---------- Escritura ----------

def linea_argumentos(etiqueta: str, valor) -> list[str]:
    """Argumentos de exiftool para dar un valor a una etiqueta (None o [] la borra)."""
    if valor is None or valor == []:
        return [f"-{etiqueta}="]
    if isinstance(valor, list):
        return [f"-{etiqueta}={v}" for v in valor]
    return [f"-{etiqueta}={valor}"]


def escribe(exiftool: str, raiz: Path, por_archivo: dict[str, list[tuple[str, object]]], crudo: bool) -> str:
    """Escribe con un solo exiftool por lote. Devuelve lo que exiftool dice por stderr."""
    args = []
    for ruta, cambios in por_archivo.items():
        args += ["-m", "-P", "-overwrite_original_in_place", "-api", "QuickTimeUTC", "-charset", "filename=utf8"]
        args += ["-n"] if crudo else []
        for etiqueta, valor in cambios:
            args += linea_argumentos(etiqueta, valor)
        args += [str(raiz / ruta), "-execute"]
    r = subprocess.run([exiftool, "-@", "-"], input="\n".join(args), capture_output=True, text=True)
    return r.stderr


def comprueba(esperado: dict, leido: dict) -> bool:
    if "fecha" in esperado:
        fecha, offset = esperado["fecha"]
        if not leido.get("fecha"):
            return False
        # Los vídeos se leen en la zona del ordenador: se compara el instante, no el texto
        if offset and leido.get("offset"):
            if a_datetime(leido["fecha"], leido["offset"]) != a_datetime(fecha, offset):
                return False
        elif leido["fecha"] != fecha:
            return False
    if "gps" in esperado and not (leido.get("gps") and distancia_km(leido["gps"], esperado["gps"]) < 0.01):
        return False
    if "personas" in esperado and not set(esperado["personas"][0]) <= set(leido.get("personas", [])):
        return False
    if "descripcion" in esperado and not leido.get("descripcion"):
        return False
    return True


# ---------- Qué entra en la biblioteca ----------

def candidatos(tk: dict, indice: dict, decs: dict) -> list[dict]:
    """Todos los archivos de los dos lados con su estado: 'emparejada', 'conservar', 'descartar' o None (sin decidir).

    Cada uno: {"lado", "ruta", "a" (datos EXIF del archivo), "g" (datos de Google o None), "abs" (ruta completa), "estado"}.
    """
    raiz_local, raiz_google = Path(indice["raiz"]), Path(tk["takeout_raiz"])
    emparejadas = tk["emparejadas"]
    res = []
    for a in indice["archivos"]:
        if a.get("error"):
            continue
        g = emparejadas.get(a["ruta"])
        estado = "emparejada" if g else decs.get(("local", a["ruta"]))
        res.append({"lado": "local", "ruta": a["ruta"], "a": a, "g": g, "abs": raiz_local / a["ruta"], "estado": estado})
    for a in tk["solo_google"]:
        res.append({"lado": "google", "ruta": a["ruta"], "a": a, "g": a["google"], "abs": raiz_google / a["ruta"],
                    "estado": decs.get(("google", a["ruta"]))})
    return res


def plan_metadatos(cands: list[dict], zona: str, decisiones: dict) -> tuple[dict, dict, list[dict]]:
    """Para los candidatos que se exportan: (finales {id: {campo: valor}}, origen {(id, campo): texto}, conflictos).

    id = (lado, ruta). Los conflictos sin respuesta en `decisiones` no entran en `finales`.
    """
    finales, origen, conflictos = defaultdict(dict), {}, []
    for c in cands:
        if c["estado"] == "descartar":
            continue
        clave = (c["lado"], c["ruta"])
        cambios, confl = propone(c["a"], c["g"], zona)
        for campo, (valor, de) in cambios.items():
            finales[clave][campo] = valor
            origen[(clave, campo)] = de
        for x in confl:
            x["abs"], x["lado"] = c["abs"], c["lado"]
            conflictos.append(x)
            e = decisiones.get((x["ruta"], x["campo"]))
            if e is not None and x["opciones"].get(e) is not None:
                finales[clave][x["campo"]] = x["opciones"][e]
                origen[(clave, x["campo"])] = f"{NOMBRES_OPCION[e]} (conflicto)"
    return finales, origen, conflictos


def ruta_decisiones_exif(salida: Path, indice: dict) -> Path:
    return salida / f"exif_decisiones__{indice['disco']}__{Path(indice['raiz']).name}.csv"


# ---------- Principal ----------

def main():
    from diferencias import decisiones as decisiones_grupos

    parser = argparse.ArgumentParser(description="Decide fecha, GPS, personas y álbumes de lo que se va a exportar (no escribe en las fotos).")
    parser.add_argument("indice", help="Índice de exif_lee.py de la biblioteca (.json)")
    parser.add_argument("takeout", help="Resultado de takeout.py (.json)")
    parser.add_argument("--zona", default=ZONA_POR_DEFECTO,
                        help=f"Zona horaria para pasar a hora local las fechas UTC de Google y Pixel (por defecto {ZONA_POR_DEFECTO})")
    parser.add_argument("--decidir", action="store_true", help="Preguntar los conflictos pendientes")
    parser.add_argument("--auto", action="store_true", help="Con --decidir: no preguntar, usar la opción por defecto")
    parser.add_argument("-o", "--salida", default=os.path.expanduser("~/indices"),
                        help="Carpeta de planes y decisiones (por defecto ~/indices)")
    args = parser.parse_args()

    indice = carga_indice(args.indice)
    with open(Path(args.takeout).expanduser(), encoding="utf-8") as f:
        tk = json.load(f)
    if tk["fotos_raiz"] != indice["raiz"]:
        raise SystemExit(f"Error: el Takeout se emparejó con '{tk['fotos_raiz']}', no con '{indice['raiz']}'.")
    salida = Path(args.salida).expanduser()
    cands = candidatos(tk, indice, decisiones_grupos(salida))

    ruta_dec = ruta_decisiones_exif(salida, indice)
    decisiones = carga_decisiones(ruta_dec)
    finales, origen, conflictos = plan_metadatos(cands, args.zona, decisiones)
    a_exportar = [c for c in cands if c["estado"] != "descartar"]
    no_escribibles = sum(1 for c in a_exportar if (c["lado"], c["ruta"]) in finales and not escribible(c["a"]))

    if args.decidir:
        if not pregunta(conflictos, decisiones, ruta_dec, Path(indice["raiz"]), args.auto):
            print("\nLo contestado está guardado: la próxima vez sigue donde lo dejaste.")
        finales, origen, conflictos = plan_metadatos(cands, args.zona, decisiones)

    ruta_plan = salida / f"exif_plan__{indice['disco']}__{Path(indice['raiz']).name}.csv"
    por_clave = {(c["lado"], c["ruta"]): c for c in cands}
    with open(ruta_plan, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lado", "ruta", "campo", "antes", "despues", "origen"])
        for clave in sorted(finales):
            a = por_clave[clave]["a"]
            antes = {"fecha": (a.get("fecha"), a.get("offset")) if a.get("fecha") else None, "gps": a.get("gps"),
                     "personas": (a.get("personas"), []) if a.get("personas") else None,
                     "descripcion": a.get("descripcion")}
            for campo in CAMPOS:
                if campo in finales[clave]:
                    w.writerow([*clave, campo, texto(campo, antes[campo]), texto(campo, finales[clave][campo]),
                                origen[(clave, campo)]])
        for c in conflictos:
            if (c["ruta"], c["campo"]) not in decisiones:
                w.writerow([c["lado"], c["ruta"], c["campo"], "", "", f"PENDIENTE: {c['detalle']}"])

    estados = Counter(c["estado"] or "sin decidir" for c in cands)
    print(f"Archivos: " + ", ".join(f"{e} {n}" for e, n in estados.most_common()))
    print("\nCambios de metadatos (en lo que no está descartado):")
    for (campo, de), n in sorted(Counter((campo, o.split(" (")[0]) for (_, campo), o in origen.items()).items()):
        print(f"  {n:6}  {campo:12} ← {de}")
    print(f"  {len(finales):6}  archivos con algún cambio")
    pendientes = sum(1 for c in conflictos if (c["ruta"], c["campo"]) not in decisiones)
    print(f"\nConflictos: {len(conflictos)}  (decididos {len(conflictos) - pendientes}, pendientes {pendientes})")
    for campo, n in Counter(c["campo"] for c in conflictos).items():
        print(f"  {n:6}  {campo}")
    if no_escribibles:
        print(f"\n{no_escribibles} archivos tendrían cambios pero su formato no se puede escribir (se exportan tal cual)")
    print(f"\nPlan en '{ruta_plan}'")
    if pendientes and not args.decidir:
        print("Añade --decidir para contestar los conflictos.")


if __name__ == "__main__":
    main()
