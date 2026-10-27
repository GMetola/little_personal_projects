#!/usr/bin/env python3
"""Empareja las fotos de un Google Takeout (Google Fotos) con las de mi biblioteca y saca sus metadatos.

Uso:
    python3 exif_lee.py "/opt/extracted/fotos1/Takeout/Google Photos" -d takeout   # 1. leer el Takeout
    python3 exif_lee.py ~/Pictures -d local                                         # 2. leer la biblioteca
    python3 takeout.py "~/indices/exif_takeout__Google Photos.json" ~/indices/exif_local__Pictures.json

De cada foto de Google se toma lo que guarda en su .json: fecha (en UTC), GPS, personas, descripción,
álbumes y favorito. El resultado (~/indices/takeout__<disco>__<carpeta>.json) tiene las emparejadas, lo que
solo está en Google y lo que solo está en local; lo usan diferencias.py, exif_unifica.py y exporta.py.

Carpetas del Takeout (la raíz del índice tiene que ser la carpeta "Google Photos"):
  - Principales: "Photos from AAAA", "Archive" (las archivadas NO salen en las anuales) y "Locked Folder".
  - Álbumes: el resto. Solo aportan el nombre del álbum, salvo fotos que solo están en un álbum
    (compartidas por otros), que cuentan como fotos de Google.
  - Ignoradas: "Trash" (lo borrado, borrado está) y "Failed Videos".

Emparejamiento, en este orden:
  1. huella: el archivo es idéntico (subido en "calidad original").
  2. nombre + fecha EXIF idéntica (Google recomprimió la foto, "ahorro de espacio").
  3. nombre + la fecha de Google cuadra con la local (salvo zona horaria).
  4. nombre único en los dos lados y misma proporción de imagen. Es el menos fiable: van marcados
     en el CSV para revisarlos.

Los .json de Takeout tienen nombres caprichosos (foto.jpg.json, foto.jpg.supplemental-metadata.json,
truncados a ~47 caracteres, foto(1).jpg <-> foto.jpg(1).json...). Por eso se usa el campo "title"
del .json y no su nombre. Las copias "-editado" que crea Google se ignoran salvo con --editadas.
"""

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePath

from exif_lee import a_datetime, carga_indice, cuadran, cuadran_dia, es_video
from rescata import format_size

RE_CONTADOR_JSON = re.compile(r"\((\d+)\)\.json$", re.I)
RE_CONTADOR = re.compile(r" ?\((\d+)\)$")
RE_EDITADA = re.compile(r"-(edited|editado|editada|bearbeitet|modifié|modificato)$", re.I)
RE_ORIGINAL = re.compile(r"^original_[0-9a-f-]{36}_", re.I)
RE_CARPETA_ANUAL = re.compile(r"^(Photos from|Fotos de|Fotos del) \d{4}$", re.I)
ARCHIVO = {"archive", "archivo"}
BLOQUEADA = {"locked folder", "carpeta bloqueada"}
IGNORADAS = {"trash", "papelera", "failed videos", "vídeos fallidos"}
# "Álbumes" que pone Google y no son míos
PSEUDO_ALBUMES = {"untitled", "sin título"}


def tipo_carpeta(ruta: str) -> str:
    """'anual' | 'archivo' | 'bloqueada' | 'ignorada' | 'album', según la carpeta de primer nivel."""
    carpeta = PurePath(ruta).parts[0]
    if RE_CARPETA_ANUAL.match(carpeta):
        return "anual"
    for nombre, conjunto in (("archivo", ARCHIVO), ("bloqueada", BLOQUEADA), ("ignorada", IGNORADAS)):
        if carpeta.lower() in conjunto:
            return nombre
    return "album"


def nfc(texto: str) -> str:
    return unicodedata.normalize("NFC", texto)


def nombre_normalizado(nombre: str) -> str:
    """'IMG_0001 (1).JPEG' -> 'img_0001.jpg'. Sirve para comparar nombres entre Takeout y la biblioteca."""
    p = PurePath(nfc(nombre))
    stem = RE_EDITADA.sub("", RE_CONTADOR.sub("", RE_ORIGINAL.sub("", p.stem)))
    ext = p.suffix.lower().replace(".jpeg", ".jpg")
    return (stem + ext).lower()


def datos_google(datos: dict) -> dict:
    """Lo que nos interesa del .json de una foto de Takeout."""
    fecha = None
    es_subida = False
    if ts := (datos.get("photoTakenTime") or {}).get("timestamp"):
        try:
            fecha = datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            # Sin fecha de captura, Google pone la de subida: entonces no es una fecha fiable
            subida = (datos.get("creationTime") or {}).get("timestamp")
            es_subida = subida is not None and abs(int(ts) - int(subida)) <= 600
        except (ValueError, OSError):
            pass
    gps = None
    for clave in ("geoData", "geoDataExif"):
        g = datos.get(clave) or {}
        lat, lon = g.get("latitude"), g.get("longitude")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and (lat, lon) != (0, 0):
            gps = [round(lat, 7), round(lon, 7)]
            break
    return {
        "fecha_utc": fecha,
        "fecha_es_subida": es_subida,
        "gps": gps,
        "personas": [p["name"].strip() for p in datos.get("people", []) if p.get("name", "").strip()],
        "descripcion": (datos.get("description") or "").strip() or None,
        "favorito": bool(datos.get("favorited")),
    }


def lee_sidecars(raiz: Path, medios: list[dict], editadas: bool) -> tuple[list[dict], int, int]:
    """Asigna a cada foto/vídeo del Takeout los datos de su .json.

    Devuelve (medios con datos de Google, nº de .json sin foto, nº de editadas ignoradas).
    """
    por_carpeta = defaultdict(dict)
    for m in medios:
        p = PurePath(m["ruta"])
        por_carpeta[str(p.parent)][nfc(p.name)] = m

    json_huerfanos = 0
    for carpeta, en_carpeta in por_carpeta.items():
        try:
            jsons = [e for e in os.scandir(raiz / carpeta) if e.is_file() and e.name.lower().endswith(".json")]
        except OSError:
            continue
        for e in jsons:
            try:
                with open(e.path, encoding="utf-8") as f:
                    datos = json.load(f)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(datos, dict) or not datos.get("title") or "photoTakenTime" not in datos:
                continue   # metadata.json del álbum, print-subscriptions.json, etc.
            titulo = PurePath(nfc(datos["title"]).replace("/", "_"))
            n = m.group(1) if (m := RE_CONTADOR_JSON.search(e.name)) else None
            esperado = f"{titulo.stem}({n}){titulo.suffix}" if n else titulo.name
            medio = en_carpeta.get(esperado)
            if medio is None:
                # Nombre de archivo truncado por Google: el stem del archivo (sin el "(1)") es el principio
                # del título, y el contador tiene que ser el mismo que el del .json
                candidatos = []
                for nombre, x in en_carpeta.items():
                    p = PurePath(nombre)
                    m = RE_CONTADOR.search(p.stem)
                    base = p.stem[:m.start()] if m else p.stem
                    if ("google" not in x and p.suffix.lower() == titulo.suffix.lower() and len(base) >= 20
                            and (m.group(1) if m else None) == n and titulo.stem.startswith(base)):
                        candidatos.append(x)
                medio = max(candidatos, key=lambda x: len(x["ruta"]), default=None)
            if medio is None:
                json_huerfanos += 1
                continue
            medio["google"] = datos_google(datos)

        # Sin .json propio: copias "-editado" y vídeos de fotos en movimiento (IMG_1.HEIC + IMG_1.MP4)
        con_json = {PurePath(nombre).stem.lower(): x for nombre, x in en_carpeta.items() if "google" in x}
        for nombre, x in en_carpeta.items():
            if "google" in x:
                continue
            stem = PurePath(nombre).stem
            x["editada"] = bool(RE_EDITADA.search(stem))
            base = RE_EDITADA.sub("", stem).lower()
            if base in con_json:
                x["google"] = con_json[base]["google"]

    ignoradas = sum(1 for m in medios if m.get("editada") and not editadas)
    validos = [m for m in medios if "google" in m and not (m.get("editada") and not editadas)]
    return validos, json_huerfanos, ignoradas


def agrupa_por_huella(medios: list[dict]) -> list[dict]:
    """La misma foto sale en 'Photos from 2019' y en cada álbum que la contiene: una sola entrada con todos
    sus álbumes. Se prefiere la ruta de una carpeta principal (anual, archivo o bloqueada)."""
    grupos = defaultdict(list)
    for m in medios:
        grupos[m.get("huella") or m["ruta"]].append(m)
    orden = {"anual": 0, "archivo": 1, "bloqueada": 2, "album": 3}
    unicos = []
    for copias in grupos.values():
        pares = sorted(((tipo_carpeta(c["ruta"]), c) for c in copias), key=lambda x: (orden[x[0]], x[1]["ruta"]))
        tipos, copias = [t for t, _ in pares], [c for _, c in pares]
        m = dict(copias[0])
        m["google"] = dict(m["google"])
        m["google"]["albumes"] = sorted({PurePath(c["ruta"]).parts[0] for c, t in zip(copias, tipos)
                                         if t == "album" and PurePath(c["ruta"]).parts[0].lower() not in PSEUDO_ALBUMES})
        m["google"]["archivado"] = "archivo" in tipos
        m["google"]["bloqueado"] = "bloqueada" in tipos
        m["google"]["solo_album"] = set(tipos) == {"album"}
        unicos.append(m)
    return unicos


def fecha_local(a: dict) -> tuple[datetime, str] | None:
    """Fecha de un archivo de la biblioteca (EXIF o, si no hay, la del nombre) y su precisión."""
    if a.get("fecha"):
        return a_datetime(a["fecha"], a.get("offset")), "segundo"
    if a.get("fecha_nombre"):
        return a_datetime(a["fecha_nombre"], utc=a.get("nombre_utc", False)), a["nombre_precision"]
    return None


def fecha_cuadra(google: dict, local: dict) -> bool:
    if not google["google"]["fecha_utc"] or not (fl := fecha_local(local)):
        return False
    fg = a_datetime(google["google"]["fecha_utc"], utc=True)
    dt, precision = fl
    return cuadran_dia(dt, fg) if precision == "dia" else cuadran(fg, dt, 600 if es_video(local) else 120)


def misma_proporcion(a: dict, b: dict) -> bool:
    if not (a.get("ancho") and a.get("alto") and b.get("ancho") and b.get("alto")):
        return True
    ra, rb = a["ancho"] / a["alto"], b["ancho"] / b["alto"]
    return abs(ra - rb) < 0.01 or abs(ra - 1 / rb) < 0.01   # girada o no


def empareja(google: list[dict], locales: list[dict]) -> dict[str, tuple[dict, str]]:
    """ruta local -> (entrada de Google, método)."""
    por_huella = defaultdict(list)
    por_nombre = defaultdict(list)
    for a in locales:
        if a.get("huella"):
            por_huella[a["huella"]].append(a)
        por_nombre[nombre_normalizado(PurePath(a["ruta"]).name)].append(a)
    g_por_nombre = Counter(nombre_normalizado(PurePath(g["ruta"]).name) for g in google)

    res = {}

    def asigna(a, g, metodo):
        if a["ruta"] not in res:
            res[a["ruta"]] = (g, metodo)

    for g in google:
        for a in por_huella.get(g.get("huella"), []):
            asigna(a, g, "huella")
    for g in google:
        nombre = nombre_normalizado(PurePath(g["ruta"]).name)
        candidatos = [a for a in por_nombre.get(nombre, []) if a["ruta"] not in res]
        for a in candidatos:
            if g.get("fecha") and a.get("fecha") == g["fecha"]:
                asigna(a, g, "nombre+fecha EXIF")
            elif fecha_cuadra(g, a):
                asigna(a, g, "nombre+fecha Google")
        if (len(candidatos) == 1 and g_por_nombre[nombre] == 1 and candidatos[0]["ruta"] not in res
                and misma_proporcion(g, candidatos[0])):
            asigna(candidatos[0], g, "solo nombre (revisar)")
    # Lo que queda: mismo nombre y mismas dimensiones (fotos antiguas sin fecha que Google recomprimió).
    # Los JPEG metidos en gzip no tienen dimensiones: basta el nombre.
    usadas = {id(g) for g, _ in res.values()}
    for g in google:
        if id(g) in usadas:
            continue
        nombre = nombre_normalizado(PurePath(g["ruta"]).name)
        for a in por_nombre.get(nombre, []):
            if a["ruta"] not in res and (a.get("tipo") == "GZIP" or misma_dimension(a, g)):
                asigna(a, g, "nombre+dimensiones")
                break
    # Renombradas: misma fecha EXIF al segundo y misma cámara, y que sea la única así en cada lado
    usadas = {id(g) for g, _ in res.values()}
    clave = lambda x: (x["fecha"], x.get("modelo")) if x.get("fecha") and x.get("modelo") else None
    libres_l = Counter(clave(a) for a in locales if a["ruta"] not in res and clave(a))
    libres_g = Counter(clave(g) for g in google if id(g) not in usadas and clave(g))
    por_clave = {clave(a): a for a in locales if a["ruta"] not in res and clave(a)}
    for g in google:
        k = clave(g)
        if id(g) not in usadas and k and libres_l[k] == 1 and libres_g[k] == 1 and misma_proporcion(g, por_clave[k]):
            asigna(por_clave[k], g, "fecha EXIF+cámara (renombrada)")
    return res


def misma_dimension(a: dict, b: dict) -> bool:
    if not (a.get("ancho") and a.get("alto") and b.get("ancho") and b.get("alto")):
        return False
    return (a["ancho"], a["alto"]) in ((b["ancho"], b["alto"]), (b["alto"], b["ancho"]))


def resume_google(g: dict) -> dict:
    """Entrada de Google tal como se guarda en el resultado (sin campos que no hacen falta)."""
    claves = ("ruta", "tamano", "mtime", "huella", "tipo", "fecha", "fecha_tag", "offset", "gps", "modelo", "ancho",
              "alto", "personas", "jerarquia", "descripcion", "fecha_nombre", "nombre_precision", "nombre_utc", "google")
    return {k: g[k] for k in claves if k in g}


def main():
    parser = argparse.ArgumentParser(description="Empareja Google Takeout con la biblioteca de fotos y extrae fecha, GPS y personas de Google.")
    parser.add_argument("takeout", help="Índice de exif_lee.py de la carpeta 'Google Photos' del Takeout (.json)")
    parser.add_argument("fotos", help="Índice de exif_lee.py de la biblioteca (.json)")
    parser.add_argument("-o", "--salida", default=os.path.expanduser("~/indices"),
                        help="Carpeta donde guardar el resultado (por defecto ~/indices)")
    parser.add_argument("--editadas", action="store_true", help="Tener en cuenta también las copias '-editado' de Google")
    args = parser.parse_args()

    takeout = carga_indice(args.takeout)
    fotos = carga_indice(args.fotos)
    raiz_takeout = Path(takeout["raiz"])
    if not raiz_takeout.is_dir():
        sys.exit(f"Error: el Takeout no está en '{raiz_takeout}' (¿está montado?).")

    print(f"Takeout:    {takeout['raiz']}  ({takeout['num_archivos']} fotos y vídeos)")
    print(f"Biblioteca: {fotos['raiz']}  ({fotos['num_archivos']} fotos y vídeos)\n")

    tipos = Counter(tipo_carpeta(m["ruta"]) for m in takeout["archivos"])
    print("Archivos por tipo de carpeta: " + ", ".join(f"{t} {n}" for t, n in tipos.most_common()))
    medios = [m for m in takeout["archivos"] if not m.get("error") and tipo_carpeta(m["ruta"]) != "ignorada"]
    con_datos, huerfanos, ignoradas = lee_sidecars(raiz_takeout, medios, args.editadas)
    google = agrupa_por_huella(con_datos)
    sin_json = len(medios) - len(con_datos) - ignoradas
    print(f"Google: {len(google)} fotos y vídeos distintos con sus datos  (Trash y Failed Videos ignorados)")
    print(f"  archivadas {sum(g['google']['archivado'] for g in google)}, carpeta bloqueada "
          f"{sum(g['google']['bloqueado'] for g in google)}, solo en álbumes {sum(g['google']['solo_album'] for g in google)}")
    if ignoradas:
        print(f"  {ignoradas} copias '-editado' ignoradas (usa --editadas para incluirlas)")
    if sin_json:
        print(f"  {sin_json} archivos sin .json (no se usan)")
    if huerfanos:
        print(f"  {huerfanos} .json sin su foto")

    locales = [a for a in fotos["archivos"] if not a.get("error")]
    pares = empareja(google, locales)
    emparejadas = {id(g) for g, _ in pares.values()}
    solo_google = [g for g in google if id(g) not in emparejadas]
    solo_local = sorted(a["ruta"] for a in locales if a["ruta"] not in pares)

    print(f"\nEmparejadas: {len(pares)} archivos de la biblioteca con {len(emparejadas)} de Google")
    for metodo, n in Counter(m for _, m in pares.values()).most_common():
        print(f"  {n:6}  {metodo}")

    local_por_ruta = {a["ruta"]: a for a in locales}

    def aporta(condicion) -> int:
        return sum(1 for ruta, (g, _) in pares.items() if condicion(g["google"], local_por_ruta[ruta]))

    print("\nQué aporta Google a las emparejadas:")
    print(f"  {aporta(lambda g, a: g['fecha_utc'] and not a.get('fecha')):6}  fecha donde no hay EXIF")
    print(f"  {aporta(lambda g, a: g['gps'] and not a.get('gps')):6}  GPS donde no hay")
    print(f"  {aporta(lambda g, a: g['personas']):6}  con personas")
    print(f"  {aporta(lambda g, a: g['albumes']):6}  en algún álbum")
    print(f"  {aporta(lambda g, a: g['descripcion'] and not a.get('descripcion')):6}  descripción")

    print(f"\nSolo en Google: {len(solo_google)} archivos ({format_size(sum(g['tamano'] for g in solo_google))})")
    for carpeta, n in Counter(PurePath(g["ruta"]).parts[0] for g in solo_google).most_common(15):
        print(f"  {n:6}  {carpeta}")
    print(f"\nSolo en local: {len(solo_local)} archivos "
          f"({format_size(sum(local_por_ruta[r]['tamano'] for r in solo_local))})")
    for carpeta, n in Counter(PurePath(r).parts[0] for r in solo_local).most_common(15):
        print(f"  {n:6}  {carpeta}")

    salida = Path(args.salida).expanduser()
    salida.mkdir(parents=True, exist_ok=True)
    nombre = f"{fotos['disco']}__{Path(fotos['raiz']).name}"
    resultado = {
        "takeout_raiz": takeout["raiz"],
        "fotos_raiz": fotos["raiz"],
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "emparejadas": {ruta: {**g["google"], "ruta_takeout": g["ruta"], "metodo": metodo}
                        for ruta, (g, metodo) in sorted(pares.items())},
        "solo_google": [resume_google(g) for g in sorted(solo_google, key=lambda g: g["ruta"])],
        "solo_local": solo_local,
    }
    ruta_json = salida / f"takeout__{nombre}.json"
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=0)
    ruta_csv = salida / f"takeout__{nombre}.csv"
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metodo", "ruta_biblioteca", "ruta_takeout", "fecha_google_utc", "gps_google", "personas", "albumes"])
        for ruta, (g, metodo) in sorted(pares.items(), key=lambda x: (x[1][1], x[0])):
            w.writerow([metodo, ruta, g["ruta"], g["google"]["fecha_utc"] or "", g["google"]["gps"] or "",
                        " | ".join(g["google"]["personas"]), " | ".join(g["google"]["albumes"])])
        for g in sorted(solo_google, key=lambda g: g["ruta"]):
            w.writerow(["solo en Google", "", g["ruta"], g["google"]["fecha_utc"] or "", g["google"]["gps"] or "",
                        " | ".join(g["google"]["personas"]), " | ".join(g["google"]["albumes"])])
        for r in solo_local:
            w.writerow(["solo en local", r, "", "", "", "", ""])
    print(f"\nResultado en '{ruta_json}'\nDetalle en '{ruta_csv}'")
    print("\nSiguiente paso: python3 diferencias.py " + str(ruta_json))


if __name__ == "__main__":
    main()
