#!/usr/bin/env python3
"""Agrupa lo que solo está en un lado (local o Google) para decidir por grupos qué se conserva.

Uso:
    python3 diferencias.py ~/indices/takeout__local__Pictures.json ~/indices/exif_local__Pictures.json

Regla: lo que se borró en un lado se borró a propósito. Así que un grupo que solo está en un lado se
*descarta* si el otro lado tiene ese evento (mismos días, carpeta con hermanas emparejadas) y se *conserva*
si el otro lado no tiene nada de esos días (nunca se sincronizó).

Grupos:
  - Solo en local: por carpeta local.
  - Solo en Google: junto a la carpeta local con más fotos de ese día; si en local no hay nada ese día, por
    mes. Aparte las que estuvieron en local (su nombre está en los índices de discos antiguos o en los
    borrados de duplicados.py): esas se quitaron a propósito. Aparte: las archivadas, la carpeta bloqueada y las que solo están en un álbum (compartidas).

Salida:
  ~/indices/diferencias_grupos.csv     una fila por grupo, con lo que tiene el otro lado esos días
  ~/indices/diferencias_archivos.csv   a qué grupo va cada archivo
  <--revision>/<grupo>/                enlaces a las fotos de los dos lados de esos días, con nombres
                                       "fecha_L_nombre" / "fecha_G_nombre" para verlas en orden en el visor

Las decisiones van en ~/indices/decisiones_grupos.csv (grupo, sugerencia, motivo, decision) y, archivo a
archivo, en ~/indices/decisiones_archivos.csv. Las rellena revisa.py.
"""

import argparse
import bisect
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePath
from zoneinfo import ZoneInfo

from exif_lee import ZONA_POR_DEFECTO, carga_indice
from takeout import nombre_normalizado

INDICES = Path(os.path.expanduser("~/indices"))
REVISION_POR_DEFECTO = "/opt/fotos_trabajo/revision"
MAX_ENLACES_OTRO_LADO = 300


# ---------- Decisiones (compartido con revisa.py, exif_unifica.py y exporta.py) ----------

def lee_csv(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribe_csv(ruta: Path, columnas: list[str], filas: list[dict]) -> None:
    tmp = ruta.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    tmp.replace(ruta)


def decisiones(salida: Path = INDICES) -> dict[tuple[str, str], str | None]:
    """(lado, ruta) -> 'conservar' | 'descartar' | None (sin decidir) para todo lo que solo está en un lado.

    Manda la decisión archivo a archivo sobre la del grupo; 'revisar' sin decisión por archivo = sin decidir.
    """
    grupos = {r["grupo"]: r.get("decision", "") for r in lee_csv(salida / "decisiones_grupos.csv")}
    por_archivo = {(r["lado"], r["ruta"]): r["decision"] for r in lee_csv(salida / "decisiones_archivos.csv")}
    res = {}
    for r in lee_csv(salida / "diferencias_archivos.csv"):
        clave = (r["lado"], r["ruta"])
        d = por_archivo.get(clave) or grupos.get(r["grupo"], "")
        res[clave] = d if d in ("conservar", "descartar") else None
    return res


# ---------- Fechas ----------

def fecha_de(a: dict, g: dict | None, zona: str, google_primero: bool) -> datetime | None:
    """Fecha local (sin zona) de un archivo: Google, EXIF o nombre, en ese orden o empezando por EXIF."""
    def de_google():
        if g and g.get("fecha_utc"):
            dt = datetime.strptime(g["fecha_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            return dt.astimezone(ZoneInfo(zona)).replace(tzinfo=None)

    def de_exif():
        if a.get("fecha"):
            return datetime.strptime(a["fecha"], "%Y-%m-%d %H:%M:%S")

    def de_nombre():
        if a.get("fecha_nombre"):
            dt = datetime.strptime(a["fecha_nombre"], "%Y-%m-%d %H:%M:%S")
            if a.get("nombre_utc"):
                dt = dt.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(zona)).replace(tzinfo=None)
            return dt

    orden = (de_google, de_exif, de_nombre) if google_primero else (de_exif, de_nombre, de_google)
    for f in orden:
        if dt := f():
            return dt
    return None


class Linea:
    """Fotos de un lado ordenadas por fecha, para preguntar qué hay entre dos fechas."""

    def __init__(self, items: list[tuple[datetime, str, dict]]):
        self.items = sorted(items, key=lambda t: t[0])
        self.fechas = [t[0] for t in self.items]

    def entre(self, desde: datetime, hasta: datetime) -> list[tuple[datetime, str, dict]]:
        return self.items[bisect.bisect_left(self.fechas, desde):bisect.bisect_right(self.fechas, hasta)]


def nombres_en_discos(carpeta: Path, excluir: set[str]) -> set[str]:
    """Nombres (normalizados) de todos los archivos de los índices de indexa.py de otros discos y de los
    borrados de duplicados.py. Si una foto de Google está aquí, estuvo en local y se quitó a propósito."""
    nombres = set()
    for f in carpeta.glob("*.json"):
        if f.name.startswith(("exif_", "takeout__")) or f.name in excluir:
            continue
        try:
            with open(f, encoding="utf-8") as fi:
                indice = json.load(fi)
        except (OSError, json.JSONDecodeError):
            continue
        nombres |= {nombre_normalizado(PurePath(a["ruta"]).name) for a in indice.get("archivos", [])}
    for f in carpeta.glob("borrados_*.csv"):
        for r in lee_csv(f):
            for v in r.values():
                if v and "." in PurePath(v).name:
                    nombres.add(nombre_normalizado(PurePath(v).name))
    return nombres


def contenedor_google(g: dict) -> str:
    """Dónde está una foto de Google: su álbum o su carpeta principal."""
    if g["google"].get("albumes"):
        return g["google"]["albumes"][0]
    return PurePath(g["ruta"]).parts[0]


def nombre_carpeta(texto: str) -> str:
    return re.sub(r'[/\\:*?"<>|]', "_", texto)[:120]


def main():
    parser = argparse.ArgumentParser(description="Agrupa lo que solo está en local o solo en Google para decidirlo por grupos.")
    parser.add_argument("takeout", help="Resultado de takeout.py (.json)")
    parser.add_argument("fotos", help="Índice de exif_lee.py de la biblioteca (.json)")
    parser.add_argument("--revision", default=REVISION_POR_DEFECTO,
                        help=f"Carpeta donde crear los enlaces para revisar (por defecto {REVISION_POR_DEFECTO}; '' = no crearlos)")
    parser.add_argument("--zona", default=ZONA_POR_DEFECTO, help="Zona horaria para las fechas UTC de Google")
    parser.add_argument("-o", "--salida", default=str(INDICES), help="Carpeta de los CSV (por defecto ~/indices)")
    args = parser.parse_args()

    with open(Path(args.takeout).expanduser(), encoding="utf-8") as f:
        tk = json.load(f)
    fotos = carga_indice(args.fotos)
    if tk["fotos_raiz"] != fotos["raiz"]:
        sys.exit(f"Error: el Takeout se emparejó con '{tk['fotos_raiz']}', no con '{fotos['raiz']}'.")
    raiz_local, raiz_google = Path(fotos["raiz"]), Path(tk["takeout_raiz"])
    salida = Path(args.salida).expanduser()

    locales = {a["ruta"]: a for a in fotos["archivos"] if not a.get("error")}
    emparejadas = tk["emparejadas"]
    solo_local = [locales[r] for r in tk["solo_local"] if r in locales]
    solo_google = tk["solo_google"]

    # Línea de tiempo de cada lado. Google: lo emparejado (con la fecha de Google) + lo que solo está allí.
    linea_local = Linea([(dt, str(PurePath(a["ruta"]).parent), a) for a in locales.values()
                         if (dt := fecha_de(a, emparejadas.get(a["ruta"]), args.zona, False))])
    g_items = [(dt, contenedor_google(g), g) for g in solo_google if (dt := fecha_de(g, g["google"], args.zona, True))]
    g_items += [(dt, (g["albumes"] or [PurePath(g["ruta_takeout"]).parts[0]])[0], {"ruta": g["ruta_takeout"], "google": g})
                for ruta, g in emparejadas.items() if (dt := fecha_de(locales[ruta], g, args.zona, True))]
    # Una foto de Google emparejada con dos locales (duplicados) solo cuenta una vez
    vistos = set()
    g_items = [t for t in g_items if not (t[2]["ruta"] in vistos or vistos.add(t[2]["ruta"]))]
    linea_google = Linea(g_items)

    # Grupos
    grupos: dict[str, dict] = {}
    por_carpeta = defaultdict(list)
    for a in solo_local:
        por_carpeta[str(PurePath(a["ruta"]).parent)].append(a)
    for carpeta, lista in por_carpeta.items():
        grupos[f"L:{carpeta}"] = {"lado": "local", "archivos": lista}

    # Lo que solo está en Google se agrupa con la carpeta local que tiene más fotos de ese día ("Google tiene
    # más fotos del evento X") o, si en local no hay nada ese día, por mes (época que nunca se bajó).
    por_dia = defaultdict(Counter)
    for dt, carpeta, _ in linea_local.items:
        if carpeta != ".":
            por_dia[dt.date()][carpeta] += 1
    carpeta_del_dia = {dia: c.most_common(1)[0][0] for dia, c in por_dia.items()}
    # El índice de indexa.py de la propia biblioteca (local__Pictures.json) no cuenta como disco antiguo
    en_discos = nombres_en_discos(salida, {f"{fotos['disco']}__{raiz_local.name}.json"})
    por_clave = defaultdict(list)
    for g in solo_google:
        dt = fecha_de(g, g["google"], args.zona, True)
        prefijo = ("G:Archive:" if g["google"].get("archivado") else "G:") + \
                  ("estuvo en local:" if nombre_normalizado(PurePath(g["ruta"]).name) in en_discos else "")
        if g["google"].get("bloqueado"):
            clave = "G:álbum:Locked Folder"
        elif g["google"].get("solo_album"):
            clave = f"G:álbum:{g['google']['albumes'][0] if g['google']['albumes'] else PurePath(g['ruta']).parts[0]}"
        elif dt is None:
            clave = f"{prefijo}sin fecha"
        elif carpeta := carpeta_del_dia.get(dt.date()):
            clave = f"{prefijo}junto a:{carpeta}"
        else:
            clave = f"{prefijo}mes:{dt:%Y-%m}"
        por_clave[clave].append(g)
    for clave, lista in por_clave.items():
        grupos[clave] = {"lado": "google", "archivos": lista}

    total_carpeta = Counter(str(PurePath(r).parent) for r in locales)
    # Por día y lado: cuántas fotos hay y cuántas están también en el otro lado. Si un día está casi todo
    # emparejado, ese día se sincronizó y se limpió: lo que sobra se borró a propósito en el otro lado.
    dia_local, dia_google = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for dt, _, a in linea_local.items:
        dia_local[dt.date()][0] += 1
        dia_local[dt.date()][1] += a["ruta"] in emparejadas
    for dt, _, g in linea_google.items:
        dia_google[dt.date()][0] += 1
        dia_google[dt.date()][1] += "metodo" in g["google"]
    emparejadas_carpeta = Counter(str(PurePath(r).parent) for r in emparejadas)

    filas, filas_archivos = [], []
    revision = Path(args.revision) if args.revision else None
    if revision:
        try:
            revision.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"Aviso: no puedo crear '{revision}' ({e.strerror}); no hago los enlaces para revisar.\n"
                  f"  Para crearla:  sudo mkdir -p {revision.parent} && sudo chown $USER: {revision.parent}")
            revision = None

    for clave in sorted(grupos, key=lambda k: (k[0], k.lower())):
        lado = grupos[clave]["lado"]
        lista = grupos[clave]["archivos"]
        es_local = lado == "local"
        fechas = sorted(dt for x in lista if (dt := fecha_de(x, emparejadas.get(x["ruta"]) if es_local else x["google"],
                                                              args.zona, not es_local)))
        otro = []
        if fechas:
            otro = (linea_google if es_local else linea_local).entre(fechas[0] - timedelta(days=1),
                                                                     fechas[-1] + timedelta(days=2))
        donde = Counter(c for _, c, _ in otro).most_common(4)
        dias = {dt.date() for dt in fechas}
        mismo = dia_local if es_local else dia_google
        total_dias, emparejadas_dias = (sum(mismo[d][i] for d in dias) for i in (0, 1))
        carpeta = clave[2:] if es_local else ""
        filas.append({
            "grupo": clave, "lado": lado, "n": len(lista),
            "mb": round(sum(x["tamano"] for x in lista) / 2**20, 1),
            "desde": fechas[0].strftime("%Y-%m-%d") if fechas else "",
            "hasta": fechas[-1].strftime("%Y-%m-%d") if fechas else "",
            "sin_fecha": len(lista) - len(fechas),
            "carpeta_total": total_carpeta[carpeta] if es_local else "",
            "carpeta_emparejadas": emparejadas_carpeta[carpeta] if es_local else "",
            "dias_emparejadas": f"{emparejadas_dias}/{total_dias}",
            "otro_lado_esos_dias": len(otro),
            "otro_lado_donde": " | ".join(f"{c} ({n})" for c, n in donde),
            "personas": " | ".join(p for p, _ in Counter(p for x in lista for p in
                                                         (x.get("google") or {}).get("personas", [])).most_common(4)),
            "ejemplos": " | ".join(PurePath(x["ruta"]).name for x in lista[:3]),
        })
        for x in lista:
            filas_archivos.append({"grupo": clave, "lado": lado, "ruta": x["ruta"]})

        if revision:
            d = revision / nombre_carpeta(clave.replace(":", " ", 2))
            d.mkdir(parents=True, exist_ok=True)
            for e in os.scandir(d):
                if e.is_symlink():
                    os.unlink(e.path)
            propios = [(fecha_de(x, emparejadas.get(x["ruta"]) if es_local else x["google"], args.zona, not es_local),
                        "L" if es_local else "G", (raiz_local if es_local else raiz_google) / x["ruta"]) for x in lista]
            ajenos = [(dt, "G" if es_local else "L", (raiz_google if es_local else raiz_local) / x["ruta"])
                      for dt, _, x in otro[:MAX_ENLACES_OTRO_LADO]]
            for dt, letra, origen in propios + ajenos:
                prefijo = dt.strftime("%Y%m%d_%H%M%S") if dt else "sin_fecha"
                enlace = d / f"{prefijo}_{letra}_{origen.name}"
                if not enlace.exists() and not enlace.is_symlink():
                    os.symlink(origen, enlace)

    columnas = ["grupo", "lado", "n", "mb", "desde", "hasta", "sin_fecha", "carpeta_total", "carpeta_emparejadas",
                "dias_emparejadas", "otro_lado_esos_dias", "otro_lado_donde", "personas", "ejemplos"]
    escribe_csv(salida / "diferencias_grupos.csv", columnas, filas)
    escribe_csv(salida / "diferencias_archivos.csv", ["grupo", "lado", "ruta"], filas_archivos)

    print(f"Solo en local:  {len(solo_local):6} archivos en {sum(1 for f in filas if f['lado'] == 'local')} grupos")
    print(f"Solo en Google: {len(solo_google):6} archivos en {sum(1 for f in filas if f['lado'] == 'google')} grupos")
    print(f"\nGrupos en '{salida / 'diferencias_grupos.csv'}'")
    if revision:
        print(f"Enlaces para revisar en '{revision}'")
    print("\nSiguiente paso: rellenar las sugerencias en decisiones_grupos.csv y confirmarlas con revisa.py")


if __name__ == "__main__":
    main()
