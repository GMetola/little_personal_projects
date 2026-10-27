#!/usr/bin/env python3
"""Confirma, grupo a grupo, qué se conserva de lo que solo está en un lado (local o Google).

Uso:
    python3 revisa.py                    # los grupos sin decidir
    python3 revisa.py --lado google      # solo los de Google
    python3 revisa.py --grupo 2019       # solo los grupos cuyo nombre contiene "2019"
    python3 revisa.py --todas            # también los ya decididos

Cada grupo enseña lo que hay en el otro lado esos días y la sugerencia (de ~/indices/decisiones_grupos.csv):
    [Intro] aceptar la sugerencia   [c] conservar   [d] descartar   [u] uno a uno   [v] ver en el visor
    [s] saltar   [q] salir
"Ver" abre la carpeta de enlaces de diferencias.py, con las fotos de los dos lados de esos días en orden
(fecha_L_... = local, fecha_G_... = Google). Uno a uno abre cada foto y guarda la decisión de cada archivo.
Todo se guarda al momento: se puede salir y seguir otro día.
"""

import argparse
import subprocess
from pathlib import Path

from diferencias import INDICES, REVISION_POR_DEFECTO, escribe_csv, lee_csv, nombre_carpeta

COLUMNAS_GRUPOS = ["grupo", "sugerencia", "motivo", "decision"]
COLUMNAS_ARCHIVOS = ["lado", "ruta", "decision"]
OPCION = {"c": "conservar", "d": "descartar"}


def abre(ruta: Path) -> None:
    subprocess.Popen(["xdg-open", str(ruta)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description="Confirma por grupos qué se conserva de lo que solo está en un lado.")
    parser.add_argument("--lado", choices=["local", "google"], help="Solo los grupos de un lado")
    parser.add_argument("--grupo", help="Solo los grupos cuyo nombre contiene este texto")
    parser.add_argument("--todas", action="store_true", help="Preguntar también los grupos ya decididos")
    parser.add_argument("--aceptar-sugerencias", action="store_true",
                        help="Dar por buenas, sin preguntar, las sugerencias conservar/descartar de los grupos sin decidir "
                             "(con los filtros --lado/--grupo); solo se pregunta lo que sugiere 'revisar'")
    parser.add_argument("--revision", default=REVISION_POR_DEFECTO, help="Carpeta de enlaces de diferencias.py")
    parser.add_argument("--local", default=str(Path.home() / "Pictures"), help="Raíz de la biblioteca local")
    parser.add_argument("--takeout", default="/opt/extracted/fotos1/Takeout/Google Photos", help="Raíz del Takeout")
    parser.add_argument("-o", "--salida", default=str(INDICES), help="Carpeta de los CSV (por defecto ~/indices)")
    args = parser.parse_args()
    indices = Path(args.salida).expanduser()

    grupos = lee_csv(indices / "diferencias_grupos.csv")
    if not grupos:
        raise SystemExit("No hay grupos: ejecuta antes diferencias.py.")
    ruta_dec = indices / "decisiones_grupos.csv"
    dec = {r["grupo"]: r for r in lee_csv(ruta_dec)}
    ruta_dec_arch = indices / "decisiones_archivos.csv"
    dec_arch = {(r["lado"], r["ruta"]): r for r in lee_csv(ruta_dec_arch)}
    archivos_de = {}
    for r in lee_csv(indices / "diferencias_archivos.csv"):
        archivos_de.setdefault(r["grupo"], []).append(r)

    def guarda():
        escribe_csv(ruta_dec, COLUMNAS_GRUPOS, list(dec.values()))
        escribe_csv(ruta_dec_arch, COLUMNAS_ARCHIVOS, list(dec_arch.values()))

    pendientes = [g for g in grupos
                  if (args.todas or not dec.get(g["grupo"], {}).get("decision"))
                  and (not args.lado or g["lado"] == args.lado) and (not args.grupo or args.grupo in g["grupo"])]
    if args.aceptar_sugerencias:
        aceptados = 0
        for g in pendientes:
            d = dec.get(g["grupo"])
            if d and not d["decision"] and d["sugerencia"] in OPCION.values():
                d["decision"] = d["sugerencia"]
                aceptados += 1
        guarda()
        print(f"Aceptadas {aceptados} sugerencias.")
        pendientes = [g for g in pendientes if not dec.get(g["grupo"], {}).get("decision")]
    hechos = sum(1 for g in grupos if dec.get(g["grupo"], {}).get("decision"))
    print(f"{len(grupos)} grupos, {hechos} decididos. Ahora: {len(pendientes)}.")

    for i, g in enumerate(pendientes, 1):
        d = dec.setdefault(g["grupo"], {"grupo": g["grupo"], "sugerencia": "", "motivo": "", "decision": ""})
        print(f"\n[{i}/{len(pendientes)}] {g['grupo']}   ({g['lado']}, {g['n']} archivos, {g['mb']} MB)")
        print(f"  fechas: {g['desde']} .. {g['hasta']}" + (f"   ({g['sin_fecha']} sin fecha)" if g["sin_fecha"] != "0" else ""))
        if g["lado"] == "local":
            print(f"  en su carpeta: {g['carpeta_emparejadas']} de {g['carpeta_total']} están también en Google")
        print(f"  el otro lado esos días: {g['otro_lado_esos_dias']}  {g['otro_lado_donde']}")
        if g["personas"]:
            print(f"  personas: {g['personas']}")
        print(f"  ejemplos: {g['ejemplos']}")
        if d["sugerencia"]:
            print(f"  SUGERENCIA: {d['sugerencia']} — {d['motivo']}")
        if d["decision"]:
            print(f"  decidido: {d['decision']}")
        intro = f"[Intro] {d['sugerencia']}   " if d["sugerencia"] in OPCION.values() else ""
        while True:
            r = input(f"  {intro}[c] conservar  [d] descartar  [u] uno a uno  [v] ver  [s] saltar  [q] salir > ").strip().lower()
            if r == "" and intro:
                d["decision"] = d["sugerencia"]
            elif r in OPCION:
                d["decision"] = OPCION[r]
            elif r == "v":
                abre(Path(args.revision) / nombre_carpeta(g["grupo"].replace(":", " ", 2)))
                continue
            elif r == "u":
                raiz = Path(args.local if g["lado"] == "local" else args.takeout)
                salir = False
                for x in archivos_de.get(g["grupo"], []):
                    previa = dec_arch.get((x["lado"], x["ruta"]), {}).get("decision", "")
                    abre(raiz / x["ruta"])
                    while True:
                        rr = input(f"    {x['ruta']}{f' [{previa}]' if previa else ''}  [c] conservar  [d] descartar  "
                                   f"[s] saltar  [q] salir > ").strip().lower()
                        if rr in OPCION:
                            dec_arch[(x["lado"], x["ruta"])] = {**x, "decision": OPCION[rr]}
                            guarda()
                        elif rr == "q":
                            salir = True
                        elif rr != "s":
                            continue
                        break
                    if salir:
                        break
                # El grupo solo queda decidido (archivo a archivo) si todos sus archivos tienen respuesta; si no,
                # se vuelve a preguntar la próxima vez, con lo ya contestado a la vista
                if all(dec_arch.get((x["lado"], x["ruta"]), {}).get("decision") for x in archivos_de.get(g["grupo"], [])):
                    d["decision"] = "revisar"
                guarda()
                if salir:
                    print("\nGuardado. Hasta la próxima.")
                    return
            elif r == "s":
                pass
            elif r == "q":
                guarda()
                print("\nGuardado. Hasta la próxima.")
                return
            else:
                print("    Respuesta no válida.")
                continue
            break
        guarda()
    print("\nNo quedan grupos por decidir con estos filtros.")


if __name__ == "__main__":
    main()
