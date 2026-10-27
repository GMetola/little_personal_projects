# Gestor de almacenaje

A set of small command-line tools to merge my files from several disks (and Google Photos) into one clean place,
without ever comparing folder trees by hand.

The core idea: **files are matched by content (a fingerprint), not by name or path.** A file that was moved or
renamed still counts as present. Every tool is written in Spanish (messages, flags) and prints what it is going to do
before doing it.

> `LEEME_GUAPO.md` is my personal working log (current state per disk, to-do list, decisions). This README only
> explains how the programs work.

## Contents

- [Requirements](#requirements)
- [The big picture](#the-big-picture)
- [Part 1 – Disks: index, compare, rescue, deduplicate](#part-1--disks-index-compare-rescue-deduplicate)
  - [`indexa.py`](#indexapy)
  - [`compara.py`](#comparapy)
  - [`rescata.py`](#rescatapy)
  - [`duplicados.py`](#duplicadospy)
- [Part 2 – Photos: Google Takeout → NAS/Immich](#part-2--photos-google-takeout--nasimmich)
  - [`exif_lee.py`](#exif_leepy)
  - [`takeout.py`](#takeoutpy)
  - [`diferencias.py`](#diferenciaspy)
  - [`revisa.py`](#revisapy)
  - [`exif_unifica.py`](#exif_unificapy)
  - [`exporta.py`](#exportapy)
  - [`marca_bilder.py`](#marca_bilderpy)
  - [`timeline.py`](#timelinepy)
- [Legacy tools](#legacy-tools): `analiza_carpetas.py`, `inventory_scanner.py`
- [Files these tools read and write](#files-these-tools-read-and-write)

## Requirements

- Python 3.12 (standard library only, except `inventory_scanner.py`).
- [`exiftool`](https://exiftool.org) for the photo tools: `sudo apt install libimage-exiftool-perl`.
- `pip install -r requirements.txt` (`pyyaml`, `blake3`) only if you use the legacy `inventory_scanner.py`.

## The big picture

```
                 Part 1: disks                                 Part 2: photos
 ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────────┐
 │ indexa   │──▶│ compara  │──▶│ rescata  │──▶│ duplicados  │      exif_lee ─▶ takeout ─▶ diferencias ─▶ revisa
 │ (index)  │   │ (diff)   │   │ (copy    │   │ (dedupe the │         │                                     │
 └──────────┘   └──────────┘   │  missing)│   │  master)    │         └──▶ exif_unifica ◀──────────────────┘
                               └──────────┘   └─────────────┘                    │
                                                                               exporta ─▶ NAS ─▶ marca_bilder
```

Rules the tools are built around:

- **One master.** The master copy is the SSD. Other disks are never reorganised; I only look at what they have that
  the master lacks, and copy it over (`rescata.py`).
- **Nothing is deleted without proof.** Before removing or overwriting anything, the tools compare full hashes of the
  copy that stays. Deletions go to the trash by default.
- **Everything is a dry run until you say so.** Tools that change files need `--ejecutar` (or `--borrar`); without
  it they only show the plan.
- **Everything is resumable.** Indexes are cached, decisions are saved as you make them, and logs let each tool skip
  what is already done.
- All intermediate data lives in `~/indices/` (JSON indexes, CSV plans and logs).

---

## Part 1 – Disks: index, compare, rescue, deduplicate

Typical flow:

```bash
# 1. Index each disk/folder (fast to repeat: unchanged files reuse their fingerprint)
python3 indexa.py ~/Music -d local
python3 indexa.py "/media/me/Seagate/Música" -j 2          # -j 2 on spinning/USB disks

# 2. See what each index is missing compared to the others
python3 compara.py ~/indices/local__Music.json ~/indices/Windows__Music.json --solo-diferencias -n 2

# 3. Copy into the master whatever only exists on the other disk (dry run first)
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4"
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4" --ejecutar
python3 indexa.py ~/Pictures -d local                      # re-index the master afterwards

# 4. Remove duplicates inside the master
python3 duplicados.py ~/indices/local__Pictures.json            # report only
python3 duplicados.py ~/indices/local__Pictures.json --borrar   # interactive cleanup
```

### `indexa.py`

Takes a "photograph" of a folder: a flat JSON index with, for each file, its relative path, size, modification time
and a content fingerprint. Indexes let you compare disks that are not connected at the same time.

```bash
python3 indexa.py <folder> [-d DISK_NAME] [-o OUTPUT_DIR] [--completo] [--ocultos]
                  [--excluir PATTERN]... [--incluir-todos] [-j THREADS]
```

- **Fingerprint.** By default a *fast fingerprint* (BLAKE2b of the size plus the first, middle and last 64 KB), which
  reads very little of each file and is enough for media. `--completo` hashes the whole file (slow on USB disks) –
  use it for the final check before wiping a disk. Fast fingerprints are prefixed `r:`, full ones `c:`.
- **Incremental.** If an index with the same name already exists, fingerprints are reused for files whose path, size
  and mtime have not changed, so repeating is almost instant.
- **Exclusions.** Windows system/cache folders (`AppData/*`, `NTUSER.DAT*`, `System Volume Information/*`,
  `$Recycle.Bin/*`, `venv/*`, `.git/*`, `__pycache__/*`, …) are skipped by default – 92 % of a Windows C: drive is
  cache. `--incluir-todos` disables that, `--excluir PATTERN` adds more (repeatable, e.g. `'*.tmp'`).
- Hidden files are skipped unless `--ocultos`. Symlinks are never followed. `Thumbs.db` and `desktop.ini` are
  always ignored by the other tools.
- **Output:** `~/indices/<disk>__<folder>.json`. The disk name defaults to the mount point (`/media/<user>/<disk>/…`)
  or `local`.

### `compara.py`

Compares two or more indexes by content and reports what each one is missing.

```bash
python3 compara.py INDEX1.json INDEX2.json [...] [-n LEVEL] [-o CSV] [--todo] [--solo-diferencias]
```

It prints:

1. **Per disk:** how many files it lacks compared to the others.
2. **Per folder** (to depth `-n`, default 1): files missing on each other disk. A folder with 0 missing is fully
   copied. `--solo-diferencias` hides folders with nothing missing.
3. **A CSV** with one row per distinct content and its path on each disk (by default only contents that are not on
   every disk; `--todo` includes all).

Files that are missing elsewhere while a **same-named** file exists there that has no match either are flagged
`¿versión distinta?` (typical for MP3s with retouched tags).

### `rescata.py`

Copies into the master the files whose content exists on another disk but **not** in the master.

```bash
python3 rescata.py MASTER.json SOURCE.json [--ejecutar] [--destino DIR] [--ignora NAME]... [--excluir PATTERN]...
```

- **One source per run.** Without `--ejecutar` it only shows the plan.
- Files go to `<master root>/_rescatado/<disk>/<original path>`, keeping the source path so you can put them in
  their right place later. Each content is copied once; extra source copies are listed in the log.
- **Safety:** never deletes or modifies the source; never overwrites (a name clash gets ` (2)`); after copying it
  compares the full hash of source and copy and deletes the copy if they differ; skips (and warns about) files that
  changed since they were indexed.
- `--excluir` takes relative-path patterns (`'*.mp4'`, `'Videos MOVA/*'`). A CSV log `rescate_<timestamp>.csv` is
  written in the destination folder.

### `duplicados.py`

Finds duplicate files **inside one index** and helps keep a single copy.

```bash
python3 duplicados.py INDEX.json [-o CSV] [--borrar] [--sin-papelera] [--auto-sitios] [--auto-nombres]
```

**Report (default).** All contents that live in exactly the same set of places form one *group*; groups are shown
from largest to smallest duplicated size. If the folders only differ by a common tail
(`Rock/Band/CD1` and `Copias/Band/CD1`), that tail is ignored, so a whole copied tree shows up as a single group
`Rock ↔ Copias`. Duplicates inside one folder (`photo.jpg` / `photo (1).jpg`) are listed one by one. Nothing is
deleted.

**`--borrar`** asks group by group. For each place it shows what percentage of that folder's files are these
duplicates, warns if the folder has more than 50 loose files (`⚠`) or fewer than 5 (`pocos archivos`), and
**suggests** a place to keep (prefer folders with 5–50 files, then higher %, then shorter path). The decision is
yours:

| Answer | Meaning |
|---|---|
| `a`, `b`, `a, c` … | letters of the places (or names, within one folder) to **keep** |
| `n` / Intro | delete nothing |
| `l` | list the files in the group |
| `q` | quit |

**Safety:**

- Everything goes to the **trash** by default. `--sin-papelera` deletes permanently, but only what you decided by hand.
- `--auto-sitios` applies the suggestion without asking; `--auto-nombres` keeps the simplest name (no ` (1)`,
  `copia`…, then the shortest) for same-folder duplicates. Both imply `--borrar`, **always use the trash**, and print
  each file they touch.
- Before deleting each file, the full hash proves the kept copy exists and is identical; otherwise that file is not
  deleted. Files with the same fast fingerprint but different content are never deleted automatically.
- Empty folders left behind are removed. The index is updated in place (the old one is kept as `.json.bak`) and every
  deletion is appended to `borrados_<index>.csv` next to the index (with mode and destination).
- In code/exercise folders duplicates are often intentional – skip those.

---

## Part 2 – Photos: Google Takeout → NAS/Immich

Goal: one library on the NAS with everything in `~/Pictures` plus whatever is worth keeping from Google Photos, with
each photo's date, GPS, people and albums written **inside the file** (so Immich can read them). All the work is
decided locally on the NVMe (`/opt/fotos_trabajo`); only decided files reach the NAS, already tagged. `~/Pictures` and
the Takeout are never modified (they are the undo until everything is verified).

```bash
sudo apt install libimage-exiftool-perl
T="/opt/extracted/fotos1/Takeout/Google Photos"

# 1. Read both sides (changes nothing) and pair them up
python3 exif_lee.py ~/Pictures -d local
python3 exif_lee.py "$T" -d takeout
python3 takeout.py "$HOME/indices/exif_takeout__Google Photos.json" ~/indices/exif_local__Pictures.json

# 2. Decide what to keep of what exists on only one side
python3 diferencias.py ~/indices/takeout__local__Pictures.json ~/indices/exif_local__Pictures.json
python3 revisa.py --aceptar-sugerencias         # accept the clear cases, ask only the "revisar" ones
python3 revisa.py --grupo "2018/China"          # review one group (or --todas)

# 3. Resolve metadata: plan and conflicts (Google wins by default)
python3 exif_unifica.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --decidir

# 4. Export to the NAS (repeatable: skips what is already exported)
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json            # plan
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --ejecutar --limite 50
python3 exporta.py ~/indices/exif_local__Pictures.json ~/indices/takeout__local__Pictures.json --ejecutar

# 5. Optional: review the NAS library chronologically and move chosen photos to the shared `bilder` folder
python3 marca_bilder.py
python3 marca_bilder.py --aplicar --ejecutar
```

### `exif_lee.py`

Reads the metadata (date, GPS, people…) of every photo and video in a folder using `exiftool`. **Changes nothing.**

```bash
python3 exif_lee.py <folder> [-d DISK_NAME] [-o OUTPUT_DIR] [--exiftool PATH] [--ocultos]
                    [--excluir PATTERN]... [-j THREADS]
```

- Saves `~/indices/exif_<disk>__<folder>.json`; like `indexa.py`, it reuses results for unchanged files.
- Prints a summary: how many files have no EXIF date, how many can be dated from the **filename**
  (`IMG-20140101-WA0001.jpg`, `20170712_131309.jpg`, `PXL_…`, screenshots…) and how many cannot be dated. The
  problematic ones go to `~/indices/exif_revisar__<…>.csv`.
- QuickTime (video) dates are stored in UTC; they are read with `-api QuickTimeUTC` so they come out in local time,
  like photo dates.

### `takeout.py`

Pairs the photos in a Google Takeout with the local library and extracts Google's metadata from each `.json`
sidecar: date (UTC), GPS, people, description, albums, favourite.

```bash
python3 takeout.py TAKEOUT_INDEX.json LOCAL_INDEX.json [-o OUTPUT_DIR] [--editadas]
```

The Takeout index root must be the `Google Photos` folder. Folders are treated as:

- **Main:** `Photos from YYYY`, `Archive` (archived photos do *not* appear in the yearly folders) and `Locked Folder`.
- **Albums:** everything else – they only contribute the album name (unless a photo is *only* in an album, e.g.
  shared by someone else, in which case it counts as a Google photo).
- **Ignored:** `Trash`, `Failed Videos`, phone `.trashed-…` files on both sides, and Google's `-editado` copies
  (unless `--editadas`).

Pairing, in this order (the method used is recorded per file in the output CSV):

1. identical fingerprint (uploaded in "original quality");
2. same name + same EXIF date (Google recompressed it);
3. same name + Google's date matches the local one (ignoring time zone);
4. name that is unique on both sides (`solo nombre (revisar)` – least reliable, check these);
5. same name + same dimensions (old undated photos Google recompressed);
6. same EXIF date to the second + same camera, unique on each side (renamed files).

Takeout `.json` filenames are unreliable (truncated, `(1)` in odd places), so the `title` field inside is used
instead. For paired files the **local bytes** are exported (Google recompresses videos), with Google's metadata.

Output: `~/indices/takeout__<disk>__<folder>.json` with the paired files, the Google-only files and the local-only
files.

### `diferencias.py`

Groups what exists on only one side so you can decide per *group* instead of per photo.

```bash
python3 diferencias.py TAKEOUT_RESULT.json LOCAL_INDEX.json [--revision DIR] [--zona TZ] [-o OUTPUT_DIR]
```

The rule: **what was deleted on one side was deleted on purpose.** A one-sided group is suggested for *discarding*
if the other side has that event (same days, sibling folders paired) and for *keeping* if the other side has nothing
from those days (it was never synced).

- **Local-only:** grouped by local folder.
- **Google-only:** grouped next to the local folder with most photos that day (or by month if there is none). Photos whose name appears in the old-disk indexes or
  in the `duplicados.py` deletion logs are separated: they were in local and I removed them → discard. Archived,
  locked-folder and album-only (shared) photos get their own groups.

Output: `~/indices/diferencias_grupos.csv` (one row per group), `~/indices/diferencias_archivos.csv` (file → group),
and a review folder (`/opt/fotos_trabajo/revision/<group>/`) of symlinks named `date_L_name` (local) / `date_G_name`
(Google) so both sides show in order in an image viewer. Suggestions are written to
`~/indices/decisiones_grupos.csv`.

### `revisa.py`

Interactive confirmation, group by group, of what to keep. Everything is saved immediately – quit and continue another
day.

```bash
python3 revisa.py [--lado local|google] [--grupo TEXT] [--todas] [--aceptar-sugerencias]
```

For each group it shows what the other side has on those days and the suggestion:

| Key | Action |
|---|---|
| Intro | accept the suggestion |
| `c` / `d` | keep / discard the group |
| `u` | one by one (decision saved per file in `decisiones_archivos.csv`, which overrides the group decision) |
| `v` | open the review folder in the viewer |
| `s` / `q` | skip / quit |

`--aceptar-sugerencias` accepts the clear suggestions unasked and only asks the ones marked `revisar`. `--grupo`
filters by name, `--todas` also shows already-decided groups. Videos that exist only locally were never uploaded to
Google, so they are all kept even when their group is discarded.

### `exif_unifica.py`

Decides the final metadata (date, GPS, people, albums, description) for everything that will be exported. **It
writes to no photo** – it produces a plan (`~/indices/exif_plan__<…>.csv`) and stores your answers to conflicts
(`~/indices/exif_decisiones__<…>.csv`); `exporta.py` does the writing, on a copy.

```bash
python3 exif_unifica.py LOCAL_INDEX.json TAKEOUT_RESULT.json [--decidir [--auto]] [--zona TZ] [-o OUTPUT_DIR]
```

- **Date.** If the photo has an EXIF date and Google confirms it, nothing changes. Google stores UTC while EXIF has
  local time without zone, so whole-hour differences (multiples of 15 min, up to 14 h) are *not* conflicts (Pixel
  `PXL_…` names are UTC too; the conversion uses the photo's offset or `Europe/Madrid`). Without an EXIF date, the
  Google or filename date is used; if both exist and disagree, you are asked. When they agree, the filename wins if it
  has a time (it is exact local time). When Google has no capture date it uses the *upload* date, which never
  overrides EXIF or the filename. WhatsApp names only give the day (set to 12:00).
- **GPS.** Google's is added if the photo has none; if both exist and are more than 1 km apart you are asked
  (videos with GPS are left alone).
- **People / albums / description.** People → XMP `PersonInImage` and a `Personas|Name` tag; albums →
  `Álbumes|Name`; Google's description only if the photo has none.

`--decidir` asks the pending conflicts (grouped by folder: answer once for the folder or file by file; `q` to
continue another day; Intro = Google). `--decidir --auto` answers with the default (Google) without asking.

### `exporta.py`

Takes the decided photos and videos to the NAS with their metadata already written.

```bash
python3 exporta.py LOCAL_INDEX.json TAKEOUT_RESULT.json [--ejecutar] [--limite N] [--nas DIR] [--bilder DIR]
                   [--trabajo DIR] [--persona NAME]... [--liberar-takeout] [--exiftool PATH] [--zona TZ]
```

Without `--ejecutar` it only prints the plan (`~/indices/exporta_plan.csv`). For each file:

1. copy it to `<trabajo>/staging/<destination>` (JPEGs wrapped in gzip are decompressed);
2. write its metadata with `exiftool` (from the `exif_unifica.py` plan) and check it stuck;
3. copy it to the NAS, verify with the full hash and delete the staging copy;
4. record it in `~/indices/exporta__log.csv`. What is already exported is skipped, so you can rerun any time.

**What is exported:** paired files (local bytes, better quality) and groups marked *keep* in `revisa.py`, unless
they have an unanswered metadata conflict. Local files marked *discard* are copied to `<trabajo>/descartadas/local/`
so you can look at them before retiring `~/Pictures`. Everything else is listed in `~/indices/pendientes.csv`.

**Where each file goes:**

- local → the same path it had;
- Google-only → the local folder with most photos that day, else `YYYY/<album>/`, else `YYYY/`; a taken name gets ` (2)`;
- `bilder` → `<--bilder>/YYYY/<subfolders>` (a separate shared folder, `/mnt/bilder`): photos featuring any person in
  `--persona` (a Google person or a tag in the file – defaults are the `PERSONAS_BILDER` constant), photos with one of
  those names in the path, filename or Google album, everything archived or in the Locked Folder, the folders in
  `~/indices/bilder_carpetas.txt`, and an existing `bilder/`. In plans and logs they appear as `bilder/YYYY/…`.

`--liberar-takeout` deletes from the Takeout each Google photo already exported and verified (the `.json` files stay).

### `marca_bilder.py`

A small local web app to go through the NAS library chronologically and mark photos that belong in `bilder`, then
move them.

```bash
python3 marca_bilder.py                       # review: asks the start date, opens the browser (default port 8765)
python3 marca_bilder.py --aplicar             # show what would be moved
python3 marca_bilder.py --aplicar --ejecutar  # move it
```

**Review** (`http://localhost:8765`, page in `marca_bilder.html`): `→`/Intro next, `←` previous; one key per person
toggles their mark (several allowed); PgDn/PgUp jump to the next/previous folder; `F` types a date
(`YYYY-MM-DD HH:MM` or just the day – undated photos come last); `G` goes to a date; `O` opens the photo in the
system viewer. Each mark is saved instantly in `~/indices/bilder_marcas.csv`, so you can stop and resume.

**Apply:** each marked photo is copied to the NVMe, gets the people tags (`PersonInImage`, `Personas|X`) and any
typed date written, is copied to `<--bilder>/YYYY/<subfolders>`, verified by full hash, and removed from `<--nas>`
(with its `.xmp`, if any). If only a date was typed, it is rewritten in place. Log in `~/indices/bilder_movidas.csv`;
what was already moved is skipped.

### `timeline.py`

Converts Google's location history (`Timeline.json`, the new on-device format from 2025) to GPX, one file per year.

```bash
python3 timeline.py ~/Downloads/Takeout/Timeline/Timeline.json [-o OUTPUT_DIR]   # default ~/indices/timeline/
```

It reads `semanticSegments` and `rawSignals` (coordinates are text like `"40.37°, -3.77°"`) and extracts, all with
timestamps: `timelinePath` (the fine track), `activity` (start/end of each trip), `visit` (the place, at arrival and
departure time) and `rawSignals.position` (raw readings from the last month, with altitude). `timelineMemory` entries
(trip summaries) have no coordinates and are ignored. Import the GPX files into Dawarich (Imports → GPX) or any viewer.

---

## Legacy tools

Kept for reference; I no longer use them to compare disks.

### `analiza_carpetas.py`

Recursively analyses a folder's structure (the old approach of comparing folder trees).

```bash
python3 analiza_carpetas.py <folder> [-o OUTPUT]
```

Writes `<folder>_estructura.json` (nested structure with file/folder counts and total sizes, including all files in
each subfolder, not just the direct ones) and `<folder>_estructura.csv` (name, total files and total size per
top-level subfolder). Symlinks are skipped.

### `inventory_scanner.py`

Scans several storages recursively and writes a CSV inventory showing where each file exists across all of them.

- **Content-based:** BLAKE3 hashes (SHA-256 if the `blake3` package is missing) identify identical files regardless
  of name or path.
- **Configurable:** storages and file extensions by category (images, videos, audio, documents, spreadsheets,
  presentations) in `config.yaml`; `test_config.yaml` is a small example.
- **Efficient:** only hashes files whose size matches another; parallel hashing; large files hashed in chunks.
- **Read-only:** never modifies or deletes anything. Symlinks followed only if `follow_symlinks: true`; hidden files
  skipped if `skip_hidden: true`.

```bash
python3 inventory_scanner.py                   # uses config.yaml
python3 inventory_scanner.py -c my_config.yaml -o my_inventory.csv -j 8 -v
```

```yaml
storages:
  - name: "storageA"
    path: "/mnt/SSD_A"
  - name: "storageB"
    path: "/mnt/SSD_B"
file_types:
  images: [".jpg", ".png"]      # add/remove extensions as needed
hash_algorithm: "blake3"
chunk_size: 1048576
duplicate_separator: " | "
output_csv: "inventory.csv"
skip_hidden: true
follow_symlinks: false
```

Output: one row per unique content: `filename,size,filetype,storageA_path,storageB_path,…,hash`. A storage column is
empty if the file is not there; several copies on the same storage are joined with `duplicate_separator`.

---

## Files these tools read and write

All in `~/indices/` unless noted.

| File | Written by | Used by |
|---|---|---|
| `<disk>__<folder>.json` | `indexa.py` | `compara.py`, `rescata.py`, `duplicados.py`, `diferencias.py` |
| `comparacion_<disks>.csv` | `compara.py` | – |
| `<destination>/rescate_<timestamp>.csv` | `rescata.py` | – |
| `borrados_<index>.csv`, `<index>.json.bak` | `duplicados.py` | `diferencias.py` (names deleted on purpose) |
| `exif_<disk>__<folder>.json` | `exif_lee.py` | `takeout.py`, `exif_unifica.py`, `exporta.py`, `marca_bilder.py` |
| `exif_revisar__<…>.csv` | `exif_lee.py` | – |
| `takeout__<disk>__<folder>.json` | `takeout.py` | `diferencias.py`, `exif_unifica.py`, `exporta.py` |
| `diferencias_grupos.csv`, `diferencias_archivos.csv` | `diferencias.py` | `revisa.py` |
| `decisiones_grupos.csv`, `decisiones_archivos.csv` | `diferencias.py` (suggestions), `revisa.py` (decisions) | `exif_unifica.py`, `exporta.py` |
| `exif_plan__<…>.csv`, `exif_decisiones__<…>.csv` | `exif_unifica.py` | `exporta.py` |
| `exporta_plan.csv`, `exporta__log.csv`, `pendientes.csv` | `exporta.py` | `marca_bilder.py` |
| `bilder_carpetas.txt` | by hand (folders that always go to `bilder`) | `exporta.py` |
| `bilder_marcas.csv`, `bilder_movidas.csv` | `marca_bilder.py` | `marca_bilder.py` |
| `timeline/*.gpx` | `timeline.py` | Dawarich |
| `/opt/fotos_trabajo/{staging,descartadas,revision}/` | `exporta.py`, `diferencias.py` | – |
