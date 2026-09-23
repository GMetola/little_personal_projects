# Unificación de mis archivos

## Objetivos generales

### Unir en un mismo sitio todos mis archivos

1. Indexar los archivos de cada disco duro y de la nube (`indexa.py`)
2. Comparar los índices y rescatar lo que solo está en un disco (`compara.py`, `rescata.py`)

### Limpiar

1. Eliminar archivos duplicados (`duplicados.py --borrar`)
2. Eliminar archivos innecesarios
3. Eliminar carpetas viejas

### Reducir tamaño de multimedia

1. Comprobar el estado de las fotos y vídeos: tamaño, resoluciones, bit rate, códec, etc.
2. Vídeos: reducir su resolución a 2k máximo, cambiarlos a H265 y valorar reducir bit rate. Ojo, elegir excepciones

## Cómo trabajo ahora

### Reglas

- **No comparo árboles de carpetas a mano.** Comparo por contenido (huella de cada archivo), así que no importa
  dónde esté cada cosa ni cómo se llame.
- **Maestro = `/home/oraculo3060/...` (SSD).** Es la versión buena y limpia de cada tema. Los demás discos no los
  reorganizo: solo miro qué tienen que no esté en el maestro.
- **Archivo = Seagate Expansion Desk 2TB.** Lo que no cabe o no uso a diario (p. ej. vídeos del máster) vive ahí.
- **Todo archivo en al menos 2 discos físicos distintos.** Antes de borrar la copia de un disco, comprobar que el
  resto está al día.

### Flujo

```bash
cd ~/git/little_personal_projects/gestor_almacenaje

# 1. Indexar (los índices van a ~/indices/). Repetir es casi instantáneo: reutiliza las huellas.
python3 indexa.py ~/Music -d local
python3 indexa.py "/media/oraculo3060/Seagate Expansion Drive1/Música" -j 2   # -j 2 en discos mecánicos/USB

# 2. Comparar dos o más índices (qué le falta a cada uno)
python3 compara.py ~/indices/local__Music.json ~/indices/Windows__Music.json --solo-diferencias -n 2

# 3. Rescatar al maestro lo que solo está en el otro disco (UN origen por ejecución).
#    Sin --ejecutar solo enseña el plan. Copia a <maestro>/_rescatado/<disco>/ y verifica cada copia.
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4"
python3 rescata.py ~/indices/local__Pictures.json ~/indices/Windows__Pictures.json --excluir "*.mp4" --ejecutar
python3 indexa.py ~/Pictures -d local          # volver a indexar el maestro después de rescatar

# 4. Limpiar duplicados en el maestro, grupo a grupo: [a] conservar A, [b] conservar B, [n] nada, [l] listar, [q] salir
python3 duplicados.py ~/indices/local__Pictures.json -u 0.5 -m 1 --borrar
```

Notas:

- `duplicados.py` solo borra archivos que están en las dos carpetas y comprueba antes con el hash completo que la
  copia que se queda es idéntica. Actualiza el índice solo (copia del original en `.json.bak`) y apunta todo lo
  borrado en `~/indices/borrados_<índice>.csv`.
- `-u` es el % mínimo de coincidencia entre carpetas. Me va bien empezar con `-u 0.5` y luego bajar a `-u 0.1`.
  Por debajo (`-u 0.01`) los grupos ya no tienen sentido.
- "Carpeta (solo archivos sueltos)" = los archivos directos de esa carpeta, sin sus subcarpetas.
- Si avisa de una tercera copia, volver a ejecutar `--borrar` (con `-m 1` si no aparece).
- En carpetas de código o ejercicios (Coursera `ex*/lib`, datasets de prácticas) los duplicados son a propósito:
  no borrarlos aunque no se pierdan datos, porque los ejercicios dejarían de funcionar.
- La huella rápida lee principio, mitad y final de cada archivo. Para la comprobación final antes de borrar un disco
  entero, indexar con `--completo` (tarda más).
- `Thumbs.db` y `desktop.ini` se ignoran siempre (los regenera Windows).
- `analiza_carpetas.py` e `inventory_scanner.py` quedan como herramientas antiguas; ya no las uso para comparar.

## Mapa de discos

| Disco | Montado como | Tamaño | Libre (24-sep) | Papel |
|---|---|---|---|---|
| Samsung SSD 980 PRO 1TB | `/home` | 273 GB | 35 GB | **Maestro** |
| Samsung SSD 980 PRO 1TB | `01DCEF891F270080` (Windows C:) | 359 GB | 18 GB | Sin indexar |
| ST1000DM003 1TB (HDD interno) | `Windows` | 920 GB | 455 GB | Copia antigua de Windows (`Users/Gabriel`) |
| WDC WD10EZEX 1TB | sin montar | 1 TB | ? | Sin indexar |
| Seagate 500GB (portátil) | `Seagate Expansion Drive` | 466 GB | 121 GB | Copia antigua (`GABRIEL/`) |
| Seagate Expansion Desk 2TB | `Seagate Expansion Drive1` | 1,9 TB | 1,1 TB | **Archivo** |

## Estado por tema

### Música ✅

- Las 4 copias (SSD, HDD Windows, Seagate 500, Seagate 2TB) tienen **el mismo contenido**: no falta nada en ninguna.
- El maestro está limpio de duplicados de carpetas: 22.96 GB → 21.30 GB (411 archivos borrados). Quedan 244
  duplicados sueltos, sobre todo canciones repetidas entre selecciones tipo `Nochevieja`, `Música Sara` y
  `Recopilatorios anuales` (son listas, las dejo).

### Formación (Documents/Formación) ✅ casi

- Rescatado del HDD Windows todo lo que no era vídeo → `~/Documents/Formación/_rescatado/Windows` (914 archivos, 397 MB).
- `Vision Artificial` copiada al Seagate 2TB. Los **vídeos del máster MOVA** (144 vídeos, ~38 GB, 171 horas) están a
  propósito **solo en el HDD Windows y en el Seagate 2TB**, no en el SSD. Ya van ligeros (720p H.264, ~0.6 Mbps):
  pasarlos a H.265 ahorraría poco para un día de CPU.
- Limpiados 1530 duplicados en el maestro.

### Imágenes (Pictures) ✅ casi

- Rescatado al maestro todo lo que faltaba:
  - HDD Windows → `~/Pictures/_rescatado/Windows` (2355 archivos, 2.69 GB)
  - Seagate 2TB `iMAGES` → `~/Pictures/_rescatado/Seagate Expansion Drive1` (22 archivos, 1.64 GB, incluye `Vídeos Salsa`)
- El maestro (168 GB) tiene ya **todo** lo que hay en HDD Windows, Seagate 2TB `iMAGES` y Seagate 500 `GABRIEL/Imágenes`.
- Limpiados 2047 duplicados. Quedan 361 duplicados sueltos (~880 MB).

### Documentos (resto)

Estoy copiando todos los documentos a oracle3060/Documents/:
- Seagate Expansion 1
  - GABRIEL-PC abr2019/Documents
  - Documents
  - My Documents 2020nov

He empezado a limpiar los documentos repetidos

## Estado por disco

### Seagate Expansion 1 (2TB)

- GABRIEL-PC tiene backups de 2014 y 2015 en formato zip
- GABRIEL-PC abr2019 tiene
  - Los archivos del máster
  - 6GB de imágenes varias viejas y seguramente sin limpiar
  - Vídeos del máster (ahora también copiados en `Vision Artificial/`)

## Tareas

### Revisar a mano

- [ ] **Mirar visualmente estas fotos/vídeos.** Tienen el mismo nombre y tamaño en las dos carpetas pero el
      contenido no es idéntico, así que `duplicados.py` se negó a borrarlas. Puede que una de las dos copias esté
      corrupta. Decidir cuál se queda y borrar la otra a mano:
  - `~/Pictures/2017/Pamplona - Donostia - Ordesa/Ordesa Monte Perdido/` frente a `~/Pictures/2017/Parque Nacional Ordesa/`:
    `20170712_131309.jpg`, `20170712_132245.jpg`, `20170712_132258.jpg`, `20170712_144011.jpg`,
    `20170712_155145.jpg`, `20170712_155625.mp4`, `20170713_130218.mp4`, `20170713_132746.jpg`
  - `~/Pictures/2017/Irlanda/` frente a `~/Pictures/2017/Irlanda/Norte de Irlanda/`:
    `20170415_122036.jpg`, `20170415_122045.jpg`, `20170415_122557.jpg`, `20170415_122826.jpg`,
    `20170416_103423.jpg`, `20170416_185630.mp4`
- [ ] Recolocar lo rescatado en su sitio y vaciar las carpetas `_rescatado/` (Formación y Pictures).
- [ ] Revisar los dos `mova_RP2_02.pdf` de `Vision Artificial/Patrones/Patrones Alfredo/Apuntes Alfredo patrones/`
      (casi mismo tamaño, contenido distinto) y quedarme con uno.

### Copias de seguridad

- [ ] Actualizar la copia del Seagate 2TB desde el maestro limpio (Música, Pictures, Formación). Ahora el maestro
      tiene cosas que el Seagate no (lo rescatado + fotos nuevas: ~33 archivos en Pictures).
- [ ] Cuando el Seagate 2TB esté al día y comprobado con `indexa.py --completo` + `compara.py`: borrar las copias
      sobrantes de Música e Imágenes del HDD Windows y del Seagate 500 (este último tiene 266 GB de imágenes con
      ~11.800 duplicados).

### Siguientes temas

- [ ] Resto de Documents: terminar de limpiar los documentos repetidos en /home/oracle3060/Documents y dejarlo como
      la base (indexar cada origen → compara → rescata → duplicados).
- [ ] Videos, Desktop, Downloads.
- [ ] Indexar los discos que faltan: Windows C: del SSD (`01DCEF…`, 96 % lleno) y el WDC 1TB (montarlo antes).
- [ ] Reducir tamaño de multimedia (ver objetivos).

### Ideas para las herramientas

- [ ] `duplicados.py`: modo para duplicados dentro de la misma carpeta (`foto.jpg` / `foto (1).jpg`) y para
      duplicados sueltos entre carpetas que casi no se parecen.
- [ ] `rescata.py`: aceptar varios discos de origen en una sola ejecución.

## Cuaderno de bitácora

### 2026-08-18

Creo inventory_scanner.py para analizar imágenes y vídeos en el futuro y reducir su tamaño. Pero de momento creo que es mejor comenzar por otro lado

### 2026-09-06

- Cambio analiza_carpetas.py para que guarde en el CSV el número total de archivos en cada subcarpeta, no solo los archivos directos. Esto me permitirá ver cuántos archivos hay en total en cada subcarpeta y no solo los que están directamente dentro de ella.
- Guardo los progresos en Google Drive, en el excel de chapuzas.
- Estoy unificando todos los documentos en ST1000DM003 HD 1TB.
- He creado un comando para llamar a analiza_carpetas.py. Simplemente escribe 'analiza':

```bash
oraculo3060@pop-os:~/Pictures$ analiza
Estructura guardada exitosamente en '/home/oraculo3060/Pictures_estructura.json'.
```

### 2026-09-23/24

- Cambio de método: en vez de comparar estructuras de carpetas, comparo por contenido. Creo `indexa.py`,
  `compara.py`, `rescata.py` y `duplicados.py` (ver "Cómo trabajo ahora").
- **Música**: compruebo que las 4 copias son iguales. Limpio duplicados en el maestro (411 archivos, −1.66 GB).
- **Formación**: rescato del HDD Windows lo que no era vídeo (397 MB). Copio `Vision Artificial` al Seagate 2TB,
  así los vídeos del máster quedan en dos discos sin ocupar el SSD. Limpio 1530 duplicados.
- **Imágenes**: rescato 2355 archivos del HDD Windows y 22 del Seagate 2TB. El maestro ya tiene todo lo de los tres
  discos. Limpio 2047 duplicados.
- Espacio libre en `/home`: 21 GB → 35 GB, y eso que he metido ~4.7 GB rescatados.
- Descubro 14 fotos/vídeos con mismo nombre y tamaño pero contenido distinto (ver "Revisar a mano").
