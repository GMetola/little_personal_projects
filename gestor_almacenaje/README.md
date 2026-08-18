# Multi-Storage File Inventory Scanner

Scans multiple storage devices recursively and creates a CSV inventory showing where each file exists across all storages.

## Features

- **Multi-storage scanning**: Configurable list of storage roots
- **Content-based deduplication**: Uses BLAKE3 hashes to identify identical files regardless of filename or path
- **File type filtering**: Only processes configured file extensions (images, videos, audio, documents, etc.)
- **Parallel hashing**: Multi-threaded hash computation for performance
- **Size-based pre-filtering**: Only hashes files with matching sizes
- **CSV output**: One row per unique file content, with paths for each storage

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to match your setup:

```yaml
storages:
  - name: "storageA"
    path: "/mnt/SSD_A"
  - name: "storageB"
    path: "/mnt/SSD_B"
  - name: "storageC"
    path: "/mnt/SSD_C"

file_types:
  images:
    - ".jpg"
    - ".png"
    # ... add/remove extensions as needed

hash_algorithm: "blake3"
chunk_size: 1048576
duplicate_separator: " | "
output_csv: "inventory.csv"
skip_hidden: true
follow_symlinks: false
```

## Usage

```bash
# Basic usage
python inventory_scanner.py

# Custom config file
python inventory_scanner.py -c my_config.yaml

# Custom output path
python inventory_scanner.py -o my_inventory.csv

# More parallel workers for faster hashing
python inventory_scanner.py -j 8

# Verbose logging
python inventory_scanner.py -v
```

## CSV Output Format

```
filename,size,filetype,storageA_path,storageB_path,storageC_path,hash
IMG_1234.jpg,8456231,images,/mnt/SSD_A/Photos/IMG_1234.jpg,/mnt/SSD_B/Backup/IMG_1234.jpg,,a82f...
video.mp4,1827364512,videos,/mnt/SSD_A/Videos/video.mp4,,/mnt/SSD_C/Old/video.mp4,91bc...
```

- **filetype**: Category from config (images, videos, audio, documents, spreadsheets, presentations)
- **storageX_path**: Full path on that storage, or empty if not present
- **hash**: BLAKE3 (or configured algorithm) content hash
- **Duplicate handling**: If a file appears multiple times on the same storage, all paths are joined with `duplicate_separator` (default ` | `)

## Behavior Notes

- **Read-only**: Never modifies or deletes files
- **Symlinks**: Followed only if `follow_symlinks: true` in config
- **Hidden files**: Skipped by default (`skip_hidden: true`)
- **Unicode**: Fully supported
- **Large files**: Hashed in chunks (configurable `chunk_size`)
- **Modified during scan**: Hash reflects content at time of read

## Extending File Types

Add or remove extensions in `config.yaml` under `file_types`. Each category maps to a filetype column in the CSV.

## Hash Algorithm

Defaults to BLAKE3 (fast, secure). Falls back to SHA-256 if blake3 package not available. Change via `hash_algorithm` in config.