import os
import sys
import csv
import yaml
import hashlib
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

try:
    import blake3
    HAS_BLAKE3 = True
except ImportError:
    HAS_BLAKE3 = False
    import hashlib


@dataclass
class StorageConfig:
    name: str
    path: str


@dataclass
class FileTypeConfig:
    categories: Dict[str, List[str]]


@dataclass
class AppConfig:
    storages: List[StorageConfig]
    file_types: FileTypeConfig
    hash_algorithm: str
    chunk_size: int
    duplicate_separator: str
    output_csv: str
    skip_hidden: bool
    follow_symlinks: bool


@dataclass
class FileInfo:
    storage_name: str
    full_path: str
    relative_path: str
    filename: str
    size: int
    filetype_category: str
    extension: str


@dataclass
class FileGroup:
    hash: str
    size: int
    filetype_category: str
    filename: str
    extensions: Set[str]
    paths: Dict[str, List[str]] = field(default_factory=dict)


def load_config(config_path: str) -> AppConfig:
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    storages = [StorageConfig(s['name'], s['path']) for s in data['storages']]
    file_types = FileTypeConfig(data['file_types'])

    return AppConfig(
        storages=storages,
        file_types=file_types,
        hash_algorithm=data.get('hash_algorithm', 'blake3'),
        chunk_size=data.get('chunk_size', 1048576),
        duplicate_separator=data.get('duplicate_separator', ' | '),
        output_csv=data.get('output_csv', 'inventory.csv'),
        skip_hidden=data.get('skip_hidden', True),
        follow_symlinks=data.get('follow_symlinks', False)
    )


def build_extension_map(file_types: FileTypeConfig) -> Dict[str, str]:
    ext_map = {}
    for category, extensions in file_types.categories.items():
        for ext in extensions:
            ext_map[ext.lower()] = category
    return ext_map


def classify_file(filename: str, ext_map: Dict[str, str]) -> Tuple[str, str]:
    ext = Path(filename).suffix.lower()
    if ext in ext_map:
        return ext_map[ext], ext
    return 'other', ext or ''


def compute_hash(filepath: str, algorithm: str, chunk_size: int) -> str:
    if algorithm == 'blake3' and HAS_BLAKE3:
        hasher = blake3.blake3()
    elif algorithm == 'blake3' and not HAS_BLAKE3:
        hasher = hashlib.sha256()
    else:
        hasher = hashlib.new(algorithm)

    try:
        with open(filepath, 'rb') as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
    except (OSError, IOError) as e:
        raise RuntimeError(f"Failed to read {filepath}: {e}")

    return hasher.hexdigest()


def scan_storage(storage: StorageConfig, ext_map: Dict[str, str], skip_hidden: bool, follow_symlinks: bool) -> List[FileInfo]:
    results = []
    root = Path(storage.path)

    if not root.exists():
        logging.warning(f"Storage path does not exist: {storage.path}")
        return results

    try:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
            if skip_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith('.')]
                filenames = [f for f in filenames if not f.startswith('.')]

            for filename in filenames:
                filetype_category, extension = classify_file(filename, ext_map)
                full_path = os.path.join(dirpath, filename)

                try:
                    stat = os.stat(full_path)
                    size = stat.st_size
                except (OSError, IOError) as e:
                    logging.warning(f"Cannot stat {full_path}: {e}")
                    continue

                relative_path = os.path.relpath(full_path, root)

                results.append(FileInfo(
                    storage_name=storage.name,
                    full_path=full_path,
                    relative_path=relative_path,
                    filename=filename,
                    size=size,
                    filetype_category=filetype_category,
                    extension=extension
                ))
    except (OSError, IOError) as e:
        logging.error(f"Error walking {storage.path}: {e}")

    return results


def group_by_size(files: List[FileInfo]) -> Dict[int, List[FileInfo]]:
    groups = defaultdict(list)
    for f in files:
        groups[f.size].append(f)
    return {k: v for k, v in groups.items() if len(v) > 1}


def compute_hashes_for_group(file_infos: List[FileInfo], algorithm: str, chunk_size: int, max_workers: int = 4) -> Dict[str, List[FileInfo]]:
    hash_groups = defaultdict(list)
    lock = threading.Lock()

    def hash_file(fi: FileInfo) -> Tuple[str, FileInfo]:
        try:
            h = compute_hash(fi.full_path, algorithm, chunk_size)
            return h, fi
        except Exception as e:
            logging.error(f"Hash failed for {fi.full_path}: {e}")
            return "", fi

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(hash_file, fi) for fi in file_infos]
        for future in as_completed(futures):
            h, fi = future.result()
            if h:
                with lock:
                    hash_groups[h].append(fi)

    return hash_groups


def build_file_groups(all_files: List[FileInfo], algorithm: str, chunk_size: int, max_workers: int = 4) -> Dict[str, FileGroup]:
    size_groups = group_by_size(all_files)
    file_groups = {}

    for size, files in size_groups.items():
        hash_groups = compute_hashes_for_group(files, algorithm, chunk_size, max_workers)
        for h, file_infos in hash_groups.items():
            first = file_infos[0]
            paths = defaultdict(list)
            extensions = set()
            filenames = set()

            for fi in file_infos:
                paths[fi.storage_name].append(fi.relative_path)
                extensions.add(fi.extension)
                filenames.add(fi.filename)

            file_groups[h] = FileGroup(
                hash=h,
                size=size,
                filetype_category=first.filetype_category,
                filename=sorted(filenames)[0],
                extensions=extensions,
                paths=dict(paths)
            )

    return file_groups


def write_csv(file_groups: Dict[str, FileGroup], storages: List[StorageConfig], output_path: str, separator: str):
    storage_names = [s.name for s in storages]

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['filename', 'size', 'filetype'] + [f'{name}_path' for name in storage_names] + ['hash']
        writer.writerow(header)

        for group in sorted(file_groups.values(), key=lambda g: g.filename):
            row = [group.filename, group.size, group.filetype_category]
            for name in storage_names:
                paths = group.paths.get(name, [])
                row.append(separator.join(paths) if paths else '')
            row.append(group.hash)
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Multi-storage file inventory scanner')
    parser.add_argument('-c', '--config', default='config.yaml', help='Path to config file')
    parser.add_argument('-o', '--output', help='Output CSV path (overrides config)')
    parser.add_argument('-j', '--jobs', type=int, default=4, help='Number of parallel hash workers')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    config = load_config(args.config)
    if args.output:
        config.output_csv = args.output

    ext_map = build_extension_map(config.file_types)
    logging.info(f"Loaded {len(ext_map)} file extensions across {len(config.file_types.categories)} categories")
    logging.info(f"Scanning {len(config.storages)} storage devices...")

    all_files = []
    for storage in config.storages:
        logging.info(f"Scanning {storage.name} at {storage.path}")
        files = scan_storage(storage, ext_map, config.skip_hidden, config.follow_symlinks)
        all_files.extend(files)
        logging.info(f"  Found {len(files)} relevant files")

    logging.info(f"Total files to process: {len(all_files)}")

    logging.info("Grouping by size and computing hashes...")
    file_groups = build_file_groups(all_files, config.hash_algorithm, config.chunk_size, args.jobs)
    logging.info(f"Found {len(file_groups)} unique file groups")

    logging.info(f"Writing CSV to {config.output_csv}")
    write_csv(file_groups, config.storages, config.output_csv, config.duplicate_separator)
    logging.info("Done!")


if __name__ == '__main__':
    main()
