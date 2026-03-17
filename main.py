import hashlib
import os
from pathlib import Path

# globals
checksum_path = "./.checksums"
andy_path = "./andy8744"
andy_checksum = "51263d9b1f57ad5b4d7a0279a3327f9f"
gp_path = "./gpiosenka"
gp_checksum = "0c2039499411c503fc15dda1454cfbb2"
mx_path = "./mxiidd"
mx_checksum = "da321cb014030bf6462b4a01d80d14ba"


def directory_checksum(path: str | Path):
    exists = os.path.exists(path) and os.path.isdir(path)
    if exists:
        path_o = Path(path)
        hasher = hashlib.md5()

        for file in sorted(path_o.rglob("*")):
            if file.is_file():
                rel_path = file.relative_to(path_o).as_posix()
                hasher.update(rel_path.encode())

                with open(file, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        hasher.update(chunk)

        return hasher.hexdigest()
    else:
        return ""


def check_current_checksums():
    exists = os.path.exists(checksum_path) and os.path.isfile(checksum_path)
    if not exists:
        return False
    else:
        with open(checksum_path, "rb") as f:
            # from: https://www.geeksforgeeks.org/python/read-a-file-line-by-line-in-python/
            lines = f.readlines()
            length = len(lines)
            if length < 3:
                print(f"Not enough checksums, wanted 3, got {length}")
                return False
            if not lines[0].decode().strip() == andy_checksum.strip():
                print(f"For andy, expected {andy_checksum}, got {lines[0].decode()}")
                return False
            if not lines[1].decode().strip() == gp_checksum.strip():
                print(f"For gp, expected {gp_checksum}, got {lines[1].decode()}")
                return False
            if not lines[2].decode().strip() == mx_checksum.strip():
                print(f"For mx, expected {mx_checksum}, got {lines[2].decode()}")
                return False
            return True


def save_checksums(andy: str, gp: str, mx: str):
    with open(checksum_path, "w") as f:
        _ = f.write(f"{andy}\n{gp}\n{mx}")


def checkFolders():
    cur = check_current_checksums()
    if cur:
        print("current checksums are correct, proceeding")
        return True
    print("Calculating checksums...")
    andy_res = directory_checksum(andy_path)
    if andy_res == "":
        print(f"'{andy_path}' directory not found, aborting...")
        return False
    gp_res = directory_checksum(gp_path)
    if gp_res == "":
        print(f"'{gp_path}' directory not found, aborting...")
        return False
    mx_res = directory_checksum(mx_path)
    if mx_res == "":
        print(f"'{mx_path}' directory not found, aborting...")
        return False
    save_checksums(andy_res, gp_res, mx_res)
    cur = check_current_checksums()
    if not cur:
        print("checksums not matching, aborting...")
    return False


def main():
    check = checkFolders()
    if not check:
        return


if __name__ == "__main__":
    main()
