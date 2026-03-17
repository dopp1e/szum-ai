import checks


def main():
    check = checks.checkFolders()
    if not check:
        return


if __name__ == "__main__":
    main()
