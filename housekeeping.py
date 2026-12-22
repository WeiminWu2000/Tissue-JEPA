import io, zipfile, subprocess, pathlib

url = "https://drive.usercontent.google.com/download?id=1aPK1nItsOEPxTihUAKMig-vLY-DMMIce&export=download&confirm=t"


class Remote(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.size = 6847993475

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.size][whence] + n
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if not n:
            return b""
        b = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-filesize",
                "50000000",
                "-r",
                f"{self.pos}-{self.pos + n - 1}",
                url,
            ]
        )
        assert len(b) == n, (len(b), n)
        self.pos += len(b)
        return b


z = zipfile.ZipFile(Remote())
names = [
    n
    for n in z.namelist()
    if n.endswith("/housekeeping_genes.csv") and "__MACOSX" not in n
]
print(names)
pathlib.Path("raw/housekeeping_genes.csv").write_bytes(z.read(names[0]))
