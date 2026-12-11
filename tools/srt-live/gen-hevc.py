# Test frames for www/decode.html: one Main 8-bit 4:2:0 IDR per size (libx265,
# Annex B, parameter sets in band) and the Mac's decoded luma CRC-32 of each.
# keyint > 1 on purpose: with keyint=1 x265 signals the RExt "Main Intra"
# profile (general_profile_idc 4), which an hvc1.1.6 (Main) decoder may refuse.
import json, os, subprocess, zlib

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "www", "hevc")
SIZES = [(1920, 1080), (1080, 1920), (1920, 1920), (2048, 1024), (2048, 2048), (2560, 1440),
         (3840, 2160), (4096, 2160), (4096, 4096), (4608, 4480), (2304, 2240)]
os.makedirs(OUT, exist_ok=True)
manifest = []
for w, h in SIZES:
    name = f"f{w}x{h}.hevc"
    path = os.path.join(OUT, name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={w}x{h}:rate=30,noise=alls=40:allf=t", "-frames:v", "1",
                    "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params",
                    "profile=main:keyint=30:log-level=error:repeat-headers=1", "-f", "hevc", path],
                   check=True)
    y = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                       capture_output=True, check=True).stdout
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                                  capture_output=True, check=True).stdout)["streams"][0]
    y = y[: w * h]  # the Y plane as coded: "gray" would rescale limited range
    manifest.append(dict(file=name, w=w, h=h, level=s.get("level"), profile=s.get("profile"),
                         bytes=os.path.getsize(path), lumaCrc=zlib.crc32(y), lumaLen=len(y), lumaSum=sum(y)))
    print(name, s.get("profile"), s.get("level"))
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)

# www/exact.html's pair: the same 1080p frame coded in limited and in full
# range, with ffmpeg's Y plane of each (.y) for the byte-by-byte comparison.
for rng in ("limited", "full"):
    path = os.path.join(OUT, f"r1920x1080-{rng}.hevc")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=1920x1080,noise=alls=40:allf=t", "-frames:v", "1",
                    "-pix_fmt", "yuv420p", "-color_range", "pc" if rng == "full" else "tv",
                    "-c:v", "libx265", "-x265-params",
                    f"profile=main:keyint=30:log-level=error:repeat-headers=1:range={rng}",
                    "-f", "hevc", path], check=True)
    y = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                       capture_output=True, check=True).stdout[: 1920 * 1080]
    open(path.replace(".hevc", ".y"), "wb").write(y)

# www/chroma.html: planar references (Y, Cb, Cr) of the full-range 4:2:0
# frame, and a 4:4:4 (RExt, main444-8) frame with its planes.
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(OUT, "r1920x1080-full.hevc"), "-f", "rawvideo",
                      "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
open(os.path.join(OUT, "r1920x1080-full.yuv"), "wb").write(raw)
path = os.path.join(OUT, "r1920x1080-444.hevc")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080,noise=alls=40:allf=t",
                "-frames:v", "1", "-pix_fmt", "yuv444p", "-color_range", "pc", "-c:v", "libx265", "-x265-params",
                "profile=main444-8:keyint=30:log-level=error:repeat-headers=1:range=full", "-f", "hevc", path], check=True)
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"],
                     capture_output=True, check=True).stdout
open(path.replace(".hevc", ".yuv"), "wb").write(raw)
