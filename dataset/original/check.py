#!/usr/bin/env python3
"""
원본 데이터셋 점검 도구 모음 (check_pure_pngs.py + check_video_info.py 통합).

[pngs] PURE 데이터의 깨진 PNG(툴박스가 읽다가 죽는 파일)를 찾고, 필요하면 옆의 정상 프레임으로 대체한다.
툴박스와 같은 cv2.imread 로 읽어서 None 이 나오는 파일을 "깨진 파일"로 본다.

    python check.py pngs scan   --root dataset/PURE              # 전체 검사 -> dataset/PURE_bad_pngs.txt
    python check.py pngs repair --root dataset/PURE              # 깨진 파일을 같은 세션의 가까운 정상 프레임으로 대체
    python check.py pngs scan   --root dataset/PURE/30            # fps 폴더가 잘 고쳐졌는지 재검사

- scan 은 root 바로 아래의 fps 폴더(30,25,20,15,10,5)는 건너뜁니다(원본만 검사).
- repair 는 대체하기 전에 깨진 원본을 <root>_bad_backup/ 에 보관합니다.
  fps 폴더의 PNG 는 원본의 하드링크라 repair 하면 fps 폴더에도 같이 반영됩니다.
  (rclone 으로 다시 받은 경우엔 하드링크가 끊기므로 make_fps_datasets.py 로 fps 폴더를 다시 만드세요)

[info] UBFC / PURE / MMPD 원본 영상의 해상도와 fps 를 한 번에 출력한다. (기본: dataset/{DS}/30 에서 각 데이터셋 영상 몇 개)

    python check.py info                    # 세 데이터셋 모두, 데이터셋마다 3개씩
    python check.py info --n 1              # 데이터셋마다 1개씩
    python check.py info --root dataset --base 30

- UBFC : avi 헤더의 fps / 가로 / 세로 / 프레임 수
- PURE : PNG 한 장의 가로 / 세로, 같은 세션의 json 타임스탬프로 계산한 fps (json 을 못 찾으면 표시만 생략)
- MMPD : .mat 의 video 배열 shape(프레임, 세로, 가로, 채널). fps 는 파일에 없어서 툴박스 가정값 30 으로 표시
"""
import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

# ----------------------------------------------------------------- pngs (check_pure_pngs.py)
FPS_DIRS = {"30", "25", "20", "15", "10", "5"}


def _silence_stderr():
    # libpng 경고/에러가 수만 줄 찍히지 않게
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)


def is_bad(path):
    import cv2
    try:
        return path if cv2.imread(path) is None else None
    except Exception:
        return path


def list_pngs(root):
    out = []
    for f in glob.glob(os.path.join(root, "**", "*.png"), recursive=True):
        first = os.path.relpath(f, root).split(os.sep)[0]
        if first in FPS_DIRS:
            continue
        out.append(f)
    return sorted(out)


def session_of(root, path):
    parts = os.path.relpath(path, root).split(os.sep)
    return parts[0] if len(parts) > 1 else "."


def pngs_scan(root, workers):
    files = list_pngs(root)
    print(f"PNG {len(files)}개 검사 중 (workers={workers}) ...", flush=True)
    bad = []
    with Pool(workers, initializer=_silence_stderr) as pool:
        for i, r in enumerate(pool.imap_unordered(is_bad, files, chunksize=64), 1):
            if r:
                bad.append(r)
            if i % 20000 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    bad.sort()
    out = root.rstrip("/") + "_bad_pngs.txt"
    with open(out, "w") as f:
        for b in bad:
            f.write(os.path.relpath(b, root) + "\n")
    per = Counter(session_of(root, b) for b in bad)
    print(f"\n깨진 PNG {len(bad)}개 / 영향받는 세션 {len(per)}개  -> {out}")
    for s, n in sorted(per.items()):
        print(f"  {s}: {n}개")
    return bad


def pngs_repair(root, workers):
    bad = pngs_scan(root, workers)
    if not bad:
        print("고칠 파일이 없습니다.")
        return
    backup = root.rstrip("/") + "_bad_backup"
    badset = set(bad)
    fixed = 0
    for b in bad:
        d = os.path.dirname(b)
        names = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
        paths = [os.path.join(d, n) for n in names]
        i = paths.index(b)
        donor = None
        for j in range(i - 1, -1, -1):          # 먼저 앞쪽에서 가까운 정상 프레임
            if paths[j] not in badset:
                donor = paths[j]
                break
        if donor is None:
            for j in range(i + 1, len(paths)):  # 없으면 뒤쪽
                if paths[j] not in badset:
                    donor = paths[j]
                    break
        if donor is None:
            print("대체할 정상 프레임이 없음:", b)
            continue
        bk = os.path.join(backup, os.path.relpath(b, root))
        os.makedirs(os.path.dirname(bk), exist_ok=True)
        if not os.path.exists(bk):
            shutil.copyfile(b, bk)
        shutil.copyfile(donor, b)               # 같은 inode 에 덮어써서 하드링크된 fps 폴더에도 반영됨
        fixed += 1
        print(f"  대체: {os.path.relpath(b, root)}  <-  {os.path.basename(donor)}")
    print(f"\n{fixed}개 대체 완료. 원본 백업: {backup}")
    print("다시 검사해서 0개인지 확인하세요: python check.py pngs scan --root", root)


def cmd_pngs(a):
    if not os.path.isdir(a.root):
        sys.exit(f"폴더가 없습니다: {a.root}")
    (pngs_scan if a.mode == "scan" else pngs_repair)(a.root, a.workers)


# ----------------------------------------------------------------- info (check_video_info.py)
def info_ubfc(base, n):
    import cv2
    files = sorted(glob.glob(os.path.join(base, "**", "*.avi"), recursive=True))
    print(f"[UBFC] avi {len(files)}개 중 {min(n, len(files))}개")
    for f in files[:n]:
        c = cv2.VideoCapture(f)
        w, h, fr, fps = int(c.get(3)), int(c.get(4)), int(c.get(7)), c.get(5)
        print(f"  {os.path.relpath(f, base)}: {w}x{h}  fps={fps:.2f}  프레임={fr}  길이={fr / fps:.1f}s" if fps else f"  {f}: {w}x{h} (fps 없음)")


def info_pure(base, n, json_root):
    import cv2
    sessions = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and d[:2].isdigit())
    print(f"[PURE] 세션 {len(sessions)}개 중 {min(n, len(sessions))}개")
    for s in sessions[:n]:
        pngs = sorted(glob.glob(os.path.join(base, s, "**", "*.png"), recursive=True))
        if not pngs:
            print(f"  {s}: png 없음")
            continue
        im = cv2.imread(pngs[0])
        h, w = im.shape[:2]
        fps = "json 없음"
        for jp in (os.path.join(json_root, s + ".json"), os.path.join(base, s + ".json"), os.path.join(base, s, s + ".json")):
            if os.path.exists(jp):
                try:
                    d = json.load(open(jp))
                    t = np.array([x["Timestamp"] for x in d["/Image"]], dtype=np.float64) / 1e9
                    fps = f"{1 / np.median(np.diff(t)):.2f}"
                except Exception as e:
                    fps = f"json 읽기 실패({type(e).__name__})"
                break
        print(f"  {s}: {w}x{h}  fps={fps}  프레임={len(pngs)}")


def info_mmpd(base, n):
    import scipy.io as sio
    files = sorted(glob.glob(os.path.join(base, "**", "*.mat"), recursive=True))
    print(f"[MMPD] mat {len(files)}개 중 {min(n, len(files))}개 (파일이 커서 느릴 수 있음)")
    for f in files[:n]:
        try:
            v = sio.loadmat(f)["video"]
            t, h, w = v.shape[:3]
            print(f"  {os.path.relpath(f, base)}: {w}x{h}  fps=30(툴박스 가정, 파일에 없음)  프레임={t}  채널={v.shape[3:]}  dtype={v.dtype}")
        except Exception as e:
            print(f"  {f}: 읽기 실패 {type(e).__name__}: {e}")


def cmd_info(a):
    for name, fn in (("UBFC", lambda b: info_ubfc(b, a.n)),
                     ("PURE", lambda b: info_pure(b, a.n, os.path.join(a.root, "PURE", "json"))),
                     ("MMPD", lambda b: info_mmpd(b, a.n))):
        b = os.path.join(a.root, name, a.base)
        if not os.path.isdir(b):
            print(f"[{name}] 폴더 없음: {b}")
            continue
        try:
            fn(b)
        except Exception as e:
            print(f"[{name}] 실패: {type(e).__name__}: {e}")
        print()


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pngs = sub.add_parser("pngs", help="PURE 깨진 PNG 검사/복구 (옛 check_pure_pngs.py)")
    p_pngs.add_argument("mode", choices=["scan", "repair"])
    p_pngs.add_argument("--root", default="dataset/PURE")
    p_pngs.add_argument("--workers", type=int, default=8)
    p_pngs.set_defaults(func=cmd_pngs)

    p_info = sub.add_parser("info", help="UBFC/PURE/MMPD 원본 해상도·fps 출력 (옛 check_video_info.py)")
    p_info.add_argument("--root", default="dataset", help="dataset 폴더")
    p_info.add_argument("--base", default="30", help="원본 fps 폴더 이름")
    p_info.add_argument("--n", type=int, default=3, help="데이터셋마다 볼 영상 수")
    p_info.set_defaults(func=cmd_info)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
