#!/usr/bin/env python3
"""
MMPD 데이터 중 0.8로 사전학습 (PhysNet, TS-CAN, PhysFormer, PhysMamba, RhythmFormer)

사용 설정 파일 config/mmpd/pretrain/MMPD_MMPD_<MODEL>_BASIC.yaml 5개
여기서는 이 5개를 순서대로 main.py 로 돌리고 로그/완료 여부만 관리한다.

예:
    uv run python run_mmpd_pretrain.py                      # 5개 모델 전부 순서대로 학습
    uv run python run_mmpd_pretrain.py --dry-run            # 계획만 출력
사전학습(TRAIN)은 GPU 가 반드시 있어야 해서, 실행 전에 CUDA 사용 가능 여부를 먼저 확인한다.

"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def check_cuda():
    try:
        import torch
    except ImportError:
        print("[오류] torch 가 설치되어 있지 않습니다. GPU 서버의 학습 환경에서 실행하세요.", file=sys.stderr)
        sys.exit(1)
    if not torch.cuda.is_available():
        print("[오류] CUDA 사용 가능한 GPU 가 없습니다. MMPD 사전학습은 GPU 가 필요합니다.", file=sys.stderr)
        print("       (테스트만 하려면 config/mmpd/test/*_CPU_TEST.yaml 을 main.py 로 직접 실행하세요)", file=sys.stderr)
        sys.exit(1)
    print(f"GPU 확인됨: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")

# key: --models 에 쓸 짧은 이름 -> config 파일
CONFIGS = {
    "PhysNet": "config/mmpd/pretrain/MMPD_MMPD_PHYSNET_BASIC.yaml",
    "TSCAN": "config/mmpd/pretrain/MMPD_MMPD_TSCAN_BASIC.yaml",
    "PhysFormer": "config/mmpd/pretrain/MMPD_MMPD_PHYSFORMER_BASIC.yaml",
    "PhysMamba": "config/mmpd/pretrain/MMPD_MMPD_PHYSMAMBA_BASIC.yaml",
    "RhythmFormer": "config/mmpd/pretrain/MMPD_MMPD_RHYTHMFORMER_BASIC.yaml",
}
MODEL_ORDER = ["PhysNet", "TSCAN", "PhysFormer", "PhysMamba", "RhythmFormer"]

RESULTS_DIR = os.path.join(ROOT, "results", "mmpd_pretrain")
DONE_DIR = os.path.join(RESULTS_DIR, "done")
LOG_DIR = os.path.join(ROOT, "logs", "mmpd_pretrain")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="실행하지 않고 계획만 출력")
    return p.parse_args()


def is_done(model):
    p = os.path.join(DONE_DIR, model + ".json")
    if not os.path.exists(p):
        return False
    return json.load(open(p)).get("status") == "ok"


def record(model, status, log_path, elapsed):
    os.makedirs(DONE_DIR, exist_ok=True)
    row = {"model": model, "status": status, "log": os.path.relpath(log_path, ROOT),
           "elapsed_sec": round(elapsed, 1), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(row, open(os.path.join(DONE_DIR, model + ".json"), "w"), ensure_ascii=False, indent=2)


def fail_reason(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in reversed(lines):
        if "error" in l.lower() or "traceback" in l.lower():
            return l[:200]
    return lines[-1][:200] if lines else "로그 없음"


def run_one(model, cfg_rel):
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{model}.log")
    print(f"== {model} 학습 시작 (설정: {cfg_rel}) ==", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.run([sys.executable, "main.py", "--config_file", cfg_rel], cwd=ROOT,
                            stdout=lf, stderr=subprocess.STDOUT).returncode
    elapsed = time.time() - t0
    text = open(log_path, errors="replace").read()
    ok = rc == 0 and "Traceback" not in text
    status = "ok" if ok else f"fail: {fail_reason(text)}"
    record(model, status, log_path, elapsed)
    mins = elapsed / 60
    print(f"  -> {status} ({mins:.1f}분, rc={rc}), 로그: {os.path.relpath(log_path, ROOT)}", flush=True)
    return ok


def main():
    args = parse_args()
    check_cuda()
    todo = MODEL_ORDER
    print("학습 순서:", ", ".join(todo))
    for model in todo:
        cfg_rel = CONFIGS[model]
        if is_done(model):
            print(f"== {model}: 이미 완료됨, 건너뜀 ==")
            continue
        if args.dry_run:
            print(f"== {model}: (dry-run) {cfg_rel} ==")
            continue
        if not os.path.exists(os.path.join(ROOT, cfg_rel)):
            print(f"[경고] 설정 파일 없음: {cfg_rel} -> {model} 건너뜀")
            continue
        run_one(model, cfg_rel)
    print("\n완료. 결과 요약:")
    for model in todo:
        p = os.path.join(DONE_DIR, model + ".json")
        if os.path.exists(p):
            row = json.load(open(p))
            print(f"  {model}: {row['status']} ({row['elapsed_sec']/60:.1f}분)")
        else:
            print(f"  {model}: 실행 안 됨")


if __name__ == "__main__":
    main()
