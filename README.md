# VLA From Scratch — Transformer → ViT → VLM → VLA 직접 구현 학습 저장소

Transformer(GPT) → ViT → VLM → VLA 순서로, 핵심 구현부를 직접 채워가며 공부하기 위한 저장소입니다.
학습 모드 규칙(핵심 구현은 TODO만 남기기, "힌트"/"정답"/"리뷰" 명령 등)은 [CLAUDE.md](./CLAUDE.md)에 정리되어 있습니다.

## GPU / 환경

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| VRAM | 8GB (8188MiB) |
| Driver | 560.94 |
| CUDA (Driver) | 12.6 |
| Python | 3.11.5 (anaconda `base`) |
| torch | 2.5.1+cu121 |
| CUDA (torch 빌드) | 12.1 |
| `torch.cuda.is_available()` | `True` |

> 확인 명령: `nvidia-smi`, `python --version`, `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` (2026-12-02 기준)
>
> VRAM이 8GB로 제한적인 노트북 GPU이므로, 모든 단계에서 **mixed precision(bf16/fp16 autocast)** 사용과 **작은 모델 크기**를 기본값으로 둡니다. 배치를 더 키우고 싶으면 모델/이미지 크기를 줄이기보다 **gradient accumulation**으로 effective batch size를 늘리는 쪽을 권장합니다.
>
> 만약 이 환경에 GPU가 없었다면: CPU만으로는 02_vit부터 사실상 학습이 거의 불가능한 속도가 나오므로, 01_gpt는 아주 작은 설정(d_model 64, n_layer 2~4, 짧은 context)으로 "shape와 로직이 맞는지" 확인하는 용도로만 돌리고, 이후 단계는 Colab 등 무료 GPU 환경을 함께 쓰는 것을 권장합니다.

## 학습 순서

1. `01_gpt` — Transformer 디코더(GPT류) 직접 구현
2. `02_vit` — Vision Transformer 직접 구현
3. `03_vlm` — ViT 인코더 + GPT 디코더를 projector로 연결한 작은 VLM
4. `04_vla` — VLM에 action head를 붙인 Vision-Language-Action 모델
5. `05_vla_finetune` — 04에서 만든(또는 공개) VLA를 새로운 task/로봇 데이터로 파인튜닝 (LoRA 등)

`common/`에는 단계 간 재사용하는 유틸(데이터 로딩, 학습 루프, 로깅, 체크포인트, 시각화 등)을 둡니다.

## 단계별 권장 모델 크기 / 배치 크기 (8GB VRAM 기준)

| 단계 | 모델 크기(대략) | 주요 하이퍼파라미터 | 배치 크기 | 비고 |
|---|---|---|---|---|
| 01_gpt | ~10–25M params | d_model 256–384, n_layer 6, n_head 6, context 128–256 | 64 (context 256) | char/byte-level LM, bf16 autocast |
| 02_vit | ~5–10M params | d_model 192, depth 6–12, heads 3–6, patch 4(CIFAR) / 16 | 128–256 | CIFAR-10/100 또는 Tiny-ImageNet 서브셋 |
| 03_vlm | ViT(02) + GPT(01) + projector | 이미지 해상도 96–128px | 16–32 (grad accum으로 effective 64+) | 작은 캡셔닝 데이터셋(Flickr8k 등) |
| 04_vla | 03과 유사 backbone + action head(MLP) | 시퀀스 길이에 따라 조정 | 8–16 trajectory | bf16 필수, grad accum 권장 |
| 05_vla_finetune | 04 체크포인트 또는 공개 소형 VLA | LoRA rank 8–16, backbone 대부분 freeze | 4–8 (grad accum으로 effective 16+) | 전체 파인튜닝은 VRAM 부족 가능성 높음 |

이 표의 수치는 시작점입니다. 실제로 돌려보면서 OOM이 나거나 여유가 있으면, 조정한 값과 그 이유를 각 단계 README의 "결과"/"배운 점" 섹션에 기록하세요.

## 폴더 구조

```
.
├── 01_gpt/              # Transformer 디코더(GPT) 직접 구현
├── 02_vit/              # Vision Transformer 직접 구현
├── 03_vlm/              # ViT + GPT + projector = 작은 VLM
├── 04_vla/              # VLM + action head = VLA
├── 05_vla_finetune/     # VLA 파인튜닝
├── common/              # 단계 간 공유 유틸리티
├── CLAUDE.md            # 학습 모드 규칙
├── requirements.txt
├── pytest.ini
└── .gitignore
```

## 시작하는 법

### 1. 가상환경 생성 (venv)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Git Bash에서 activate하려면: `source .venv/Scripts/activate`

설치 확인:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.5.1+cu121 True 가 나오면 정상
```

`.venv/`는 `.gitignore`에 포함되어 커밋되지 않습니다. 가상환경은 새 터미널을 열 때마다 다시 activate해야 합니다.

### 2. 테스트 실행

```bash
pytest   # 01_gpt에 테스트가 있으면 결과가 뜨고, 아직 구현 전인 TODO는 실패하는 게 정상입니다
```

각 단계 폴더의 README.md에서 목표 → 실행 방법 → 결과 → 배운 점 순으로 채워나가세요.
