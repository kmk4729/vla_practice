# 01. GPT (Transformer Decoder-only) 직접 구현

## 환경 / 권장 설정
GPU 환경 전체 내용은 루트 [README.md](../README.md)를 참고하세요.

- 권장 모델 크기: d_model 256–384, n_layer 6, n_head 6, d_ff = 4×d_model
- 권장 context length(block_size): 128–256
- 권장 batch size: 64 (context 256 기준, bf16 autocast 사용 시 8GB VRAM에서 여유 있음)
- 데이터: 작은 char-level 또는 BPE 데이터셋(예: tinyshakespeare)으로 시작 권장

## 목표
<!-- 이 단계에서 구현하며 배우고 싶은 것(예: scaled dot-product attention, causal mask, multi-head attention, LayerNorm 위치, positional encoding 등)을 적어주세요. -->

## 실행 방법
<!-- 예: python train.py --config configs/base.yaml -->

## 결과
<!-- 학습 후 loss curve, 샘플 생성 결과, 수치를 기록하고 그래프 경로를 링크하세요. -->

## 배운 점
<!-- 구현하면서 막혔던 부분, 깨달은 점, 추가로 공부하고 싶은 내용을 적어주세요. -->
