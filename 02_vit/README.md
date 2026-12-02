# 02. Vision Transformer (ViT) 직접 구현

## 환경 / 권장 설정
GPU 환경 전체 내용은 루트 [README.md](../README.md)를 참고하세요.

- 권장 모델 크기: d_model 192, depth 6–12, heads 3–6 (ViT-Tiny 급)
- 권장 patch size: 4 (CIFAR-10/100, 32×32) 또는 16 (96–128px 이미지)
- 권장 batch size: 128–256 (bf16 autocast)
- 데이터: CIFAR-10/CIFAR-100 또는 작은 Tiny-ImageNet 서브셋으로 시작 권장

## 목표
<!-- patch embedding, class token/positional embedding, multi-head self-attention, transformer encoder block 등 구현하며 배우고 싶은 것을 적어주세요. -->

## 실행 방법
<!-- 예: python train.py --config configs/vit_tiny.yaml -->

## 결과
<!-- 학습/검증 accuracy, loss curve 등을 기록하고 그래프 경로를 링크하세요. -->

## 배운 점
<!-- 구현하면서 막혔던 부분, 깨달은 점, 01_gpt와 비교해서 새로 배운 점을 적어주세요. -->
