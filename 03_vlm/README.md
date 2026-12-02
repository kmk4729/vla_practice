# 03. 작은 VLM (ViT 인코더 + GPT 디코더 + Projector)

## 환경 / 권장 설정
GPU 환경 전체 내용은 루트 [README.md](../README.md)를 참고하세요.

- 구성: `02_vit`의 비전 인코더 + `01_gpt`의 언어 디코더 + 둘을 잇는 projector
- 권장 이미지 해상도: 96–128px (메모리 절약)
- 권장 batch size: 16–32 (image-text pair), gradient accumulation으로 effective batch 64 이상 권장
- 권장 precision: bf16/fp16 autocast 필수
- 데이터: 작은 이미지 캡셔닝 데이터셋(Flickr8k 등 소규모 서브셋)으로 시작 권장

## 목표
<!-- vision projector 설계, 이미지 토큰과 텍스트 토큰 결합(concat 위치 등), loss 마스킹(이미지/프롬프트 토큰은 loss에서 제외) 등 구현하며 배우고 싶은 것을 적어주세요. -->

## 실행 방법
<!-- 예: python train.py --config configs/vlm_small.yaml -->

## 결과
<!-- 학습 loss, 샘플 캡션 생성 결과 등을 기록하고 그래프 경로를 링크하세요. -->

## 배운 점
<!-- 구현하면서 막혔던 부분, 깨달은 점을 적어주세요. -->
