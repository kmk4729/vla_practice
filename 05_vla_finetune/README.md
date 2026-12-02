# 05. VLA 파인튜닝

## 환경 / 권장 설정
GPU 환경 전체 내용은 루트 [README.md](../README.md)를 참고하세요.

- 기반: `04_vla`에서 만든 체크포인트 또는 공개 소형 VLA
- 권장 방법: LoRA 등 파라미터 효율적 파인튜닝(rank 8–16), backbone 대부분 freeze (8GB VRAM에서 전체 파인튜닝은 어려움)
- 권장 batch size: 4–8, gradient accumulation으로 effective batch 16 이상 권장
- 권장 precision: bf16/fp16 autocast 필수

## 목표
<!-- 새로운 task/로봇 데이터에 맞춘 파인튜닝 설계, LoRA 적용 위치, 데이터 포맷 변환 등 구현하며 배우고 싶은 것을 적어주세요. -->

## 실행 방법
<!-- 예: python finetune.py --config configs/finetune_lora.yaml --ckpt ../04_vla/checkpoints/best.pt -->

## 결과
<!-- 파인튜닝 전/후 성능 비교 수치, 그래프 경로를 기록하세요. -->

## 배운 점
<!-- 구현하면서 막혔던 부분, 깨달은 점을 적어주세요. -->
