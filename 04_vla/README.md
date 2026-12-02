# 04. VLA (Vision-Language-Action) 직접 구현

## 환경 / 권장 설정
GPU 환경 전체 내용은 루트 [README.md](../README.md)를 참고하세요.

- 구성: `03_vlm` 수준의 backbone + action head(MLP 등)
- 권장 batch size: 8–16 trajectory (시퀀스 길이에 따라 축소), gradient accumulation 권장
- 권장 precision: bf16/fp16 autocast 필수
- 데이터: 소규모 시뮬레이션 로봇 데이터셋(예: LIBERO 서브셋 또는 합성 trajectory)으로 시작 권장

## 목표
<!-- action head 설계, continuous/discrete action 표현, 입력 토큰(이미지+언어+상태) 결합 방식, action loss 설계 등 구현하며 배우고 싶은 것을 적어주세요. -->

## 실행 방법
<!-- 예: python train.py --config configs/vla_small.yaml -->

## 결과
<!-- 학습 loss, 평가(성공률 등) 수치, 영상/그래프 경로를 기록하세요. -->

## 배운 점
<!-- 구현하면서 막혔던 부분, 깨달은 점을 적어주세요. -->
