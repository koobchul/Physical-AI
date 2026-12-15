# CoRL 후속 연구안 · 교정 라벨의 통계적 신뢰성

[연구 개요](README.md) · [IROS 실험 계획](IROS.md)

가제 *Learning Which Corrections to Trust: Statistical Risk Control for Robot Imitation Learning*

> 시뮬레이터에서 일부 후보만 실행할 수 있다면, 허용 오류율을 만족하면서 얼마나 많은 교정 라벨을 채택할 수 있을까?

IROS 실험에서 축적한 후보를 활용하되, 서로 다른 생성 방법에서 나온 라벨에도 적용할 수 있는 선택 규칙을 연구한다. CoRL 2027은 후속 목표다. 독립된 기여와 해당 연도의 투고 규정을 확인한 후 제출 여부를 결정한다.

## 1. 지금부터 남길 기록

한 행은 한 개의 교정 후보다. 후보를 선택하기 전에 식별자를 부여하고 거절된 후보도 보존한다. 다수의 원본 시연을 조합하면 하위 작업별 원본 ID를 연결한다.

| 구분 | 기록 항목 |
|---|---|
| 출처 | source_demo_id, episode_id, timestep, candidate_id, generator, seed |
| 작업 상황 | phase_id, contact_flag, perturbation_size, state, target_state |
| 모델 출력 | action, predicted_next_state, ccil_score, model_version |
| 선택 과정 | accepted, rejection_reason, verified, verification_probability |
| 실제 검증 | next_state, corrective_error, valid, simulator_calls |
| 정책 평가 | policy_id, training_seed, evaluation_scene_id, recovered, task_success |

실행하지 않은 후보의 실제 오차와 유효성은 결측으로 둔다. 채택 후보만 검증하면 거절 후보의 품질을 추정하기 어렵다. 단계와 점수 구간에 걸쳐 무작위 검증 표본을 확보하고 추출 확률을 기록한다. 정책 평가는 별도 실행 기록으로 관리하고 학습 데이터 버전으로 연결한다.

## 2. 통계적 문제

실행 후 목표 오차를 $e_i$, 허용 오차를 $\delta$, 오류 지표를 $Y_i=\mathbb 1[e_i>\delta]$로 둔다. $b_i$는 작을수록 신뢰도가 높은 점수이며 $Z_i$는 작업 단계다.

$$
R_k(t)=P(Y_i=1\mid b_i\le t,Z_i=k),\qquad
C_k(t)=P(b_i\le t\mid Z_i=k).
$$

단계별 검증 표본 수 $n_k$, 총 검증 예산 $B$, 사전 지정한 단계 가중치 $w_k$를 사용한다.

$$
\max_{\tau_1,\ldots,\tau_K}\sum_k w_k C_k(\tau_k)
\quad\text{subject to}\quad
R_k(\tau_k)\le\alpha_k\ \text{for each }k,\qquad
\sum_k n_k\le B.
$$

첫 실험에서는 단계별 예산을 고정하고 임계값만 선택한다. 채택 표본이 없는 단계의 조건부 위험은 정의되지 않으므로 채택 보류로 표시한다.

## 3. 검증 순서

1. **단계 차이 진단** — 같은 점수대에서 접근·파지·운반의 실제 오류율을 비교한다. 로지스틱 회귀에 점수, 단계 및 상호작용을 넣는다. GEE를 쓸 때는 독립 군집 수와 원본 시연 공유를 확인한다.
2. **점수 후보 비교** — 기본 CCIL 점수, 동역학 앙상블의 예측 분산, 조건부 상위 오차 분위수를 비교한다. 예측 분산과 실제 오차의 관계는 별도로 측정한다.
3. **보정과 검정** — 학습, 임계값 탐색, 독립 검증, 최종 평가의 역할을 구분한다. 고정된 규칙과 독립 이항 표본이라면 단측 Clopper–Pearson 상한을 검토한다. 여러 단계와 임계값을 탐색하면 다중검정 또는 독립 검증 절차를 설계한다.
4. **일반화 평가** — 같은 후보 풀과 호출 예산에서 기본 필터, 공통 임계값, 단계별 임계값, 전체 실행 검증을 비교한다. 전체 실행 검증은 비용을 별도 산출하는 참조 조건이다.
5. **정책 효과 확인** — 동일 채택률에서의 오류율과 동일 목표 위험에서의 채택률을 보고한다. 라벨 품질, 무교란 성공률, 교란 후 복구율이 함께 개선되는지 다른 과제와 생성기에서 확인한다.

일반적인 conformal prediction의 주변 포함률과 채택된 후보의 조건부 오류율은 다른 대상이다. 단조 손실, 교환가능성, 군집 의존성, 검증 표본 추출 방식이 적용할 정리의 조건에 맞는지 확인한 뒤 보장 범위를 명시한다.

## 4. 우선 읽을 문헌

| 자료 | 적용할 부분 |
|---|---|
| [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) | 위험과 채택률의 관계 |
| [Learn then Test](https://arxiv.org/abs/2110.01052) | 여러 후보 규칙의 위험 검정 |
| [Conformal Risk Control](https://arxiv.org/abs/2208.02814) | 단조 손실의 기대 위험 제어와 적용 조건 |
| [Deep Ensembles](https://arxiv.org/abs/1612.01474) | 동역학 모델 간 불일치 측정 |
| [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222) | 조건부 오차 분포의 상위 분위수 |
| [Liang & Zeger, 1986](https://doi.org/10.1093/biomet/73.1.13) | 반복 측정 자료의 회귀 분석 |
| [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) | 적은 학습 반복에서 정책 성능의 불확실성 보고 |
