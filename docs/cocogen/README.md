# CoCoGen · 합성 시연에서 복구 행동 학습하기

2026-12-15 연구 설계 기록 · Data-Centric Robot Learning

> 블록을 집기 직전에 그리퍼가 옆으로 빗나갔다. 실패한 시연에서 이 순간을 찾아, 사람이 다시 조작해 주지 않아도 정렬을 회복하는 행동을 학습시킬 수 있을까?

[11월 2일 연구 노트](../worklog/2026-11-02.md)에서 제기한 배치 일반화와 실행 오차 복구 문제를 연결한다. MimicGen으로 물체 배치를 바꿔 성공 시연을 확보하고, 실패한 시도에서 교정이 필요한 상태를 찾는다. CCIL을 참고해 실패 상태에서 탐색한 교정 행동이 실제 파지와 적층까지 이어지는지 확인한다.

| 연구 | 핵심 질문 | 첫 산출물 |
|---|---|---|
| [IROS 2027 연구 계획](IROS.md) | 실패 직전 상태에서 성공 궤적으로 돌아가는 행동을 어떻게 생성할까? | Stack에서 기본 CCIL과 비교한 교정 오차 및 복구율 |
| [CoRL 후속 연구안](CoRL.md) | 제한된 검증 예산으로 어떤 교정 라벨을 신뢰할 수 있을까? | 작업 단계별 오류율과 채택률의 관계 |

## 현재 결정과 검증할 가설

- IROS를 우선한다. 2027년 2월 1일까지 실제 결과를 포함한 영문 원고를 완성하고 이후 지도교수와 검토한다.
- MimicGen 재현은 [mimicgen-reproduction](https://github.com/koobchul/mimicgen-reproduction)에서 진행 중이다. [논문 리뷰](https://github.com/koobchul/Robotics-Paper-Review/tree/main/papers)와 구현 기록을 함께 참고한다.
- 첫 실험은 `Stack_D0`, 상태 기반 BC, 한 스텝 교정 쌍으로 설계했다. 기본 CCIL 결합과 제안 방법의 성능은 아직 검증 전이다.
- 초기 구상인 작업 단계별 통계적 선택은 후속 연구로 옮겼다. IROS에서는 단계 정보를 복귀 목표를 찾고 실패를 분석하는 데 사용한다.
- CoCoGen은 가칭이다. 생성 단위가 한 스텝이면 제목에 *Corrective Data Generation*을 사용하고, 연결된 복구 궤적을 생성할 수 있을 때 *Trajectory Generation*을 검토한다.

## MimicGen과 CCIL을 연결하는 방법

실패 기록에서 교정을 시작할 상태를 찾고, 성공 시연에서 돌아갈 목표를 고른다. 예를 들어 큐브 옆에서 그리퍼를 닫은 시도라면 닫기 직전의 관측을 보존한다. 그때 실행한 행동은 재생 실험의 대조군으로 쓰고, 같은 상태에서 정렬을 개선한 행동을 학습 후보로 남긴다.

| 방법 | 고정하는 값 | 새로 찾는 값 | 목표 |
|---|---|---|---|
| CCIL BackTrack | 시연 행동 $a_t$ | 출발 상태 | 시연의 현재 상태 $s_t$ |
| CCIL Disturbed Action | 교란한 행동 | 출발 상태 | 시연의 다음 상태 $s_{t+1}$ |
| CoCoGen 제안 | 관측된 실패 상태와 복귀 목표 | 교정 행동 | 같은 작업 단계에서 한 스텝으로 도달 가능한 성공 상태 |

실패 전이를 그대로 CCIL에 넣으면 실패한 다음 상태가 복귀 목표가 될 수 있다. CoCoGen의 핵심 가설은 실제로 정렬이 어긋난 출발점을 고정하고 행동을 탐색하면 정책이 겪는 오차를 더 잘 복구할 수 있다는 것이다.

### 원본 코드 읽기 순서

링크는 분석한 커밋에 고정했다. 재현 실험에 사용한 버전과 실행 설정은 별도로 대조한다.

| 순서 | 파일과 함수 | 확인할 내용 |
|---|---|---|
| 1 | [generate_dataset.py · generate_dataset](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/scripts/generate_dataset.py#L309-L372) | 성공과 실패를 분리하는 조건, 실패 저장 상한 |
| 2 | [data_generator.py · generate](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/datagen/data_generator.py#L264-L408) | 원본 시연 선택, 물체 기준 변환, 궤적 연결과 실행 |
| 3 | [waypoint.py · execute](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/datagen/waypoint.py#L376-L415) | 행동 전 상태, 잡음까지 반영한 실제 행동, 행동 후 성공 판정 |
| 4 | [file_utils.py · write_demo_to_hdf5](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/utils/file_utils.py#L224-L295) | 상태·관측·행동과 원본 시연 인덱스의 저장 위치 |
| 5 | [representation.py · transitions](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/representation.py#L88-L103) · [TransitionBatch](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/batch.py#L20-L59) | 에피소드 안에서만 현재 상태·행동·다음 상태 묶기 |
| 6 | [transition.py · TransitionModel](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/transition.py#L25-L115) | 상태 변화량을 예측하는 모델의 입력과 출력 |
| 7 | [generators.py · BackwardEuler](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/generators.py#L39-L52) · [NoisyAction](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/generators.py#L222-L243) | 두 생성 방식이 목표로 삼는 시점의 차이 |
| 8 | [validators.py](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/validators.py#L69-L100) · [certificates.py](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/certificates.py#L393-L472) · [curate.py](https://github.com/personalrobotics/CCIL/blob/12b2fbf8c336ed55a35e942f471d7c96a0f69005/src/ccil/core/curate.py#L69-L97) | 모델 잔차 측정, 오차 상한의 가정, 최종 채택 규칙 |

### Stack_D0에서 한 스텝 추적하기

1. **실패 표본 확인** — 실행 설정의 `keep_failed`, `max_num_failures`, `collect_obs`를 확인한다. `demo.hdf5`와 `demo_failed.hdf5`에서 각각 한 건을 연다. 저장 상한 때문에 전체 실패 횟수와 보존된 궤적 수가 다를 수 있다. 정책 평가 실패율은 별도 지표다.
2. **시간 정렬** — 복원용 `states`, 정책 입력 `obs`, 동역학에 쓸 상태 특징을 구분한다. 37번 행동은 37번 상태에서 실행하고 38번 상태와 비교한다. 종료 관측이 따로 없으면 길이 $T$인 에피소드에서 $T-1$개의 전이가 나온다.
3. **파지 직전 찾기** — [MG_Stack](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/env_interfaces/robosuite.py#L344-L378)의 파지 신호와 [Stack_Config](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/configs/robosuite.py#L214-L248)의 구간 경계를 구분한다. 기본 설정은 원본 파지 경계에 10~20스텝을 더한다. 파지 신호가 끝까지 0이면 그리퍼 닫힘 명령 직전의 큐브 높이와 말단 위치를 살핀다. 파지 후 낙하는 따로 집계한다.
4. **목표 선택** — 학습용 성공 궤적에서 같은 단계의 큐브 기준 말단 자세를 비교한다. `src_demo_labels`는 원본 시연 번호만 알려 준다. 대응 프레임과 한 스텝 도달 가능성은 별도로 확인하고 적합한 목표가 없으면 교정을 보류한다.
5. **복원과 교정 검증** — 원래 행동부터 재실행해 다음 상태를 재현한다. 복원 오차가 작을 때 같은 시작점에서 기하학적 교정과 모델 기반 교정을 비교한다. [정규화된 행동](https://github.com/NVlabs/mimicgen/blob/c0fbff22ba40060f05a917a80817f3f5c20731e7/mimicgen/env_interfaces/robosuite.py#L58-L82)과 실제 이동 거리를 구분한다.

모델의 예측 잔차가 작아도 실제 파지에 실패할 수 있다. 실행 전 선별 여부, 시뮬레이터에서 측정한 목표 오차, 최종 학습 포함 여부를 따로 남긴다. 실행하지 않은 후보의 실제 오차는 결측으로 둔다. 첫 학습에는 검증한 관측–행동 쌍을 사용한다. 순환 정책이나 Diffusion Policy로 확장하려면 일관된 관측 이력이나 연속 행동이 필요하다.

## 첫 실험에서 내릴 결정

1. 실패 궤적에서 물리적으로 복원할 수 있는 파지 직전 상태를 확보한다.
2. 같은 상태에서 원래 행동, 기하학적 교정, 학습한 동역학 기반 교정을 실행한다.
3. 각 행동이 정렬 오차를 얼마나 줄였는지, 이어서 같은 정책을 실행했을 때 파지에 성공했는지 기록한다.
4. 한 스텝으로 접근할 수 있는 목표가 드물면 목표 선택과 복구 길이를 먼저 재검토한다. 기하학적 교정과 성능이 비슷하면 학습한 동역학이 필요한 조건을 조사한다.

## 읽을 자료

| 자료 | 확인할 내용 |
|---|---|
| [MimicGen · CoRL 2023](https://mimicgen.github.io/) | 물체 기준 변환, 하위 작업 경계, 성공 판정과 실패 저장 경로 |
| [CCIL · ICLR 2024](https://personalrobotics.cs.washington.edu/CCIL/) | BackTrack의 목표 상태, 국소 연속성 조건, 오차 기반 필터 |
| [IntervenGen · IROS 2024](https://doi.org/10.1109/IROS58592.2024.10801523) | 사람의 교정 개입을 다른 실수 상태에 적용하는 과정 |
| [DemoGen · ADR](https://demo-generation.github.io/) | 물체와 말단의 비동기 변환으로 교란을 모사하는 방법 |
| [Kintsugi-VLA · 2026년 9월 공개](https://arxiv.org/abs/2609.31048) | 실패 상태를 복원하고 전문가 실행을 분기해 복구 가능성을 추정하는 방법 |

Kintsugi-VLA가 이미 실패 궤적을 복구 학습에 활용한다. CoCoGen에서 검증할 차별점은 별도의 복구 전문가를 반복 호출하지 않고 국소 동역학으로 유용한 교정 행동을 찾을 수 있는지다. 시뮬레이터 호출 비용도 함께 비교한다.
