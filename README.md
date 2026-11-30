# Maze RL Trainer

Maze RL Trainer는 Q-Learning 에이전트가 15×15 미로에서 시행착오를 거치며
목표까지 가는 법을 배우는 과정을 보여주는 교육용 프로그램입니다.

## 실행 환경

- Python 3.11 이상
- Pygame
- NumPy
- Matplotlib

## 처음 설치하기

프로젝트 폴더에서 아래 명령을 실행합니다. 예시는 Python 3.13으로 프로젝트
전용 가상환경을 만들고, 실행과 테스트에 필요한 패키지를 설치합니다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## 창에서 학습하고 경로 재생하기

아래 명령으로 학습 창을 엽니다. 기본 학습 횟수는 5,000회입니다.
짧게 확인하려면 `--episodes 1000`을 추가하세요. `--seed 42`를 지정하면
같은 환경과 설정에서 동일한 학습 결과를 재현할 수 있습니다.

```bash
python main.py --seed 42
```

학습 화면에서는 **Training progress**가 완료한 학습 횟수를 보여줍니다.
오른쪽에서 무작위 탐험 확률(`epsilon`)과 최근 최대 100회의 성공률, 평균 스텝,
평균 보상을 확인할 수 있습니다. 학습 중에는 미로에 가장 최근에 끝난 학습 회차의
경로가 표시됩니다.

**학습 화면 조작법**

- `Enter` 또는 **Hold to train**을 누르고 있는 동안 학습합니다. 버튼이나 키에서 손을 떼면 학습이 멈추고, 그때까지 배운 경로가 재생 대기 상태로 열립니다.
- **Hold to train** 옆 `−` / `+` 또는 키보드 `-` / `=`로 초당 학습 횟수를 조절합니다. 기본 목표 속도는 초당 60회입니다.
- `R` 또는 **Reset**은 현재 설정으로 학습을 초기화합니다. `N` 또는 **New seed**는 새 시드로 초기화합니다. 두 경우 모두 다시 누르고 있을 때 학습을 시작합니다.

**같은 화면에서 재생하기**

- `Space` 또는 **Play policy / Pause replay**로 재생을 시작·일시정지·재개합니다. `P`를 누르면 출발점부터 다시 재생합니다.
- **Play policy** 옆 `−` / `+` 또는 키보드 `[` / `]`로 초당 재생 스텝을 조절합니다. 기본은 초당 4스텝입니다.
- 다시 `Enter`나 **Hold to train**을 누르고 있으면 학습을 이어갑니다. `Esc` 또는 창 닫기 버튼으로 종료합니다.

재생 화면에서 파란 선은 지나온 경로, 주황색 화살표는 벽이나 경계에 막힌
방향입니다. **Replay**는 재생한 행동 시도 횟수로, 제자리에서 막힌
행동도 한 번으로 셉니다. 시드 `42`로 1회 학습하면 출발점 근처에 막히고,
1,000회 학습하면 44스텝 만에 목표에 도달합니다.

창을 열 때 `--save-qtable artifacts/q_table.npz`를 추가하면 학습 완료 시
Q-table을 저장합니다. `python main.py --load-qtable artifacts/q_table.npz`로
이미 저장한 15×15 정책의 재생 화면을 바로 열 수 있습니다. 기존 5×5
Q-table은 새 미로와 크기가 다르므로 새로 학습해야 합니다.

## 터미널에서 학습하기

`--headless`를 붙이면 창 없이 기본 5,000회를 학습합니다.

```bash
python main.py --headless --seed 42
```

터미널에는 탐험 확률과 최근 최대 100회 학습의 성공률, 평균 보상, 평균 스텝이
표시됩니다. 학습이 끝나면 탐험 확률을 `0`으로 두고 경로를 평가한 뒤, 실제로
이동한 방향과 최단 경로 길이를 출력합니다. `S`는 출발점, `G`는 목표, `X`는
목표에 못 가고 멈춘 위치입니다. `Route`에 `right ×1 → up ×99 (blocked)`가
나오면 오른쪽으로 한 칸 이동한 뒤 위로 99번 시도했지만 모두 막혔다는 뜻입니다.

시드는 고정하고 학습 횟수를 바꿔 경로를 비교할 수 있습니다.

```bash
python main.py --headless --episodes 1 --seed 42
python main.py --headless --episodes 1000 --seed 42
```

학습 결과를 파일에 저장하고, 나중에 불러와 바로 평가할 수도 있습니다.

```bash
python main.py --headless --episodes 1000 --seed 42 --save-qtable artifacts/q_table.npz
python main.py --headless --load-qtable artifacts/q_table.npz
```

## 자동 테스트 실행

```bash
python -m pytest
```
