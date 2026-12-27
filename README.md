# NeedAimBot

게임 화면에서 표적을 찾아 조준을 보조하는 프로그램입니다. PC 두 대를 씁니다.

- **Game PC (Windows)**: 게임을 실행하고 화면을 보냅니다.
- **Inference PC (Jetson/Linux)**: 화면에서 표적을 찾고, Makcu로 마우스를 움직입니다.

**목차**: [준비물](#준비물) · [설치](#설치) · [처음 한 번 할 일](#처음-한-번-할-일) · [실행](#실행) · [게임별 설정](#게임별-설정) · [감도 측정](#감도-측정) · [반동 보정](#반동-보정) · [문제 해결](#문제-해결)

## 준비물

- Windows PC, NVIDIA Jetson 또는 GPU가 있는 Linux PC
- 두 PC를 잇는 유선 네트워크
- Makcu: 마우스를 꽂고, Game PC와 Inference PC에 각각 USB로 연결
- TensorRT 모델 파일(`.engine`). 저장소에는 들어 있지 않습니다. `engines/` 폴더에 넣으세요.

## 설치

### Inference PC

CUDA, TensorRT, CMake 3.20 이상, Python 3과 numpy가 필요합니다.

```bash
cd inference_pc
./build.sh
```

> `./build.sh --clean`은 설정 파일까지 지웁니다. 먼저 `inference_pc/build/bin/Release/`의 `simple_config.json`을 복사해 두세요.

Makcu를 쓸 수 있도록 권한을 한 번 설정합니다. 로그아웃했다가 다시 로그인하면 적용됩니다.

```bash
sudo usermod -aG dialout $USER
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="1a86", MODE="0666"' | sudo tee /etc/udev/rules.d/99-makcu.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### Game PC

Rust(stable, MSVC)가 필요합니다.

```bash
cd game_pc_rust
cargo build --release
```

`target/release/game_pc_streamer.exe`와 `config.ini`를 같은 폴더에 두고, `config.ini`를 고칩니다.

| 항목 | 넣을 값 |
|---|---|
| `InferenceIP` | Inference PC의 주소. **반드시 바꾸세요** |
| `TargetFPS` | 보낼 초당 화면 수. 모니터 주사율 이상으로 |
| `PacketPayloadBytes` | 두 PC와 스위치가 모두 점보 프레임(MTU 9000)이면 `8900`, 아니면 `1400` |

## 처음 한 번 할 일

아래는 에이펙스 예시입니다. 모두 Inference PC에서 실행합니다.

```bash
./profile.sh                                              # 1. 프로필 목록 보기
./profile.sh set engine_path engines/모델.engine apex     # 2. 게임에 쓸 모델 지정
./measure_sens.sh apex                                    # 3. 감도 측정 (아래 '감도 측정' 참고)
```

목록에 없는 게임은 `./profile.sh new valorant apex`처럼 기존 프로필을 복사해서 만듭니다. 감도는 복사되지 않으니 새로 재세요.

## 실행

1. Game PC에서 `game_pc_streamer.exe`를 관리자 권한으로 켭니다.
2. Inference PC에서 게임 이름을 붙여 실행합니다.

   ```bash
   ./needaimbot.sh apex   # 이름을 생략하면 마지막에 쓴 프로필
   ```

   Jetson 클럭을 최대로 고정하느라 `sudo` 비밀번호를 물을 수 있습니다. 끄면 원래대로 돌아갑니다.

3. 끝낼 때는 Ctrl-C를 누릅니다. 배운 반동은 이때 저장됩니다.

| 버튼 | 동작 |
|---|---|
| 우클릭 누르는 동안 | 조준 보조 (조준 감도 사용) |
| 엄지버튼(사이드 2번) 누르는 동안 | 조준 보조 (일반 감도 사용) |

실행 중에는 상태가 한 줄로 나옵니다.

```
[Simple] FPS:240.0 aim:ON shoot:OFF drop:0
```

| 표시 | 뜻 |
|---|---|
| `FPS` | 초당 처리한 화면 수. Game PC의 `TargetFPS`와 비슷하면 정상 |
| `aim` / `shoot` | 조준 버튼 / 왼쪽 버튼을 누르고 있는지 |
| `drop` | 놓친 화면 수. 계속 늘면 네트워크를 확인 |

## 게임별 설정

값을 바꾼 뒤에는 프로그램을 다시 켜야 적용됩니다. 맨 뒤의 게임 이름을 생략하면 현재 프로필에 적용됩니다.

```bash
./profile.sh                              # 목록. * 가 현재 프로필
./profile.sh show apex                    # 프로필에 적힌 값 보기
./profile.sh set conf_threshold 0.3 apex  # 값 바꾸기
./profile.sh unset conf_threshold apex    # 프로필에서 빼고 공통 값 쓰기
```

자주 바꾸는 값:

| 이름 | 바꾸면 |
|---|---|
| `conf_threshold` | 올리면 엉뚱한 것을 덜 잡고, 내리면 흐릿한 표적도 잡음 |
| `head_aim_point` | 머리를 잡았을 때 조준 높이. `0`은 맨 위, `1`은 맨 아래 |
| `body_aim_point` | 몸을 잡았을 때 조준 높이. `0`은 맨 위, `1`은 맨 아래 |
| `aim_y_scale` | 세로 보정 세기. `1.0`이 기본, `0`이면 가로만 보정 |
| `aim_lead` | 움직이는 표적을 앞서 가는 정도. 조준이 좌우로 떨리면 `0.5`로 낮춰 보세요 |
| `aim_max_step` | 한 번에 움직이는 최대량. 가까이서 빠른 표적을 놓치면 `20`으로 올려 보세요 |
| `aim_sens_adapt` | 조준경을 바꿔 감도가 커져도 자동으로 맞추기(`true`) / 끄기(`false`) |

나머지 설정은 [설정 설명서](inference_pc/CONFIG_REFERENCE.md)에 있습니다.

## 감도 측정

**처음 설치했을 때**, 그리고 게임의 **마우스 감도, 조준경 배율, 시야각, 해상도를 바꿨을 때** 다시 잽니다. 마우스 DPI는 바꿔도 상관없습니다.

1. Game PC에서 `game_pc_streamer.exe`를 켭니다. Inference PC의 `needaimbot.sh`는 꺼 둡니다.
2. 게임에서 무늬가 있는 벽이나 풍경을 보고 가만히 섭니다. 표적은 필요 없습니다.
3. Inference PC에서 `./measure_sens.sh apex`를 실행합니다.
4. **엄지버튼을 약 10초**, **우클릭을 약 10초** 누르고 있습니다. 순서는 상관없습니다. 화면이 좌우로 조금씩 흔들리는 것은 정상입니다.
5. 둘 다 끝나면 자동으로 저장하고 종료합니다.

- 우클릭은 가장 자주 쓰는 조준경을 끼고 재세요. 다른 배율에서는 맞지 않을 수 있습니다.
- 하나만 재려면 그 버튼만 누른 뒤 Ctrl-C를 누르세요.

```bash
./measure_sens.sh apex show           # 저장된 값 보기
./measure_sens.sh apex scale 2.0 1.5  # 게임 감도를 2.0에서 1.5로 바꿨을 때, 재지 않고 계산
```

## 총별 반동

적이 안 보일 때 쏘면, 총마다 재 둔 반동만큼 화면을 내립니다. 적이 보이면 조준 제어가 반동까지 잡으므로 더 내리지 않습니다. 우클릭으로 조준하고 쏠 때만 동작합니다.

```bash
./gun.sh                   # 번호로 고르기. 실행 화면에서는 숫자 키만 누르면 바뀝니다
./gun.sh list              # 잰 총과 지금 쓰는 총
./gun.sh use "폭파 AKM"    # 총 고르기. 실행 중에도 바로 바뀜
./gun.sh use 없음          # 반동 제어 끄기 (./gun.sh off 와 같음)
```

새 총 재기:

1. `./gun.sh off`를 하고 `./needaimbot.sh 게임이름 --no-aim --record-aim`으로 켭니다. `--no-aim`은 조준을 끄고 켭니다. 이미 켜져 있으면 실행 화면에서 `0`(총 없음), `a`(조준), `r`(녹화) 키로 바꿔도 됩니다.
2. 사람이 없는 벽을 조준하고, **마우스를 움직이지 않고** 탄창 끝까지 5번 쏩니다. 매번 조준을 풀고 2초 쉽니다.
3. 프로그램을 끄고 `./gun.sh measure "총 이름"`을 실행합니다.
4. `./needaimbot.sh 게임이름 --no-aim --record-aim`으로 켜서 똑같이 쏴 봅니다. 화면이 조금 뜨거나 내려가면 `./gun.sh tune "총 이름"`으로 맞춥니다.

- 쏘는 동안 손으로 마우스를 내리지 마세요. 반동을 두 번 내리게 됩니다.
- 배율이나 부착물, 게임 감도를 바꾸면 다시 재야 합니다.
- 총을 바꾼 것을 프로그램이 알지 못합니다. 다른 총을 들면 `use`로 바꾸거나 `off`로 끄세요.

<!-- 반동 학습은 없앰 (2026-12-27): 실전에서 반동이 매번 달라 효과가 없었고, 표적이 없을 때 직전 총의 값으로 너무 내렸음. 코드는 주석으로 남아 있음.

## 반동 보정

연사할 때 화면이 뜨는 모양을 플레이 중에 배워 두었다가, 다음부터는 뜨기 전에 미리 내립니다. 총을 고르거나 총마다 잴 필요가 없습니다.

![보정 없음, 학습 켬(표적 보임), 학습 켬(표적 없음) 비교](docs/recoil_no_target.gif)

| 같은 G3 반동, 연사 3회 | 조준점이 벗어난 평균 |
|---|---|
| 보정 없음 (반동 그대로) | 120px |
| 학습 켬, 표적 보임 | 2.2px |
| 학습 켬, 표적 없음 | 12.6px |

*실제 게임이 아닌 시험 환경의 기록입니다. 공개된 게임 영상에서 잰 G3의 반동을 재현했고, '학습 켬'은 이미 배운 상태입니다. 반동이 약하거나 매번 다른 총은 차이가 작습니다.*

```bash
./profile.sh set aim_recoil_learn true apex   # 켜기. 감도를 잰 프로필에서만 동작
```

- 표적을 조준한 채 같은 총으로 0.3초 이상 연사하면 배웁니다. 몇 번 쏠수록 정확해집니다.
- **쏘는 동안 손으로 마우스를 당기지 마세요.** Makcu는 손의 움직임을 알려 주지 않아서, 손과 프로그램이 같은 반동을 두 번 내리게 됩니다.
- **쏘는 중에 표적을 놓치거나 표적이 없어도 계속 내립니다.** 조준 버튼(우클릭 또는 엄지버튼)은 누르고 있어야 합니다.
- 표적이 없을 때는 직전에 쓴 총이라고 가정합니다. 총을 바꿨으면 먼저 표적에 한 번 연사해 주세요.
- 반동이 아주 센 총은 처음 한두 번의 연사에서 많이 흔들립니다. 배운 뒤에는 줄어듭니다.
- 세로 반동만 보정합니다.
- 상태 줄의 `recoil:94% gun1/2`는 기억한 패턴 2개 중 1번을 쓰고, 화면이 꾸준히 뜨는 양의 94%를 미리 내린다는 뜻입니다. 낮게 유지되면 반동이 매번 다른 총입니다.
- 게임 패치 뒤에 이상하면 프로그램을 끄고 지운 다음 다시 배우게 하세요.

  ```bash
  ./profile.sh forget-recoil apex
  ```

-->

## 문제 해결

| 증상 | 확인할 것 |
|---|---|
| `Engine not found` | `./profile.sh set engine_path engines/모델.engine 게임이름`으로 모델을 다시 지정 |
| `Failed to open Makcu` | USB 연결, 권한 설정 뒤 다시 로그인했는지 확인. `ls /dev/ttyACM*`에 장치가 나와야 함 |
| FPS가 0 | Game PC 스트리머가 켜져 있는지, `InferenceIP`가 맞는지, UDP 5007 포트가 막혀 있지 않은지 확인. 그래도 안 되면 `PacketPayloadBytes`를 `1400`으로 낮춤 |
| 조준이 표적을 지나치거나 떨림 | 감도를 다시 측정. 그래도 떨리면 `aim_lead`를 `0.5`로 낮춤 |
| 조준이 너무 약하거나 느림 | 감도를 쟀는지 `./measure_sens.sh 게임이름 show`로 확인 |
| 연사할 때 조준점이 표적 아래로 내려감 | 손으로 당기고 있지 않은지, `./gun.sh list`의 총이 지금 든 총과 같은지 확인 |
| 감도 측정에서 `결과가 불안정함` | 무늬가 더 뚜렷한 곳을 보고, 재는 동안 마우스와 캐릭터를 움직이지 않기 |

## License

[LICENSE](LICENSE)를 참고하세요.
