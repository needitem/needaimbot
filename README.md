# NeedAimBot — 2PC Architecture

AI 기반 조준 보조 시스템. TensorRT 추론과 하드웨어 마우스 제어(Makcu/Kmbox)를
별도 Inference PC(Jetson/Linux)에서 실행하고, Game PC(Windows)는 화면 캡처와
UDP 전송만 담당하는 **듀얼 PC 아키텍처**.

```
┌─────────────────┐                    ┌──────────────────┐
│    Game PC      │    UDP (frames)    │  Inference PC    │
│  Windows        │ ─────────────────→ │  Linux / Jetson  │
│  화면 캡처       │                    │  TensorRT 추론   │
│  UDP 전송        │                    │  마우스 제어      │
└────────┬────────┘                    └────────┬─────────┘
         │          Makcu / Kmbox USB           │
         └──────────────←───────────────────────┘
                   Direct Mouse Input
```

## 디렉터리 구조

```
.
├── game_pc_rust/         # Windows 화면 캡처 + UDP 전송 (Rust)
│   ├── Cargo.toml
│   ├── config.ini
│   └── src/
├── inference_pc/         # TensorRT 추론 + 마우스 제어
│   ├── build.sh          # 빌드 스크립트 (Linux/Jetson)
│   ├── CMakeLists.txt
│   ├── simple_config.default.json
│   ├── CONFIG_REFERENCE.md
│   ├── needaimbot/       # 핵심 소스 (app, capture, cuda, mouse)
│   └── third_party/
├── bench/                # 조준 튜닝 하네스 (Python)
├── tools/                # 운영 도구 (측정, 프로필, 네트워크 튜닝)
├── needaimbot.sh         # Inference PC 실행 스크립트 (Jetson 클럭 고정 포함)
├── needaimbot_stable.sh  # 안정 버전 실행 스크립트
├── measure_sens.sh       # 인게임 마우스 감도 측정 스크립트
├── profile.sh            # 게임별 프로필 관리
└── CMakeLists.txt        # 루트 CMake (inference_pc 래퍼)
```

## 빌드

### Inference PC (Linux / Jetson)

요구사항: CUDA Toolkit, TensorRT, CMake 3.20+

```bash
cd inference_pc
./build.sh
```

또는 수동:

```bash
cd inference_pc
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Game PC (Windows)

요구사항: Rust (stable, MSVC 툴체인)

```bash
cd game_pc_rust
cargo build --release
```

빌드 결과는 `target/release/game_pc_streamer.exe`이며, 같은 폴더에 `config.ini`를 두고 실행합니다.

저장소의 `config.ini`에는 예시 주소가 들어 있습니다. 실행 전에 `InferenceIP`를 실제 Inference PC 주소로 바꾸세요.
`PacketPayloadBytes=8900`은 두 PC와 중간 스위치가 모두 점보 프레임(MTU 9000)을 지원해야 합니다. 지원하지 않으면 1400으로 낮추세요.

## 실행

Inference PC에서:

```bash
./needaimbot.sh apex   # 게임 프로필을 골라 실행
./needaimbot.sh        # 마지막에 쓴 프로필로 실행
```

이 스크립트는 Jetson GPU/CPU 클럭을 최대로 고정한 뒤 추론 바이너리를 실행하고,
종료 시(Ctrl-C) 클럭을 자동 복원합니다.

Game PC에서는 빌드된 `game_pc_streamer.exe`를 관리자 권한으로 실행합니다.

## 게임별 프로필

메인 설정 파일 `inference_pc/build/bin/Release/simple_config.json` 하나에 모두 들어 있습니다.
모델, 감도, 조준 위치, 세로 보정 세기(`aim_y_scale`)처럼 게임마다 다른 값만 `profiles`에 적고, 프로그램이 시작할 때 `active_profile`로 고른 프로필을 공통 값 위에 덮어씁니다.

```json
{
    "conf_threshold": 0.25,
    "active_profile": "apex",
    "profiles": {
        "apex": { "engine_path": "engines/....engine", "aim_px_per_count": 0.58 },
        "deltaforce": { "engine_path": "engines/....engine" }
    }
}
```

파일을 직접 고쳐도 되고, 아래 명령을 써도 됩니다. 바꾼 값은 프로그램을 다시 켤 때 적용됩니다.

```bash
./profile.sh                                # 목록. * 가 현재 프로필
./profile.sh use deltaforce                 # 현재 프로필 바꾸기
./profile.sh new valorant apex              # apex를 복사해 새로 만들기 (감도는 복사하지 않음)
./profile.sh set engine_path engines/모델.engine valorant
./profile.sh set conf_threshold 0.3 valorant
./profile.sh unset conf_threshold valorant  # 프로필에서 빼고 공통 값 쓰기
./profile.sh forget-recoil valorant         # 배워 둔 총기 반동 지우기 (프로그램을 끈 뒤에)
```

감도를 재지 않은 프로필은 보정 없이(1.0) 실행되고 경고가 나옵니다. 새 프로필은 먼저 감도를 재세요.

## 수직 반동 학습

연사할 때 화면이 얼마나 뜨는지를 플레이 중에 스스로 배워, 다음 연사부터 뜨기 전에 미리 내립니다.
총을 고르거나 총마다 따로 잴 필요는 없습니다. 배운 내용은 종료할 때 저장하고 다음 실행 때 불러옵니다.

![수직 반동 학습 전과 후 비교](docs/recoil_before_after.gif)

| G3 반동, 연사 7회 | 끔 | 켬 (이전 실행에서 7회 배운 뒤) |
|---|---|---|
| 조준점 세로 ±4px 안에 있던 시간 | 55% | 87% |
| 세로 평균 오차 | 4.3px | 2.1px |

실제 게임이 아니라 시험 환경의 결과입니다. 공개된 게임 영상에서 잰 G3 반동 곡선을 가상의 Game PC가 화면으로 만들어 보내고, 추론부터 마우스 출력까지는 실제 프로그램이 처리했습니다. 발마다 ±20%, 연사마다 ±10%의 변동을 넣었습니다. 반동이 약하거나 매번 다른 총에서는 차이가 작습니다.

```bash
./profile.sh set aim_recoil_learn true apex   # 켜기. 감도를 잰 프로필에서만 동작
```

## 마우스 감도 측정

처음 설치했을 때, 그리고 인게임 감도·조준경 배율·시야각·해상도를 바꿨을 때 한 번 실행합니다.
마우스 DPI는 상관없습니다. 이동 카운트를 직접 보내므로 DPI를 바꿔도 다시 잴 필요가 없습니다.
다른 조준 설정은 화면 px 기준이라 감도가 바뀌어도 그대로 두면 됩니다.

1. Game PC에서 `game_pc_streamer.exe`를 켭니다. `needaimbot.sh`는 꺼 둡니다.
2. 게임에서 무늬가 있는 벽이나 풍경을 보고 가만히 섭니다. 표적은 필요 없습니다.
3. Inference PC에서 실행합니다.

   ```bash
   ./measure_sens.sh apex   # 프로필 이름을 생략하면 현재 프로필
   ```

4. **엄지버튼(사이드 2번)** 을 약 10초 누르고 있으면 일반 감도를, **우클릭**을 약 10초 누르고 있으면 조준 감도를 잽니다. 순서는 상관없습니다.
5. 둘 다 끝나면 그 프로필에 자동으로 저장하고 종료합니다. `needaimbot.sh`를 켜면 새 값이 적용됩니다.

측정 중에는 화면이 좌우로 조금씩 흔들립니다. 하나만 재려면 그 버튼만 누른 뒤 Ctrl-C를 누르세요. 잰 값만 저장됩니다.

| 저장되는 값 | 쓰이는 때 |
|---|---|
| `aim_hip_px_per_count` | 엄지버튼만 눌렀을 때 (일반 감도) |
| `aim_px_per_count` | 우클릭을 눌렀을 때 (조준 감도) |

```bash
./measure_sens.sh show               # 현재 값 확인
./measure_sens.sh scale 2.0 1.5      # 감도를 2.0에서 1.5로 바꿨을 때 재지 않고 계산
./measure_sens.sh scale 2.0 1.5 ads  # 조준 감도만 바꿨을 때 (일반 감도만이면 hip)
```

- 조준 감도는 잴 때 쓴 조준경 배율에만 맞습니다. 가장 자주 쓰는 조준경으로 재세요.
- `결과가 불안정함`이 나오면 무늬가 더 뚜렷한 곳을 보고, 재는 동안 마우스와 캐릭터를 움직이지 마세요.

## 설정

- **기본 설정**: `inference_pc/simple_config.default.json`을 복사하여 수정
- **설정 항목 레퍼런스**: `inference_pc/CONFIG_REFERENCE.md`
- **조준 튜닝 값**: `inference_pc/needaimbot/cuda/aim_params.def`. 모든 게임에 공통이고, 고치면 다시 빌드합니다. 시험할 때는 설정 파일이나 프로필에 같은 키를 적으면 덮어씁니다.
- **Game PC 네트워크**: `game_pc_rust/config.ini`

## 도구 (tools/)

| 파일 | 용도 |
|---|---|
| `sens.py` | 감도 측정 본체. `measure_sens.sh`가 실행한다 |
| `profile_store.py` | 프로필 관리 본체. `profile.sh`가 실행한다 |
| `net_tune.sh` | 네트워크 튜닝 (sysctl 등) |
| `net_measure.sh` | 네트워크 지연시간 측정 |
| `net_coalesce_probe.sh` | NIC coalesce 설정 탐색 |
| `needaimbot-nettune.service` | 네트워크 튜닝 systemd 서비스 |
| `latency_mode_benchmark.py` | 지연시간 모드 벤치마크 |
| `makcu_square.py` | Makcu 사각파 테스트 |
| `udp_capture_benchmark.cpp` | UDP 캡처 벤치마크 (C++) |
| `udp_frame_load_test.py` | UDP 프레임 부하 테스트 |

## 벤치마크 (bench/)

조준 컨트롤러 튜닝, 실측 데이터 분석, 패리티 테스트를 위한 Python 하네스.
자세한 내용은 `bench/README.md` 참조.

## 하드웨어 마우스 설정

### Makcu (Linux/Jetson)

USB 리셋 권한을 위한 udev 규칙 설정:

```bash
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="1a86", MODE="0666"' | sudo tee /etc/udev/rules.d/99-makcu.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### Kmbox

동일 네트워크에 연결 후 `simple_config.default.json`에서 IP/Port/UUID 설정.

## License

See [LICENSE](LICENSE).
