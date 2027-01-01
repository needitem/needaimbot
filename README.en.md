# NeedAimBot

[한국어](README.md) | **English**

A program that finds targets on the game screen and assists aiming. It uses two PCs.

- **Game PC (Windows)**: runs the game and sends the screen.
- **Inference PC (Jetson/Linux)**: finds targets on the screen and moves the mouse through a Makcu.

The program's own messages, menu and scripts are in Korean. This page gives the English meaning where you need it.

**Contents**: [Requirements](#requirements) · [Installation](#installation) · [First-time setup](#first-time-setup) · [Running](#running) · [Per-game settings](#per-game-settings) · [Measuring sensitivity](#measuring-sensitivity) · [Per-gun recoil](#per-gun-recoil) · [Troubleshooting](#troubleshooting)

## Requirements

- A Windows PC, and an NVIDIA Jetson or a Linux PC with a GPU
- A wired network between the two PCs
- A Makcu: plug the mouse into it, and connect it by USB to both the Game PC and the Inference PC
- A TensorRT model file (`.engine`). It is not included in this repository. Put it in the `engines/` folder.

## Installation

### Inference PC

You need CUDA, TensorRT, CMake 3.20 or later, Python 3 and numpy.

```bash
cd inference_pc
./build.sh
```

> `./build.sh --clean` also deletes the settings file. Copy `simple_config.json` from `inference_pc/build/bin/Release/` somewhere safe first.

Set the permissions for the Makcu once. They take effect after you log out and back in.

```bash
sudo usermod -aG dialout $USER
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="1a86", MODE="0666"' | sudo tee /etc/udev/rules.d/99-makcu.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### Game PC

You need Rust (stable, MSVC).

```bash
cd game_pc_rust
cargo build --release
```

Put `target/release/game_pc_streamer.exe` and `config.ini` in the same folder, then edit `config.ini`.

| Setting | Value |
|---|---|
| `InferenceIP` | Address of the Inference PC. **You must change this** |
| `TargetFPS` | Frames to send per second. Use at least your monitor's refresh rate |
| `PacketPayloadBytes` | `8900` if both PCs and the switch use jumbo frames (MTU 9000), otherwise `1400` |

## First-time setup

This example uses Apex. Run everything on the Inference PC.

```bash
./profile.sh                                              # 1. List the profiles
./profile.sh set engine_path engines/MODEL.engine apex    # 2. Choose the model for the game
./measure_sens.sh apex                                    # 3. Measure sensitivity (see below)
```

If your game is not listed, copy an existing profile, for example `./profile.sh new valorant apex`. Sensitivity is not copied, so measure it again.

## Running

1. On the Game PC, start `game_pc_streamer.exe` as administrator.
2. On the Inference PC, start the program with the game's name.

   ```bash
   ./needaimbot.sh apex   # without a name, it uses the last profile
   ```

   It may ask for your `sudo` password, because it locks the Jetson clocks at maximum. They are restored when you quit.

3. Press `q` to quit.

| Mouse button | Action |
|---|---|
| Hold right button | Aim assist (uses the aiming sensitivity) |
| Hold thumb button (side button 2) | Aim assist (uses the normal sensitivity) |

### The menu

When the program starts, this menu appears in the terminal. Keys take effect immediately, even during a game. You do not need to press Enter.

```
apex   0:12:34
240 fps   조준 버튼 ON    발사 off

  a  조준 켜짐
  r  녹화 꺼짐

총
> 1  R-301
  2  플랫라인
  0  없음 (반동을 내리지 않음)

숫자: 총 바꾸기   a: 조준   r: 녹화   l: 로그 보기   q: 끄기
```

| On screen | Meaning |
|---|---|
| `apex   0:12:34` | Current game profile, and time since the program started |
| `240 fps` | Frames processed per second. Should be close to what the Game PC sends |
| `조준 버튼` / `발사` | Aim button (right or thumb) / fire button (left) is held: `ON` or `off` |
| `놓친 화면` | Missed frames. Shown only when there are some. If it keeps growing, check the network |
| `조준 켜짐` / `녹화 꺼짐` | Aiming is on / recording is off (`켜짐` = on, `꺼짐` = off) |
| `총` | List of guns. `>` marks the current one |
| `없음 (반동을 내리지 않음)` | No gun: recoil is not pulled down |
| Yellow lines starting with `!` | Problems that need attention |

| Key | Action |
|---|---|
| `1`, `2`, … | Choose a gun. From the 10th gun on, use the letter shown on screen ([Per-gun recoil](#per-gun-recoil)) |
| `0` | No gun. Recoil is not pulled down |
| `a` | Aiming on / off. When off, it does not follow targets and only pulls down recoil |
| `r` | Recording on / off. Each time you turn it on, a new recording starts |
| `l` | Show / hide the log |
| `q` | Quit |

The last 10 logs are kept in `inference_pc/logs/`.

### Command summary

Run these on the Inference PC, in the repository folder. Replace `apex` with your game profile's name.

| Command | What it does |
|---|---|
| `./needaimbot.sh apex` | Start the program and open the menu |
| `./needaimbot.sh apex --no-aim --record-aim` | Start with aiming off and recording on. Handy for measuring recoil |
| `./profile.sh` | List the game profiles ([Per-game settings](#per-game-settings)) |
| `./profile.sh set NAME VALUE apex` | Change a setting |
| `./measure_sens.sh apex` | Measure sensitivity ([Measuring sensitivity](#measuring-sensitivity)) |
| `./gun.sh measure "GUN NAME"` | Save a new gun from the last recording ([Adding a new gun](#adding-a-new-gun)) |
| `./gun.sh tune "GUN NAME"` | Correct a gun by the recoil that was left |
| `./gun.sh parts "GUN NAME" 보정기 수직손잡이` | PUBG: change the attachments on a gun (`없음` for none). In the menu: `z` muzzle, `x` grip, `c` stock |
| `./gun.sh remove "GUN NAME"` | Delete a gun |

## Per-game settings

Restart the program after changing a value. Without a game name at the end, the change applies to the current profile.

```bash
./profile.sh                              # List. * marks the current profile
./profile.sh show apex                    # Show the values in a profile
./profile.sh set conf_threshold 0.3 apex  # Change a value
./profile.sh unset conf_threshold apex    # Remove it from the profile and use the shared value
```

Values you are most likely to change:

| Name | Effect |
|---|---|
| `conf_threshold` | Higher: fewer false targets. Lower: also picks up faint targets |
| `conf_start_threshold` | A higher score needed only to pick up a new target. Reduces brief false detections. `0` turns it off |
| `head_aim_point` | Aim height when a head is detected. `0` is the top, `1` is the bottom |
| `body_aim_point` | Aim height when a body is detected. `0` is the top, `1` is the bottom |
| `aim_y_scale` | Strength of vertical correction. `1.0` is the default, `0` corrects sideways only |
| `aim_lead` | How far to lead a moving target. If the aim shakes sideways, try `0.5` |
| `aim_max_step` | Largest single movement. If you lose fast targets up close, try `20` |
| `aim_sens_adapt` | Adjust automatically when a different sight changes the sensitivity (`true` / `false`) |

The other settings are in the [settings reference](inference_pc/CONFIG_REFERENCE.md) (Korean only).

## Measuring sensitivity

Measure **when you first install the program**, and again whenever you change the game's **mouse sensitivity, sight magnification, field of view or resolution**. Changing the mouse DPI does not matter.

1. Start `game_pc_streamer.exe` on the Game PC. Keep `needaimbot.sh` closed on the Inference PC.
2. In the game, stand still facing a wall or scenery with visible detail. You do not need a target.
3. On the Inference PC, run `./measure_sens.sh apex`.
4. Hold the **thumb button for about 10 seconds** and the **right button for about 10 seconds**, in either order. The screen will shake slightly from side to side. This is normal.
5. When both are done, it saves the result and quits.

- Measure the right button with the sight you use most. The result may not fit other magnifications.
- To measure only one, hold just that button and then press Ctrl-C.

```bash
./measure_sens.sh apex show           # Show the saved values
./measure_sens.sh apex scale 2.0 1.5  # Game sensitivity changed from 2.0 to 1.5: calculate instead of measuring
```

## Per-gun recoil

You measure each gun's recoil once and save it as a profile. When you fire, the program pulls the view down by that amount. It does not learn while you play, so **measure your guns beforehand, and choose the gun yourself whenever you switch.**

![How far the view climbs with the recoil profile off and on](docs/gun_recoil_en.gif)

- It works when you aim with the right button and fire. With no target visible it pulls down the measured amount. **With a target visible**, the aim control cancels the recoil ahead of time: while you fire it measures how much of the recoil is left (you may be pulling down by hand or crouching) and pulls down only that much (games with `aim_fast_predict` on).
- Each game profile has its own guns, saved in `guns/<game>.json`.

### Choosing a gun

Press the number next to the gun in [the menu](#the-menu). It changes immediately, even during a game, and stays selected the next time you start. Press `0` for a gun you have not measured. Newly measured guns are added to the menu automatically.

### Adding a new gun

[Measure the game's sensitivity](#measuring-sensitivity) first. Fit the gun with the sight and attachments you will really use.

1. Start the program with `./needaimbot.sh apex`.
2. Press **`0`** to select no gun (`없음`), and **`a`** to turn aiming off (`조준 꺼짐`).
3. Face a wall with visible detail and no people. The view climbs a lot, so a tall wall is best.
4. Press **`r`** to start recording.
5. Aim with the right button and fire the whole magazine **without moving the mouse**. Release the aim, wait 2 seconds and repeat, 5 times in total. At least 3 sprays must be measured successfully.
6. Press **`q`** to quit, then save the gun under a name.

   ```bash
   ./gun.sh measure "GUN NAME"
   ```

This measures the recoil and the sight position from the last recording, saves them, and selects the gun. Record only one gun per recording.

### Checking and tuning

1. Start the program again and check that the new gun is selected. Press **`a`** to turn aiming off and **`r`** to start recording.
2. Fire at the wall the same way at least twice. If the view stays almost still, you are done.
3. If the view climbs or drops a little, quit with `q` and correct what is left. Repeat from step 1 if needed.

   ```bash
   ./gun.sh tune "GUN NAME"
   ```

To delete a gun, run `./gun.sh remove "GUN NAME"`.

### Good to know

- Do not pull the mouse down by hand while firing. The recoil would be corrected twice.
- Measure again if you change the **sight, attachments, game sensitivity, field of view or resolution**. Save different attachments as separate guns, such as `M4` and `M4 no attachments`.
- The program cannot tell that you switched guns. Press `0` when you use a gun you have not measured.
- Sideways recoil differs with every spray, so it cannot be removed completely.

## Troubleshooting

| Problem | What to check |
|---|---|
| `Engine not found` | Set the model again with `./profile.sh set engine_path engines/MODEL.engine GAME` |
| `Failed to open Makcu` | Check the USB connection, and that you logged in again after setting the permissions. `ls /dev/ttyACM*` should list a device |
| FPS is 0 | Check that the Game PC streamer is running, `InferenceIP` is correct and UDP port 5007 is not blocked. If it still fails, lower `PacketPayloadBytes` to `1400` |
| Aim overshoots the target or shakes | Measure sensitivity again. If it still shakes, lower `aim_lead` to `0.5` |
| Aim is too weak or slow | Check that sensitivity was measured with `./measure_sens.sh GAME show` |
| Aim drops below the target while firing | Check that you are not pulling the mouse by hand, and that the selected gun is the one you are holding. Press `0` for a gun you have not measured |
| View climbs while firing | Check that a gun is selected, and that its attachments and sight are the same as when you measured it. If it climbs only a little, use `./gun.sh tune` |
| Sensitivity measurement says `결과가 불안정함` (unstable result) | Face something with clearer detail, and do not move the mouse or your character while measuring |

## License

For educational, non-commercial use only. If you use, modify or distribute this software, you **must show the copyright notice**:

```
Based on NeedAimBot, Copyright (c) Needitem
https://github.com/needitem/needaimbot
```

See [LICENSE](LICENSE) for the full terms, including prohibited uses.
