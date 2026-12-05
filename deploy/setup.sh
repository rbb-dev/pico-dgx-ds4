#!/usr/bin/env bash
# deploy/setup.sh: pico-dgx-ds4 on four DGX Sparks, from the downloaded checkpoint to a served and checked engine.
#
# Run it on rank 0, from a clone of this repository, after copying deploy/setup.conf.example to deploy/setup.conf and
# filling it in. The only thing done before is the checkpoint's download (setup.conf says how).
#
#   deploy/setup.sh               every step, in order
#   deploy/setup.sh STEP ...      only those steps
#
# Steps: check network build install weights settings ring media units start. Every step can be run again: work that is
# already done is kept and said so. docs/setup.md explains what each step does and why.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=$REPO/ds41f-4xgx10-switchless            # the engine's and the front-end's sources
B=$SRC/engine/build                          # the engine's build folder
PICO=$HOME/dsgb10                            # everything installed lives here, on every Spark
CUT=$PICO/cut                                # rank 0's scratch space for the files cut from the checkpoint
LOG=$PICO/logs                               # the build's and the checks' full output
RUST_VERSION=1.91.1                          # the Rust release the front-end was built and measured with
ABLIT_SHA256=42b85416c5c61dae4f1ec6450c86634a1dffc271297a80e414304342f2d3fdd4
STEPS=(check network build install weights settings ring media units start)
declare -A ABOUT=(  # what each step does and how long it took on four Sparks
  [check]="a few seconds: what the later steps need, on all four Sparks"
  [network]="about 1 minute: the rails' setup, then full-size frames between every pair of Sparks"
  [build]="about 3 minutes: the engine and the front-end (Rust is installed first if missing)"
  [install]="seconds: folders, the fleet file, binaries, tools and units"
  [weights]="about 18 minutes: each Spark's files cut and checked here (about 4 minutes a Spark), then sent over RDMA (about 1.5 minutes)"
  [settings]="seconds: the settings file, the abliteration file, the API key"
  [ring]="about 2 minutes: the engine's transport test on all four Sparks, in both modes"
  [media]="about 2 minutes: the media worker's container image"
  [units]="seconds: the three services enabled at boot"
  [start]="about 3 minutes: the engine loads on all four Sparks, then a first answer, the -ablit name and an image")

say()  { printf '%s  %s\n' "$(date +%T)" "$*"; }
warn() { printf '%s  NOTE: %s\n' "$(date +%T)" "$*"; }
die()  { printf '%s  STOPPED: %s\n' "$(date +%T)" "$*" >&2; exit 1; }

# a command on Spark r (rank 0 is this machine); on_in passes this script's input on to it
on()    { local r=$1; shift; if (( r == 0 )); then bash -c "$*"; else ssh -n -o BatchMode=yes "${LAN[r]}" "$*"; fi; }
on_in() { local r=$1; shift; if (( r == 0 )); then bash -c "$*"; else ssh -o BatchMode=yes "${LAN[r]}" "$*"; fi; }
# a script on stdin, run on Spark r with arguments
on_script() { local r=$1; shift; if (( r == 0 )); then bash -s -- "$@"; else ssh -o BatchMode=yes "${LAN[r]}" bash -s -- "$@"; fi; }
load_config() {
  local conf=$REPO/deploy/setup.conf
  [[ -r $conf ]] || die "there is no deploy/setup.conf: copy deploy/setup.conf.example to deploy/setup.conf and fill it in"
  grep -v '^#' "$conf" | grep '<' > /dev/null && die "deploy/setup.conf still has a <placeholder>: fill in every value"
  # shellcheck source=/dev/null
  source "$conf"
  HOST=() LAN=() RAIL_A=() RAIL_B=()
  for r in 0 1 2 3; do
    local line=SPARK$r
    read -r "HOST[$r]" "LAN[$r]" "RAIL_A[$r]" "RAIL_B[$r]" <<< "${!line:-}"
    [[ -n ${RAIL_B[r]:-} ]] || die "SPARK$r in deploy/setup.conf needs four values: hostname, LAN address, rail A address, rail B address"
  done
  [[ -d $CHECKPOINT ]] || die "CHECKPOINT=$CHECKPOINT in deploy/setup.conf is not a folder"
  [[ $NETWORK =~ ^(ask|yes|no)$ ]] || die "NETWORK in deploy/setup.conf must be ask, yes or no"
  [[ $GPU_CLOCK =~ ^(2400|2200|2000|1800)$ ]] || die "GPU_CLOCK in deploy/setup.conf must be 2400, 2200, 2000 or 1800"
}

# ---- check: everything the later steps rely on, before anything is changed ------------------------------------------
step_check() {
  local problems=() line r t
  for t in cmake g++ gcc make git python3 rsync curl openssl docker; do command -v "$t" > /dev/null || problems+=("rank 0 has no $t"); done
  [[ -e /usr/include/infiniband/verbs.h ]] || problems+=("rank 0 has no libibverbs-dev (the file copy over RDMA is built against it)")
  [[ -x /usr/local/cuda-13.0/bin/nvcc ]] || problems+=("rank 0 has no CUDA 13.0 (/usr/local/cuda-13.0/bin/nvcc)")
  docker info > /dev/null 2>&1 || problems+=("rank 0: $USER cannot run docker (add $USER to the docker group, then log in again)")
  for t in config.json tokenizer.json inference/config.json model.safetensors.index.json; do
    [[ -e $CHECKPOINT/$t ]] || problems+=("the checkpoint has no $t: is the download complete?")
  done
  for r in 0 1 2 3; do
    (( r == 0 )) || ssh -n -o BatchMode=yes -o ConnectTimeout=10 "${LAN[r]}" true 2> /dev/null ||
      { problems+=("rank 0 cannot ssh to ${LAN[r]} without a password (Spark $r)"); continue; }
    while read -r line; do [[ -z $line ]] || problems+=("Spark $r (${HOST[r]}): $line"); done < <(on_script "$r" "${HOST[r]}" "$GPU_CLOCK" "$r" <<'EOF'
want_host=$1 clock=$2 rank=$3
[[ $(hostname) == "$want_host" ]] || echo "its hostname is $(hostname), not $want_host as setup.conf says"
command -v nvidia-smi > /dev/null || echo "no NVIDIA driver (nvidia-smi)"
for d in mlx5_0 mlx5_2; do [[ -d /sys/class/infiniband/$d ]] || echo "no RDMA device $d (rdma-core and the ConnectX-7 driver)"; done
sudo -n -l nvidia-smi -lgc "0,$clock" > /dev/null 2>&1 || echo "sudo without a password is missing for: nvidia-smi -lgc 0,$clock (docs/setup.md section 7)"
sudo -n -l sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' > /dev/null 2>&1 || echo "sudo without a password is missing for: sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' (docs/setup.md section 7)"
need=$(( rank == 0 ? 550 : 150 )); free=$(( $(df --output=avail -k "$HOME" | tail -1) / 1048576 ))
(( free >= need )) || echo "only $free GiB free in $HOME, $need GiB needed"
EOF
    )
    on "$r" "grep -qw kho=off /proc/cmdline" || warn "Spark $r runs without the kernel option kho=off; if the engine's start fails in ibv_reg_mr, add it (docs/setup.md section 1)"
    on "$r" "test -r /dev/dri/card0 -a -w /dev/dri/card0" || warn "Spark $r: $USER cannot open /dev/dri/card0, so the Engram cache uses ordinary memory (docs/setup.md section 1)"
  done
  if (( ${#problems[@]} )); then printf '  - %s\n' "${problems[@]}" >&2; die "fix the problems above, then run deploy/setup.sh again"; fi
  say "all four Sparks are ready for the setup"
}

# ---- network: each Spark's two rails addressed, MTU 9000, priority flow control on (network/, NETWORK.md) ------------
rail_plan() {  # the netplan file Spark r needs: the repository's template with its two addresses
  sed -e "s|10.255.0.N/|${RAIL_A[$1]}/|" -e "s|10.255.1.N/|${RAIL_B[$1]}/|" "$REPO/network/51-cx7-roce-static.yaml"
}
rail_setup_in_place() {  # the same settings (comments aside) in Spark r's netplan file, and the flow-control unit enabled
  local want got
  want=$(rail_plan "$1" | grep -v '^\s*#')
  got=$(on "$1" "sudo -n cat /etc/netplan/51-cx7-roce-static.yaml 2> /dev/null" | grep -v '^\s*#') || return 1
  [[ $want == "$got" ]] || return 1
  [[ $(on "$1" "md5sum < /etc/systemd/system/roce-pfc.service 2> /dev/null") == "$(md5sum < "$REPO/network/roce-pfc.service")" ]] &&
    on "$1" "systemctl is-enabled -q roce-pfc.service"
}
step_network() {
  local r todo=() s d ok
  for r in 0 1 2 3; do rail_setup_in_place "$r" || todo+=("$r"); done
  if (( ${#todo[@]} )); then
    [[ $NETWORK == no ]] && die "the rails' setup is missing on Spark(s) ${todo[*]} and NETWORK=no: set it up by NETWORK.md, or set NETWORK=ask"
    if [[ $NETWORK == ask ]]; then
      [[ -t 0 ]] || die "the rails' setup is missing on Spark(s) ${todo[*]}: run deploy/setup.sh network on a terminal, or set NETWORK=yes"
      echo "Spark(s) ${todo[*]} need the rails' setup: a netplan file with their two fabric addresses and MTU 9000, and the"
      echo "flow-control unit (network/roce-pfc.service). Applying netplan can drop the network for a few seconds."
      read -r -p "Install it now? [y/N] " ok; [[ $ok == [yY]* ]] || die "the rails' setup is needed: set it up by NETWORK.md, then run again"
    fi
    for r in "${todo[@]}"; do
      on "$r" "sudo -n true" || die "Spark $r: the rails' setup needs sudo without a password"
      rail_plan "$r" | on_in "$r" "sudo -n install -m 600 /dev/stdin /etc/netplan/51-cx7-roce-static.yaml && sudo -n netplan generate && sudo -n netplan apply"
      say "Spark $r: rails addressed (${RAIL_A[r]}, ${RAIL_B[r]}, MTU 9000)"
    done
    local targets=(); for r in "${todo[@]}"; do targets+=("$USER@${LAN[r]}"); done
    "$REPO/network/install-roce-pfc.sh" --start "${targets[@]}"
  else
    say "the rails' setup is in place on all four Sparks"
  fi
  # the checks that must pass before the engine runs: each rail up at full PCIe width with flow control on priority 3,
  # GID 3 of type RoCE v2, and a full-size frame with the don't-fragment bit from every Spark to every other, on both rails
  for r in 0 1 2 3; do
    while read -r line; do [[ -z $line ]] || die "Spark $r: $line"; done < <(on_script "$r" <<'EOF'
for d in mlx5_0 mlx5_2; do
  net=$(ls /sys/class/infiniband/$d/device/net | head -1); pci=/sys/class/infiniband/$d/device
  [[ $(cat $pci/current_link_width) == "$(cat $pci/max_link_width)" ]] ||
    echo "$d's PCIe link trained at x$(cat $pci/current_link_width) of x$(cat $pci/max_link_width): reboot this Spark (it slows every decode step)"
  [[ $(cat /sys/class/net/$net/mtu) == 9000 ]] || echo "$net has MTU $(cat /sys/class/net/$net/mtu), not 9000"
  dcb pfc show dev "$net" | grep -q '3:on' || echo "$net has no priority flow control on priority 3 (roce-pfc.service)"
  [[ $(cat /sys/class/infiniband/$d/ports/1/gid_attrs/types/3 2> /dev/null) == "RoCE v2" ]] || echo "$d: GID index 3 is not RoCE v2"
done
EOF
    )
    for s in 0 1 2 3; do
      (( s == r )) && continue
      for d in "${RAIL_A[s]}" "${RAIL_B[s]}"; do
        on "$r" "ping -M do -s 8972 -c 2 -W 2 -q $d > /dev/null" || die "Spark $r cannot reach $d with a 9000-byte frame (MTU, cabling or the switch: NETWORK.md)"
      done
    done
  done
  say "the fabric checks passed: full-width links, MTU 9000, flow control, and full-size frames between every pair on both rails"
}

# ---- build: the engine and the front-end, from this clone ---------------------------------------------------------
step_build() {
  if ! command -v cargo > /dev/null && [[ ! -x $HOME/.cargo/bin/cargo ]]; then
    say "installing Rust $RUST_VERSION for $USER (rustup, the Rust project's installer)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION" > "$LOG/setup-rust.log" 2>&1 ||
      die "Rust's installer failed: $LOG/setup-rust.log"
  fi
  export PATH=$HOME/.cargo/bin:$PATH
  say "building the engine (about 2 minutes; the output goes to $LOG/setup-build.log)"
  { cmake -S "$SRC/engine" -B "$B" && cmake --build "$B" -j4; } > "$LOG/setup-build.log" 2>&1 || die "the engine's build failed: $LOG/setup-build.log"
  say "building the front-end (about 1 minute)"
  (cd "$SRC/frontend" && cargo build --release -j4) >> "$LOG/setup-build.log" 2>&1 || die "the front-end's build failed: $LOG/setup-build.log"
  make -C "$REPO/deploy/fabric-xfer" >> "$LOG/setup-build.log" 2>&1 || die "the file copy's build failed: $LOG/setup-build.log"
  "$REPO/deploy/fabric-xfer/fabric-xfer" selftest --addr "${RAIL_A[0]}" --addr "${RAIL_B[0]}" >> "$LOG/setup-build.log" 2>&1 ||
    die "the file copy's self-test found no RDMA on rank 0's rails: $LOG/setup-build.log"
  say "built: the engine, the weight tools, the front-end and the file copy over RDMA (its self-test found both rails)"
}

# ---- install: the folders on every Spark, the fleet file from setup.conf, the binaries, tools and units on rank 0 ---
step_install() {
  local r f=$REPO/deploy/fleet.conf.example
  for r in 0 1 2 3; do on "$r" "mkdir -p ~/dsgb10/{bin,logs,run,spill,weights,vision,engram}"; done
  cp "$f" "$PICO/fleet.conf"
  for r in 0 1 2 3; do
    sed -i -e "s|<rank$r-hostname>|${HOST[r]}|" -e "s|<rank$r-lan-address>|${LAN[r]}|" \
      -e "s|<rank$r-rail-a-address>|${RAIL_A[r]}|g" -e "s|<rank$r-rail-b-address>|${RAIL_B[r]}|g" "$PICO/fleet.conf"
  done
  cp "$PICO/fleet.conf" "$PICO/bin/fleet.conf"
  "$REPO/deploy/pico-ctl.sh" install "$SRC"
  ln -sfn "$CHECKPOINT" "$PICO/model"
  say "installed: the binaries and tools in $PICO/bin, the three units in ~/.config/systemd/user, the checkpoint as $PICO/model"
}

# ---- weights: every Spark's files cut from the checkpoint on rank 0, checked against it, and sent over the fabric ----
step_weights() {
  local r todo=() workers=()
  for r in 0 1 2 3; do
    if on "$r" "test -e \$HOME/dsgb10/weights/.complete-rank$r"; then say "Spark $r already has its files: kept"; else todo+=("$r"); fi
  done
  (( ${#todo[@]} )) || return 0
  mkdir -p "$CUT"/{weights,vision,engram,bin}
  cp "$B/weights/dsw_load" "$CUT/bin/"
  for r in "${todo[@]}"; do cut_rank "$r"; (( r == 0 )) || workers+=("$r"); done
  (( ${#workers[@]} == 0 )) || send_to_workers "${workers[@]}"
  if [[ " ${todo[*]} " == *" 0 "* ]]; then  # rank 0's own files: moved into place, the shared ones copied
    mv "$CUT/weights/rank0.dsw" "$PICO/weights/"; mv "$CUT/vision/vision.rank0.dsw" "$PICO/vision/"
    mv "$CUT/engram/engram-l1-r0of4.bin" "$CUT/engram/engram-l14-r0of4.bin" "$PICO/engram/"
    cp "$CUT/engram/engram_hashmap.bin" "$PICO/engram/"; cp "$CUT/bin/dsw_load" "$PICO/bin/"
  fi
  say "loading each Spark's weight file with every tensor's CRC (about 30 s a Spark)"
  for r in "${todo[@]}"; do
    on "$r" "\$HOME/dsgb10/bin/dsw_load \$HOME/dsgb10/weights/rank$r.dsw --verify-crc --rank $r" > /dev/null 2>&1 ||
      die "Spark $r's weight file does not load with its CRCs"
    on "$r" "touch \$HOME/dsgb10/weights/.complete-rank$r"   # written last: a run cut short does this Spark again
  done
  rm -rf "$CUT"
  say "every Spark has its weight file (loaded with every tensor's CRC), its quarter of the image encoder, its Engram shards and the hash map"
}
run_logged() { local log=$LOG/setup-$1.log; shift; "$@" >> "$log" 2>&1 || die "$(basename "$1") failed: $log"; }
cut_rank() {  # Spark r's files, cut and checked on rank 0 into $CUT, laid out as under ~/dsgb10
  local r=$1
  say "Spark $r: cutting its weight file (about 80 s), then comparing every byte with the checkpoint (about 70 s)"
  run_logged weights "$B/weights/dsw_convert" --ckpt "$CHECKPOINT" --rank "$r" --out "$CUT/weights/rank$r.dsw"
  run_logged weights "$B/weights/dsw_verify" --ckpt "$CHECKPOINT" --file "$CUT/weights/rank$r.dsw" --threads 4
  run_logged vision "$B/weights/dsw_convert" --vision --ckpt "$CHECKPOINT" --rank "$r" --out "$CUT/vision/vision.rank$r.dsw"
  run_logged vision "$B/weights/dsw_verify" --vision --ckpt "$CHECKPOINT" --file "$CUT/vision/vision.rank$r.dsw" --threads 4
  say "Spark $r: packing its Engram shards (about 75 s)"
  run_logged engram "$B/engram/engram_pack" "$CHECKPOINT" "$CUT/engram" "$r"
  [[ -s $CUT/engram/engram_hashmap.bin ]] ||
    run_logged engram python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$CHECKPOINT" "$CUT/engram/engram_hashmap.bin"
}
send_to_workers() {  # one run over RDMA on both rails: each worker gets its own files and the shared ones, each file read once
  local r targets=() addresses=() i=0
  for r in "$@"; do targets+=("${LAN[r]}"); addresses+=("${RAIL_A[r]},${RAIL_B[r]}"); done
  say "sending Spark(s) $* their files over RDMA on both rails, all at once (about 1.5 minutes: 128 GB each, every chunk checked)"
  {
    for r in "$@"; do  # "N<TAB>PATH": the Nth target only (deploy/fabric-xfer/README.md)
      i=$((i + 1))
      printf '%s\t%s\n' "$i" "weights/rank$r.dsw" "$i" "vision/vision.rank$r.dsw" "$i" "engram/engram-l1-r${r}of4.bin" "$i" "engram/engram-l14-r${r}of4.bin"
    done
    printf '%s\n' engram/engram_hashmap.bin bin/dsw_load   # every target
  } | FX_OPTS="--progress-s 30" "$REPO/deploy/fabric-xfer/fabric-xfer.sh" -l setup "$(IFS=,; echo "${targets[*]}")" "$(IFS=';'; echo "${addresses[*]}")" \
      "$CUT" "\$HOME/dsgb10" 2>&1 | tee -a "$LOG/setup-copy.log" || die "sending the workers their files failed: $LOG/setup-copy.log"
}

# ---- settings: rank 0's settings file, the abliteration file and the API key ---------------------------------------
step_settings() {
  local env=$PICO/pico.env new r
  cp "$SRC/tools/ablit/ablit.bin" "$PICO/ablit.bin"
  [[ $(sha256sum < "$PICO/ablit.bin" | cut -d' ' -f1) == "$ABLIT_SHA256" ]] || die "ablit.bin's sha256 is not the expected one"
  [[ -s $PICO/api-key ]] || { (umask 077; openssl rand -hex 24 > "$PICO/api-key"); say "made an API key: $PICO/api-key"; }
  new=$(mktemp)
  sed -e "s|<user>|$USER|g" -e "s|^GPU_CLOCK=.*|GPU_CLOCK=$GPU_CLOCK|" "$REPO/deploy/pico.env.example" > "$new"
  for r in 0 1 2 3; do sed -i -e "s|<rank$r-lan-address>|${LAN[r]}|g" -e "s|<rank$r-rail-a-address>|${RAIL_A[r]}|g" "$new"; done
  [[ -z ${EXTRA_LISTEN:-} ]] || sed -i "s|^FRONT_ARGS=|FRONT_ARGS=--listen $EXTRA_LISTEN |" "$new"
  if [[ ! -x /usr/local/bin/dgx-fan-fleet ]]; then  # no fan tool: the dashboard shows no cooling box (docs/setup.md section 9)
    sed -i -e 's| --fan-tool /usr/local/bin/dgx-fan-fleet||' -e '/^DGX_FAN_/d' "$new"
  fi
  grep -v '^#' "$new" | grep '<' > /dev/null && die "pico.env would keep a <placeholder>: $new"
  if [[ -e $env ]] && ! cmp -s "$new" "$env"; then cp "$env" "$env.before-setup"; say "kept your previous pico.env as $env.before-setup"; fi
  mv "$new" "$env"
  say "settings: $env (the served settings: README, As served), ablit.bin, the API key"
}

# ---- ring: the engine's own transport test on all four, as the fleet file says and in the served direct mode --------
step_ring() {
  if systemctl --user is-active -q pico-engine; then say "the engine is running: the ring check runs only with it stopped, skipped"; return; fi
  local mode out
  for mode in 0 2; do
    out=$(cd "$SRC" && DSGB10_RING_DIRECT=$mode FLEET=$PICO/fleet.conf engine/server/ring.sh engine/comm/run4.sh engine/build/comm/ring_test 2>&1) ||
      { echo "$out" > "$LOG/setup-ring.log"; die "the ring check failed (DSGB10_RING_DIRECT=$mode): $LOG/setup-ring.log"; }
    grep -q FAIL <<< "$out" && { echo "$out" > "$LOG/setup-ring.log"; die "the ring check reported a failure (DSGB10_RING_DIRECT=$mode): $LOG/setup-ring.log"; }
  done
  say "the ring check passed on all four, in both modes"
}

# ---- media: the worker that reads images and clips, as a container image ------------------------------------------
step_media() {
  local image; image=$(sed -n 's/^MEDIA_IMAGE=//p' "$PICO/pico.env")
  (cd "$SRC/tools/vision" && docker build -q -f Dockerfile.media-worker -t "$image" .) > "$LOG/setup-media.log" 2>&1 || die "the media worker's image failed: $LOG/setup-media.log"
  say "media worker image built: $image"
}

# ---- units: the three services start at boot -------------------------------------------------------------------
step_units() {
  if [[ $(loginctl show-user "$USER" -p Linger --value 2> /dev/null) != yes ]]; then
    sudo -n loginctl enable-linger "$USER" || die "starting the services at boot needs: sudo loginctl enable-linger $USER"
  fi
  systemctl --user daemon-reload
  systemctl --user enable pico-media pico-engine pico-front 2> /dev/null
  say "pico-media, pico-engine and pico-front start at boot"
}

# ---- start: the services, then the checks of a first answer ----------------------------------------------------
step_start() {
  say "starting the media worker, the engine on all four Sparks and the front-end"
  systemctl --user start pico-media pico-engine || die "the engine did not start: journalctl --user -u pico-engine"
  systemctl --user start pico-front
  for _ in $(seq 60); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 2; done
  PICO_KEY_FILE=$PICO/api-key python3 - <<'EOF' || die "the first-answer checks failed (above)"
import base64, json, os, urllib.request
key = open(os.environ["PICO_KEY_FILE"]).read().strip()
def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(req, timeout=600))
def ask(model, content):
    r = call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 64,
                                      "temperature": 0, "chat_template_kwargs": {"thinking": False}})
    return r["model"], r["choices"][0]["message"]["content"] or ""
names = [m["id"] for m in call("/v1/models")["data"]]
plain = min(names, key=len); ablit = plain + "-ablit"
assert ablit in names, f"the models are {names}: no {ablit}"
_, text = ask(plain, "Say pong and nothing else.")
assert "pong" in text.lower(), f"asked for pong, got {text!r}"
model, _ = ask(ablit, "Say pong and nothing else.")
assert model == ablit, f"the -ablit name answered as {model}"
red = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAUElEQVR42u3PQREAAAQAMGTQP5kwUni42xospzs+q3hOQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4N4CQ5MBhMgt2OkAAAAASUVORK5CYII="
_, text = ask(plain, [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + red}},
                      {"type": "text", "text": "What colour fills this image? One word."}])
assert "red" in text.lower(), f"asked for the colour of a red image, got {text!r}"
print(f"  the API answers: {plain} and {ablit}, a text answer, and an image read as {text.strip()!r}")
EOF
  local lan; lan=$(sed -n 's/^LAN_ADDR=//p' "$PICO/pico.env")
  say "pico is serving: http://$lan:8000/v1 (OpenAI and Anthropic APIs), the dashboard at http://$lan:8000/dashboard, the key in $PICO/api-key"
}

# ---- main ------------------------------------------------------------------------------------------------------
load_config
mkdir -p "$LOG"
(( $# )) || { say "pico-dgx-ds4's setup: ${#STEPS[@]} steps, about 25 minutes on four Sparks"; set -- "${STEPS[@]}"; }
for step in "$@"; do
  [[ " ${STEPS[*]} " == *" $step "* ]] || die "no step '$step': the steps are ${STEPS[*]}"
  say "== $step (${ABOUT[$step]})"
  start=$(date +%s)
  "step_$step"
  took=$(( $(date +%s) - start )); say "== $step done in $(( took / 60 )) min $(( took % 60 )) s"
done
