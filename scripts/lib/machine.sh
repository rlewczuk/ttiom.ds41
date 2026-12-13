# SPDX-License-Identifier: Apache-2.0
#
# Sourced by scripts/quickcheck, scripts/fullcheck, scripts/golden and scripts/qwen4-teacher: finds the
# checkout, loads the machine values and provides the build helpers, load1, io_full60 and tool_run. Locks
# and resets are scripts/device-run's.
# Sets: top (this checkout), main (the main checkout, or top outside git), checkout_name, _ttiom_in_git.

die() { echo "${0##*/}: $*" >&2; exit 64; }

_ttiom_script_top=$(dirname "$(dirname "$(dirname "$(realpath "${BASH_SOURCE[0]:-$0}")")")")
_ttiom_in_git=0
top=$_ttiom_script_top
main=$_ttiom_script_top
if [ -e "$_ttiom_script_top/.git" ] &&
    _ttiom_git_top=$(git -C "$_ttiom_script_top" rev-parse --show-toplevel 2>/dev/null) &&
    [ "$_ttiom_git_top" = "$_ttiom_script_top" ] &&
    _ttiom_git_common=$(git -C "$_ttiom_script_top" rev-parse --path-format=absolute --git-common-dir 2>/dev/null); then
    _ttiom_in_git=1
    top=$_ttiom_git_top
    main=$(dirname "$_ttiom_git_common")
fi
case $top in
    */.cswtmp/*/*) _ttiom_rel=${top#*/.cswtmp/*/}; checkout_name=${_ttiom_rel//\//--} ;;
    */.cswd/work/*) _ttiom_rel=${top#*/.cswd/work/}; checkout_name=${_ttiom_rel//\//--} ;;
    *) checkout_name=${top##*/} ;;
esac
unset _ttiom_script_top _ttiom_git_top _ttiom_git_common _ttiom_rel

# Machine values: the environment wins over the machine env file.
env_file=${TTIOM_ENV:-$main/.cswd/machine.env}
if [ -f "$env_file" ]; then
    saved_env=$(export -p)
    set -a; . "$env_file"; set +a
    eval "$saved_env" 2>/dev/null
fi
# Temp files of the tests and tools go to this checkout's own directory under TTIOM_TMP_DIR
# when it is set, which scripts/clean-tmp removes (docs/TESTING_MANUAL.md § Test temp files).
# OpenMPI (initialised by tt-metal) puts its shared-memory segments there too, not in /dev/shm.
if [ -n "${TTIOM_TMP_DIR:-}" ]; then
    mkdir -p "$TTIOM_TMP_DIR/$checkout_name" 2>/dev/null || die "cannot create the temp directory $TTIOM_TMP_DIR/$checkout_name (TTIOM_TMP_DIR)"
    export TMPDIR=$TTIOM_TMP_DIR/$checkout_name
    export OMPI_MCA_btl_sm_backing_directory=${OMPI_MCA_btl_sm_backing_directory:-$TMPDIR}
fi

# log_step LOG NAME [CMD...]: a step's header line in LOG, for reading the order and times.
log_step() {
    local log=$1 name=$2; shift 2
    echo "== $(date +%T) $name:$(printf ' %q' "$@")" >> "$log"
}

# configure_build BUILD_DIR LOG [CMAKE_ARGS...]: configure from the default preset on
# first use, then build. ccache's settings are in the launcher, not the environment, so they
# live in the build dir and a plain `cmake --build` compiles as the scripts do: one __FILE__
# form (relative to the build dir) for every object, which doctest's file order relies on.
# base_dir=$main and hash_dir=false share the cache across Worktrees; max_size=$TTIOM_CCACHE_SIZE
# (machine.env) when set, so the shared cache keeps the objects other Worktrees built. It links
# with mold when ${TTIOM_MOLD-$(command -v mold)} names one (the variable is a test hook; "" is
# no mold): every libttiom change relinks ~80 test executables. A build dir with an older ccache
# launcher, or without a linker type while mold is there, is reconfigured once (ninja then
# recompiles all, as ccache hits, and relinks). A build dir configured by hand without a build
# type compiles -O0 (its timed tests flake); it gets the preset's RelWithDebInfo once. A type
# the user chose is left alone. It builds with --parallel ${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}:
# CMake 4 ignores the variable under a bare --parallel, which runs an unbounded make -j on a
# Makefiles build dir.
configure_build() {
    local build=$1 log=$2; shift 2
    local launcher= mold=${TTIOM_MOLD-$(command -v mold)}
    if command -v ccache >/dev/null; then
        launcher="ccache;base_dir=$main;hash_dir=false"
        [ -n "${TTIOM_CCACHE_SIZE:-}" ] && launcher+=";max_size=$TTIOM_CCACHE_SIZE"
    fi
    if [ ! -f "$build/CMakeCache.txt" ]; then
        local cmd=(cmake -S "$top" --preset default -B "$build")
        [ -n "$launcher" ] && cmd+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [ -n "$mold" ] && cmd+=(-DCMAKE_LINKER_TYPE=MOLD)
        cmd+=("$@")
        log_step "$log" configure "${cmd[@]}"
        "${cmd[@]}" >> "$log" 2>&1 || return 1
    else
        local changes=() cached
        cached=$(sed -n 's/^CMAKE_CXX_COMPILER_LAUNCHER:[^=]*=//p' "$build/CMakeCache.txt")
        [[ -n $launcher && $cached == ccache* && $cached != "$launcher" ]] &&
            changes+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [[ -n $mold ]] && ! grep -q '^CMAKE_LINKER_TYPE:[^=]*=.' "$build/CMakeCache.txt" &&
            changes+=(-DCMAKE_LINKER_TYPE=MOLD)
        grep -q '^CMAKE_BUILD_TYPE:[^=]*=$' "$build/CMakeCache.txt" &&
            changes+=(-DCMAKE_BUILD_TYPE=RelWithDebInfo)
        if [ ${#changes[@]} -gt 0 ]; then
            local cmd=(cmake -S "$top" -B "$build" "${changes[@]}")
            log_step "$log" reconfigure "${cmd[@]}"
            "${cmd[@]}" >> "$log" 2>&1 || return 1
        fi
    fi
    local jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
    log_step "$log" build cmake --build "$build" --parallel "$jobs"
    cmake --build "$build" --parallel "$jobs" >> "$log" 2>&1
}


# load1: the 1-minute load, the first field of ${TTIOM_LOADAVG:-/proc/loadavg} (the
# variable is a test hook), or "?" when it cannot be read. Never fails.
load1() {
    local l=
    { read -r l _ < "${TTIOM_LOADAVG:-/proc/loadavg}"; } 2>/dev/null
    [[ $l =~ ^[0-9]+(\.[0-9]+)?$ ]] || l='?'
    echo "$l"
}

# io_full60: the I/O pressure, the avg60 field of the `full` line of
# ${TTIOM_PRESSURE_IO:-/proc/pressure/io} (the variable is a test hook): the percentage of
# the last minute in which every non-idle task waited on I/O. "?" when it cannot be read
# (no PSI in the kernel). Never fails.
io_full60() {
    local kind rest v=
    {
        while read -r kind rest; do
            [ "$kind" = full ] || continue
            [[ " $rest " =~ \ avg60=([^ ]*)\  ]] && v=${BASH_REMATCH[1]}
            break
        done < "${TTIOM_PRESSURE_IO:-/proc/pressure/io}"
    } 2>/dev/null
    [[ $v =~ ^[0-9]+(\.[0-9]+)?$ ]] || v='?'
    echo "$v"
}

# tool_run TOOL ENTRY [ARGS...]: runs `ENTRY ARGS`, or `CMD ARGS` for `run CMD [ARGS...]`, through uv in the
# venv of the uv project tools/TOOL; never returns. The venv lives outside the versioned tree:
# - The main checkout syncs the shared venv $main/.cswd/venv/TOOL (--locked: a stale uv.lock fails instead
#   of being rewritten).
# - A Worktree never syncs the shared venv, whose editable install would then point at the Worktree (and at
#   nothing once it is removed). When a read-only `uv sync --check` finds this tree's locked packages
#   there, it runs there unsynced with its own tools/TOOL/src first on PYTHONPATH.
# - Otherwise it syncs a venv of its own, $TTIOM_TMP_DIR/<tree>/TOOL-venv (minutes and ~5 GB once), which
#   scripts/clean-tmp removes; the message says why, with uv's output of the check.
tool_run() {
    local tool=$1 entry=$2; shift 2
    local cmd=("$entry" "$@")
    if [ "${1:-}" = run ]; then
        shift; [ $# -gt 0 ] || die "run needs a command"
        cmd=("$@")
    fi
    local project=$top/tools/$tool shared=$main/.cswd/venv/$tool sync=--locked why=
    if [ "$_ttiom_in_git" = 1 ] && [ "$top" = "$main" ]; then
        export UV_PROJECT_ENVIRONMENT=$shared
    elif [ "$_ttiom_in_git" = 1 ] && [ -d "$shared" ] && why=$(UV_PROJECT_ENVIRONMENT=$shared \
            uv sync --project "$project" --locked --inexact --no-install-project --check 2>&1); then
        export UV_PROJECT_ENVIRONMENT=$shared PYTHONPATH=$project/src${PYTHONPATH:+:$PYTHONPATH}
        sync=--no-sync
    else
        if [ "$_ttiom_in_git" = 0 ]; then
            why="git-less checkout (no shared venv)"
        elif [ ! -d "$shared" ]; then
            why="no shared venv $shared"
        fi
        [ -n "${TTIOM_TMP_DIR:-}" ] || die "the shared venv $shared lacks this tree's locked packages, and TTIOM_TMP_DIR is unset for this tree's own venv; uv sync --check said:"$'\n'"$why"
        export UV_PROJECT_ENVIRONMENT=$TTIOM_TMP_DIR/$checkout_name/$tool-venv
        echo "${0##*/}: the shared venv lacks this tree's locked packages; using this tree's own $UV_PROJECT_ENVIRONMENT. uv sync --check said:" >&2
        echo "$why" >&2
    fi
    exec uv run --project "$project" "$sync" "${cmd[@]}"
}
